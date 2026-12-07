"""Continue GRPO with the original optimizer, reference and global rollout seeds."""
import argparse
from datetime import datetime, timezone
import gc
import gzip
import json
import math
import os
from pathlib import Path
import resource
from statistics import fmean
import sys
import time
import traceback

import torch
from filelock import FileLock
from peft import set_peft_model_state_dict
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "grpo_accum07" / "code"))
import train_accum as tr
from train_short import grpo_objective, sequence_logps
from thermal_guard import CoolingDeadline, ThermalGuard


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sample_and_score(model, tokenizer, ids, cfg, group_seed, batch, gold, guard, update):
    answers, texts, scores = [], [], []
    eos = model.generation_config.eos_token_id
    eos_set = set(eos if isinstance(eos, (tuple, list)) else [eos])
    model.eval()
    while len(answers) < tr.G:
        n = min(batch, tr.G - len(answers))
        guard("generating")
        update(phase="generating", group_completed=len(answers), generation_batch=n)
        # Same seed schedule and decoding options as the original generate_group.
        torch.manual_seed(group_seed + len(answers))
        try:
            with torch.inference_mode():
                prompts = ids.expand(n, -1).contiguous()
                generated = model.generate(input_ids=prompts, attention_mask=torch.ones_like(prompts),
                                           do_sample=True, temperature=cfg["temperature"], top_k=0, top_p=1.,
                                           repetition_penalty=1., max_new_tokens=cfg["max_new_tokens"],
                                           pad_token_id=tokenizer.eos_token_id, use_cache=True)
                tails = generated[:, ids.size(1):].tolist()
                del prompts, generated
        except torch.OutOfMemoryError:
            if n == 1:
                raise
            tails = None
        if tails is None:
            # Leave the except block before reclaiming the failed generation's cache.
            gc.collect()
            torch.cuda.empty_cache()
            batch = n // 2
            continue
        for tokens in tails:
            end = next((i+1 for i, token in enumerate(tokens) if token in eos_set), len(tokens))
            answer = tokens[:end]
            text = tokenizer.decode(answer, skip_special_tokens=True)
            score = tr.score_completion(text, gold)
            answers.append(answer)
            texts.append(text)
            scores.append(score)
    return answers, texts, scores, batch


def traced_gradients(model, prompt, answers, advantages, cfg, chunk, guard):
    loss_total, kl_total, traces = 0., 0., []
    for tokens, a in zip(answers, advantages):
        guard("reference_forward")
        c = torch.tensor([tokens], device=prompt.device)
        model.set_adapter("ref", inference_mode=True)
        model.eval()
        with torch.no_grad():
            ref = sequence_logps(model, prompt, c, cfg["temperature"], chunk, False)
        guard("policy_backward")
        model.set_adapter("default")
        model.train()
        policy = sequence_logps(model, prompt, c, cfg["temperature"], chunk, True)
        loss, kl = grpo_objective(policy, ref, a, cfg["beta"])
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite GRPO loss")
        (loss / tr.G).backward()
        with torch.no_grad():
            delta = ref - policy.detach()
            token_kl = delta.expm1() - delta
            traces.append(dict(reference_logp=ref.tolist(), policy_logp=policy.detach().tolist(),
                               k3=token_kl.tolist(), mean_kl=kl.item()))
        loss_total += loss.item() / tr.G
        kl_total += kl.item() / tr.G
        del c, ref, policy, loss, kl, delta, token_kl
    return loss_total, kl_total, traces


def process_prompt(model, tokenizer, optimizer, params, sums, system, row, group,
                   step, cfg, batch, chunk, update, guard):
    tick, cpu_tick = time.monotonic(), time.process_time()
    torch.cuda.reset_peak_memory_stats()
    sample_id = row["chunk_id"]
    update(phase="starting_group", active_step=step, active_group=group, sample_id=sample_id)
    prompt = tokenizer.apply_chat_template([
        {"role": "system", "content": system},
        {"role": "user", "content": "Extract chains from this passage:\n\n" + row["text"]},
    ], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], device="cuda")
    model.set_adapter("default")
    gold = tr.target_without_evidence(row["chains"])
    answers, texts, scores, batch = sample_and_score(model, tokenizer, ids, cfg, cfg["seed"] + 100 * group,
                                                    batch, gold, guard, update)
    generation_peak = torch.cuda.max_memory_allocated() / 2**20
    generation_reserved = torch.cuda.max_memory_reserved() / 2**20
    torch.cuda.reset_peak_memory_stats()
    rewards = [float(s["reward"]) for s in scores]
    if not all(math.isfinite(r) and 0 <= r <= 1.00000001 for r in rewards):
        raise ValueError(f"Invalid reward in {sample_id}")
    update(phase="backward", group_completed=tr.G, group_reward=fmean(rewards))
    vec = torch.tensor(rewards, dtype=torch.float32, device=ids.device)
    std = vec.std(correction=1)
    adv = ((vec - vec.mean()) / (std + 1e-4) if len(set(rewards)) > 1 else torch.zeros_like(vec))
    while True:
        try:
            loss, kl, traces = traced_gradients(model, ids, answers, adv, cfg, chunk, guard)
            break
        except torch.OutOfMemoryError:
            if chunk <= 4:
                raise
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        chunk //= 2
        update(phase="retrying_backward", logits_chunk=chunk)
    tr.cpu_accumulate(sums, params)
    lengths = [len(a) for a in answers]
    record = dict(step=group, update_step=step, policy_step=step-1, sample_id=sample_id,
                  reward=fmean(rewards), reward_std=float(std), rewards=rewards, loss=loss, kl=kl,
                  unique_text_count=len(set(texts)), unique_reward_count=len(set(rewards)),
                  valid_fraction=fmean(bool(s["valid"]) for s in scores), completion_tokens=lengths,
                  generation_batch=batch, logits_chunk=chunk, seconds=time.monotonic()-tick,
                  cpu_seconds=time.process_time()-cpu_tick, generation_peak_alloc_mib=generation_peak,
                  backward_peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_memory_mib=max(generation_peak, torch.cuda.max_memory_allocated()/2**20),
                  peak_reserved_mib=max(generation_reserved, torch.cuda.max_memory_reserved()/2**20),
                  process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    roll = dict(step=group, update_step=step, policy_step=step-1, sample_id=sample_id,
                candidates=[dict(raw_output=t, score=s, new_tokens=n, kl=trace["mean_kl"])
                            for t,s,n,trace in zip(texts,scores,lengths,traces)])
    for a, trace in zip(answers, traces):
        trace["token_ids"] = a
    token_record = dict(step=group, sample_id=sample_id, candidates=traces)
    return record, roll, token_record, batch, chunk


def save_trace(directory, step, groups):
    path = directory / "token_trace" / f"update-{step}.json.gz"
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3) as stream:
        json.dump(dict(update_step=step, policy_step=step-1, groups=groups), stream,
                  ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    temp.replace(path)


def restore_journals(out, parent_step, step):
    for name in ("progress.jsonl", "groups.jsonl", "rollouts.jsonl"):
        (out / name).write_text("", encoding="utf-8")
    for i in range(parent_step + 1, step + 1):
        packet = read_json(out / "commits" / f"update-{i}.json")
        if packet["update"]["step"] != i or not (out / "token_trace" / f"update-{i}.json.gz").is_file():
            raise ValueError(f"Incomplete update {i}")
        tr.journal(out, packet)


def publish_best(out, adapter, best):
    # The immutable source and metadata are referenced by the committed
    # optimizer snapshot, so interruption during publication is recoverable.
    src = out / "best_records" / f"policy-{best['policy_step']}.safetensors"
    tr.publish_adapter(out / "best_train_reward_adapter", adapter, src)
    tr.write_json(out / "best_train_reward.json", best)


def run(args, update):
    out, data, parent = args.output_dir, args.data_dir, args.parent_run
    guard = ThermalGuard(args.pause_at_c, args.resume_at_c, args.deadline_utc, update)
    manifest = read_json(data / "manifest.json")
    prior = read_json(parent / "config.json")
    parent_status = read_json(parent / "job_status.json")
    offset = parent_status["step"]
    if parent_status["state"] != "completed" or offset != manifest["parent_step"]:
        raise RuntimeError("Frozen parent update does not match parent run")
    adapter = Path(prior["init_adapter"])
    parent_cp = parent / "resume.pt"
    for path, expected in [
        (parent_cp, manifest["parent_resume_sha256"]),
        (parent / "final_adapter" / "adapter_model.safetensors", manifest["parent_adapter_sha256"]),
        (adapter / "adapter_model.safetensors", prior["initial_adapter_sha256"]),
        (data / "train.jsonl", manifest["train_sha256"]),
        (data / "system_prompt.txt", prior["system_prompt_sha256"]),
        (tr.SHORT / "activity_reward.py", prior["reward_sha256"]),
        (tr.SHORT / "train_short.py", prior["objective_helpers_sha256"]),
    ]:
        if tr.digest(path) != expected:
            raise ValueError(f"Frozen input differs: {path}")
    rows = tr.read_annotations(data / "train.jsonl")
    if not rows or len(rows) % tr.ACCUM:
        raise ValueError("Expected complete groups of four training records")
    system = (data / "system_prompt.txt").read_text(encoding="utf-8")
    limit = offset + len(rows) // tr.ACCUM
    cfg = dict(prior, train_sha256=manifest["train_sha256"], train_size=len(rows), total_steps=limit,
               parent_run=str(parent.resolve()), parent_step=offset, parent_resume_sha256=manifest["parent_resume_sha256"],
               initial_generation_batch=args.generation_batch)
    if [cfg["group_size"], cfg["temperature"], cfg["learning_rate"], cfg["schedule"], cfg["accumulation_steps"]] != [
        8, .7, 5e-6, "constant", 4
    ]:
        raise ValueError("Unexpected parent objective settings")
    cp = out / "resume.pt"
    config_file = out / "config.json"
    if args.resume:
        recorded_cfg = read_json(config_file)
        # This field records how the run started. Subsequent microbatch sizes
        # are runtime caps, logged in the status and each committed group.
        cfg["initial_generation_batch"] = recorded_cfg["initial_generation_batch"]
        if cfg != recorded_cfg:
            raise ValueError("Resume configuration mismatch")
    else:
        if cp.exists() or config_file.exists():
            raise FileExistsError("Run already exists; use --resume")
        tr.write_json(config_file, cfg)
    for name in ("commits", "token_trace", "best_records"):
        (out / name).mkdir(exist_ok=True)
    update(phase="loading_model", step=offset, total_steps=limit, total_groups=limit*tr.ACCUM,
           extension_train_size=len(rows), parent_step=offset)
    tokenizer, model, params = tr.load_model(adapter, cfg["model"])
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0., foreach=False)
    source = cp if args.resume and cp.exists() else parent_cp
    saved = torch.load(source, map_location="cpu", weights_only=True)
    completed, batch, chunk, durations = (saved[k] for k in ("step", "batch", "chunk", "durations"))
    if (source == parent_cp and completed != offset) or not offset <= completed <= limit:
        raise ValueError("Unexpected resume step")
    batch = min(batch, args.generation_batch)
    chunk = min(chunk, args.logits_chunk)
    set_peft_model_state_dict(model, saved["policy"], adapter_name="default")
    optimizer.load_state_dict(saved["optimizer"])
    if any(g["lr"] != cfg["learning_rate"] for g in optimizer.param_groups):
        raise ValueError("Restored learning rate differs from parent")
    best = saved.get("best")
    if completed > offset and completed % 8 == 0:
        tr.publish_adapter(out/f"checkpoint-{completed}", adapter, saved["policy"])
    del saved
    if best is not None:
        publish_best(out, adapter, best)
    restore_journals(out, offset, completed)
    update(phase="ready", step=completed, generation_batch=batch, logits_chunk=chunk,
           pause_at_c=args.pause_at_c, resume_at_c=args.resume_at_c)
    tracked = next(p for n,p in model.named_parameters() if "lora_B.default" in n)
    reason = "sample_limit"
    for step in range(completed + 1, limit + 1):
        estimate = max(fmean(durations[-4:]), durations[-1]) if durations else 180.
        if time.time() + estimate + 8 >= args.deadline_utc:
            reason = "time_budget"
            break
        tick = time.monotonic()
        groups, rolls, traces, sums = [], [], [], [None]*len(params)
        optimizer.zero_grad(set_to_none=True)
        try:
            for group in range((step-1)*tr.ACCUM + 1, step*tr.ACCUM + 1):
                row = rows[group - offset*tr.ACCUM - 1]
                g, r, trace, batch, chunk = process_prompt(model, tokenizer, optimizer, params, sums, system,
                                                           row, group, step, cfg, batch, chunk, update, guard)
                groups.append(g)
                rolls.append(r)
                traces.append(trace)
            guard("optimizer_update")
        except CoolingDeadline:
            optimizer.zero_grad(set_to_none=True)
            del sums
            model.set_adapter("default")
            reason = "time_budget"
            break
        tr.assign_mean_grad(params, sums)
        del sums
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
        mean_reward = fmean(g["reward"] for g in groups)
        improved = best is None or mean_reward > best["mean_reward"]
        if improved:
            best = dict(policy_step=step-1, update_step=step, mean_reward=mean_reward,
                        sample_ids=[g["sample_id"] for g in groups])
            record = out / "best_records" / f"policy-{step-1}.safetensors"
            temp = record.with_suffix(".tmp")
            save_file(tr.policy_state(model), str(temp), metadata={"format":"pt"})
            temp.replace(record)
        previous = tracked.detach().clone()
        optimizer.step()
        delta = float((tracked.detach()-previous).abs().max())
        del previous
        optimizer.zero_grad(set_to_none=True)
        last = dict(step=step, policy_step=step-1, groups_seen=step*tr.ACCUM,
                    extension_groups_seen=(step-offset)*tr.ACCUM,
                    sample_ids=[g["sample_id"] for g in groups], learning_rate=cfg["learning_rate"],
                    grad_norm=norm, tracked_adapter_max_delta=delta, generation_batch=batch, logits_chunk=chunk,
                    **{k:fmean(g[k] for g in groups) for k in ("loss","kl","reward","reward_std","valid_fraction")},
                    peak_memory_mib=max(torch.cuda.max_memory_allocated()/2**20, *(g["peak_memory_mib"] for g in groups)),
                    seconds=time.monotonic()-tick)
        packet = dict(update=last,groups=groups,rollouts=rolls)
        save_trace(out, step, traces)
        tr.write_json(out/"commits"/f"update-{step}.json", packet)
        state = tr.policy_state(model)
        durations.append(last["seconds"]+3)
        temp = out / "resume.pt.tmp"
        torch.save(dict(policy=state, optimizer=optimizer.state_dict(), step=step, batch=batch,
                        chunk=chunk, durations=durations, best=best), temp)
        temp.replace(cp)
        if step % 8 == 0:
            tr.publish_adapter(out/f"checkpoint-{step}", adapter, state)
        if improved:
            publish_best(out, adapter, best)
        tr.journal(out, packet)
        durations[-1] = time.monotonic()-tick
        completed = step
        update(step=completed, groups_seen=completed*tr.ACCUM, extension_groups_seen=(completed-offset)*tr.ACCUM,
               phase="committed", reward=mean_reward, loss=last["loss"], seconds_last_update=durations[-1])
        print(json.dumps(last, ensure_ascii=True), flush=True)
    if completed == offset:
        raise RuntimeError("Training deadline too early for the first full update")
    tr.publish_adapter(out/"final_adapter", adapter, tr.policy_state(model))
    update(state="completed", phase="completed", step=completed, groups_seen=completed*tr.ACCUM,
           extension_groups_seen=(completed-offset)*tr.ACCUM, stop_reason=reason, exit_code=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"run")
    parser.add_argument("--parent-run", type=Path, default=ROOT.parent/"grpo_accum07/run")
    parser.add_argument("--deadline-utc", type=float, required=True)
    parser.add_argument("--generation-batch", type=int, default=1, choices=(1,2,4,8))
    parser.add_argument("--logits-chunk", type=int, default=8, choices=(4,8,16,32))
    parser.add_argument("--pause-at-c", type=int, default=75)
    parser.add_argument("--resume-at-c", type=int, default=70)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output_dir/".train.lock"), timeout=0):
        status = dict(state="running", pid=os.getpid())
        def update(**values):
            status.update(values, updated_at=datetime.now(timezone.utc).isoformat())
            tr.write_json(args.output_dir/"job_status.json", status)
        try:
            update(phase="initializing")
            run(args, update)
        except BaseException:
            update(state="failed", phase="failed", error=traceback.format_exc(), exit_code=1)
            raise


if __name__ == "__main__":
    main()
