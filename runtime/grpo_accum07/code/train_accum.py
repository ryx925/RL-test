"""Single-pass GRPO with one fixed-rate update per four independent prompts."""
import argparse
from datetime import datetime, timezone
import gc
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
from peft import PeftModel, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SHORT = ROOT.parent / "grpo_temp_short_20261202" / "code"
sys.path.insert(0, str(SHORT))
from train_short import (
    G, append_record, compute_gradients, digest, generate_group, policy_state,
    publish_adapter, read_annotations, score_completion, target_without_evidence, write_json,
)

ACCUM = 4


def cpu_accumulate(sums, params):
    # Only one prompt's gradients reside on the GPU at a time. A failed backward
    # pass can be discarded without disturbing any previously completed prompt.
    for i, p in enumerate(params):
        if p.grad is None:
            continue
        grad = p.grad.detach().to(device="cpu", copy=True)
        if sums[i] is None:
            sums[i] = grad
        else:
            sums[i].add_(grad)
        p.grad = None


def assign_mean_grad(params, sums):
    for p, grad in zip(params, sums):
        if grad is not None:
            p.grad = grad.div_(ACCUM).to(p.device)


def journal(directory, packet):
    append_record(directory / "progress.jsonl", packet["update"])
    for row in packet["groups"]:
        append_record(directory / "groups.jsonl", row)
    for row in packet["rollouts"]:
        append_record(directory / "rollouts.jsonl", row)


def restore_journals(directory, committed):
    for name in ("progress.jsonl", "groups.jsonl", "rollouts.jsonl"):
        (directory / name).write_text("", encoding="utf-8")
    for step in range(1, committed + 1):
        packet = json.loads((directory / "commits" / f"update-{step}.json").read_text("utf-8"))
        if packet["update"]["step"] != step or len(packet["groups"]) != ACCUM or len(packet["rollouts"]) != ACCUM:
            raise ValueError(f"Damaged commit {step}")
        journal(directory, packet)


def backward_group(model, optimizer, ids, answers, rewards, config, chunk, update):
    scores = torch.tensor(rewards, dtype=torch.float32, device=ids.device)
    std = scores.std(correction=1)
    # Identical float32 scores can still have a rounded mean. Setting their
    # advantages to exactly zero avoids spurious reward gradients for tied groups.
    adv = ((scores - scores.mean()) / (std + 1e-4)
           if len(set(rewards)) > 1 else torch.zeros_like(scores))
    tokens = [torch.tensor([a], device=ids.device) for a in answers]
    while True:
        try:
            loss, kl = compute_gradients(model, ids, tokens, adv, config, chunk)
            return loss, kl, float(std), chunk
        except torch.OutOfMemoryError:
            if chunk <= 4:
                raise
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        chunk //= 2
        update(phase="retrying_backward", logits_chunk=chunk)


def prompt_group(model, tokenizer, optimizer, params, sums, system, row, group, step,
                 config, batch, chunk, update):
    tick, cpu_tick = time.monotonic(), time.process_time()
    torch.cuda.reset_peak_memory_stats()
    ident = row["chunk_id"]
    update(phase="starting_group", active_step=step, active_group=group, sample_id=ident)
    prompt = tokenizer.apply_chat_template([
        {"role": "system", "content": system},
        {"role": "user", "content": "Extract chains from this passage:\n\n" + row["text"]},
    ], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], device="cuda")
    model.set_adapter("default")
    answers, batch = generate_group(model, tokenizer, ids, config, config["seed"] + 100 * group, batch, update)
    gold = target_without_evidence(row["chains"])
    texts = tokenizer.batch_decode(answers, skip_special_tokens=True)
    scores = [score_completion(t, gold) for t in texts]
    rewards = [float(s["reward"]) for s in scores]
    if not all(math.isfinite(r) and 0 <= r <= 1.00000001 for r in rewards):
        raise ValueError(f"Invalid reward for {ident}")
    mean = fmean(rewards)
    update(phase="backward", group_completed=G, group_reward=mean)
    loss, kl, std, chunk = backward_group(model, optimizer, ids, answers, rewards, config, chunk, update)
    cpu_accumulate(sums, params)
    lengths = [len(a) for a in answers]
    record = dict(step=group, update_step=step, policy_step=step-1, sample_id=ident,
                  loss=loss, kl=kl, reward=mean, reward_std=std, rewards=rewards,
                  unique_text_count=len(set(texts)), unique_reward_count=len(set(rewards)),
                  valid_fraction=fmean(bool(s["valid"]) for s in scores), completion_tokens=lengths,
                  generation_batch=batch, seconds=time.monotonic()-tick, cpu_seconds=time.process_time()-cpu_tick,
                  peak_memory_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    roll = dict(step=group, update_step=step, policy_step=step-1, sample_id=ident,
                candidates=[dict(raw_output=t, score=s, new_tokens=n) for t,s,n in zip(texts,scores,lengths)])
    return record, roll, batch, chunk


def load_model(adapter, base_path, *, with_reference=True):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA device required")
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16, device_map={"": 0},
                                               attn_implementation="sdpa", local_files_only=True)
    model = PeftModel.from_pretrained(base, adapter, adapter_name="default", is_trainable=True)
    if with_reference:
        model.load_adapter(adapter, adapter_name="ref", is_trainable=False)
    model.set_adapter("default")
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.
    base.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any(".default." not in n for n,p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Unexpected trainable parameters")
    return tokenizer, model, params


def run(args, update):
    out = args.output_dir
    data = args.data_dir
    manifest = json.loads((data / "manifest.json").read_text("utf-8-sig"))
    adapter = Path(manifest["initial_adapter"])
    for path, key in [(data/"train.jsonl","train_sha256"), (data/"system_prompt.txt","system_prompt_sha256"),
                      (adapter/"adapter_model.safetensors","initial_adapter_sha256")]:
        if digest(path) != manifest[key]:
            raise ValueError(f"Frozen input mismatch: {path}")
    rows = read_annotations(data / "train.jsonl")
    system = (data / "system_prompt.txt").read_text("utf-8")
    count = min(len(rows), 144) // ACCUM
    if count == 0:
        raise ValueError("Need at least four training examples")
    cfg = dict(temperature=.7, top_p=1., top_k=0, max_new_tokens=1024, group_size=G, seed=42,
               beta=.04, epsilon=.2, schedule="constant", learning_rate=5e-6, accumulation_steps=ACCUM,
               initial_generation_batch=args.generation_batch, total_steps=count, train_size=len(rows),
               model=manifest["base_model"], init_adapter=str(adapter), train_sha256=manifest["train_sha256"],
               initial_adapter_sha256=manifest["initial_adapter_sha256"], system_prompt_sha256=manifest["system_prompt_sha256"],
               reward_sha256=digest(SHORT/"activity_reward.py"), objective_helpers_sha256=digest(SHORT/"train_short.py"))
    cp = out / "resume.pt"
    if args.resume:
        if cfg != json.loads((out/"config.json").read_text("utf-8")):
            raise ValueError("Resume config mismatch")
    else:
        if cp.exists() or (out / "config.json").exists():
            raise FileExistsError("Run already exists; pass --resume")
        write_json(out / "config.json", cfg)
    (out/"commits").mkdir(exist_ok=True)
    update(phase="loading_model", total_steps=count, total_groups=count*ACCUM)
    tokenizer, model, params = load_model(adapter, cfg["model"])
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0., foreach=False)
    tracked = next(p for n,p in model.named_parameters() if "lora_B.default" in n)
    completed, batch, chunk = 0, args.generation_batch, 32
    durations = []
    if args.resume and cp.is_file():
        state = torch.load(cp, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(model, state["policy"], adapter_name="default")
        optimizer.load_state_dict(state["optimizer"])
        completed, batch, chunk, durations = (state[k] for k in ("step", "batch", "chunk", "durations"))
        if completed % 8 == 0:
            publish_adapter(out/f"checkpoint-{completed}", adapter, state["policy"])
        del state
    restore_journals(out, completed)
    reason = "sample_limit"
    for step in range(completed + 1, count + 1):
        estimate = max(fmean(durations[-4:]), durations[-1]) if durations else 180.
        if time.time() + estimate + 8 >= args.deadline_utc:
            reason = "time_budget"
            break
        tick = time.monotonic()
        groups, rollouts, sums = [], [], [None]*len(params)
        optimizer.zero_grad(set_to_none=True)
        for ix in range((step-1)*ACCUM, step*ACCUM):
            g, r, batch, chunk = prompt_group(model, tokenizer, optimizer, params, sums, system,
                                              rows[ix], ix+1, step, cfg, batch, chunk, update)
            groups.append(g)
            rollouts.append(r)
        assign_mean_grad(params, sums)
        del sums
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
        previous = tracked.detach().clone()
        optimizer.step()
        delta = float((tracked.detach()-previous).abs().max())
        del previous
        optimizer.zero_grad(set_to_none=True)
        last = dict(step=step, policy_step=step-1, groups_seen=step*ACCUM,
                    sample_ids=[r["sample_id"] for r in groups], learning_rate=cfg["learning_rate"],
                    grad_norm=norm, tracked_adapter_max_delta=delta, generation_batch=batch,
                    **{k:fmean(r[k] for r in groups) for k in ("loss","kl","reward","reward_std","valid_fraction")},
                    peak_memory_mib=max(torch.cuda.max_memory_allocated()/2**20, *(g["peak_memory_mib"] for g in groups)),
                    seconds=time.monotonic()-tick)
        packet = dict(update=last, groups=groups, rollouts=rollouts)
        write_json(out/"commits"/f"update-{step}.json", packet)
        state = policy_state(model)
        durations.append(last["seconds"] + 3)
        tmp = out / "resume.pt.tmp"
        torch.save(dict(policy=state, optimizer=optimizer.state_dict(), step=step, batch=batch,
                        chunk=chunk, durations=durations), tmp)
        tmp.replace(cp)
        if step % 8 == 0:
            publish_adapter(out/f"checkpoint-{step}", adapter, state)
        journal(out, packet)
        durations[-1] = time.monotonic() - tick
        completed = step
        update(step=completed, groups_seen=completed*ACCUM, phase="committed", reward=last["reward"],
               loss=last["loss"], seconds_last_update=durations[-1])
        print(json.dumps(last, ensure_ascii=True), flush=True)
    if not completed:
        raise RuntimeError("Time budget expired before first update")
    publish_adapter(out/"final_adapter", adapter, policy_state(model))
    update(state="completed", step=completed, groups_seen=completed*ACCUM, phase="completed",
           stop_reason=reason, exit_code=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"run")
    parser.add_argument("--deadline-utc", type=float, required=True)
    parser.add_argument("--generation-batch", type=int, default=8, choices=(1,2,4,8))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output_dir/".train.lock"), timeout=0):
        status = dict(state="running", pid=os.getpid(), step=0)
        def update(**values):
            status.update(values, updated_at=datetime.now(timezone.utc).isoformat())
            write_json(args.output_dir/"job_status.json", status)
        try:
            update(phase="initializing")
            run(args, update)
        except BaseException:
            update(state="failed", phase="failed", error=traceback.format_exc(), exit_code=1)
            raise


if __name__ == "__main__":
    main()
