"""Short constant-LR GRPO run, initialized from the frozen SFT adapter."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone

import torch
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import save_file
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "Qwen_SFT" / "src"))
from trip_chain.data.grpo import target_without_evidence
from trip_chain.data.sft_input import read_annotations
from activity_reward import score_completion

G = 8


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def append_record(path, value):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def reconcile(path, last):
    # The optimizer snapshot commits before its journal lines. Repair either side
    # of an interrupted append using the exact committed step held in the snapshot.
    cutoff = last["step"] if last else 0
    n = 0
    if path.exists():
        with path.open("r+b") as f:
            while True:
                start = f.tell()
                line = f.readline()
                if not line:
                    break
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    row = {}
                if not line.endswith(b"\n") or row.get("step") != n + 1 or n >= cutoff:
                    f.seek(start)
                    f.truncate()
                    break
                n += 1
    if n < cutoff - 1:
        raise RuntimeError(f"Journal missing historical records: {path}")
    if n < cutoff:
        append_record(path, last)


def policy_state(model):
    return {k: v.detach().cpu().contiguous() for k, v in
            get_peft_model_state_dict(model, adapter_name="default").items()}


def publish_adapter(directory, adapter, weights):
    directory.mkdir(parents=True, exist_ok=True)
    for filename in ["adapter_config.json", "tokenizer_config.json", "tokenizer.json",
                     "chat_template.jinja", "special_tokens_map.json"]:
        source = adapter / filename
        if source.is_file() and not (directory / filename).exists():
            shutil.copyfile(source, directory / filename)
    target = directory / "adapter_model.safetensors"
    tmp = target.with_name(target.name + ".tmp")
    if isinstance(weights, Path):
        shutil.copyfile(weights, tmp)
    else:
        save_file(weights, str(tmp), metadata={"format": "pt"})
    tmp.replace(target)


def generate_group(model, tokenizer, ids, cfg, group_seed, batch, update):
    answers = []
    eos = model.generation_config.eos_token_id
    eos_set = set(eos if isinstance(eos, (list, tuple)) else [eos])
    model.eval()
    while len(answers) < G:
        n = min(batch, G - len(answers))
        torch.manual_seed(group_seed + len(answers))
        update(phase="generating", group_completed=len(answers), generation_batch=n)
        failed = False
        try:
            prompt = ids.expand(n, -1).contiguous()
            with torch.inference_mode():
                out = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                     do_sample=True, temperature=cfg["temperature"], top_k=0, top_p=1.,
                                     repetition_penalty=1., max_new_tokens=cfg["max_new_tokens"],
                                     pad_token_id=tokenizer.eos_token_id, use_cache=True)
            tails = out[:, ids.shape[1]:].tolist()
            del out, prompt
        except torch.OutOfMemoryError:
            if n == 1:
                raise
            failed = True
        if failed:
            gc.collect()
            torch.cuda.empty_cache()
            batch = max(1, n // 2)
            continue
        for tokens in tails:
            end = next((j + 1 for j, t in enumerate(tokens) if t in eos_set), len(tokens))
            answers.append(tokens[:end])  # include EOS; exclude all padding after it
    return answers, batch


def sequence_logps(model, prompt, completion, temperature, chunk, gradients):
    # Materialize logits for response positions only, in small recomputed chunks.
    base = model.get_base_model()
    sequence = torch.cat([prompt, completion], dim=1)
    hidden = base.model(input_ids=sequence, use_cache=False).last_hidden_state
    start = prompt.size(1) - 1
    latent = hidden[0, start:start + completion.size(1)]
    def project(x, labels):
        logits = base.lm_head(x).float() / temperature
        return -torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    pieces = []
    for x, labels in zip(latent.split(chunk), completion[0].split(chunk)):
        pieces.append(checkpoint(project, x, labels, use_reentrant=False) if gradients else project(x, labels))
    return torch.cat(pieces)


def grpo_objective(policy, reference, advantage, beta):
    # TRL 0.29.1, loss_type=grpo, scale_rewards=group, one on-policy iteration.
    # For one iteration TRL uses detached current logps as old logps.
    ratio = (policy - policy.detach()).exp()
    delta = reference - policy
    kl = delta.expm1() - delta
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
    return (-surrogate + beta * kl).mean(), kl.mean()


def compute_gradients(model, prompt, answers, advantages, cfg, chunk):
    model.set_adapter("ref", inference_mode=True)
    model.eval()
    with torch.no_grad():
        reference = [sequence_logps(model, prompt, c, cfg["temperature"], chunk, False) for c in answers]
    model.set_adapter("default")
    model.train()
    total_loss, total_kl = 0., 0.
    for c, r, a in zip(answers, reference, advantages):
        policy = sequence_logps(model, prompt, c, cfg["temperature"], chunk, True)
        loss, kl = grpo_objective(policy, r, a, cfg["beta"])
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite per-completion GRPO loss")
        (loss / G).backward()
        total_loss += loss.detach().item() / G
        total_kl += kl.detach().item() / G
        del policy, loss, kl
    return total_loss, total_kl


def run(args, update):
    directory = args.output_dir
    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8-sig"))
    adapter = Path(args.init_adapter or manifest["initial_adapter"])
    base_path = args.model or manifest["base_model"]
    train_file = args.data_dir / "train.jsonl"
    prompt_file = args.data_dir / "system_prompt.txt"
    for path, name in [(train_file, "train_sha256"), (prompt_file, "system_prompt_sha256"),
                       (adapter / "adapter_model.safetensors", "initial_adapter_sha256")]:
        if digest(path) != manifest[name]:
            raise ValueError(f"Input differs from frozen manifest: {path}")
    examples = read_annotations(train_file)
    system = prompt_file.read_text(encoding="utf-8")
    total = len(examples) * args.epochs
    config = dict(model=str(base_path), init_adapter=str(adapter), group_size=G,
                  max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=1., top_k=0,
                  learning_rate=5e-6, beta=.04, epsilon=.2, epochs=args.epochs,
                  seed=42, initial_generation_batch=args.generation_batch, train_size=len(examples),
                  total_steps=total, train_sha256=manifest["train_sha256"],
                  system_prompt_sha256=manifest["system_prompt_sha256"],
                  initial_adapter_sha256=manifest["initial_adapter_sha256"],
                  reward_sha256=digest(Path(__file__).with_name("activity_reward.py")),
                  schedule="constant",
                  optimizer="AdamW, weight_decay=0", kl="TRL k3, frozen SFT, uncorrected",
                  reward_selection="highest mean of eight candidates, earliest tie; policy before update")
    cp = directory / "resume.pt"
    config_file = directory / "config.json"
    if args.resume:
        if json.loads(config_file.read_text(encoding="utf-8")) != config:
            raise ValueError("Resume configuration differs from original run")
    elif config_file.exists() or cp.exists():
        raise FileExistsError(f"Existing run in {directory}; use --resume")
    else:
        write_json(config_file, config)
    update(total_steps=total, phase="loading_model")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA device is required")
    torch.manual_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16, device_map={"": 0},
                                              attn_implementation="sdpa", local_files_only=True)
    model = PeftModel.from_pretrained(base, adapter, adapter_name="default", is_trainable=True)
    model.load_adapter(adapter, adapter_name="ref", is_trainable=False)
    model.set_adapter("default")
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.
    base.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any(".default." not in name for name, p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Unexpected trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=0., foreach=False)
    tracked = next(p for name, p in model.named_parameters() if "lora_B.default" in name)
    best, best_step, last_step = -1., 0, 0
    batch, chunk = args.generation_batch, 32
    last = roll = None
    if args.resume and cp.is_file():
        saved = torch.load(cp, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(model, saved["policy"], adapter_name="default")
        optimizer.load_state_dict(saved["optimizer"])
        last, roll = saved["last"], saved["roll"]
        last_step, best, best_step = last["step"], saved["best"], saved["best_step"]
        batch, chunk = saved["batch"], saved["chunk"]
        del saved
        publish_adapter(directory / "best_adapter", adapter,
                        directory / "records" / f"best_group_{best_step}.safetensors")
    reconcile(directory / "progress.jsonl", last)
    reconcile(directory / "rollouts.jsonl", roll)
    sequence = []
    for e in range(args.epochs):
        order = list(range(len(examples)))
        random.Random(config["seed"] + e).shuffle(order)
        sequence.extend(order)
    for i in range(last_step, total):
        step = i + 1
        epoch = i // len(examples) + 1
        row = examples[sequence[i]]
        ident = row["chunk_id"]
        tick = time.perf_counter()
        cpu_start = time.process_time()
        torch.cuda.reset_peak_memory_stats()
        update(phase="starting_group", step=i, active_step=step, epoch=epoch, sample_id=ident)
        text = tokenizer.apply_chat_template([{"role": "system", "content": system},
                        {"role": "user", "content": "Extract chains from this passage:\n\n" + row["text"]}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = torch.tensor([tokenizer.encode(text, add_special_tokens=False)], device="cuda")
        model.set_adapter("default")
        optimizer.zero_grad(set_to_none=True)
        answers, batch = generate_group(model, tokenizer, ids, config, 42 + 100 * step, batch, update)
        gold = target_without_evidence(row["chains"])
        texts = tokenizer.batch_decode(answers, skip_special_tokens=True)
        scores = [score_completion(t, gold) for t in texts]
        rewards = [float(s["reward"]) for s in scores]
        if not all(math.isfinite(v) and 0 <= v <= 1.00000001 for v in rewards):
            raise ValueError(f"Invalid reward: {rewards}")
        group_mean = sum(rewards) / G
        vec = torch.tensor(rewards, dtype=torch.float32, device="cuda")
        std = vec.std(correction=1)
        adv = (vec - vec.mean()) / (std + 1e-4)
        tokens = [torch.tensor([a], device="cuda") for a in answers]
        update(phase="optimizing", group_completed=G, group_reward=group_mean)
        while True:
            failed = False
            try:
                loss, kl = compute_gradients(model, ids, tokens, adv, config, chunk)
            except torch.OutOfMemoryError:
                if chunk <= 4:
                    raise
                failed = True
            if not failed:
                break
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            chunk //= 2
            update(phase="retrying_backward", logits_chunk=chunk)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
        lr = optimizer.param_groups[0]["lr"]
        improved = group_mean > best
        if improved:
            record = directory / "records" / f"best_group_{step}.safetensors"
            record.parent.mkdir(exist_ok=True)
            tmp = record.with_suffix(".tmp")
            save_file(policy_state(model), str(tmp), metadata={"format":"pt"})
            tmp.replace(record)
            best, best_step = group_mean, step
        previous = tracked.detach().clone()
        optimizer.step()
        delta = float((tracked.detach() - previous).abs().max())
        del previous
        optimizer.zero_grad(set_to_none=True)
        lengths = [len(a) for a in answers]
        last = dict(step=step, epoch=epoch, sample_id=ident, policy_step=i, loss=loss, kl=kl,
                    learning_rate=lr, grad_norm=grad_norm, tracked_adapter_max_delta=delta,
                    reward=group_mean, reward_std=std.item(), rewards=rewards, completion_tokens=lengths,
                    valid_fraction=sum(bool(s["valid"]) for s in scores) / G, generation_batch=batch,
                    unique_text_count=len(set(texts)), unique_reward_count=len(set(rewards)),
                    peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                    peak_memory_mib=torch.cuda.max_memory_allocated() / 2**20,
                    process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                    cpu_seconds=time.process_time() - cpu_start,
                    best_reward=best, best_group=best_step, seconds=time.perf_counter() - tick)
        roll = dict(step=step, policy_step=i, epoch=epoch, sample_id=ident,
                    candidates=[{"raw_output": t, "score": s, "new_tokens": n}
                                for t,s,n in zip(texts,scores,lengths)])
        state = policy_state(model)
        temp_cp = directory / "resume.pt.tmp"
        torch.save(dict(policy=state, optimizer=optimizer.state_dict(), best=best, best_step=best_step,
                        batch=batch, chunk=chunk, last=last, roll=roll), temp_cp)
        temp_cp.replace(cp)
        if improved:
            publish_adapter(directory / "best_adapter", adapter, record)
            write_json(directory / "best_group.json",
                       dict(group_step=step, policy_step=i, mean_reward=best, sample_id=ident))
        append_record(directory / "progress.jsonl", last)
        append_record(directory / "rollouts.jsonl", roll)
        del state
        update(step=step, phase="committed", best_reward=best, best_group=best_step)
        print(json.dumps(last, ensure_ascii=True), flush=True)
        if args.stop_after is not None and step >= args.stop_after and step < total:
            update(state="stopped", phase="requested_step_limit", exit_code=0)
            return
    publish_adapter(directory / "final_adapter", adapter, policy_state(model))
    update(state="completed", phase="completed", step=total, best_reward=best, best_group=best_step, exit_code=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--output-dir", type=Path, default=ROOT / "run")
    p.add_argument("--init-adapter", type=Path)
    p.add_argument("--model")
    p.add_argument("--epochs", type=int, choices=(1,), default=1)
    p.add_argument("--temperature", type=float, choices=(0.6, 0.9), required=True)
    p.add_argument("--generation-batch", type=int, choices=(1,2,4,8), default=4)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.epochs <= 0 or args.max_new_tokens <= 0 or (args.stop_after is not None and args.stop_after <= 0):
        p.error("Expected positive epoch, length and stop limits")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output_dir / ".train.lock"), timeout=0):
        config_path = args.output_dir / "config.json"
        if config_path.exists() and not args.resume:
            p.error("Existing run: pass --resume")
        status = dict(state="running", pid=os.getpid(), step=0)
        def update(**values):
            status.update(values, updated_at=datetime.now(timezone.utc).isoformat())
            write_json(args.output_dir / "job_status.json", status)
        try:
            update(phase="initializing")
            run(args, update)
        except BaseException:
            update(state="failed", phase="failed", error=traceback.format_exc(), exit_code=1)
            raise


if __name__ == "__main__":
    main()
