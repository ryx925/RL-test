"""Paired frozen-policy sampling probes and greedy held-out extraction tests (WSL)."""
import argparse
import hashlib
import json
import resource
import statistics
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
DATA = CODE.parent / "data"
sys.path.insert(0, str(CODE.parents[1] / "Qwen_SFT" / "src"))
from activity_reward import score_completion
from trip_chain.data.grpo import target_without_evidence
from trip_chain.data.sft_input import read_annotations
from trip_chain.evaluation.chain_f1 import aggregate, compare


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(path, text):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def write_json(path, obj):
    atomic_write(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_jsonl(path, rows):
    atomic_write(path, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def structured_key(record):
    if record["scores"]["json_valid"]:
        return ("json", json.dumps(json.loads(record["raw_output"]), sort_keys=True, ensure_ascii=False))
    return ("invalid", record["raw_output"])


def summarize(groups, raw):
    n = len(groups)
    timing = sum(g["generation_seconds"] for g in groups)
    tokens = sum(r["new_tokens"] for r in raw)
    return {
        **aggregate([r["scores"] for r in raw]), "groups": n,
        "mean_reward": statistics.fmean(r["task_scores"]["reward"] for r in raw),
        "valid_task": sum(r["task_scores"]["valid"] for r in raw),
        "identical_text_groups": sum(g["unique_text_count"] == 1 for g in groups),
        "identical_structured_groups": sum(g["unique_structured_count"] == 1 for g in groups),
        "zero_reward_std_groups": sum(g["unique_reward_count"] == 1 for g in groups),
        "mean_unique_text_count": statistics.fmean(g["unique_text_count"] for g in groups),
        "mean_unique_reward_count": statistics.fmean(g["unique_reward_count"] for g in groups),
        "mean_reward_std": statistics.fmean(g["reward_std"] for g in groups),
        "mean_best_of_group_reward": statistics.fmean(max(g["rewards"]) for g in groups),
        "generation_seconds": timing, "completion_tokens": tokens,
        "generated_tokens_per_second": tokens / timing if timing > 0 else None,
        "peak_cuda_allocated_mib": max(g["peak_cuda_allocated_mib"] for g in groups),
        "peak_cuda_reserved_mib": max(g["peak_cuda_reserved_mib"] for g in groups),
        "peak_process_rss_mib": max(g["peak_process_rss_mib"] for g in groups),
        "group_cpu_seconds": sum(g["cpu_seconds"] for g in groups),
        "hit_token_limit": sum(r["hit_token_limit"] for r in raw),
    }


def run(args, rows, adapter, base_model, system_prompt, modes):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from train_short import generate_group

    out = args.output_dir
    cache = out / "groups"
    cache.mkdir(exist_ok=True)
    ident = {"mode": args.mode, "adapter": str(adapter), "adapter_sha256": sha(adapter / "adapter_model.safetensors"),
             "model": base_model, "input_sha256": sha(args.input), "ordered_ids": [r["chunk_id"] for r in rows],
             "system_prompt_sha256": sha(args.system_prompt), "reward_code_sha256": sha(CODE / "activity_reward.py"),
             "seed": args.seed, "max_new_tokens": args.max_new_tokens, "modes": dict(modes),
             "group_size": 8 if args.mode == "probe" else 1, "initial_generation_batch": args.generation_batch if args.mode == "probe" else 1,
             "top_p": 1., "top_k": 0, "repetition_penalty": 1., "enable_thinking": False}
    cfg = out / "config.json"
    if cfg.exists() and read_json(cfg) != ident:
        raise ValueError(f"Output config differs from requested evaluation: {cfg}")
    write_json(cfg, ident)
    task_count = len(rows) * len(modes)
    summary_path = out / "summary.json"
    if summary_path.exists() and all((out / name).is_file() for name in ("raw.jsonl", "groups.jsonl")):
        print(f"Already complete: {summary_path}", flush=True)
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA device required")
    start = time.perf_counter()
    cpu_start = time.process_time()
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(base_model, local_files_only=True, dtype=torch.bfloat16,
                                               device_map={"": 0}, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
    model.eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    load_peak_alloc = torch.cuda.max_memory_allocated() / 2**20
    load_peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    eos = model.generation_config.eos_token_id
    eos_set = set(eos if isinstance(eos, (list, tuple)) else [eos])
    all_groups, all_raw, mode_results = [], [], {}
    computed = 0
    for mode, temp in modes:
        groups, raw = [], []
        for ix, row in enumerate(rows):
            sample_id = row["chunk_id"]
            path = cache / f"{mode}_{ix:04d}.json"
            if path.exists():
                packet = read_json(path)
                if packet["group"]["id"] != sample_id or len(packet["candidates"]) != ident["group_size"]:
                    raise ValueError(f"Inconsistent cached group: {path}")
            else:
                state = {"phase": "generating", "id": sample_id, "mode": mode,
                         "groups_complete": len(all_groups) + len(groups), "groups_total": task_count}
                write_json(out / "job_status.json", state)
                seed = args.seed + 100 * (ix + 1)
                prompt = tokenizer.apply_chat_template([
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": "Extract chains from this passage:\n\n" + row["text"]}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], device="cuda")
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                tick, cpu_tick = time.perf_counter(), time.process_time()
                if temp is None:
                    with torch.inference_mode():
                        seq = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                             max_new_tokens=args.max_new_tokens, use_cache=True,
                                             repetition_penalty=1., pad_token_id=tokenizer.eos_token_id)
                    answers = [seq[0, ids.shape[1]:].tolist()]
                    del seq
                    batch = 1
                else:
                    answers, batch = generate_group(model, tokenizer, ids,
                        {"temperature": temp, "max_new_tokens": args.max_new_tokens},
                        seed, args.generation_batch, lambda **progress: write_json(out / "job_status.json", {**state, **progress}))
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - tick
                prompt_len = ids.shape[1]
                del ids
                gold = target_without_evidence(row["chains"])
                records = []
                for i, (tokens, text) in enumerate(zip(answers, tokenizer.batch_decode(answers, skip_special_tokens=True))):
                    records.append({"id": sample_id, "mode": mode, "temperature": temp, "group_seed": seed,
                                    "candidate": i + 1, "new_tokens": len(tokens), "prompt_tokens": prompt_len,
                                    "hit_token_limit": len(tokens) == args.max_new_tokens and tokens[-1] not in eos_set,
                                    "raw_output": text, "gold": gold, "scores": compare(text, gold),
                                    "task_scores": score_completion(text, gold)})
                rewards = [r["task_scores"]["reward"] for r in records]
                group = {"id": sample_id, "mode": mode, "temperature": temp, "group_seed": seed,
                         "generation_batch": batch, "group_size": len(rewards), "rewards": rewards,
                         "reward": statistics.fmean(rewards),
                         "reward_std": statistics.stdev(rewards) if len(rewards) > 1 else 0.,
                         "unique_text_count": len({r["raw_output"] for r in records}),
                         "unique_structured_count": len({structured_key(r) for r in records}),
                         "unique_reward_count": len(set(rewards)), "completion_tokens": [len(a) for a in answers],
                         "generation_seconds": elapsed, "cpu_seconds": time.process_time() - cpu_tick,
                         "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.,
                         "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                         "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
                packet = {"group": group, "candidates": records}
                write_json(path, packet)
                computed += 1
                print(f"{mode} {ix+1}/{len(rows)} {sample_id} reward={group['reward']:.4f} "
                      f"unique_text={group['unique_text_count']} unique_reward={group['unique_reward_count']}", flush=True)
            groups.append(packet["group"])
            raw.extend(packet["candidates"])
        all_groups.extend(groups)
        all_raw.extend(raw)
        mode_results[mode] = summarize(groups, raw)
    write_jsonl(out / "groups.jsonl", all_groups)
    write_jsonl(out / "raw.jsonl", all_raw)
    summary = {"modes": mode_results, "gpu": torch.cuda.get_device_name(), "model_load_seconds": load_seconds,
               "wall_seconds_this_invocation": time.perf_counter() - start, "cpu_seconds_this_invocation": time.process_time() - cpu_start,
               "groups_generated_this_invocation": computed, "cached_groups": task_count - computed,
               "peak_cuda_allocated_mib": max(load_peak_alloc, *(g["peak_cuda_allocated_mib"] for g in all_groups)),
               "peak_cuda_reserved_mib": max(load_peak_reserved, *(g["peak_cuda_reserved_mib"] for g in all_groups)),
               "peak_process_rss_mib": max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.,
                                            *(g["peak_process_rss_mib"] for g in all_groups))}
    write_json(summary_path, summary)
    write_json(out / "job_status.json", {"phase": "completed", "groups_complete": task_count, "groups_total": task_count})
    print(f"Completed {summary_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["probe", "greedy"], required=True)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--model")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=DATA / "manifest.json")
    parser.add_argument("--system-prompt", type=Path, default=DATA / "system_prompt.txt")
    parser.add_argument("--generation-batch", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    rows = read_annotations(args.input)
    if args.mode == "greedy" and len(rows) != 4:
        parser.error("Expected four frozen held-out examples in greedy mode")
    modes = [("greedy", None)] if args.mode == "greedy" else [("temperature_0.6", .6), ("temperature_0.9", .9)]
    base_model = args.model or read_json(args.manifest)["base_model"]
    system_prompt = args.system_prompt.read_text(encoding="utf-8")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    from filelock import FileLock
    with FileLock(str(args.output_dir / ".lock"), timeout=0):
        run(args, rows, args.adapter.resolve(), base_model, system_prompt, modes)


if __name__ == "__main__":
    main()
