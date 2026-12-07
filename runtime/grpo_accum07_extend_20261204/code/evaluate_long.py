"""Evaluate distinct continuation policies and compare them with the two frozen baselines."""
import hashlib
import json
from pathlib import Path
from statistics import fmean
import subprocess
import sys

from filelock import FileLock
from safetensors import safe_open
import torch

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT.parent / "grpo_accum07"
DATA, RUN, OUTPUT = ROOT / "data", ROOT / "run", ROOT / "evaluations"
sys.path.insert(0, str(ROOT.parent / "grpo_temp_short_20261202/code"))
import test_short as scoring


def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def weights_key(adapter):
    """Hash adapter configuration and named tensors independent of container metadata."""
    h = hashlib.sha256(json.dumps(scoring.read_json(adapter / "adapter_config.json"),
                                  sort_keys=True).encode())
    with safe_open(str(adapter / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for name in sorted(f.keys()):
            tensor = f.get_tensor(name)
            h.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
            h.update(tensor.view(torch.uint8).numpy().data)
    return h.hexdigest()


def verified_inputs():
    manifest = scoring.read_json(DATA / "manifest.json")
    parent = scoring.read_json(PREVIOUS / "data/manifest.json")
    for filename, key in (("test.jsonl", "test_sha256"), ("system_prompt.txt", "system_prompt_sha256")):
        if scoring.sha(DATA / filename) != parent[key] or manifest[key] != parent[key]:
            raise ValueError(f"Continuation and original evaluation inputs differ: {filename}")
    for key in ("initial_adapter_sha256", "base_model"):
        if manifest[key] != parent[key]:
            raise ValueError(f"Continuation baseline differs: {key}")
    rows = scoring.read_annotations(DATA / "test.jsonl")
    gold = {row["chunk_id"]: scoring.target_without_evidence(row["chains"]) for row in rows}
    if len(rows) != 30 or len(gold) != 30:
        raise ValueError("Expected the original 30 unique test passages")
    return manifest, gold


def score_file(path, gold):
    records = read_rows(path)
    if [r["id"] for r in records] != list(gold):
        raise ValueError(f"Passages/order differ in {path}")
    fields, task = [], []
    for row in records:
        target = gold[row["id"]]
        if row["mode"] != "greedy" or row["gold"] != target:
            raise ValueError(f"Decoding or gold differs at {row['id']} in {path}")
        fields.append(scoring.compare(row["raw_output"], target))
        task.append(scoring.score_completion(row["raw_output"], target))
    overall = scoring.aggregate(fields)
    return dict(samples=len(records), field_micro_f1=overall["metrics"]["overall"]["f1"],
                mean_skeleton_f1=fmean(r["skeleton"] for r in task),
                mean_reward=fmean(r["reward"] for r in task), strict_valid=sum(r["valid"] for r in task),
                valid_json=overall["valid_json"], perfect_skeleton=sum(r["skeleton"] == 1 for r in task))


def check_cached(cfg, adapter, manifest):
    hash_of_input = cfg.get("test_sha256", cfg.get("input_sha256"))
    checks = (hash_of_input == manifest["test_sha256"], cfg["system_prompt_sha256"] == manifest["system_prompt_sha256"],
              cfg["model"] == manifest["base_model"], cfg["modes"].get("greedy", "missing") is None,
              cfg["max_new_tokens"] == 1024, cfg["enable_thinking"] is False,
              cfg["adapter_sha256"] == scoring.sha(adapter / "adapter_model.safetensors"))
    if not all(checks):
        raise ValueError(f"Historical evaluation differs from current settings: {adapter}")


def checkpoints(run):
    status = scoring.read_json(run / "job_status.json")
    if status["state"] != "completed":
        raise RuntimeError("Training must finish before comparing checkpoint predictions")
    last = int(status["step"])
    best = scoring.read_json(run / "best_train_reward.json")
    selected = [("final", last, run / "final_adapter")]
    selected.extend((f"update{step}", step, run / f"checkpoint-{step}") for step in (56, 88) if step <= last)
    selected.append(("best_train_reward", int(best["policy_step"]), run / "best_train_reward_adapter"))
    return best, selected


def evaluate():
    manifest, gold = verified_inputs()
    best, selected = checkpoints(RUN)
    sft = Path(manifest["initial_adapter"])
    baseline_eval = sft.parent / "evaluations/epoch-1"
    parent_step = int(scoring.read_json(PREVIOUS / "run/job_status.json")["step"])
    previous_eval = PREVIOUS / "evaluations/final"
    results = {}
    cache = {}
    for name, step, adapter, path in (
            ("sft", 0, sft, baseline_eval / "greedy.jsonl"),
            ("previous_final", parent_step, PREVIOUS / "run/final_adapter", previous_eval / "raw.jsonl")):
        check_cached(scoring.read_json(path.parent / "config.json"), adapter, manifest)
        key = weights_key(adapter)
        metrics = score_file(path, gold)
        cache[key] = (name, path, metrics)
        results[name] = dict(policy_step=step, tensor_sha256=key, raw=str(path), **metrics)
    report = dict(state="evaluating", test_sha256=manifest["test_sha256"], decoding="greedy",
                  best_training_group=best, targets=[name for name, _, _ in selected], policies=results)
    for name, step, adapter in selected:
        key = weights_key(adapter)
        if key in cache:
            source, path, metrics = cache[key]
            print(f"{name} at update {step}: sharing predictions with {source}", flush=True)
        else:
            dest = OUTPUT / name
            print(f"Testing {name} at policy update {step} on 30 passages", flush=True)
            subprocess.run([sys.executable, "-u", str(PREVIOUS / "code/test_checkpoint.py"),
                            "--adapter", str(adapter), "--output-dir", str(dest)], check=True)
            path = dest / "raw.jsonl"
            check_cached(scoring.read_json(dest / "config.json"), adapter, manifest)
            metrics = score_file(path, gold)
            source = name
            cache[key] = (source, path, metrics)
        results[name] = dict(policy_step=step, tensor_sha256=key, prediction_source=source, raw=str(path), **metrics)
        scoring.write_json(OUTPUT / "comparison.json", report)
    report["state"] = "completed"
    scoring.write_json(OUTPUT / "comparison.json", report)
    print(f"Greedy holdout comparison complete: {OUTPUT / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT / ".comparison.lock"), timeout=0):
        evaluate()
