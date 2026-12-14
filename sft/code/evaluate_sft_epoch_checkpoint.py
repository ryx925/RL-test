"""Evaluate or resume a saved SFT epoch with the same four decoders as the baseline."""
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from trip_chain.data.grpo import target_without_evidence
from trip_chain.data.sft_input import assert_disjoint, read_annotations
from trip_chain.evaluation.chain_f1 import compare, aggregate


MODES = (("temperature_0.7", 0.7),)
MAX_NEW_TOKENS = 1024


def write_atomic(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json(path, obj):
    write_atomic(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def prepare_inputs(run, tokenizer):
    test_file = run / "dataset/test_annotations.jsonl"
    audit = read_json(run / "input_audit.json")
    if sha256(test_file) != audit["test_sha256"]:
        raise ValueError("Frozen test file differs from input audit")
    rows = read_annotations(test_file)
    if len(rows) != audit["test_records"]:
        raise ValueError("Test record count differs from input audit")
    train = read_annotations(run / "dataset/all_annotations.jsonl")
    assert_disjoint(train, rows)
    system = (run / "system_prompt.txt").read_text(encoding="utf-8")
    inputs = []
    for row in rows:
        gold = target_without_evidence(row["chains"])
        messages = [{"role": "system", "content": system}, {"role": "user",
                    "content": "Extract chains from this passage:\n\n" + row["text"]}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        inputs.append((row["chunk_id"], gold, ids))
    return inputs


def load_records(path, inputs, epoch, mode, temp, seed):
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(records) > len(inputs):
        raise ValueError(f"Unexpected extra results in {path}")
    for i, item in enumerate(records):
        ident, gold, _ = inputs[i]
        if (item["epoch"], item["id"], item["gold"], item["mode"], item["temperature"], item["seed"]) != (
                epoch, ident, gold, mode, temp, seed + i):
            raise ValueError(f"Cannot resume {path.name}: result {i + 1} differs from the current test")
        if item["scores"] != compare(item["raw_output"], gold):
            raise ValueError(f"Cannot resume {path.name}: stored score differs for {ident}")
    return records


def evaluate_epoch(run_dir, epoch, output_dir, model, tokenizer):
    """The trainer passes its model immediately after saving checkpoint-epoch-{epoch}, in eval mode."""
    import torch
    from filelock import FileLock
    run, out = Path(run_dir).resolve(), Path(output_dir).resolve()
    if model.training:
        raise ValueError("Call model.eval() before evaluating the checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / ".eval.lock"), timeout=0):
        config = read_json(run / "config.json")
        seed = config["seed"]
        checkpoint = run / f"checkpoint-epoch-{epoch}"
        inputs = prepare_inputs(run, tokenizer)
        manifest = {
            "epoch": epoch, "adapter": str(checkpoint), "model": config["model"],
            "adapter_sha256": sha256(checkpoint / "adapter_model.safetensors"),
            "system_prompt_sha256": sha256(run / "system_prompt.txt"),
            "test_sha256": sha256(run / "dataset/test_annotations.jsonl"), "test_records": len(inputs),
            "seed": seed, "max_new_tokens": MAX_NEW_TOKENS, "top_p": 1.0, "top_k": 0,
            "repetition_penalty": 1.0, "modes": dict(MODES), "enable_thinking": False,
        }
        config_path = out / "config.json"
        if config_path.exists() and read_json(config_path) != manifest:
            raise ValueError(f"Existing evaluation uses different settings or weights: {out}")
        write_json(config_path, manifest)
        status = {"epoch": epoch, "state": "running", "completed": 0,
                  "total": len(inputs) * len(MODES), "pid": os.getpid()}
        def update(**kwargs):
            status.update(kwargs, updated_at=datetime.now(timezone.utc).isoformat())
            write_json(out / "job_status.json", status)
        update()
        try:
            device = next(model.parameters()).device
            summaries = {}
            for name, temp in MODES:
                path = out / (name + ".jsonl")
                records = load_records(path, inputs, epoch, name, temp, seed)
                completed_before = sum(summary["samples"] for summary in summaries.values())
                update(mode=name, completed=completed_before + len(records))
                for i in range(len(records), len(inputs)):
                    ident, gold, ids = inputs[i]
                    tick = time.perf_counter()
                    torch.manual_seed(seed + i)
                    tensor = torch.tensor([ids], device=device)
                    gen_kwargs = dict(do_sample=temp is not None, use_cache=True,
                                      max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.eos_token_id,
                                      repetition_penalty=1.0)
                    if temp is not None:
                        gen_kwargs.update(temperature=temp, top_p=1.0, top_k=0)
                    with torch.inference_mode():
                        output = model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor),
                                                **gen_kwargs)
                    tokens = output[0, len(ids):].tolist()
                    raw = tokenizer.decode(tokens, skip_special_tokens=True)
                    del output, tensor
                    records.append({"epoch": epoch, "id": ident, "mode": name,
                                    "seed": seed + i, "temperature": temp, "raw_output": raw,
                                    "gold": gold, "scores": compare(raw, gold), "new_tokens": len(tokens),
                                    "hit_token_limit": len(tokens) >= MAX_NEW_TOKENS and tokens[-1] != tokenizer.eos_token_id,
                                    "seconds": time.perf_counter() - tick})
                    # Publish only complete lines, so a killed generation can safely resume.
                    write_atomic(path, "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records))
                    update(completed=completed_before + len(records), current_sample=ident)
                    print(f"epoch={epoch} test={name} {i + 1}/{len(inputs)} id={ident} "
                          f"F1={records[-1]['scores']['metrics']['overall']['f1']:.4f}", flush=True)
                summaries[name] = aggregate([r["scores"] for r in records])
                write_json(out / "metrics.partial.json", summaries)
            write_json(out / "metrics.json", summaries)
            update(state="completed", exit_code=0)
            return summaries
        except BaseException as exc:
            update(state="failed", exit_code=1, error=repr(exc))
            raise


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--epoch", required=True, type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    cfg = read_json(run / "config.json")
    checkpoint = run / f"checkpoint-epoch-{args.epoch}"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(cfg["model"], local_files_only=True,
                                               dtype=torch.bfloat16, device_map={"": 0},
                                               attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False)
    model.eval()
    out = args.output_dir or run / "evaluations" / f"epoch-{args.epoch}"
    evaluate_epoch(run, args.epoch, out, model, tokenizer)


if __name__ == "__main__":
    main()
