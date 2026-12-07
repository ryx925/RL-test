"""Greedy evaluation on the original, frozen 30-passage holdout."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT.parent / "grpo_temp_short_20261202/code"))
import test_short
from filelock import FileLock
from trip_chain.data.sft_input import read_annotations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((DATA / "manifest.json").read_text())
    args.input = DATA / "test.jsonl"
    args.system_prompt = DATA / "system_prompt.txt"
    for path, key in ((args.input, "test_sha256"), (args.system_prompt, "system_prompt_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f"Frozen evaluation input differs: {path}")
    rows = read_annotations(args.input)
    if len(rows) != 30:
        raise ValueError("Expected original 30 holdout records")
    args.mode, args.seed, args.max_new_tokens, args.generation_batch = "greedy", 42, 1024, 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output_dir / ".eval.lock"), timeout=0):
        test_short.run(args, rows, args.adapter.resolve(), manifest["base_model"],
                       args.system_prompt.read_text(encoding="utf8"), [("greedy", None)])


if __name__ == "__main__":
    main()
