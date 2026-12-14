"""Prepare frozen SFT inputs and train three epochs with final-epoch evaluation."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "run")
    args = parser.parse_args()
    model = args.model.resolve()
    run = args.run_dir.resolve()
    subprocess.run([
        sys.executable, str(ROOT / "code/prepare_sft_inputs.py"),
        "--train-file", str(ROOT / "inputs/train100.jsonl"),
        "--test-file", str(ROOT / "inputs/test50.jsonl"),
        "--run-dir", str(run), "--model", str(model),
    ], check=True)
    subprocess.run([
        sys.executable, "-u", str(ROOT / "code/train_sft_lora107.py"),
        "--run-dir", str(run),
    ], check=True)

if __name__ == "__main__":
    main()
