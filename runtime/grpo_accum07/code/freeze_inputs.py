"""Freeze 144 passages in a reproducible, proportionally stratified training order."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
PARENT = PROJECT / "grpo8_20261202/data"
SFT = PROJECT / "sft300_epoch_eval_20261201/train"
OUT = ROOT / "data"
SEED = 20261202


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def identifier(row):
    return row.get("chunk_id") or row["id"]


def text_key(row):
    return " ".join(row["text"].split()).casefold()


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Existing freeze differs: {path}")
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(payload)
    temp.replace(path)


def main():
    manifest = json.loads((PARENT / "manifest.json").read_text("utf8"))
    adapter = SFT / "checkpoint-epoch-1/adapter_model.safetensors"
    for path, key in [(PARENT / "train.jsonl", "train_sha256"), (PARENT / "test.jsonl", "test_sha256"),
                      (PARENT / "system_prompt.txt", "system_prompt_sha256"), (adapter, "initial_adapter_sha256")]:
        if sha(path) != manifest[key]:
            raise ValueError(f"Input hash differs: {path}")
    pool, tests = (read_rows(PARENT / file) for file in ("train.jsonl", "test.jsonl"))
    seen = {identifier(x) for x in read_rows(SFT / "dataset/all_annotations.jsonl")}
    if len(pool) != 474 or len(tests) != 30 or len(seen) != 300:
        raise ValueError("Parent corpus sizes differ")
    for key in (identifier, text_key):
        keys, test_keys = {key(x) for x in pool}, {key(x) for x in tests}
        if len(keys) != len(pool) or len(test_keys) != len(tests) or keys & test_keys:
            raise ValueError("Duplicate or overlapping corpus entries")
    if not seen <= {identifier(x) for x in pool}:
        raise ValueError("Cannot resolve SFT training identifiers in candidate pool")
    strata = defaultdict(list)
    for row in pool:
        names = [c["person"]["person_name"] for c in row["chains"]]
        if not names or (any(names) and not all(names)):
            raise ValueError(f"Unexpected name stratum: {identifier(row)}")
        exposure = "sft_seen" if identifier(row) in seen else "sft_unseen"
        label = "named" if all(names) else "anonymous"
        strata[f"{exposure}_{label}"].append(row)

    counts = {k: len(v) for k, v in strata.items()}
    rng = random.Random(SEED)
    for label in sorted(strata):
        strata[label].sort(key=identifier)
        rng.shuffle(strata[label])
    used = Counter()
    ordered, order_labels = [], []
    for position in range(1, 145):
        # Fill the stratum currently furthest below its target cumulative count.
        choices = sorted(strata)
        if position % 4 == 0:
            block = order_labels[-3:]
            choices = [label for label in choices
                       if all(len({s.rsplit("_", 1)[part] for s in [*block, label]}) == 2 for part in (0, 1))]
        k = max(choices, key=lambda label: position * counts[label] - len(pool) * used[label])
        ordered.append(strata[k][used[k]])
        order_labels.append(k)
        used[k] += 1
    for start in range(0, len(ordered), 4):
        block = order_labels[start:start + 4]
        if len({s.rsplit("_", 1)[1] for s in block}) != 2 or len({s.rsplit("_", 1)[0] for s in block}) != 2:
            raise ValueError(f"Unbalanced update {start // 4 + 1}")
    OUT.mkdir(parents=True, exist_ok=True)
    freeze(OUT / "train.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in ordered).encode())
    for name in ("test.jsonl", "system_prompt.txt"):
        freeze(OUT / name, (PARENT / name).read_bytes())
    manifest.update(parent_train_sha256=manifest["train_sha256"], parent_test_sha256=manifest["test_sha256"],
                    train_sha256=sha(OUT / "train.jsonl"), grpo_train=len(ordered), sampling_seed=SEED,
                    unselected_from_pool=len(pool)-len(ordered), pool_strata=counts, train_strata=dict(used),
                    train_ids=[identifier(r) for r in ordered], ordered_strata=order_labels,
                    held_out_ids=[identifier(r) for r in tests], prompts_per_update=4,
                    sft_train_sha256=sha(SFT / "dataset/all_annotations.jsonl"))
    freeze(OUT / "manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
    print("Frozen", manifest["grpo_train"], manifest["train_strata"], "held out", len(tests), manifest["train_sha256"])


if __name__ == "__main__":
    main()
