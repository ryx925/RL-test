"""Freeze paired short-run inputs before observing any new outcomes."""
import hashlib
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "grpo8_20261202" / "data"
SFT = ROOT.parent / "sft300_epoch_eval_20261201/train/dataset/all_annotations.jsonl"
OUT = ROOT / "data"


def read_rows(path):
    return [json.loads(line) for line in path.read_text("utf-8-sig").splitlines() if line.strip()]


def row_id(row):
    return row.get("chunk_id") or row["id"]


def freeze(name, payload):
    path = OUT / name
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"Different frozen input at {path}")
    else:
        path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def freeze_rows(name, rows):
    return freeze(name, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode())


def main():
    OUT.mkdir(exist_ok=True)
    parent = json.loads((SOURCE / "manifest.json").read_text("utf-8"))
    pool, heldout, seen = read_rows(SOURCE / "train.jsonl"), read_rows(SOURCE / "test.jsonl"), read_rows(SFT)
    seen_ids = {row_id(row) for row in seen}
    test_ids = {row_id(row) for row in heldout}
    assert len(pool) == 474 and len(seen_ids) == 300 and len(test_ids) == 30
    text_key = lambda row: " ".join(row["text"].split()).casefold()
    assert not ({text_key(r) for r in pool} & {text_key(r) for r in heldout})
    assert not ({row_id(r) for r in pool} & test_ids)
    rng = random.Random(20261202)
    strata = {}
    for row in pool:
        exposure = "sft_seen" if row_id(row) in seen_ids else "sft_unseen"
        names = [chain["person"]["person_name"] for chain in row["chains"]]
        if all(names):
            label = "named"
        elif not any(names):
            label = "anonymous"
        else:
            continue
        strata.setdefault(f"{exposure}_{label}", []).append(row)
    draws = {label: rng.sample(sorted(strata[label], key=row_id), 6) for label in sorted(strata)}
    assert len(draws) == 4
    probe = [rows[i] for i in range(6) for rows in draws.values()]
    # Alternate name/exposure across matched updates; the trainer shuffles once with seed 42.
    sequenced = [draws[k][i] for i in range(2) for k in (
        "sft_seen_named", "sft_unseen_anonymous", "sft_unseen_named", "sft_seen_anonymous")]
    order = list(range(len(sequenced)))
    random.Random(42).shuffle(order)
    train = [None] * len(order)
    for ix, row in zip(order, sequenced):
        train[ix] = row
    tests = []
    for part in (heldout[:10], heldout[10:]):
        for multi in (False, True):
            tests.append(rng.choice([r for r in part if (len(r["chains"]) > 1) == multi]))
    obj = dict(parent)
    obj.update(parent_train_sha256=parent["train_sha256"], parent_test_sha256=parent["test_sha256"],
               grpo_train=len(train), held_out=len(tests), probe_count=len(probe), sampling_seed=20261202,
               train_sha256=freeze_rows("train.jsonl", train), test_sha256=freeze_rows("test.jsonl", tests),
               probe_sha256=freeze_rows("probe.jsonl", probe),
               system_prompt_sha256=freeze("system_prompt.txt", (SOURCE / "system_prompt.txt").read_bytes()),
               probe_strata={k: [row_id(r) for r in v] for k, v in draws.items()},
               ordered_updates=[row_id(r) for r in sequenced], held_out_ids=[row_id(r) for r in tests])
    freeze("manifest.json", (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode())
    print("Frozen", len(train), len(probe), len(tests), obj["held_out_ids"])


if __name__ == "__main__":
    main()
