"""Freeze the remaining prompts after the 23 committed accumulated-gradient updates."""
from collections import Counter, defaultdict
from itertools import combinations_with_replacement
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT.parent / "grpo_accum07"
FULL = ROOT.parent / "grpo8_20261202/data"
SFT = ROOT.parent / "sft300_epoch_eval_20261201/train"
DATA = ROOT / "data"
sys.path.insert(0, str(PREVIOUS / "code"))
from freeze_inputs import freeze, identifier, read_rows, sha, text_key

SEED = 20261204


def check_sha(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Frozen input hash mismatch: {path}")


def mixed(labels):
    factors = [label.rsplit("_", 1) for label in labels]
    return all(len({factor[dimension] for factor in factors}) == 2 for dimension in (0, 1))


def order_remaining(rows, labels):
    by_label = defaultdict(list)
    for row in rows:
        by_label[labels[identifier(row)]].append(row)
    rng = random.Random(SEED)
    for label in sorted(by_label):
        by_label[label].sort(key=identifier)
        rng.shuffle(by_label[label])
    counts = Counter({k: len(v) for k, v in by_label.items()})
    used = Counter()
    output = []
    possible = [b for b in combinations_with_replacement(sorted(counts), 4) if mixed(b)]
    for stop in range(4, len(rows)+1, 4):
        block_options = [b for b in possible if all(used[k]+n <= counts[k] for k,n in Counter(b).items())]
        if not block_options:
            raise ValueError(f"No balanced block at position {stop}")
        def deviation(block):
            cumulative = used + Counter(block)
            return sum((len(rows)*cumulative[label] - stop*counts[label])**2 for label in counts)
        block = list(min(block_options, key=deviation))
        rng.shuffle(block)
        for label in block:
            output.append(by_label[label][used[label]])
            used[label] += 1
    return output


def main():
    old_data = PREVIOUS / "data"
    parent = PREVIOUS / "run"
    old = json.loads((old_data / "manifest.json").read_text("utf8"))
    check_sha(FULL/"train.jsonl", old["parent_train_sha256"])
    check_sha(old_data/"train.jsonl", old["train_sha256"])
    check_sha(old_data/"test.jsonl", old["test_sha256"])
    check_sha(old_data/"system_prompt.txt", old["system_prompt_sha256"])
    check_sha(SFT/"checkpoint-epoch-1/adapter_model.safetensors", old["initial_adapter_sha256"])
    check_sha(SFT/"dataset/all_annotations.jsonl", old["sft_train_sha256"])
    original = read_rows(FULL/"train.jsonl")
    heldout = read_rows(old_data/"test.jsonl")
    for key in (identifier, text_key):
        train_keys = {key(r) for r in original}
        test_keys = {key(r) for r in heldout}
        if len(train_keys) != 474 or len(original) != 474 or len(test_keys) != 30 or len(heldout) != 30 or train_keys & test_keys:
            raise ValueError("Invalid pool or overlap with held-out passages")
    by_id = {identifier(row): row for row in original}
    prev = read_rows(old_data/"train.jsonl")
    if len(prev) != 144 or any(by_id.get(identifier(r)) != r for r in prev):
        raise ValueError("Previous frozen selection differs from the source corpus")
    progress = read_rows(parent/"progress.jsonl")
    history = [ident for r in progress for ident in r["sample_ids"]]
    prev_ids = [identifier(r) for r in prev]
    status = json.loads((parent/"job_status.json").read_text())
    if (status["state"] != "completed" or status["step"] != 23 or
            [r["step"] for r in progress] != list(range(1,24)) or
            any(len(r["sample_ids"]) != 4 for r in progress) or history != prev_ids[:92] or
            [r["sample_id"] for r in read_rows(parent/"groups.jsonl")] != history):
        raise ValueError("Parent training journals differ from the committed 23-update prefix")
    seen = {identifier(r) for r in read_rows(SFT/"dataset/all_annotations.jsonl")}
    labels = {}
    for row in original:
        names = [c["person"]["person_name"] for c in row["chains"]]
        if not names or (any(names) and not all(names)):
            raise ValueError(f"Unexpected name stratum: {identifier(row)}")
        prefix = "sft_seen_" if identifier(row) in seen else "sft_unseen_"
        labels[identifier(row)] = prefix + ("named" if all(names) else "anonymous")
    new_rows = [row for ident,row in by_id.items() if ident not in set(prev_ids)]
    ordered = prev[92:] + order_remaining(new_rows, labels)
    ids = [identifier(r) for r in ordered]
    out_labels = [labels[i] for i in ids]
    if (len(ids) != 380 or len(set(ids)) != 380 or set(ids)&set(history) or ids[:52] != prev_ids[92:]
            or not all(mixed(out_labels[i:i+4]) for i in range(0,len(out_labels),4))):
        raise ValueError("Repeated, disordered, or unbalanced continuation")
    DATA.mkdir(exist_ok=True, parents=True)
    freeze(DATA/"train.jsonl", "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in ordered).encode())
    for name in ("test.jsonl","system_prompt.txt"):
        freeze(DATA/name, (old_data/name).read_bytes())
    out_manifest = dict(old)
    out_manifest.update(grpo_train=len(ordered), train_sha256=sha(DATA/"train.jsonl"), pool=474,
                        source_train_sha256=old["parent_train_sha256"], parent_train_sha256=old["train_sha256"],
                        unselected_from_pool=2, excluded_from_pool=len(history), parent_step=23,
                        parent_groups_seen=len(history), preserved_tail_count=52, sampling_seed=SEED,
                        parent_adapter_sha256=sha(parent/"final_adapter/adapter_model.safetensors"),
                        parent_resume_sha256=sha(parent/"resume.pt"), parent_used_ids=history,
                        parent_progress_sha256=sha(parent/"progress.jsonl"), train_ids=ids, ordered_strata=out_labels,
                        train_strata=dict(Counter(out_labels)), unused_ids=sorted(set(by_id)-set(history)-set(ids)))
    freeze(DATA/"manifest.json",(json.dumps(out_manifest,ensure_ascii=False,indent=2)+"\n").encode())
    print(len(ids),"extension passages,",len(heldout),"holdout,",out_manifest["train_sha256"],out_manifest["train_strata"])


if __name__ == "__main__":
    main()
