import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT.parent / "runtime/Qwen_SFT/src"))
from trip_chain.data.sft_input import read_annotations, assert_disjoint, text_key
from trip_chain.data.grpo import target_without_evidence
from transformers import AutoTokenizer

def write_rows(name, rows):
    (DATA / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf8")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def canonical_row(row):
    chains = target_without_evidence(row["chains"])["chains"]
    return {"id": row["chunk_id"], "text": row["text"], "chains": chains}

def main():
    pool = read_annotations(DATA / "all_345.jsonl")
    baseline = read_annotations(DATA / "test50.jsonl")
    ids = {r["chunk_id"] for r in baseline}
    texts = {text_key(r["text"]) for r in baseline}
    available = [r for r in pool if r["chunk_id"] not in ids and text_key(r["text"]) not in texts]
    index = DATA / "record_index.jsonl"
    hard = {r["id"] for r in map(json.loads, index.read_text().splitlines()) if r["difficulty"] == "hard"}
    selected = random.Random(42).sample(sorted(hard & {r["chunk_id"] for r in available}), 2)
    test = baseline + [r for r in available if r["chunk_id"] in selected]
    train = [r for r in available if r["chunk_id"] not in selected]
    assert_disjoint(train, test)
    assert (len(pool),len(train),len(test)) == (345,319,52)
    write_rows("train.jsonl", [canonical_row(row) for row in train])
    write_rows("test50.jsonl", [canonical_row(row) for row in baseline])
    write_rows("test.jsonl", [canonical_row(row) for row in test])
    tokenizer = AutoTokenizer.from_pretrained(ROOT.parent/"models/Qwen3-1.7B-modelscope",local_files_only=True)
    lengths = sorted(len(tokenizer.encode(json.dumps(target_without_evidence(r["chains"]),ensure_ascii=False,separators=(",",":"))+tokenizer.eos_token,add_special_tokens=False)) for r in train)
    cap = max(1536, math.ceil(max(lengths)*1.25/256)*256)
    manifest=dict(train=len(train),test=len(test),hard_test_ids=selected,median_gold=lengths[len(lengths)//2],p95_gold=lengths[math.ceil(.95*len(lengths))-1],max_gold=max(lengths),max_new_tokens=cap,sha256={n:digest(DATA/n) for n in ("train.jsonl","test.jsonl","system_prompt.txt")},adapter_sha256=digest(ROOT/"sft_epoch3/adapter_model.safetensors"))
    (DATA/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(manifest)
if __name__=="__main__":
    main()
