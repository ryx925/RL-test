import hashlib,json,random,sys
from collections import Counter,defaultdict
from pathlib import Path
from transformers import AutoTokenizer

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"code/src"))
from trip_chain.data.sft_input import text_key,assert_disjoint,read_annotations
from trip_chain.data.grpo import SYSTEM_PROMPT,target_without_evidence,validate_shape
data=root/"inputs"
meta=root.parent/"1.7B SFTRL/data/combined_345_v1_20261204"
def read(p): return [json.loads(x) for x in p.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
def key(r): return len(r["chains"]),sum(len(c["nodes"]) for c in r["chains"])
def histogram(rows):return {k:dict(sorted(Counter(key(x)[i] for x in rows).items())) for i,k in enumerate(["people","nodes"])}
idx={r["id"]:r for r in read(meta/"record_index.jsonl")}
old={r["id"]:r for r in read(meta/"original_formats/old_cleaned_245.jsonl")}
new={r["sample_id"]:r for r in read(meta/"original_formats/new_full_100.jsonl")}
tok=AutoTokenizer.from_pretrained("/home/gollie/models/Qwen3-1.7B-modelscope",local_files_only=True)
system=SYSTEM_PROMPT.replace("Connect every consecutive pair of nodes.","Connect activities with travel edges when travel is supported by the passage; consecutive activities at the same place need not have a travel edge.")
def eligible(r):
    p,n=key(r)
    if not (1<=p<=3 and 2<=n<=10): return False
    prompt=tok.apply_chat_template([{"role":"system","content":system},{"role":"user","content":"Extract chains from this passage:\n\n"+r["text"]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    target=json.dumps(target_without_evidence(r["chains"]),ensure_ascii=False,separators=(",",":"))+tok.eos_token
    ans=len(tok.encode(target,add_special_tokens=False))
    return ans<=1024 and ans+len(tok.encode(prompt,add_special_tokens=False))<=2048
pool=[]
for r in read(data/"combined_345_v2_20261204/all_345.jsonl"):
    ident=r["id"]; source=old.get(ident) or new[ident]
    assert r["text"]==source["text"]
    validate_shape(target_without_evidence(r["chains"]))
    if ident in old:
        if source["scenario"] not in ("single","shared_split"):continue
        assert source["synthetic"] is True
    else:
        if idx[ident]["difficulty"]!="standard":continue
        assert source["kind"]=="synthetic"
    if eligible(r):pool.append(dict(r,synthetic=True))
test=[]
for r in read(root.parent/"grpo_accum07/data/test.jsonl"):
    for chain in r["chains"]:chain["person"].pop("age",None)
    if eligible(r):test.append(r)
prior_count=len(test)
rng=random.Random(42)
bins=defaultdict(list)
for r in pool:bins[key(r)].append(r)
for entries in bins.values():rng.shuffle(entries)
def take(n):
    selected=[]
    while len(selected)<n:
        keys=[k for k,v in bins.items() if v]
        if not keys:raise ValueError("not enough eligible rows")
        rng.shuffle(keys)
        for k in keys:
            selected.append(bins[k].pop())
            if len(selected)==n:break
    rng.shuffle(selected)
    return selected
train=take(100)
test+=take(50-len(test))
for name,rows in [("train100",train),("test50",test)]:
    (data/(name+".jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
a,b=[read_annotations(data/n) for n in ("train100.jsonl","test50.jsonl")]
assert_disjoint(a,b)
assert not ({r["chunk_id"] for r in a}&{r["chunk_id"] for r in b})
audit=dict(eligible=len(pool),historical_test_retained=prior_count,train=histogram(train),test=histogram(test),filters="standard new; single/shared_split old; 1-3 chains, 2-10 nodes, <=2048 total tokens, <=1024 gold tokens; seed 42")
(data/"selection.json").write_text(json.dumps(audit,indent=2))
print(audit)
