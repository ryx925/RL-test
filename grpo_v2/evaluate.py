"""Evaluate one saved adapter on the unchanged 50 SFT texts and two added hard texts."""
import argparse
import json
import torch
from statistics import fmean
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from train import ROOT, DATA, BASE, checked_data, prompt_ids, tr
from trip_chain.evaluation.chain_f1 import compare, aggregate

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter",type=type(ROOT),default=ROOT/"run/checkpoint-epoch-5")
    parser.add_argument("--output-dir",type=type(ROOT),required=True)
    args=parser.parse_args()
    manifest,_,rows=checked_data()
    tok=AutoTokenizer.from_pretrained(args.adapter,local_files_only=True)
    base=AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.bfloat16,device_map={"":0},local_files_only=True,attn_implementation="sdpa")
    model=PeftModel.from_pretrained(base,args.adapter).eval()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    system=(DATA/"system_prompt.txt").read_text()
    results=[]
    with torch.inference_mode(), (args.output_dir/"predictions.jsonl").open("w",encoding="utf8",buffering=1) as f:
        for i,row in enumerate(rows):
            ids=prompt_ids(tok,system,row)
            torch.manual_seed(42+i)
            seq=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=True,temperature=.7,
                               top_k=0,top_p=1.,repetition_penalty=1.,max_new_tokens=manifest["max_new_tokens"],
                               pad_token_id=tok.eos_token_id,use_cache=True)
            raw=tok.decode(seq[0,ids.shape[1]:],skip_special_tokens=True)
            gold=tr.target_without_evidence(row["chains"])
            item=dict(id=row["chunk_id"],raw_output=raw,gold=gold,scores=compare(raw,gold),reward=tr.score_completion(raw,gold)["reward"])
            f.write(json.dumps(item,ensure_ascii=False)+"\n")
            results.append(item)
    report={}
    for name,subset in [("original50",results[:50]),("hard2",results[50:]),("all52",results)]:
        report[name]=dict(**aggregate([r["scores"] for r in subset]),mean_reward=fmean(r["reward"] for r in subset))
    tr.write_json(args.output_dir/"metrics.json",report)

if __name__=="__main__":
    main()
