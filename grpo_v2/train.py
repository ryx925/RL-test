"""Five epochs of on-policy, single-iteration GRPO from the no-age SFT adapter."""
import argparse
import json
import math
import random
import sys
from pathlib import Path
from statistics import fmean

import torch
from filelock import FileLock
from peft import set_peft_model_state_dict

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "runtime/grpo_accum07_extend_20261204/code"))
from train_extend import sample_and_score, sequence_logps, tr
from thermal_guard import ThermalGuard

DATA = ROOT / "data"
ADAPTER = ROOT / "sft_epoch3"
BASE = ROOT.parent / "models/Qwen3-1.7B-modelscope"
EPOCHS, ACCUM = 5, 4

def batches(rows, epoch):
    ordered = rows.copy()
    random.Random(42 + epoch).shuffle(ordered)
    for start in range(0, len(ordered), ACCUM):
        yield ordered[start:start + ACCUM]

def no_kl_loss(logps, advantage):
    ratio = (logps - logps.detach()).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage).mean()

def checked_data():
    manifest = json.loads((DATA / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        if tr.digest(DATA / name) != expected:
            raise ValueError(f"Changed input: {name}")
    if tr.digest(ADAPTER / "adapter_model.safetensors") != manifest["adapter_sha256"]:
        raise ValueError("Wrong SFT adapter")
    rows = tr.read_annotations(DATA / "train.jsonl")
    test = tr.read_annotations(DATA / "test.jsonl")
    from trip_chain.data.sft_input import assert_disjoint
    assert_disjoint(rows,test)
    if {r["chunk_id"] for r in rows} & {r["chunk_id"] for r in test}:
        raise ValueError("Shared train/test ID")
    return manifest, rows, test

def prompt_ids(tok, system, row):
    prompt = tok.apply_chat_template([{"role":"system","content":system},
                {"role":"user","content":"Extract chains from this passage:\n\n"+row["text"]}],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)
    return torch.tensor([tok.encode(prompt,add_special_tokens=False)],device="cuda")

def train_group(tok, model, system, row, cfg, group, divisor, guard):
    prompt = prompt_ids(tok, system, row)
    gold = tr.target_without_evidence(row["chains"])
    answers, _, scores, _ = sample_and_score(model,tok,prompt,cfg,42+100*group,1,gold,guard,lambda **kw: None)
    rewards = [s["reward"] for s in scores]
    a = torch.tensor(rewards,device=prompt.device,dtype=torch.float32)
    advantages = (a-a.mean())/(a.std()+1e-4) if len(set(rewards))>1 else torch.zeros_like(a)
    model.train()
    loss_sum = 0.
    for tokens, advantage in zip(answers, advantages):
        guard("policy_backward")
        logps = sequence_logps(model,prompt,torch.tensor([tokens],device=prompt.device),
                               cfg["temperature"],8,True)
        loss = no_kl_loss(logps,advantage)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite policy loss")
        (loss/(len(answers)*divisor)).backward()
        loss_sum += loss.item()
        del logps, loss
    return dict(id=row["chunk_id"],reward=fmean(rewards),rewards=rewards,
                valid_count=sum(s["valid"] for s in scores),unique_answers=len(set(map(tuple,answers))),
                cap_hits=sum(len(a)==cfg["max_new_tokens"] for a in answers),loss=loss_sum/len(answers))

def run(out, resume, manifest, rows):
    cfg=dict(epochs=EPOCHS,accumulation=ACCUM,group_size=tr.G,generation_batch=1,temperature=.7,
             beta=0.,learning_rate=5e-6,max_new_tokens=manifest["max_new_tokens"],seed=42,manifest=manifest)
    config_file, snapshot = out/"config.json", out/"resume.pt"
    if resume:
        if json.loads(config_file.read_text())!=cfg or not snapshot.is_file():
            raise ValueError("No compatible committed snapshot")
    elif any(p.name!=".lock" for p in out.iterdir()):
        raise FileExistsError("Use --resume or specify a fresh output directory")
    tr.write_json(config_file,cfg)
    tok, model, params = tr.load_model(ADAPTER,BASE,with_reference=False)
    optimizer = torch.optim.AdamW(params,lr=cfg["learning_rate"],weight_decay=0.,foreach=False)
    history, best = [], None
    if resume:
        saved = torch.load(snapshot,map_location="cpu",weights_only=True)
        set_peft_model_state_dict(model,saved["policy"])
        optimizer.load_state_dict(saved["optimizer"])
        history,best = saved["history"],saved["best"]
        del saved
    system=(DATA/"system_prompt.txt").read_text()
    guard=ThermalGuard(75,70,float("inf"),lambda **s:tr.write_json(out/"status.json",s))
    per_epoch=math.ceil(len(rows)/ACCUM)
    for epoch in range(EPOCHS):
        for i, batch in enumerate(batches(rows,epoch)):
            step=epoch*per_epoch+i+1
            if step<=len(history):
                continue
            optimizer.zero_grad(set_to_none=True)
            groups=[]
            for j,row in enumerate(batch):
                tr.write_json(out/"status.json",dict(epoch=epoch+1,step=step,id=row["chunk_id"]))
                groups.append(train_group(tok,model,system,row,cfg,epoch*len(rows)+i*ACCUM+j+1,len(batch),guard))
            reward=fmean(g["reward"] for g in groups)
            if best is None or reward>best["reward"]:
                best=dict(policy_step=step-1,reward=reward)
                tr.publish_adapter(out/f"best-policy-{step-1}",ADAPTER,tr.policy_state(model))
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            history.append(dict(step=step,epoch=epoch+1,reward=reward,loss=fmean(g["loss"] for g in groups),
                                grad_norm=norm.item(),groups=groups))
            state=tr.policy_state(model)
            if i+1==per_epoch:
                tr.publish_adapter(out/f"checkpoint-epoch-{epoch+1}",ADAPTER,state)
            tmp=snapshot.with_suffix(".tmp")
            torch.save(dict(policy=state,optimizer=optimizer.state_dict(),history=history,best=best),tmp)
            tmp.replace(snapshot)
            tr.write_json(out/"progress.json",history)
            tr.write_json(out/"best.json",best)
            print(f"epoch={epoch+1} step={step} reward={reward:.4f}",flush=True)
    tr.write_json(out/"progress.json",history)
    tr.write_json(out/"best.json",best)
    tr.write_json(out/"status.json",dict(state="completed",steps=len(history)))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--output-dir",type=Path,default=ROOT/"run")
    args=parser.parse_args()
    manifest,rows,test=checked_data()
    if args.check:
        for row in rows+test:
            gold=tr.target_without_evidence(row["chains"])
            assert tr.score_completion(json.dumps(gold),gold)["valid"]
        print(f"validated train={len(rows)} test={len(test)} epochs={EPOCHS} cap={manifest['max_new_tokens']}")
    else:
        args.output_dir.mkdir(parents=True,exist_ok=True)
        with FileLock(str(args.output_dir/".lock"),timeout=0):
            run(args.output_dir,args.resume,manifest,rows)
