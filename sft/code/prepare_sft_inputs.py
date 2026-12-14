"""Freeze explicitly selected training/test inputs and measure actual token lengths."""
import argparse, hashlib, json, math, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'src'))
from trip_chain.data.sft_input import read_annotations, assert_disjoint, check_training_status
from trip_chain.data.grpo import SYSTEM_PROMPT, target_without_evidence

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train-file',required=True,type=Path)
    p.add_argument('--test-file',required=True,type=Path)
    p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--model',default='/home/gollie/models/Qwen3-1.7B-modelscope')
    args=p.parse_args()
    run=args.run_dir.resolve()
    if run.exists():raise ValueError('Use a new run directory to preserve earlier experiments')
    train,test=read_annotations(args.train_file),read_annotations(args.test_file)
    for r in train:check_training_status(r,True)
    assert_disjoint(train,test)
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    system=SYSTEM_PROMPT.replace('Connect every consecutive pair of nodes.',
        'Connect activities with travel edges when travel is supported by the passage; consecutive activities at the same place need not have a travel edge.')
    lengths=[]
    for r in train:
        prompt=tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':'Extract chains from this passage:\n\n'+r['text']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        answer=json.dumps(target_without_evidence(r['chains']),ensure_ascii=False,separators=(',',':'))+tok.eos_token
        lengths.append({'id':r['chunk_id'],'total_tokens':len(tok.encode(prompt,add_special_tokens=False))+len(tok.encode(answer,add_special_tokens=False))})
    max_length=max(2048, math.ceil(max(r['total_tokens'] for r in lengths)/256)*256)
    (run/'dataset').mkdir(parents=True)
    shutil.copy2(args.train_file,run/'dataset/all_annotations.jsonl')
    shutil.copy2(args.test_file,run/'dataset/test_annotations.jsonl')
    cfg={'model':args.model,'train_file':str(run/'dataset/all_annotations.jsonl'),
         'test_file':str(run/'dataset/test_annotations.jsonl'),'expected_samples':len(train),
         'dataset_sha256':hashlib.sha256((run/'dataset/all_annotations.jsonl').read_bytes()).hexdigest(),
         'allow_synthetic':True,'epochs':3,'gradient_accumulation_steps':16,'learning_rate':.0002,
         'max_length':max_length,'loss_chunk_size':128,'seed':42,'scheduler':'cosine',
         'quantization':False,'source_train':str(args.train_file),'source_test':str(args.test_file)}
    (run/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    ordered=sorted(r['total_tokens'] for r in lengths)
    audit={'train_records':len(train),'test_records':len(test),'normalized_text_overlap':0,
           'duplicate_ids_or_texts':0,'target_shapes_valid':True,'human_approved_train':sum(r.get('human_approved') is True or r.get('status')=='human_approved' for r in train),
           'synthetic_train':sum(r.get('synthetic') is True for r in train),
           'min_tokens':ordered[0],'median_tokens':ordered[len(ordered)//2],'max_tokens':ordered[-1],
           'over_old_2048':sum(n>2048 for n in ordered),'max_length':max_length,
           'test_sha256':hashlib.sha256((run/'dataset/test_annotations.jsonl').read_bytes()).hexdigest(),
           'normalization':'id mapped to chunk_id in memory only; status/review flags preserved; metadata omitted only from target JSON'}
    (run/'input_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    (run/'source_snapshot').mkdir()
    for src in [Path(__file__),ROOT/'train_sft_lora107.py',ROOT/'src/trip_chain/data/sft_input.py']:
        shutil.copy2(src,run/'source_snapshot'/src.name)
    print(json.dumps(audit,ensure_ascii=True),flush=True)
if __name__=='__main__':main()
