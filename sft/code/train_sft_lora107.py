"""Full-data, unquantized BF16 LoRA SFT with target-only chunked CE."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
from datetime import datetime, timezone, timedelta

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--smoke-test', action='store_true', help='One update on median and longest samples, no truncation')
    parser.add_argument('--resume-epoch', type=int, default=0)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    status = {'state': 'running', 'phase': 'initializing', 'pid': os.getpid(),
              'step': 0, 'samples_processed': 0}
    started = time.perf_counter()

    def write_json(path, value):
        temp = path.with_suffix(path.suffix + '.tmp')
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(path)

    def update(**values):
        status.update(values)
        status['updated_at'] = datetime.now(timezone(timedelta(hours=8))).isoformat()
        status['elapsed_seconds'] = time.perf_counter() - started
        write_json(run / 'job_status.json', status)

    def log(row):
        with (run / 'progress.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(json.dumps(row, ensure_ascii=True), flush=True)

    update()
    try:
        import torch
        from evaluate_sft_epoch_checkpoint import evaluate_epoch
        from torch.utils.checkpoint import checkpoint
        from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
        from peft import LoraConfig, get_peft_model
        from trip_chain.data.grpo import SYSTEM_PROMPT, target_without_evidence, validate_shape
        from trip_chain.data.sft_input import read_annotations, assert_disjoint, check_training_status

        random.seed(config['seed'])
        torch.manual_seed(config['seed'])
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        data_path = Path(config.get('train_file', run / 'dataset/all_annotations.jsonl'))
        payload = data_path.read_bytes()
        assert hashlib.sha256(payload).hexdigest() == config['dataset_sha256']
        records = read_annotations(data_path)
        if config.get('expected_samples') is not None:
            assert len(records) == config['expected_samples']
        if config.get('test_file'):
            assert_disjoint(records, read_annotations(config['test_file']))
        tok = AutoTokenizer.from_pretrained(config['model'], local_files_only=True)
        system = SYSTEM_PROMPT.replace('Connect every consecutive pair of nodes.',
            'Connect activities with travel edges when travel is supported by the passage; consecutive activities at the same place need not have a travel edge.')
        (run / 'system_prompt.txt').write_text(system, encoding='utf-8')
        rows = []
        for r in records:
            check_training_status(r, config.get('allow_synthetic', True))
            target = target_without_evidence(r['chains'])
            validate_shape(target)
            prompt = tok.apply_chat_template([{'role': 'system', 'content': system},
                {'role': 'user', 'content': 'Extract chains from this passage:\n\n' + r['text']}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            pi = tok.encode(prompt, add_special_tokens=False)
            ai = tok.encode(json.dumps(target, ensure_ascii=False, separators=(',', ':')) + tok.eos_token,
                            add_special_tokens=False)
            if len(pi) + len(ai) > config['max_length'] or not ai:
                raise ValueError(f"{r['chunk_id']}: {len(pi)+len(ai)} tokens exceeds max_length={config['max_length']}; no silent truncation")
            rows.append({'id': r['chunk_id'], 'input_ids': pi + ai,
                         'labels': [-100] * len(pi) + ai, 'target_tokens': len(ai)})
        write_json(run / 'token_lengths.json', [{'id': r['id'], 'total_tokens': len(r['input_ids']),
                   'target_tokens': r['target_tokens']} for r in rows])
        source_samples = len(rows)
        if args.smoke_test:
            ranked = sorted(rows, key=lambda r: len(r['input_ids']))
            rows = [ranked[len(ranked)//2], ranked[-1]] if len(ranked) > 1 else ranked
            config = {**config, 'epochs': 1, 'gradient_accumulation_steps': len(rows), 'scheduler': 'constant'}
        write_json(run / 'effective_config.json', {**config, 'smoke_test': args.smoke_test,
            'source_samples': source_samples, 'selected_samples': len(rows)})
        update(phase='loading_model', samples=len(rows))
        model = AutoModelForCausalLM.from_pretrained(config['model'], local_files_only=True,
            dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
        if config.get('init_adapter'):
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, config['init_adapter'], is_trainable=True)
            if config.get('dropout') == 0:
                for module in model.modules():
                    if isinstance(module, torch.nn.Dropout):
                        module.p = 0.
        else:
            model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05,
                bias='none', task_type='CAUSAL_LM', target_modules=['q_proj', 'k_proj', 'v_proj',
                    'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
        assert not getattr(model, 'is_quantized', False)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=config['learning_rate'], foreach=False)
        steps_per_epoch = math.ceil(len(rows) / config['gradient_accumulation_steps'])
        total_steps = steps_per_epoch * config['epochs']
        if config.get('scheduler') == 'constant':
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        else:
            scheduler = get_cosine_schedule_with_warmup(optimizer,
                math.ceil(total_steps * .03), total_steps)
        base = model.get_base_model()

        def chunk_loss(x, target):
            logits = base.lm_head(x).float()
            return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                target.reshape(-1), ignore_index=-100, reduction='sum')

        write_json(run / 'model_manifest.json', {'quantized': False,
            'gpu': torch.cuda.get_device_name(), 'trainable_parameters': sum(p.numel() for p in trainable),
            'parameter_devices': sorted({str(p.device) for p in model.parameters()}),
            'steps_per_epoch': steps_per_epoch, 'total_steps': total_steps,
            'torch': torch.__version__})
        torch.cuda.reset_peak_memory_stats()
        update(phase='training', total_steps=total_steps)
        tracked = next(p for name, p in model.named_parameters() if 'lora_B' in name)
        initial = tracked.detach().cpu().clone()
        step = 0
        processed = 0
        order = list(range(len(rows)))
        if args.resume_epoch:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            saved = run / f'checkpoint-epoch-{args.resume_epoch}'
            state = torch.load(saved / 'training_state.pt', map_location='cpu', weights_only=True)
            step = state['step']
            assert state['epoch'] == args.resume_epoch and step == steps_per_epoch * args.resume_epoch
            assert json.loads((run / 'progress.jsonl').read_text().splitlines()[-1])['step'] == step
            set_peft_model_state_dict(model, load_file(str(saved / 'adapter_model.safetensors')))
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            torch.set_rng_state(state['torch_rng'])
            torch.cuda.set_rng_state_all(state['cuda_rng'])
            processed = len(rows) * args.resume_epoch
            update(step=step, samples_processed=processed, resumed_epoch=args.resume_epoch)
        for epoch in range(args.resume_epoch, config['epochs']):
            if not config.get('match_sdft_order'):
                order = list(range(len(rows)))
            random.Random(config['seed'] + epoch).shuffle(order)
            for start in range(0, len(order), config['gradient_accumulation_steps']):
                batch = order[start:start + config['gradient_accumulation_steps']]
                optimizer.zero_grad(set_to_none=True)
                losses = []
                tick = time.perf_counter()
                for i in batch:
                    r = rows[i]
                    ids = torch.tensor([r['input_ids']], device='cuda')
                    labels = torch.tensor([r['labels']], device='cuda')
                    hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state
                    h, y = hidden[:, :-1, :], labels[:, 1:]
                    loss = 0
                    for s in range(0, y.shape[1], config['loss_chunk_size']):
                        end = s + config['loss_chunk_size']
                        if (y[:, s:end] != -100).any():
                            loss = loss + checkpoint(chunk_loss, h[:, s:end, :], y[:, s:end],
                                                     use_reentrant=False)
                    loss = loss / (y != -100).sum()
                    assert torch.isfinite(loss), r['id']
                    losses.append(loss.detach().item())
                    (loss / len(batch)).backward()
                    processed += 1
                    update(samples_processed=processed, current_sample=r['id'], epoch=epoch + 1)
                    del ids, labels, hidden, h, y, loss
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
                lr = optimizer.param_groups[0]['lr']
                optimizer.step()
                scheduler.step()
                torch.cuda.synchronize()
                step += 1
                if lr > 0:
                    assert not torch.equal(initial, tracked.detach().cpu()), 'Adapter did not update'
                log({'step': step, 'epoch': epoch + min(start + len(batch), len(rows)) / len(rows),
                     'samples_processed': processed, 'sample_ids': [rows[i]['id'] for i in batch],
                     'loss': sum(losses) / len(losses), 'learning_rate': lr,
                     'adapter_changed_from_initial': not torch.equal(initial, tracked.detach().cpu()),
                     'grad_norm': grad_norm.item(), 'seconds': time.perf_counter() - tick,
                     'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
                     'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20})
                update(step=step)
            checkpoint_dir = run / f'checkpoint-epoch-{epoch + 1}'
            model.save_pretrained(checkpoint_dir)
            tok.save_pretrained(checkpoint_dir)
            torch.save({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                        'step': step, 'epoch': epoch + 1, 'torch_rng': torch.get_rng_state(),
                        'cuda_rng': torch.cuda.get_rng_state_all()}, checkpoint_dir / 'training_state.pt')
            update(last_checkpoint=str(checkpoint_dir))
            if epoch + 1 < config['epochs']:
                continue
            # Keep the training optimizer and its schedule across all three epochs.
            # Sampling test answers must not change the next epoch's dropout RNG.
            optimizer.zero_grad(set_to_none=True)
            output_dir = run / 'evaluations' / f'epoch-{epoch + 1}'
            update(phase='evaluating', evaluation_dir=str(output_dir))
            model.eval()
            try:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    evaluate_epoch(run, epoch + 1, output_dir, model, tok)
            finally:
                model.train()
            update(phase='training')
        model.save_pretrained(run / 'final_adapter')
        tok.save_pretrained(run / 'final_adapter')
        write_json(run / 'train_results.json', {'epochs': config['epochs'], 'steps': step,
            'smoke_test': args.smoke_test, 'source_samples': source_samples,
            'samples_processed': processed, 'runtime_seconds': time.perf_counter() - started,
            'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
            'final_adapter': str(run / 'final_adapter')})
        update(state='completed', phase='completed', exit_code=0)
    except BaseException:
        update(state='failed', phase='failed', exit_code=1, error=traceback.format_exc())
        raise

if __name__ == '__main__':
    main()
