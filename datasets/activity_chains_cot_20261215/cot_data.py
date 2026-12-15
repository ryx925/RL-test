"""Validate the CoT release, export chat examples and prepare assistant-only labels."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'activity_chains_20261214'
ANNOTATIONS = HERE / 'train.cot.jsonl'
SYSTEM = (HERE / 'system_prompt.txt').read_text(encoding='utf-8').strip()
HEADINGS = {
    'participants': 'Participants',
    'activities': 'Activity evidence',
    'time_and_place': 'Order, time and place',
    'travel': 'Travel',
    'scope': 'Scope',
}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def read(path=ANNOTATIONS):
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            yield json.loads(line)


def prompt(text):
    """Only the unannotated passage enters the user message, including at inference."""
    return [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': text},
    ]


def completion(row):
    sections = row['evidence']
    keys = tuple(HEADINGS)[:4] if row['chains'] else ('scope',)
    if set(sections) != set(keys):
        raise ValueError(f"{row['id']} has the wrong evidence fields")
    body = '\n\n'.join(HEADINGS[k] + '\n' + sections[k] for k in keys)
    target = compact({'chains': row['chains']})
    return f'<evidence>\n{body}\n</evidence>\n<answer>\n{target}\n</answer>'


def messages(row):
    answer = {'role': 'assistant', 'content': completion(row)}
    return {'id': row['id'], 'messages': prompt(row['text']) + [answer]}


def parse_answer(response):
    """Accept only one complete pair of blocks. Never treat a parse failure as an empty chain."""
    tags = ['<evidence>', '</evidence>', '<answer>', '</answer>']
    if any(response.count(tag) != 1 for tag in tags):
        raise ValueError('Missing or repeated block')
    match = re.fullmatch(
        r'\s*<evidence>(.*?)</evidence>\s*<answer>(.*?)</answer>\s*', response, re.S)
    if not match or not match[1].strip():
        raise ValueError('Invalid evidence/answer format')
    value = json.loads(match[2])
    if not isinstance(value, dict) or set(value) != {'chains'} or not isinstance(value['chains'], list):
        raise ValueError('Expected a single chains array')
    return value


def encode(row, tokenizer, max_length=None):
    """Qwen3. Use the same prompt template for inference. Mask the whole prompt."""
    prefix = tokenizer.apply_chat_template(
        prompt(row['text']), tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p = tokenizer.encode(prefix, add_special_tokens=False)
    a = tokenizer.encode(completion(row) + tokenizer.eos_token, add_special_tokens=False)
    if max_length is not None and len(p) + len(a) > max_length:
        raise ValueError(f"{row['id']} needs {len(p)+len(a)} tokens, limit {max_length}")
    return {'id': row['id'], 'input_ids': p+a, 'labels': [-100]*len(p)+a, 'target_tokens': len(a)}


def verify():
    def require(ok, reason):
        if not ok:
            raise ValueError(reason)

    original = list(read(SOURCE / 'train.jsonl'))
    records = list(read())
    with (SOURCE / 'index.csv').open(encoding='utf-8-sig', newline='') as f:
        source = {item['id']: item for item in csv.DictReader(f)}
    held = [r for split in ('validation', 'test') for r in read(SOURCE / (split + '.jsonl'))]
    held_ids = {r['id'] for r in held}
    held_texts = {' '.join(r['text'].split()).casefold() for r in held}
    require(len(original) == len(records) == len({r['id'] for r in records}), 'Size or duplicate ID')
    counters = {key: 0 for key in ('real', 'generated', 'empty', 'long', 'quotes')}
    for row, ref in zip(records, original):
        k = row['id']
        require(set(row) == {'id','text','evidence','chains'}, k)
        require({key:row[key] for key in ref} == ref, k + ' changed the original record')
        text = ' '.join(row['text'].split())
        require(source[k]['split'] == 'train' and k not in held_ids and
                text.casefold() not in held_texts, k + ' held-out overlap')
        require(all(isinstance(v, str) and v.strip() for v in row['evidence'].values()), k)
        body = ' '.join(row['evidence'].values())
        quotes = re.findall(r'"([^"]+)"', body)
        require(quotes and len(quotes)*2 == body.count('"') and
                all(q in text for q in quotes), k + ' check source quotes')
        for c in row['chains']:
            n = len(c['nodes'])
            require(n > 0 and [x['sequence'] for x in c['nodes']] == list(range(1,n+1)), k)
            require(all(1 <= e['from_sequence'] < e['to_sequence'] <= n for e in c['edges']), k)
        msg = messages(row)['messages']
        require(msg[:2] == prompt(ref['text']), k)
        require(parse_answer(msg[2]['content']) == {'chains': ref['chains']}, k)
        counters[source[k]['source']] += 1
        counters['quotes'] += len(quotes)
        counters['long'] += int(any(len(c['nodes']) >= 8 for c in row['chains']))
        counters['empty'] += int(not row['chains'])
    packaged = HERE / 'train.messages.jsonl'
    if packaged.exists():
        require(list(read(packaged)) == [messages(r) for r in records], 'Chat export mismatch')
    checks = HERE / 'manifest.json'
    if checks.exists():
        for rel, digest in json.loads(checks.read_text(encoding='utf-8'))['sha256'].items():
            require(hashlib.sha256((HERE / rel).read_bytes()).hexdigest() == digest, rel + ' checksum')
    return {'rows':len(records), **counters}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--export', type=Path, help='Write chat JSONL to a new path')
    cli.add_argument('--source', choices=['real', 'generated'], help='Optional export filter')
    cli.add_argument('--min-chain', type=int, default=0, help='Minimum activities for one person')
    args = cli.parse_args()
    print(verify())
    if args.export:
        with (SOURCE / 'index.csv').open(encoding='utf-8-sig', newline='') as f:
            sources = {r['id']:r['source'] for r in csv.DictReader(f)}
        count = 0
        with args.export.open('x', encoding='utf-8', newline='\n') as f:
            for row in read():
                if args.source and sources[row['id']] != args.source:
                    continue
                longest = max((len(c['nodes']) for c in row['chains']), default=0)
                if longest >= args.min_chain:
                    f.write(compact(messages(row)) + '\n')
                    count += 1
        print(f'Exported {count} rows')
