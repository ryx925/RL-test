"""Validate both annotation schemas without inventing review status."""
import hashlib
from pathlib import Path
from trip_chain.data.grpo import strict_json, target_without_evidence, validate_shape

def text_key(text):
    return hashlib.sha256(' '.join(text.split()).casefold().encode('utf-8')).hexdigest()

def read_annotations(path):
    rows, ids, texts = [], set(), set()
    for number, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        r = strict_json(line)
        key = r.get('chunk_id', r.get('id'))
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f'Line {number}: missing string id/chunk_id')
        if r.get('id') and r.get('chunk_id') and r['id'] != r['chunk_id']:
            raise ValueError(f'Line {number}: conflicting id and chunk_id')
        if not isinstance(r.get('text'), str) or not r['text'].strip():
            raise ValueError(f'{key}: missing text')
        if key in ids or text_key(r['text']) in texts:
            raise ValueError(f'{key}: duplicate id or normalized text')
        target = target_without_evidence(r['chains'])
        validate_shape(target)
        for chain in target['chains']:
            seq = [n['sequence'] for n in chain['nodes']]
            if seq != list(range(1, len(seq) + 1)):
                raise ValueError(f'{key}: non-consecutive node sequences')
            pairs = [(e['from_sequence'], e['to_sequence']) for e in chain['edges']]
            if len(set(pairs)) != len(pairs):
                raise ValueError(f'{key}: duplicate edge')
            for a, b in pairs:
                if (a is None and b is None) or any(v is not None and v not in seq for v in (a,b)):
                    raise ValueError(f'{key}: missing edge endpoint')
        ids.add(key); texts.add(text_key(r['text']))
        rows.append({**r, 'chunk_id': key})
    if not rows:
        raise ValueError('Empty annotation file')
    return rows

def assert_disjoint(train, test):
    train_texts = {text_key(r['text']) for r in train}
    overlap = [r['chunk_id'] for r in test if text_key(r['text']) in train_texts]
    if overlap:
        raise ValueError(f'Training/test text overlap: {overlap}')

def check_training_status(record, allow_synthetic):
    if record.get('synthetic') is True:
        if not allow_synthetic:
            raise ValueError('Synthetic training data requires allow_synthetic=true')
    elif record.get('status') != 'human_approved' and record.get('human_approved') is not True:
        raise ValueError(f"{record['chunk_id']}: unapproved non-synthetic data")
