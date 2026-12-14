"""Deterministic three-layer extraction F1 with existing one-to-one alignment."""
from collections import Counter
from trip_chain.data.grpo import strict_json, validate_shape
from trip_chain.training.grpo_rewards import assignment, person_similarity, node_similarity, facts

def prf(tp, pred, gold):
    p = tp / pred if pred else 0.
    r = tp / gold if gold else 0.
    return {'tp': tp, 'predicted': pred, 'gold': gold, 'precision': p, 'recall': r,
            'f1': 2 * tp / (pred + gold) if pred + gold else 0.}

def compare(raw, gold):
    validate_shape(gold)
    valid = True
    try:
        pred = strict_json(raw)
        validate_shape(pred)
    except (ValueError, TypeError, KeyError, RecursionError):
        pred, valid = {'chains': []}, False
    pc, gc = pred['chains'], gold['chains']
    people = assignment([[person_similarity(p, g) for g in gc] for p in pc])
    mapping = {}
    for i, c in enumerate(pc):
        if i not in people:
            mapping[i] = (('p', i), {})
        else:
            gi = people[i]
            nodes = assignment([[node_similarity(p, g) for g in gc[gi]['nodes']] for p in c['nodes']])
            mapping[i] = (('g', gi), {p: ('g', g) for p, g in nodes.items()})
    pf, gf = facts(pc, mapping), facts(gc)
    def categories(f):
        return {'person': Counter({k: v for k, v in f['node'].items() if k[0] == 'person_field'}),
                'activity': Counter({k: v for k, v in f['node'].items() if k[0] == 'node_field'}),
                'travel': f['edge'], 'time': f['time'], 'chain_order': f['chain']}
    a, b = categories(pf), categories(gf)
    a['overall'] = sum((a[k] for k in ('person', 'activity', 'travel', 'time')), Counter())
    b['overall'] = sum((b[k] for k in ('person', 'activity', 'travel', 'time')), Counter())
    return {'json_valid': valid, 'metrics': {k: prf((a[k] & b[k]).total(), a[k].total(), b[k].total()) for k in a},
            'exact_match': valid and pred == gold}

def aggregate(results):
    keys = ('overall', 'person', 'activity', 'travel', 'time', 'chain_order')
    return {'samples': len(results), 'valid_json': sum(r['json_valid'] for r in results),
            'exact_match_count': sum(r['exact_match'] for r in results),
            'metrics': {k: prf(sum(r['metrics'][k]['tp'] for r in results),
                              sum(r['metrics'][k]['predicted'] for r in results),
                              sum(r['metrics'][k]['gold'] for r in results)) for k in keys}}
