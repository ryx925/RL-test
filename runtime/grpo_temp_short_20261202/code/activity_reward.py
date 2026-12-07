"""Strict activity-chain GRPO reward. No evidence, format bonus or KL is scored here.

Skeleton facts require a nonempty person name and named activity endpoints. A
literal null boundary is not an activity; an annotated half-edge may still
carry mode and duration. Missing values never contribute a true positive.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Qwen_SFT" / "src"))
from trip_chain.data.grpo import strict_json, validate_shape
from trip_chain.training.grpo_rewards import assignment, norm


CATEGORIES = ("skeleton", "location", "attributes", "mode", "time")


@dataclass
class Chain:
    name: str | None
    activities: Counter
    facts: dict[str, Counter]
    partial_skeleton: Counter


def chain_facts(chain, side):
    person = chain["person"]
    name = norm(person["person_name"])
    facts = {key: Counter() for key in CATEGORIES}
    activities = Counter()
    by_sequence = {}
    incident = set()
    partial_skeleton = Counter()

    def partial_id(identifier):
        # Matching an identical incomplete declaration only waives a false
        # positive. It never creates a true positive for a null skeleton field.
        return ("unknown", identifier[2]) if identifier[0] == "unknown" else identifier

    def field(category, owner, key, value):
        if value is not None:
            facts[category][(owner, key, norm(value))] += 1

    for key in ("identity_occupation",):
        field("attributes", "person", key, person[key])
    for seq, node in enumerate(chain["nodes"], 1):
        if seq != node["sequence"]:
            raise ValueError("Node sequences must be consecutive, starting at 1")
        label = norm(node["activity_name"])
        if label is None:
            # Without a named activity this occurrence cannot identify a matching node.
            identifier = ("unknown", side, seq)
        else:
            activities[label] += 1
            identifier = ("activity", label, activities[label])
        by_sequence[seq] = identifier
        field("location", identifier, "activity_place", node["activity_place"])
        for key in ("activity_start_time", "activity_duration"):
            field("time", identifier, key, node[key])

    seen = set()
    for edge in chain["edges"]:
        start, end = edge["from_sequence"], edge["to_sequence"]
        if (start, end) == (None, None) or (start, end) in seen:
            raise ValueError("Both edge endpoints missing, or duplicate edge")
        if any(q is not None and q not in by_sequence for q in (start, end)):
            raise ValueError("Edge references an unknown activity")
        seen.add((start, end))
        incident.update((start, end))
        left = by_sequence.get(start, ("boundary", "in"))
        right = by_sequence.get(end, ("boundary", "out"))
        link = ("edge", left, right)
        if name and left[0] == right[0] == "activity":
            facts["skeleton"][(name, link)] += 1
        else:
            partial_skeleton[("edge", partial_id(left), partial_id(right))] += 1
        field("mode", link, "travel_mode", edge["travel_mode"])
        field("time", link, "travel_duration", edge["travel_duration"])

    for seq, identifier in by_sequence.items():
        if seq not in incident:
            if name and identifier[0] == "activity":
                facts["skeleton"][(name, "isolated", identifier)] += 1
            else:
                partial_skeleton[("isolated", partial_id(identifier))] += 1
    return Chain(name, activities, facts, partial_skeleton)


def parse_chains(data, side):
    validate_shape(data)
    return [chain_facts(chain, side) for chain in data["chains"]]


def counts(pred, target):
    return {k: (pred.facts[k] & target.facts[k]).total() for k in CATEGORIES}


def score_completion(raw, gold):
    """Score raw output against a clean {'chains': ...} target dict or JSON string."""
    targets = parse_chains(strict_json(gold) if isinstance(gold, str) else gold, "gold")
    try:
        predictions = parse_chains(strict_json(raw), "prediction")
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        return dict(reward=0.0, auxiliary=0.0, valid=False, error=str(exc),
                    **dict.fromkeys(CATEGORIES, 0.0))

    # One-to-one assignment occurs per normalized name. Anonymous chains may
    # align to one another using non-null activities or other attributes only.
    # Within a same-name group, maximize complete skeleton hits before using
    # activity/attribute overlap to resolve ties. This prevents mixing two
    # separate people named Lorenzo or deduplicating two same-label events.
    groups_pred = defaultdict(list)
    groups_gold = defaultdict(list)
    for chain in predictions:
        groups_pred[chain.name].append(chain)
    for chain in targets:
        groups_gold[chain.name].append(chain)
    tp = Counter()
    unsupported_partial = sum(p.partial_skeleton.total() for p in predictions)
    for name in groups_pred.keys() & groups_gold.keys():
        ps, gs = groups_pred[name], groups_gold[name]
        matches = [[counts(p, g) for g in gs] for p in ps]
        # The entire group's possible secondary score is bounded by this size.
        limit = 1 + sum(p.activities.total() + p.partial_skeleton.total()
                        + sum(p.facts[k].total() for k in CATEGORIES[1:])
                        for p in ps)
        similarities = []
        for i, p in enumerate(ps):
            scores = []
            for j, g in enumerate(gs):
                hit = matches[i][j]
                secondary = ((p.activities & g.activities).total() +
                             (p.partial_skeleton & g.partial_skeleton).total() +
                             sum(hit[k] for k in CATEGORIES[1:]))
                scores.append(limit * hit["skeleton"] + secondary)
            similarities.append(scores)
        for i, j in assignment(similarities).items():
            tp.update(matches[i][j])
            unsupported_partial -= (ps[i].partial_skeleton & gs[j].partial_skeleton).total()

    values, statistics = {}, {}
    for key in CATEGORIES:
        predicted = sum(p.facts[key].total() for p in predictions)
        if key == "skeleton":
            predicted += unsupported_partial
        expected = sum(g.facts[key].total() for g in targets)
        total = predicted + expected
        values[key] = 2 * tp[key] / total if total else 0.0
        statistics[key] = {"tp": tp[key], "predicted": predicted, "gold": expected}
    auxiliary = (6 * values["location"] + 5 * values["attributes"] +
                 2 * values["mode"] + 2 * values["time"]) / 15
    return dict(reward=0.60 * values["skeleton"] + 0.40 * auxiliary,
                auxiliary=auxiliary, valid=True, counts=statistics, **values)
