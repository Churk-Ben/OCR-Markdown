"""Recompute text-overlap statistics from local CASIA labels and prepared splits.

Only aggregate counts leave this script; images, texts and IDs are never exported.
Usage: python audit_split.py DATASET_DIRECTORY PREPARED_DIRECTORY [--output FILE]
"""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

ROOT = Path(__file__).resolve().parent
WINDOW = 12
REVISION = "2974a15ceab0657047a28d2a71b76bd7544d4663"


def normalize(text):
    return "".join(text.split())


def keys(text):
    if len(text) < WINDOW:
        return {text}
    return {text[i : i + WINDOW] for i in range(len(text) - WINDOW + 1)}


def compare(source, target):
    full = set(source)
    seen = {k for t in full for k in keys(t)}
    hits = [t for t in target if not seen.isdisjoint(keys(t))]
    return dict(
        n=len(target),
        chars=sum(map(len, target)),
        exact=sum(t in full for t in target),
        any_hit=len(hits),
        long_hit=sum(len(t) >= WINDOW for t in hits),
        short_hit=sum(len(t) < WINDOW for t in hits),
        long_miss=sum(len(t) >= WINDOW and t not in hits for t in target),
    )


def randomized(lines, n):
    # Inverted index: a held-out string matches iff at least one owner is outside the draw.
    fragments = [keys(t) for t in lines]
    owners = defaultdict(set)
    full = defaultdict(set)
    for i, text in enumerate(lines):
        full[text].add(i)
        for k in fragments[i]:
            owners[k].add(i)
    counts = []
    for seed in range(100):
        held = set(Random(seed).sample(range(len(lines)), n))
        exact = sum(not full[lines[i]] <= held for i in held)
        hits = sum(any(not owners[k] <= held for k in fragments[i]) for i in held)
        if seed == 0:  # Independent direct count guards the index implementation.
            direct = compare([t for i, t in enumerate(lines) if i not in held], [lines[i] for i in held])
            assert (exact, hits) == (direct["exact"], direct["any_hit"])
        counts.append([exact, hits])
    return counts


def audit(source, prepared):
    report = json.loads((prepared / "audit.json").read_text(encoding="utf-8"))
    assert report["source"]["resolved_revision"] == REVISION
    assert report["window"] == WINDOW and report["seed"] == 42
    pool, test = {}, []
    with (source / "labels.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["split"] == "train":
                pool[row["image"]] = normalize(row["text"])
            elif row["split"] == "test":
                test.append(normalize(row["text"]))
    assert (len(pool), len(test)) == (8000, 2000)
    names = {}
    for group in ("train", "validation"):
        raw = (prepared / f"{group}.jsonl").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == report["manifests"][group]
        items = [json.loads(x) for x in raw.splitlines()]
        assert all(pool[x["image"]] == normalize(x["text"]) for x in items)
        names[group] = [x["image"] for x in items]
    assert sorted(names["train"] + names["validation"]) == sorted(pool)
    train, valid = [[pool[x] for x in names[g]] for g in ("train", "validation")]
    assert (len(train), len(valid)) == (7200, 800)
    counts = randomized([pool[k] for k in sorted(pool)], len(valid))
    return dict(
        revision=REVISION,
        window=WINDOW,
        manifests=report["manifests"],
        groups=report["grouping"]["groups"],
        largest=report["grouping"]["largest_group"],
        train_chars=sum(map(len, train)),
        grouped=compare(train, valid),
        test_against_train=compare(train, test),
        test_against_pool=compare(pool.values(), test),
        random_protocol="Python Random(seed).sample, seeds 0..99, sorted paths; [exact, any hit]",
        random_counts=counts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "split_audit.json")
    args = parser.parse_args()
    results = audit(args.source, args.prepared)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for key, values in zip(("exact", "any hit"), zip(*results["random_counts"])):
        print(key, "min/mean/max:", min(values), mean(values), max(values), "mean %:", mean(values) / 8)
    print({k: v for k, v in results.items() if k != "random_counts"})
