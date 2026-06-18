#!/usr/bin/env python3
"""
Evaluate a submission against the hand-labeled gold set, audit honeypots, and
print top-100 composition. Run from the repo root:

    python -m eval.evaluate --submission outputs/submission.csv
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import config as C
from eval.metrics import composite
from src.io_utils import stream_candidates
from src import honeypot, scoring
from src.features import build_features


def load_gold(path):
    raw = json.load(open(path))
    return {k: int(v) for k, v in raw.items() if not k.startswith("_")}


def load_submission(path):
    ids = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            ids.append((int(row["rank"]), row["candidate_id"]))
    ids.sort()
    return [cid for _, cid in ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default="outputs/submission.csv")
    ap.add_argument("--gold", default="eval/gold_set.json")
    ap.add_argument("--candidates", default="candidates.jsonl")
    args = ap.parse_args()

    ranked = load_submission(args.submission)
    top_ids = set(ranked[:100])
    gold = load_gold(args.gold) if os.path.exists(args.gold) else {}

    # ---- artifacts for semantic scoring of gold candidates ----
    embs = jd = None; id2row = {}
    if os.path.exists(C.EMB_PATH):
        embs = np.load(C.EMB_PATH); ids = np.load(C.EMB_IDS_PATH, allow_pickle=True)
        jd = np.load(C.JD_EMB_PATH); id2row = {cid: i for i, cid in enumerate(ids.tolist())}

    # ---- single stream: score gold candidates + audit the top-100 ----
    gold_scored = []
    fams = Counter(); countries = Counter(); hp = 0; titles = Counter()
    for c in stream_candidates(args.candidates):
        cid = c["candidate_id"]
        if cid in gold:
            f = build_features(c)
            is_hp = honeypot.detect(c)["is_honeypot"]
            cos = float(jd @ embs[id2row[cid]].astype(np.float32)) if (jd is not None and cid in id2row) else 0.5
            r = scoring.score_candidate(f, cos, is_hp)
            gold_scored.append((round(r["score"], 6), cid))
        if cid in top_ids:
            f = build_features(c)
            fams[f["role_family"]] += 1
            countries[f["country"]] += 1
            titles[f["current_title"]] += 1
            if honeypot.detect(c)["is_honeypot"]:
                hp += 1

    # ---- metrics: rank the gold candidates by model score, score the ordering ----
    if gold:
        ranked_gold = [cid for _, cid in sorted(gold_scored, key=lambda x: (-x[0], x[1]))]
        m = composite(ranked_gold, gold)
        print("=== Metrics: model's ranking of the gold-labeled set ===")
        for k, v in m.items():
            print(f"  {k:10}: {v:.4f}")
        print(f"  (gold candidates scored: {len(ranked_gold)}/{len(gold)})")
    else:
        print(f"(no gold set at {args.gold})")
    print()
    print("\n=== Top-100 audit ===")
    print(f"  honeypots in top-100: {hp}  (DQ threshold: >10)")
    print(f"  role families: {dict(fams)}")
    print(f"  countries: {dict(countries.most_common(6))}")
    print(f"  top titles: {dict(titles.most_common(8))}")


if __name__ == "__main__":
    main()
