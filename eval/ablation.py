#!/usr/bin/env python3
"""
Ablation study: in a single pass, score every candidate under several variants
and report each variant's metrics against the gold set. Demonstrates that the
behavioral multiplier, the gates, and the semantic component each contribute.

    python -m eval.ablation
"""
from __future__ import annotations
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C
from eval.metrics import composite
from src.io_utils import stream_candidates
from src.features import build_features
from src import honeypot, scoring

VARIANTS = {
    "full":            dict(use_behavioral=True,  use_gates=True),
    "no_behavioral":   dict(use_behavioral=False, use_gates=True),
    "no_gates":        dict(use_behavioral=True,  use_gates=False),
    "no_semantic":     dict(use_behavioral=True,  use_gates=True, no_sem=True),
    "keyword_only":    dict(use_behavioral=False, use_gates=False, no_sem=True),
}


def main():
    gold = {k: int(v) for k, v in json.load(open("eval/gold_set.json")).items()
            if not k.startswith("_")}
    embs = np.load(C.EMB_PATH); ids = np.load(C.EMB_IDS_PATH, allow_pickle=True)
    jd = np.load(C.JD_EMB_PATH)
    id2row = {cid: i for i, cid in enumerate(ids.tolist())}

    scored = {v: [] for v in VARIANTS}
    for c in stream_candidates("candidates.jsonl"):
        cid = c["candidate_id"]
        f = build_features(c)
        hp = honeypot.detect(c)["is_honeypot"]
        row = id2row.get(cid)
        cos = float(jd @ embs[row].astype(np.float32)) if row is not None else 0.4
        for name, cfg in VARIANTS.items():
            no_sem = cfg.get("no_sem", False)
            r = scoring.score_candidate(
                f, 0.5 if no_sem else cos, hp,
                use_behavioral=cfg["use_behavioral"], use_gates=cfg["use_gates"])
            scored[name].append((round(r["score"], 6), cid))

    print(f"{'variant':16} {'NDCG@10':>8} {'NDCG@50':>8} {'MAP':>7} {'P@10':>6} {'composite':>10}")
    for name in VARIANTS:
        ranked = [cid for _, cid in sorted(scored[name], key=lambda x: (-x[0], x[1]))]
        rig = [cid for cid in ranked if cid in gold]
        m = composite(rig, gold)
        print(f"{name:16} {m['NDCG@10']:8.4f} {m['NDCG@50']:8.4f} {m['MAP']:7.4f} "
              f"{m['P@10']:6.4f} {m['composite']:10.4f}")


if __name__ == "__main__":
    main()
