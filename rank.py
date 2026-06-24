#!/usr/bin/env python3
"""
RANKING step (the graded command).

Reads candidates.jsonl, scores every candidate against the JD using precomputed
embeddings + an explainable multi-factor scorer with honeypot/disqualifier
gates, and writes the top-100 submission CSV. Also writes rejection notes for
the near-miss pool (product feature).

CPU only, no network, no GPU. Only deps: numpy, pandas (stdlib for the rest).

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./outputs/submission.csv
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import time
import unicodedata
import numpy as np


def ascii_clean(s):
    """Make text plain-ASCII so it renders correctly in any spreadsheet/editor
    (avoids the em-dash / curly-quote mojibake Excel shows for UTF-8 CSVs)."""
    if not isinstance(s, str):
        return s
    repl = {"—": "-", "–": "-", "→": "->", "…": "...",
            "‘": "'", "’": "'", "“": '"', "”": '"',
            "•": "-", "\xa0": " "}
    for k, v in repl.items():
        s = s.replace(k, v)
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")

import config as C
from src.io_utils import stream_candidates
from src.features import build_features
from src import honeypot, scoring, reasoning, rejection


def load_artifacts():
    if not os.path.exists(C.EMB_PATH):
        sys.exit("Missing artifacts. Run: python build_artifacts.py --candidates ./candidates.jsonl")
    embs = np.load(C.EMB_PATH)
    ids = np.load(C.EMB_IDS_PATH, allow_pickle=True)
    jd = np.load(C.JD_EMB_PATH)
    id2row = {cid: i for i, cid in enumerate(ids.tolist())}
    return embs, jd, id2row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="./candidates.jsonl")
    ap.add_argument("--out", default="./outputs/submission.csv")
    ap.add_argument("--rejections", default="./outputs/rejections.csv")
    ap.add_argument("--no-behavioral", action="store_true", help="ablation: drop behavioral multiplier")
    ap.add_argument("--no-gates", action="store_true", help="ablation: drop disqualifier gates (keeps honeypot)")
    ap.add_argument("--no-semantic", action="store_true", help="ablation: drop embedding similarity")
    args = ap.parse_args()
    t_master = time.time()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.no_semantic:
        embs, jd, id2row, all_cos = None, None, {}, None
    else:
        embs, jd, id2row = load_artifacts()
        # Vectorized cosine: stack all candidate vectors and do ONE matrix-vector
        # multiply (embs @ jd) to get every similarity at once, instead of a
        # per-candidate dot product inside the loop. Values are identical; it's
        # just computed in bulk by NumPy/BLAS. Single-process, memory-safe.
        all_cos = embs.astype(np.float32) @ jd

    # ---- Pass 1: score everyone (memory-light: keep only (score, id)) ----
    t0 = time.time()
    results = []  # (rounded_score, candidate_id, raw_score)
    n = 0
    for c in stream_candidates(args.candidates):
        cid = c["candidate_id"]
        f = build_features(c)
        hp = honeypot.detect(c)["is_honeypot"]
        if args.no_semantic:
            cos = 0.5
        else:
            row = id2row.get(cid)
            cos = float(all_cos[row]) if row is not None else 0.4
        r = scoring.score_candidate(
            f, cos, hp,
            use_behavioral=not args.no_behavioral,
            use_gates=not args.no_gates,
        )
        rs = round(r["score"], 6)
        results.append((rs, cid))
        n += 1
    print(f"Pass 1: scored {n:,} candidates in {time.time()-t0:.1f}s")

    # sort: score desc, then candidate_id asc (validator tie-break rule)
    results.sort(key=lambda x: (-x[0], x[1]))
    top = results[:C.TOP_K]
    pool = results[C.TOP_K:C.TOP_K + C.REJECTION_POOL_SIZE]
    need_ids = {cid for _, cid in top} | {cid for _, cid in pool}

    # ---- Pass 2: re-read raw records for the rows we must explain ----
    t0 = time.time()
    raw = {}
    for c in stream_candidates(args.candidates):
        if c["candidate_id"] in need_ids:
            raw[c["candidate_id"]] = c
            if len(raw) == len(need_ids):
                break
    print(f"Pass 2: loaded {len(raw):,} raw records in {time.time()-t0:.1f}s")

    def rescored(cid):
        c = raw[cid]
        f = build_features(c)
        hp = honeypot.detect(c)["is_honeypot"]
        row = id2row.get(cid)
        cos = 0.5 if args.no_semantic else (float(jd @ embs[row]) if row is not None else 0.4)
        r = scoring.score_candidate(f, cos, hp,
                                    use_behavioral=not args.no_behavioral,
                                    use_gates=not args.no_gates)
        return c, f, r, hp

    # ---- write submission.csv ----
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (rs, cid) in enumerate(top, start=1):
            c, f, r, hp = rescored(cid)
            why = ascii_clean(reasoning.generate(c, f, r, rank))
            w.writerow([cid, rank, f"{rs:.6f}", why])
    print(f"Wrote {args.out} (top {len(top)})")

    # ---- write rejection notes for the near-miss pool ----
    with open(args.rejections, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["candidate_id", "name", "current_title", "near_miss_rank",
                    "category", "contact", "internal_note", "email_subject", "email_body"])
        for offset, (rs, cid) in enumerate(pool, start=C.TOP_K + 1):
            c, f, r, hp = rescored(cid)
            note = rejection.generate(c, f, r, offset, hp)
            w.writerow([note["candidate_id"], ascii_clean(note["name"]),
                        ascii_clean(note["current_title"]), offset, note["category"],
                        note["contact"], ascii_clean(note["internal_note"]),
                        ascii_clean(note["email_subject"]), ascii_clean(note["email_body"])])
    print(f"Wrote {args.rejections} (near-miss pool of {len(pool)})")

    # record the real runtime so the dashboard can show it (no hardcoded number)
    total = round(time.time() - t_master, 1)
    stats_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "run_stats.json")
    with open(stats_path, "w") as fh:
        json.dump({"rank_seconds": total, "n_candidates": n}, fh)
    print(f"Total ranking runtime: {total}s for {n:,} candidates")


if __name__ == "__main__":
    main()
