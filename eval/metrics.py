"""Ranking metrics matching the challenge's scoring formula.

Composite = 0.50*NDCG@10 + 0.30*NDCG@50 + 0.15*MAP + 0.05*P@10
Relevance tiers 0..5; "relevant" = tier >= 3 (per spec P@10 definition).
"""
from __future__ import annotations
import math
from typing import Dict, List


def dcg(rels: List[float]) -> float:
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels))


def ndcg_at_k(ranked_ids: List[str], gold: Dict[str, int], k: int) -> float:
    rels = [gold.get(cid, 0) for cid in ranked_ids[:k]]
    ideal = sorted(gold.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return (dcg(rels) / idcg) if idcg > 0 else 0.0


def precision_at_k(ranked_ids: List[str], gold: Dict[str, int], k: int, thresh: int = 3) -> float:
    top = ranked_ids[:k]
    if not top:
        return 0.0
    return sum(1 for cid in top if gold.get(cid, 0) >= thresh) / len(top)


def average_precision(ranked_ids: List[str], gold: Dict[str, int], thresh: int = 3) -> float:
    hits, ap = 0, 0.0
    n_rel = sum(1 for v in gold.values() if v >= thresh)
    if n_rel == 0:
        return 0.0
    for i, cid in enumerate(ranked_ids, start=1):
        if gold.get(cid, 0) >= thresh:
            hits += 1
            ap += hits / i
    return ap / n_rel


def composite(ranked_ids: List[str], gold: Dict[str, int]) -> Dict[str, float]:
    n10 = ndcg_at_k(ranked_ids, gold, 10)
    n50 = ndcg_at_k(ranked_ids, gold, 50)
    mp = average_precision(ranked_ids, gold)
    p10 = precision_at_k(ranked_ids, gold, 10)
    comp = 0.50 * n10 + 0.30 * n50 + 0.15 * mp + 0.05 * p10
    return {"NDCG@10": n10, "NDCG@50": n50, "MAP": mp, "P@10": p10, "composite": comp}
