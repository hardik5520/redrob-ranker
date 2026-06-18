#!/usr/bin/env python3
"""
Stratified sampler to build the hand-labeled gold set.

Selects a diverse set of candidates across archetypes (genuine AI-core,
plain-language adjacents, keyword stuffers, honeypots, non-India, consulting-
only, random) and prints compact profiles for manual relevance labeling.
Output is independent of the embedding model so it can run anytime.

    python -m eval.sample_for_gold > eval/_to_label.txt
"""
from __future__ import annotations
import os, sys, json, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.io_utils import stream_candidates
from src.features import build_features
from src import honeypot

random.seed(7)
QUOTA = {
    "ai_core": 12, "adjacent_strong": 10, "adjacent_weak": 5,
    "keyword_stuffer": 8, "honeypot": 8, "non_india_core": 6,
    "consulting_only": 5, "random": 8,
}
buckets = {k: [] for k in QUOTA}


def classify_bucket(c, f, hp):
    if hp:
        return "honeypot"
    if f["role_family"] == "nontech" and f["ai_flavored_count"] >= 3:
        return "keyword_stuffer"
    if f["all_consulting"]:
        return "consulting_only"
    if f["role_family"] == "ai_core" and not f["is_india"]:
        return "non_india_core"
    if f["role_family"] == "ai_core":
        return "ai_core"
    if f["role_family"] in ("adjacent", "other") and f["evidence_score"] >= 8:
        return "adjacent_strong"
    if f["role_family"] in ("adjacent", "other"):
        return "adjacent_weak"
    return "random"


def compact(c, f):
    p = c["profile"]; sig = c["redrob_signals"]
    hist = " | ".join(f"{j.get('title','')}@{j.get('company','')}" for j in c.get("career_history", [])[:4])
    skills = ", ".join(s["name"] for s in c.get("skills", [])[:10])
    return {
        "candidate_id": f["candidate_id"], "title": f["current_title"],
        "country": f["country"], "city": f["location_raw"], "yoe": f["years_of_experience"],
        "role_family": f["role_family"], "evidence_score": round(f["evidence_score"], 1),
        "ai_skills": f["ai_flavored_count"], "rel_skills": f["relevant_skill_count"],
        "all_consulting": f["all_consulting"], "has_product": f["has_product_company"],
        "cv_hits": f["cv_hits"], "nlp_hits": f["nlp_hits"], "research": f["research_hits"],
        "willing_relocate": f["willing_relocate"],
        "response_rate": sig.get("recruiter_response_rate"),
        "last_active": sig.get("last_active_date"), "open_to_work": sig.get("open_to_work_flag"),
        "notice": sig.get("notice_period_days"),
        "summary": (p.get("summary") or "")[:300],
        "history": hist, "skills": skills,
    }


def main():
    for c in stream_candidates("candidates.jsonl"):
        f = build_features(c)
        hp = honeypot.detect(c)["is_honeypot"]
        b = classify_bucket(c, f, hp)
        # reservoir-ish: keep filling, randomly replace once full for diversity
        if len(buckets[b]) < QUOTA[b]:
            buckets[b].append(compact(c, f))
        elif random.random() < 0.02:
            buckets[b][random.randint(0, QUOTA[b] - 1)] = compact(c, f)
    for b, items in buckets.items():
        print(f"\n########## BUCKET: {b} ({len(items)}) ##########")
        for it in items:
            print(json.dumps(it, ensure_ascii=False))


if __name__ == "__main__":
    main()
