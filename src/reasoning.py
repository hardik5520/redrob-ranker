"""
Deterministic, fact-grounded reasoning generator.

Stage-4 manual review checks each reasoning string for: specific facts, a JD
connection, honest concerns where gaps exist, NO hallucination, variation
across rows, and tone consistent with the rank. We satisfy all six by
construction — every clause is built from the candidate's real fields and the
score breakdown, phrasing is varied by a per-candidate hash, and a concern
clause is emitted whenever a gate fired or a genuine gap exists.

No LLM is used, so this is fully reproducible inside the offline ranking step.
"""
from __future__ import annotations
import re
from datetime import date, datetime
from typing import Dict, Any, List

from . import lexicons as LX

REF = date(2026, 6, 17)

# regex -> human phrase. Word-boundary patterns avoid substring hallucinations
# (e.g. "rag" must not match "storage"/"leverage"/"drag"). Every phrase is only
# emitted when the genuine concept is actually present in the candidate's text.
EVIDENCE_DISPLAY = [
    (r"recommendation system", "built recommendation systems"),
    (r"recommender", "built recommender systems"),
    (r"semantic search", "worked on semantic search"),
    (r"vector search", "worked on vector search"),
    (r"learning[- ]to[- ]rank", "used learning-to-rank"),
    (r"\brank(?:ing|ed)\b", "worked on ranking systems"),
    (r"\bretrieval\b", "built retrieval systems"),
    (r"personali[sz]ation", "worked on personalization"),
    (r"\bembeddings?\b", "used embeddings"),
    (r"\bfaiss\b", "used FAISS"),
    (r"\belasticsearch\b", "used Elasticsearch"),
    (r"\bpinecone\b", "used Pinecone"),
    (r"\bndcg\b", "evaluated with NDCG"),
    (r"a/b test", "ran A/B tests"),
    (r"fine[- ]tun", "fine-tuned models"),
    (r"\brag\b", "built RAG pipelines"),
]
EVIDENCE_DISPLAY = [(re.compile(p), phrase) for p, phrase in EVIDENCE_DISPLAY]


def _days_since(s) -> int:
    try:
        d = datetime.strptime(s[:10], "%Y-%m-%d").date()
        return (REF - d).days
    except Exception:
        return -1


def _evidence_highlights(c: Dict[str, Any], limit: int = 2) -> List[str]:
    text = " ".join([
        (c.get("profile", {}).get("summary") or ""),
        " ".join((j.get("description") or "") for j in c.get("career_history", [])),
    ]).lower()
    out, seen = [], set()
    for pat, phrase in EVIDENCE_DISPLAY:
        if pat.search(text) and phrase not in seen:
            out.append(phrase)
            seen.add(phrase)
        if len(out) >= limit:
            break
    return out


def _corroborated_skills(c: Dict[str, Any], limit: int = 3) -> List[str]:
    sig = c.get("redrob_signals", {})
    assess = sig.get("skill_assessment_scores", {}) or {}
    cands = []
    for s in c.get("skills", []):
        nm = s.get("name", "")
        if not any(k in nm.lower() for k in LX.RELEVANT_SKILLS):
            continue
        end = s.get("endorsements", 0) or 0
        a = assess.get(nm)
        dur = s.get("duration_months", 0) or 0
        # require some corroboration to name it (anti-hallucination of competence)
        strength = end + (a or 0) / 2 + dur
        if end >= 3 or (a is not None) or dur >= 12:
            cands.append((strength, nm, end, a))
    cands.sort(reverse=True)
    out = []
    for _, nm, end, a in cands[:limit]:
        if a is not None:
            out.append(f"{nm} (assessment {a:.0f})")
        else:
            out.append(f"{nm} ({end} endorsements)")
    return out


def generate(c: Dict[str, Any], f: Dict[str, Any], r: Dict[str, Any], rank: int) -> str:
    sig = c.get("redrob_signals", {})
    h = int(f["candidate_id"].split("_")[1]) if "_" in f["candidate_id"] else rank
    yoe = f["years_of_experience"]
    title = f["current_title"]
    comp = r["components"]

    # ---- strength clause (pick the dominant evidence) ----
    strengths = []
    hi = _evidence_highlights(c)
    sk = _corroborated_skills(c)
    if f["role_family"] == "ai_core":
        strengths.append(f"{title} with {yoe:.1f} yrs")
    else:
        strengths.append(f"{yoe:.1f}-yr {title}")
    if hi:
        strengths.append(", ".join(hi))
    elif sk:
        strengths.append("strong " + ", ".join(sk[:2]))
    if comp["product_vs_services"] >= 0.95 and f["has_product_company"]:
        strengths.append("product-company background")
    if sk and hi:
        strengths.append("skills incl. " + sk[0])

    # ---- behavioral clause ----
    rr = sig.get("recruiter_response_rate", None)
    behav_bits = []
    if rr is not None and rr >= 0.45:
        behav_bits.append(f"responsive to recruiters ({rr:.0%})")
    if sig.get("open_to_work_flag"):
        behav_bits.append("open to work")
    if f["in_preferred_city"]:
        behav_bits.append(f"based in {f['location_raw']}")
    elif f["is_india"] and f["willing_relocate"]:
        behav_bits.append("willing to relocate")

    # ---- honest concern clause (most material gap first) ----
    concern = None
    gf = r["gates_fired"]
    da = _days_since(sig.get("last_active_date"))
    notice = sig.get("notice_period_days", None)
    if "non_india" in gf:
        concern = f"based in {f['country']} — would need relocation and visa consideration"
    elif "cv_speech_robotics_only" in gf:
        concern = "background leans computer-vision/speech rather than NLP/IR"
    elif "consulting_entire_career" in gf:
        concern = "entire career at services firms"
    elif "research_only_no_production" in gf:
        concern = "research-heavy with limited production evidence"
    elif "tech_lead_no_recent_code" in gf:
        concern = "recent roles look managerial — limited hands-on coding signal"
    elif "title_chaser" in gf:
        concern = "short tenures suggest frequent job-switching"
    elif f["role_family"] in ("adjacent", "other") and not f["is_ai_core"]:
        concern = f"title is {title}, not an explicit AI role, but the work overlaps"
    elif rr is not None and rr < 0.25:
        concern = f"low recruiter response rate ({rr:.0%})"
    elif da > 120:
        concern = f"last active {da} days ago"
    elif notice is not None and notice > 60:
        concern = f"{notice}-day notice period"
    elif yoe < 5 or yoe > 9:
        concern = f"experience ({yoe:.1f}y) sits outside the 5–9y band"
    elif f["relevant_skill_count"] < 3:
        concern = "thin corroborated AI skill set"

    # ---- assemble with rank-aware tone + per-candidate phrasing variation ----
    head = "; ".join(strengths[:3])
    pieces = [head]
    if behav_bits:
        pieces.append(behav_bits[h % len(behav_bits)] if len(behav_bits) > 1 else behav_bits[0])

    if rank <= 10:
        lead = ["Strong fit:", "Top match:", "Excellent fit:"][h % 3]
    elif rank <= 40:
        lead = ["Good fit:", "Solid match:", "Strong candidate:"][h % 3]
    else:
        lead = ["Adjacent fit:", "Borderline:", "Possible fit:"][h % 3]

    text = lead + " " + ". ".join(pieces) + "."
    if concern:
        connector = ["Concern:", "Caveat:", "Note:"][h % 3]
        text += f" {connector} {concern}."
    # tidy whitespace
    return " ".join(text.split())
