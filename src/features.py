"""
Per-candidate feature extraction.

Turns a raw candidate JSON into a flat dict of interpretable features used by
the scorer, the gates, the honeypot detector and the reasoning generator.
Pure Python + datetime — fast enough to run live inside rank.py (no caching
needed), which keeps the ranking step transparent and dependency-light.
"""
from __future__ import annotations
from datetime import date, datetime
from typing import Dict, Any, List, Optional

from . import lexicons as LX


def _parse_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except Exception:
        try:
            return datetime.strptime(s[:7], "%Y-%m").date()
        except Exception:
            return None


def _contains_any(text: str, needles: List[str]) -> bool:
    return any(n in text for n in needles)


def _count_concepts(text: str, concepts: Dict[str, float]) -> float:
    score = 0.0
    for kw, w in concepts.items():
        if kw in text:
            score += w
    return score


def build_profile_doc(c: Dict[str, Any]) -> str:
    """Text fed to the embedding model (embedding-only; rule features use the
    full text elsewhere). Sections are truncated to keep token counts — and thus
    CPU embedding time — bounded, while preserving the high-signal content
    (headline, summary, recent role descriptions, skills)."""
    p = c.get("profile", {})
    parts = [
        (p.get("headline", "") or "")[:200],
        (p.get("summary", "") or "")[:500],
    ]
    for job in c.get("career_history", [])[:3]:
        desc = (job.get("description", "") or "")[:300]
        parts.append(f"{job.get('title','')} at {job.get('company','')}. {desc}")
    skills = ", ".join(s.get("name", "") for s in c.get("skills", []))[:200]
    if skills:
        parts.append("Skills: " + skills)
    return "\n".join(x for x in parts if x).strip()


def build_features(c: Dict[str, Any]) -> Dict[str, Any]:
    p = c.get("profile", {})
    sig = c.get("redrob_signals", {})
    career = c.get("career_history", []) or []
    edu = c.get("education", []) or []
    skills = c.get("skills", []) or []

    title = (p.get("current_title") or "").lower()
    headline = (p.get("headline") or "").lower()
    summary = (p.get("summary") or "").lower()
    location = (p.get("location") or "").lower()
    country = (p.get("country") or "")

    # ---- free-text evidence (descriptions dominate; skills appended last) ----
    desc_text = " ".join((j.get("description") or "") for j in career).lower()
    title_text = " ".join((j.get("title") or "") for j in career).lower()
    skill_names = " ".join((s.get("name") or "") for s in skills).lower()
    # career descriptions are the trustworthy evidence; skills list is gameable
    evidence_text = " ".join([headline, summary, desc_text, title_text])
    full_text = evidence_text + " " + skill_names

    # ---- role family ----
    def title_in(needles):
        return any(n in title for n in needles)
    is_ai_core = title_in(LX.AI_CORE_TITLES)
    is_nontech = title_in(LX.NONTECH_TITLES) and not is_ai_core
    is_adjacent = title_in(LX.ADJACENT_TITLES) and not is_ai_core and not is_nontech
    is_mgmt_title = title_in(LX.MANAGEMENT_TITLES)
    is_junior = any(w in title for w in ["junior", "intern", "trainee", "fresher", "graduate engineer", "entry level", "entry-level"])
    if is_ai_core:
        role_family = "ai_core"
    elif is_nontech:
        role_family = "nontech"
    elif is_adjacent:
        role_family = "adjacent"
    else:
        role_family = "other"

    # ---- career-evidence concept score (descriptions + summary only) ----
    evidence_score = _count_concepts(evidence_text, LX.EVIDENCE_CONCEPTS)

    # ---- CV/speech/robotics vs NLP/IR ----
    cv_hits = sum(1 for k in LX.CV_SPEECH_ROBOTICS if k in full_text)
    nlp_hits = sum(1 for k in LX.NLP_IR_SIGNAL if k in full_text)

    # ---- research-only & framework-only signals ----
    research_hits = sum(1 for k in LX.RESEARCH_SIGNAL if k in (full_text + " " + " ".join(
        (e.get("degree","") + " " + e.get("field_of_study","")).lower() for e in edu)))
    has_production = _contains_any(evidence_text, ["production", "deployed", "real users",
                                                  "at scale", "serving", "users", "customers", "live"])
    framework_hits = sum(1 for k in LX.FRAMEWORK_ONLY_SIGNAL if k in full_text)

    # ---- consulting / product company analysis ----
    def is_consulting(name: str) -> bool:
        n = (name or "").lower()
        return any(f in n for f in LX.CONSULTING_FIRMS)
    companies = [(j.get("company") or "") for j in career]
    consulting_flags = [is_consulting(x) for x in companies]
    all_consulting = len(companies) > 0 and all(consulting_flags)
    current_consulting = bool(career) and is_consulting(career[0].get("company", "")) \
        if career else is_consulting(p.get("current_company", ""))
    has_product_company = any(not f for f in consulting_flags) if companies else True

    # ---- tenure / title-chasing ----
    completed = [j for j in career if not j.get("is_current")]
    durations = [j.get("duration_months", 0) for j in completed if j.get("duration_months")]
    avg_tenure = (sum(durations) / len(durations)) if durations else None
    short_stints = sum(1 for d in durations if d < 18)
    # title-chaser: many short stints AND seniority climbing across roles
    seniority_words = ["junior", "associate", "", "senior", "staff", "lead", "principal", "head", "director"]
    def seniority_rank(t: str) -> int:
        t = t.lower()
        if "principal" in t or "head" in t or "director" in t: return 4
        if "staff" in t or "lead" in t: return 3
        if "senior" in t or "sr." in t or "sr " in t: return 2
        if "junior" in t or "associate" in t or "intern" in t: return 0
        return 1
    title_seq = [seniority_rank(j.get("title", "")) for j in reversed(career)]  # oldest->newest
    climbing = len(title_seq) >= 3 and title_seq[-1] > title_seq[0]
    title_chaser = (short_stints >= 2 and climbing and (avg_tenure or 99) < 22)

    # ---- recent IC vs management (no-recent-code risk) ----
    recent_title = (career[0].get("title", "").lower() if career else title)
    recent_is_mgmt = any(n in recent_title for n in LX.MANAGEMENT_TITLES) and \
        not any(n in recent_title for n in ["architect"])  # architect handled separately
    recent_is_pure_arch = "architect" in recent_title and "solution" not in recent_title
    recent_code_signal = _contains_any((career[0].get("description","").lower() if career else ""),
                                       ["built", "implemented", "developed", "coded", "wrote",
                                        "designed and built", "shipped", "engineered"])

    # ---- skills: trust on *relevant* skills, and stuffing detection ----
    prof_w = {"beginner": 0.4, "intermediate": 0.7, "advanced": 1.0, "expert": 1.2}
    assess = sig.get("skill_assessment_scores", {}) or {}
    relevant_trust = 0.0
    relevant_count = 0
    ai_flavored_count = 0
    expert_zero_count = 0
    for s in skills:
        nm = (s.get("name") or "").lower()
        prof = s.get("proficiency", "intermediate")
        dur = s.get("duration_months", 0) or 0
        end = s.get("endorsements", 0) or 0
        if prof in ("expert", "advanced") and dur == 0:
            expert_zero_count += 1
        if any(k in nm for k in LX.AI_FLAVORED_SKILLS):
            ai_flavored_count += 1
        if any(k in nm for k in LX.RELEVANT_SKILLS):
            relevant_count += 1
            # corroboration: proficiency * (duration + endorsements + assessment)
            corrob = 0.0
            corrob += min(dur, 48) / 48.0                       # up to 4yrs use
            corrob += min(end, 50) / 50.0                       # endorsements
            a = assess.get(s.get("name"), None)
            if a is not None:
                corrob += min(a, 100) / 100.0                   # assessment score
            relevant_trust += prof_w.get(prof, 0.7) * corrob
    relevant_trust = relevant_trust  # raw; normalized in scoring

    # ---- experience ----
    yoe = float(p.get("years_of_experience", 0) or 0)

    # ---- location bucket ----
    is_india = (country.strip().lower() == "india")
    in_target_city = any(ci in location for ci in LX.TARGET_CITIES)
    in_preferred_city = any(ci in location for ci in LX.PREFERRED_CITIES)
    willing_relocate = bool(sig.get("willing_to_relocate", False))

    # ---- education ----
    edu_tiers = [e.get("tier", "unknown") for e in edu]
    best_tier = "unknown"
    for t in ["tier_1", "tier_2", "tier_3", "tier_4"]:
        if t in edu_tiers:
            best_tier = t
            break
    cs_field = any("computer" in (e.get("field_of_study","").lower()) or
                   "data" in (e.get("field_of_study","").lower()) or
                   "machine learning" in (e.get("field_of_study","").lower()) or
                   "artificial" in (e.get("field_of_study","").lower()) or
                   "statistic" in (e.get("field_of_study","").lower())
                   for e in edu)

    return {
        "candidate_id": c.get("candidate_id"),
        "name": p.get("anonymized_name", ""),
        "current_title": p.get("current_title", ""),
        "current_company": p.get("current_company", ""),
        "current_industry": p.get("current_industry", ""),
        "location_raw": p.get("location", ""),
        "country": country,
        "years_of_experience": yoe,
        "role_family": role_family,
        "is_ai_core": is_ai_core, "is_nontech": is_nontech,
        "is_adjacent": is_adjacent, "is_mgmt_title": is_mgmt_title,
        "is_junior": is_junior,
        "evidence_score": evidence_score,
        "cv_hits": cv_hits, "nlp_hits": nlp_hits,
        "research_hits": research_hits, "has_production": has_production,
        "framework_hits": framework_hits,
        "all_consulting": all_consulting, "current_consulting": current_consulting,
        "has_product_company": has_product_company,
        "avg_tenure_months": avg_tenure, "short_stints": short_stints,
        "title_chaser": title_chaser,
        "recent_is_mgmt": recent_is_mgmt, "recent_is_pure_arch": recent_is_pure_arch,
        "recent_code_signal": recent_code_signal,
        "relevant_trust": relevant_trust, "relevant_skill_count": relevant_count,
        "ai_flavored_count": ai_flavored_count, "expert_zero_count": expert_zero_count,
        "is_india": is_india, "in_target_city": in_target_city,
        "in_preferred_city": in_preferred_city, "willing_relocate": willing_relocate,
        "best_tier": best_tier, "cs_field": cs_field,
        "n_career": len(career), "n_skills": len(skills),
        # raw passthroughs the reasoning / behavioral modules need
        "_signals": sig,
        "_career": career,
        "_education": edu,
        "_profile": p,
    }
