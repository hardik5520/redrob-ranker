"""
The scorer: turns features + semantic similarity into a single fit score.

Design philosophy (straight from the JD):
  * The current TITLE is the decisive anti-stuffer signal — a "Marketing
    Manager" with every AI keyword is NOT a fit. -> role_fit + nontech gate.
  * Career-history DESCRIPTIONS are trustworthy evidence; the skills array is
    gameable. -> career_evidence weighted high, skill_trust requires
    corroboration (endorsements + duration + assessment).
  * Behavioral signals decide AVAILABILITY, applied as a multiplier.
  * The JD's "we do NOT want" list becomes explicit multiplicative gates.

Every score is explainable: we return the component breakdown and the list of
gates that fired, which the reasoning and rejection modules consume.
"""
from __future__ import annotations
import math
from typing import Dict, Any, List, Tuple

import config as C
from . import behavioral


def _sat(x: float, k: float) -> float:
    """Saturating 0..1 transform: ~0.63 at x=k, ->1 as x grows."""
    return 1.0 - math.exp(-max(x, 0.0) / k)


def semantic_component(cosine: float) -> float:
    return max(0.0, min(1.0, (cosine - C.SEM_LO) / (C.SEM_HI - C.SEM_LO)))


def role_fit_component(f: Dict[str, Any]) -> float:
    ev = _sat(f["evidence_score"], 8.0)
    fam = f["role_family"]
    if fam == "ai_core":
        return min(1.0, 0.80 + 0.20 * ev)
    if fam == "adjacent":
        # the "plain-language Tier-5" path: lifted entirely by real evidence
        return min(0.92, 0.30 + 0.62 * ev)
    if fam == "other":
        return min(0.80, 0.25 + 0.55 * ev)
    # nontech: not this role, no matter the skills list
    return min(0.18, 0.04 + 0.14 * ev)


def experience_component(yoe: float) -> float:
    # ideal 6-8, good 5-9, soft outside (JD: "a range, not a requirement")
    if 6.0 <= yoe <= 8.0:
        return 1.0
    if 5.0 <= yoe < 6.0:
        return 0.9 + (yoe - 5.0) * 0.1
    if 8.0 < yoe <= 9.0:
        return 1.0 - (yoe - 8.0) * 0.1
    if 4.0 <= yoe < 5.0:
        return 0.70 + (yoe - 4.0) * 0.2
    if 9.0 < yoe <= 12.0:
        return 0.90 - (yoe - 9.0) * 0.13
    if 3.0 <= yoe < 4.0:
        return 0.45 + (yoe - 3.0) * 0.25
    if yoe > 12.0:
        return max(0.25, 0.51 - (yoe - 12.0) * 0.03)
    return max(0.15, yoe / 3.0 * 0.45)  # < 3 yrs


def product_component(f: Dict[str, Any]) -> float:
    if f["all_consulting"]:
        return 0.0
    if not f["has_product_company"]:
        return 0.2
    if f["current_consulting"]:
        return 0.7   # JD: currently at services but prior product is fine
    return 1.0


def education_component(f: Dict[str, Any]) -> float:
    base = {"tier_1": 1.0, "tier_2": 0.82, "tier_3": 0.62,
            "tier_4": 0.5, "unknown": 0.48}.get(f["best_tier"], 0.48)
    if f["cs_field"]:
        base = min(1.0, base + 0.08)
    return base


def location_component(f: Dict[str, Any]) -> float:
    if f["in_preferred_city"]:
        return 1.0
    if f["in_target_city"]:
        return 0.92
    if f["is_india"] and f["willing_relocate"]:
        return 0.85
    if f["is_india"]:
        return 0.6
    if f["willing_relocate"]:
        return 0.4   # non-India, would relocate (still a visa problem)
    return 0.3


def skill_trust_component(f: Dict[str, Any]) -> float:
    return _sat(f["relevant_trust"], 4.0)


def career_evidence_component(f: Dict[str, Any]) -> float:
    return _sat(f["evidence_score"], 9.0)


def compute_gates(f: Dict[str, Any], honeypot: bool) -> Tuple[float, List[str]]:
    """Return (combined multiplicative penalty, list of gate codes that fired)."""
    fired: List[str] = []
    mult = 1.0
    if honeypot:
        return 0.0, ["honeypot"]
    if f["role_family"] == "nontech":
        mult *= C.GATE["nontech_keyword_stuffer"]; fired.append("nontech_keyword_stuffer")
    if f["all_consulting"]:
        mult *= C.GATE["consulting_entire_career"]; fired.append("consulting_entire_career")
    if f["research_hits"] >= 2 and not f["has_production"]:
        mult *= C.GATE["research_only_no_production"]; fired.append("research_only_no_production")
    if f["cv_hits"] >= 2 and f["nlp_hits"] == 0:
        mult *= C.GATE["cv_speech_robotics_only"]; fired.append("cv_speech_robotics_only")
    if f["framework_hits"] >= 1 and f["evidence_score"] < 6 and f["relevant_trust"] < 2:
        mult *= C.GATE["langchain_recent_only"]; fired.append("langchain_recent_only")
    if (f["recent_is_mgmt"] or f["recent_is_pure_arch"]) and not f["recent_code_signal"]:
        mult *= C.GATE["tech_lead_no_recent_code"]; fired.append("tech_lead_no_recent_code")
    if f["title_chaser"]:
        mult *= C.GATE["title_chaser"]; fired.append("title_chaser")
    if f.get("is_junior"):
        mult *= C.GATE["junior_for_senior_role"]; fired.append("junior_for_senior_role")
    if not f["is_india"]:
        mult *= C.GATE["non_india"]; fired.append("non_india")
    return mult, fired


def score_candidate(f: Dict[str, Any], cosine: float, honeypot: bool,
                    weights: Dict[str, float] = None,
                    use_behavioral: bool = True,
                    use_gates: bool = True) -> Dict[str, Any]:
    w = weights or C.WEIGHTS
    comp = {
        "semantic": semantic_component(cosine),
        "role_fit": role_fit_component(f),
        "career_evidence": career_evidence_component(f),
        "skill_trust": skill_trust_component(f),
        "experience": experience_component(f["years_of_experience"]),
        "product_vs_services": product_component(f),
        "education": education_component(f),
        "location": location_component(f),
    }
    base = sum(w[k] * comp[k] for k in w)

    behav = behavioral.availability_multiplier(f["_signals"]) if use_behavioral else 1.0
    if use_gates:
        gate_mult, gates_fired = compute_gates(f, honeypot)
    else:
        gate_mult, gates_fired = (0.0 if honeypot else 1.0), (["honeypot"] if honeypot else [])

    score = base * behav * gate_mult
    return {
        "score": score, "base": base, "behavioral_mult": behav,
        "gate_mult": gate_mult, "gates_fired": gates_fired, "components": comp,
        "availability": behavioral.availability_score(f["_signals"]),
    }
