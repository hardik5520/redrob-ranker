"""
Honeypot / impossible-profile detector.

The challenge seeds ~80 honeypots with "subtly impossible" profiles (e.g. 8
years of experience at a company founded 3 years ago; expert in 10 skills with
0 months of use). They are forced to relevance tier 0 in the ground truth, and
a top-100 honeypot rate > 10% is an automatic disqualification.

We detect them with deterministic internal-consistency checks rather than
special-casing IDs. Two buckets:
  HARD  — a single physically-impossible fact => honeypot.
  SOFT  — individually weak, but >= 2 together => honeypot.

The goal is high precision on the *high-scoring* slice (where a false flag
would cost us a real candidate), so HARD checks only fire on genuine
impossibilities, and SOFT checks require corroboration.
"""
from __future__ import annotations
from datetime import date, datetime
from typing import Dict, Any, List, Tuple

REFERENCE = date(2026, 6, 17)


def _d(s):
    # manual parse — ~10x faster than strptime, called millions of times
    if not s or len(s) < 7:
        return None
    try:
        y = int(s[0:4]); m = int(s[5:7])
        d = int(s[8:10]) if len(s) >= 10 else 1
        return date(y, m, d)
    except Exception:
        return None


def _months_between(a: date, b: date) -> int:
    return (b.year - a.year) * 12 + (b.month - a.month)


def detect(c: Dict[str, Any]) -> Dict[str, Any]:
    hard: List[str] = []
    soft: List[str] = []

    p = c.get("profile", {})
    sig = c.get("redrob_signals", {})
    career = c.get("career_history", []) or []
    edu = c.get("education", []) or []
    skills = c.get("skills", []) or []

    # ---- HARD: date direction errors in jobs ----
    job_spans = []
    for j in career:
        sd, ed = _d(j.get("start_date")), _d(j.get("end_date"))
        if sd and ed and ed < sd:
            hard.append("job end_date precedes start_date")
        # duration vs actual date span
        span_end = ed or REFERENCE
        if sd:
            span = _months_between(sd, span_end)
            job_spans.append((sd, span_end))
            dur = j.get("duration_months", 0) or 0
            if dur > span + 9:           # claims far more tenure than dates allow
                hard.append(f"job duration_months ({dur}) exceeds date span ({span}) at {j.get('company','?')}")
        if sd and sd > REFERENCE:
            hard.append("job start_date in the future")

    # ---- HARD: experience exceeds entire career span ----
    starts = [s for (s, _) in job_spans]
    yoe = float(p.get("years_of_experience", 0) or 0)
    if starts:
        career_span_years = _months_between(min(starts), REFERENCE) / 12.0
        if yoe > career_span_years + 4.0:
            hard.append(f"years_of_experience ({yoe:.1f}) exceeds career span ({career_span_years:.1f}y)")

    # ---- HARD: education year direction ----
    for e in edu:
        sy, ey = e.get("start_year"), e.get("end_year")
        if isinstance(sy, int) and isinstance(ey, int) and ey < sy:
            hard.append("education end_year precedes start_year")

    # ---- HARD: signal timeline impossibilities ----
    su, la = _d(sig.get("signup_date")), _d(sig.get("last_active_date"))
    if su and la and la < su:
        hard.append("last_active_date precedes signup_date")
    if su and su > REFERENCE:
        hard.append("signup_date in the future")
    if la and la > REFERENCE:
        hard.append("last_active_date in the future")

    # ---- expert/advanced skills with zero months used ----
    assess = sig.get("skill_assessment_scores", {}) or {}
    expert_zero = 0
    expert_zero_high_assess = 0
    durs = []
    for s in skills:
        prof = s.get("proficiency", "")
        dur = s.get("duration_months", 0) or 0
        durs.append(dur)
        if prof in ("expert", "advanced") and dur == 0:
            expert_zero += 1
            a = assess.get(s.get("name"))
            if a is not None and a >= 75:
                expert_zero_high_assess += 1
    # HARD: many expert skills with no usage at all ("expert in 10 skills, 0 yrs")
    if expert_zero >= 4:
        hard.append(f"{expert_zero} expert/advanced skills with 0 months of use")
    # SOFT components
    if 1 <= expert_zero <= 3:
        soft.append(f"{expert_zero} expert/advanced skill(s) with 0 months of use")
    if expert_zero_high_assess >= 1:
        soft.append("high assessment score on a skill with 0 months of use")

    # ---- SOFT: total skill usage wildly exceeds experience ----
    if durs and yoe > 0:
        if sum(durs) > yoe * 12 * 4.0 and len(durs) >= 5:
            soft.append("summed skill usage far exceeds total experience")

    # ---- SOFT: is_current flag inconsistent with end_date ----
    for j in career:
        if j.get("is_current") and j.get("end_date"):
            soft.append("is_current=true but end_date is set")
            break

    is_hp = bool(hard) or (len(soft) >= 2)
    reasons = hard + (soft if (len(soft) >= 2 or hard) else [])
    return {"is_honeypot": is_hp, "hard": hard, "soft": soft, "reasons": reasons}
