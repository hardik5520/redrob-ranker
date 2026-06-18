"""
Behavioral availability multiplier.

The JD is explicit: "a perfect-on-paper candidate who hasn't logged in for 6
months and has a 5% recruiter response rate is, for hiring purposes, not
actually available. Down-weight them appropriately."

So behavioral signals act as a *multiplier* on the fit score, not as additive
fit. A fully engaged candidate keeps ~1.0; a stale, unresponsive one is pulled
down toward BEHAVIORAL_FLOOR. This is also how "behavioral twins" (identical
profiles, different engagement) get separated.
"""
from __future__ import annotations
from datetime import date, datetime
from typing import Dict, Any

import config as C

REF = datetime.strptime(C.REFERENCE_DATE, "%Y-%m-%d").date()


def _d(s):
    if not s or len(s) < 7:
        return None
    try:
        return date(int(s[0:4]), int(s[5:7]), int(s[8:10]) if len(s) >= 10 else 1)
    except Exception:
        return None


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def availability_score(sig: Dict[str, Any]) -> float:
    """Return availability in [0,1]."""
    # recency of last activity
    la = _d(sig.get("last_active_date"))
    if la:
        days = (REF - la).days
        recency = _clip01(1.0 - (days - 30) / 335.0) if days > 30 else 1.0
    else:
        recency = 0.3

    response = _clip01(float(sig.get("recruiter_response_rate", 0) or 0))
    interview = _clip01(float(sig.get("interview_completion_rate", 0) or 0))
    open_w = 1.0 if sig.get("open_to_work_flag") else 0.25

    notice = sig.get("notice_period_days", 60)
    notice = 90 if notice is None else notice
    notice_s = 1.0 if notice <= 30 else _clip01(1.0 - (notice - 30) / 90.0)

    rt = float(sig.get("avg_response_time_hours", 72) or 72)
    rt_s = _clip01(1.0 - min(rt, 168.0) / 168.0)

    oar = sig.get("offer_acceptance_rate", -1)
    offer_s = 0.5 if (oar is None or oar < 0) else _clip01(float(oar))

    completeness = _clip01(float(sig.get("profile_completeness_score", 50) or 50) / 100.0)

    verified = (int(bool(sig.get("verified_email"))) +
                int(bool(sig.get("verified_phone"))) +
                int(bool(sig.get("linkedin_connected")))) / 3.0

    saved = min(sig.get("saved_by_recruiters_30d", 0) or 0, 10) / 10.0
    apps = min(sig.get("applications_submitted_30d", 0) or 0, 10) / 10.0
    market = 0.6 * saved + 0.4 * apps

    avail = (
        0.22 * response +
        0.20 * recency +
        0.12 * interview +
        0.10 * open_w +
        0.10 * notice_s +
        0.08 * rt_s +
        0.05 * offer_s +
        0.05 * completeness +
        0.04 * verified +
        0.04 * market
    )
    return _clip01(avail)


def availability_multiplier(sig: Dict[str, Any]) -> float:
    a = availability_score(sig)
    return C.BEHAVIORAL_FLOOR + (C.BEHAVIORAL_CEIL - C.BEHAVIORAL_FLOOR) * a
