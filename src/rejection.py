"""
Rejection notes + personalized rejection-email drafts (product feature).

For the near-miss pool (strong candidates who didn't make the top 100), a
recruiter wants to send a courteous, *specific* rejection. This module turns
the same scoring evidence into:
  * an internal note (candid: why they were not shortlisted, with the data),
  * a candidate-facing email draft (constructive, professional, and crucially
    NOT exposing internal mechanics like gate names or "keyword stuffer").

Honeypots / impossible profiles are marked do-not-contact (they aren't real
people to email).
"""
from __future__ import annotations
from datetime import date, datetime
from typing import Dict, Any

REF = date(2026, 6, 17)

# internal category -> (candidate-facing reason phrase)
CANDIDATE_REASON = {
    "role_mismatch": "this founding role needs hands-on production AI/ML "
                     "experience building retrieval and ranking systems, which "
                     "wasn't the core focus of your recent background",
    "location_visa": "this is an India-based role and we're not able to support "
                     "work-visa sponsorship for it at this time",
    "consulting_only": "we were looking for candidates with product-company "
                       "experience shipping ML systems to end users",
    "research_only": "this role is heavily production-focused, and we prioritised "
                     "candidates with more hands-on deployment experience",
    "cv_speech": "this role centres on NLP / information-retrieval, and we moved "
                 "forward with candidates whose core expertise is in that area",
    "experience_gap": "for this specific role we focused on candidates within a "
                      "particular experience range",
    "availability": "based on current activity we were unable to progress your "
                    "application within our timeline",
    "below_bar": "we were genuinely impressed, but for this founding AI role we "
                 "advanced candidates whose experience maps more directly to "
                 "production retrieval, ranking and recommendation systems",
}


def _days_since(s) -> int:
    try:
        d = datetime.strptime(s[:10], "%Y-%m-%d").date()
        return (REF - d).days
    except Exception:
        return -1


def classify(f: Dict[str, Any], r: Dict[str, Any], honeypot: bool) -> str:
    if honeypot:
        return "flagged_profile"
    gf = r["gates_fired"]
    if "nontech_keyword_stuffer" in gf:
        return "role_mismatch"
    if "non_india" in gf:
        return "location_visa"
    if "consulting_entire_career" in gf:
        return "consulting_only"
    if "research_only_no_production" in gf:
        return "research_only"
    if "cv_speech_robotics_only" in gf:
        return "cv_speech"
    if f["years_of_experience"] < 4 or f["years_of_experience"] > 11:
        return "experience_gap"
    if r["availability"] < 0.35:
        return "availability"
    return "below_bar"


def generate(c: Dict[str, Any], f: Dict[str, Any], r: Dict[str, Any],
             rank: int, honeypot: bool) -> Dict[str, Any]:
    cat = classify(f, r, honeypot)
    name = f["name"] or "Candidate"
    first = name.split()[0] if name else "there"
    title = f["current_title"]

    # internal note (candid)
    bits = [f"score={r['score']:.3f}", f"role_family={f['role_family']}",
            f"yoe={f['years_of_experience']:.1f}", f"avail={r['availability']:.2f}"]
    if r["gates_fired"]:
        bits.append("gates=" + ",".join(r["gates_fired"]))
    da = _days_since(c.get("redrob_signals", {}).get("last_active_date"))
    if da >= 0:
        bits.append(f"last_active={da}d")
    internal = f"[{cat}] " + "; ".join(bits)

    if honeypot:
        return {
            "candidate_id": f["candidate_id"], "name": name, "current_title": title,
            "rank": rank, "category": cat, "contact": "do_not_contact",
            "internal_note": internal + " | impossible/inconsistent profile",
            "email_subject": "", "email_body": "",
        }

    reason = CANDIDATE_REASON.get(cat, CANDIDATE_REASON["below_bar"])
    subject = "Update on your application — Senior AI Engineer, Redrob AI"
    body = (
        f"Hi {first},\n\n"
        f"Thank you for your interest in the Senior AI Engineer (Founding Team) "
        f"role at Redrob AI, and for the time you put into your profile.\n\n"
        f"After careful review, we won't be moving forward with your application "
        f"at this stage. To be transparent: {reason}.\n\n"
        f"This is not a reflection of your abilities as a {title} — we'd encourage "
        f"you to keep your Redrob profile active, as other roles that fit your "
        f"strengths come up regularly and we'd be glad to reconnect.\n\n"
        f"Wishing you the very best,\nThe Redrob AI Talent Team"
    )
    return {
        "candidate_id": f["candidate_id"], "name": name, "current_title": title,
        "rank": rank, "category": cat, "contact": "ok_to_contact",
        "internal_note": internal, "email_subject": subject, "email_body": body,
    }
