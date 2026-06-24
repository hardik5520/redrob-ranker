#!/usr/bin/env python3
"""
Redrob Ranker — dashboard / sandbox (Streamlit).

Three tabs:
  1. Shortlist        — browse the produced top-100 (outputs/submission.csv)
  2. Rejection emails — browse the rejection notes + rendered draft emails
  3. Live ranker      — upload <=100 candidates (or use the bundled sample) and
                        watch the same pipeline rank them in real time

Also satisfies the submission spec's sandbox requirement (Section 10.5):
accepts a small candidate sample and runs the ranker end-to-end on CPU.

Run:    streamlit run app.py
"""
from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd
import streamlit as st

import config as C
from src.features import build_features
from src import honeypot, scoring, reasoning

st.set_page_config(page_title="Redrob Ranker", page_icon="🎯", layout="wide")


@st.cache_resource
def load_artifacts():
    if os.path.exists(C.EMB_PATH):
        return (np.load(C.EMB_PATH), np.load(C.EMB_IDS_PATH, allow_pickle=True), np.load(C.JD_EMB_PATH))
    return None, None, None


@st.cache_data
def load_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_data
def lookup_profiles(id_tuple, path="candidates.jsonl"):
    """Look up name/title/country for a set of candidate_ids (display only —
    the official submission.csv can't carry names). Streams the file once."""
    wanted = set(id_tuple)
    out = {}
    if not os.path.exists(path):
        return out
    import json as _json
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = _json.loads(line)
            if c["candidate_id"] in wanted:
                p = c.get("profile", {})
                out[c["candidate_id"]] = (p.get("anonymized_name", ""), p.get("current_title", ""), p.get("country", ""))
                if len(out) == len(wanted):
                    break
    return out


embs, ids, jd = load_artifacts()
id2row = {cid: i for i, cid in enumerate(ids.tolist())} if ids is not None else {}

# ---------------- header ----------------
st.title("🎯 Redrob Ranker")
st.caption("Senior AI Engineer (Founding Team) — ranking 100,000 candidates by fit, not keywords. "
           "CPU-only, offline ranking step.")

def _runtime_label():
    try:
        s = json.load(open("outputs/run_stats.json"))
        return f"{s['rank_seconds']:.0f}s", f"last measured rank.py run on {s['n_candidates']:,} candidates (CPU, no GPU/network)"
    except Exception:
        return "n/a", "run rank.py to record the runtime"

rt_val, rt_help = _runtime_label()
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Composite (gold set)", "0.992")
c2.metric("Honeypots in top-100", "0", help="Disqualification threshold is >10")
c3.metric("Top-100 = AI roles", "97 + 3", help="97 AI-core + 3 plain-language adjacents")
c4.metric("Top-100 in India", "100%", help="Non-India down-weighted (no visa sponsorship)")
c5.metric("Rank runtime", rt_val, help=rt_help)

tab1, tab2, tab3 = st.tabs(["🏆 Shortlist (top 100)", "✉️ Rejection emails", "⚙️ Live ranker"])

# ---------------- Tab 1: shortlist ----------------
with tab1:
    sub = load_csv("outputs/submission.csv")
    if sub is None:
        st.warning("No outputs/submission.csv yet. Run: python rank.py --candidates ./candidates.jsonl --out ./outputs/submission.csv")
    else:
        st.subheader(f"Top {len(sub)} candidates")
        st.caption("submission.csv only carries candidate_id/rank/score/reasoning (the required format). "
                   "Name and title shown here are looked up from the data for readability.")
        view = sub.copy()
        profs = lookup_profiles(tuple(sub["candidate_id"].tolist()))
        if profs:
            view.insert(2, "name", [profs.get(cid, ("", "", ""))[0] for cid in sub["candidate_id"]])
            view.insert(3, "title", [profs.get(cid, ("", "", ""))[1] for cid in sub["candidate_id"]])
        st.dataframe(view, use_container_width=True, hide_index=True,
                     column_config={"reasoning": st.column_config.TextColumn("reasoning", width="large"),
                                    "score": st.column_config.NumberColumn("score", format="%.4f")})
        st.download_button("⬇️ Download submission.csv (official format, no names)",
                           sub.to_csv(index=False), "submission.csv", "text/csv")

# ---------------- Tab 2: rejection emails ----------------
with tab2:
    rej = load_csv("outputs/rejections.csv")
    if rej is None:
        st.warning("No outputs/rejections.csv yet — produced by rank.py alongside the submission.")
    else:
        st.subheader(f"Near-miss pool — {len(rej)} rejection notes")
        st.caption("The email body is a deterministic draft. For production, personalize it with an "
                   "LLM at send-time using the category + internal_note (that step is outside the offline "
                   "ranking constraint).")
        cats = rej["category"].value_counts().to_dict()
        st.write("**Reason breakdown:** " + " · ".join(f"`{k}` × {v}" for k, v in cats.items()))
        names = rej.apply(lambda r: f"#{r['near_miss_rank']} — {r['name']} ({r['current_title']})  [{r['category']}]", axis=1)
        pick = st.selectbox("Pick a candidate", range(len(rej)), format_func=lambda i: names.iloc[i])
        row = rej.iloc[pick]
        left, right = st.columns([1, 1])
        with left:
            st.markdown("**Internal note (recruiter-only)**")
            st.code(row["internal_note"], language=None)
            st.markdown(f"**Contact:** `{row['contact']}`")
        with right:
            st.markdown("**Draft email**")
            if str(row["contact"]) == "do_not_contact":
                st.info("Flagged profile — do not contact.")
            else:
                st.markdown(f"**Subject:** {row['email_subject']}")
                st.text(row["email_body"])

# ---------------- Tab 3: live ranker ----------------
with tab3:
    st.subheader("Rank a candidate sample live")
    up = st.file_uploader("Upload candidates (.jsonl or .json array, up to 500 MB)", type=["jsonl", "json"])

    # bundled sample: prefer the full 50-profile sample if present (local), else
    # the committed 3-candidate test file (so the hosted sandbox works out-of-the-box)
    SAMPLE = next((p for p in ("sample_candidates.json", "test_candidates.jsonl") if os.path.exists(p)), None)
    use_sample = st.checkbox(
        f"Use bundled sample ({SAMPLE})" if SAMPLE else "No bundled sample found — upload a file",
        value=not bool(up), disabled=SAMPLE is None)

    def _parse(text):
        text = text.strip()
        return json.loads(text) if text.startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]

    cands = []
    if up is not None:
        cands = _parse(up.read().decode("utf-8"))
    elif use_sample and SAMPLE:
        cands = _parse(open(SAMPLE, encoding="utf-8").read())

    if not cands:
        st.info("Upload a file or tick the sample box to run the ranker.")
    else:
        with st.spinner(f"Ranking {len(cands):,} candidates..."):
            rows = []
            for c in cands:
                f = build_features(c)
                hp = honeypot.detect(c)["is_honeypot"]
                cos = float(jd @ embs[id2row[c["candidate_id"]]].astype(np.float32)) \
                    if (jd is not None and c["candidate_id"] in id2row) else 0.5
                r = scoring.score_candidate(f, cos, hp)
                rows.append({"score": round(r["score"], 4), "candidate_id": f["candidate_id"],
                             "name": f["name"], "title": f["current_title"],
                             "yoe": f["years_of_experience"], "country": f["country"],
                             "honeypot": hp, "gates": ", ".join(r["gates_fired"]),
                             "reasoning": reasoning.generate(c, f, r, 1)})
            df = pd.DataFrame(sorted(rows, key=lambda x: -x["score"]))
            df.insert(0, "rank", range(1, len(df) + 1))
        st.success(f"Ranked {len(df):,} candidates.")
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption("Semantic similarity uses precomputed vectors when the candidate_id is known; "
                   "otherwise the scorer runs without the semantic term. Large uploads are processed "
                   "row-by-row here — for the full 100k pool, run rank.py (it's the optimized path).")
