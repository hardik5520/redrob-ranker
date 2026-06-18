# Redrob Ranker — Intelligent Candidate Discovery & Ranking

Ranks the 100,000-candidate pool against the **Senior AI Engineer (Founding Team)**
job description the way a careful recruiter would: by reading what each candidate
actually *did*, separating genuine fit from keyword stuffing, weighing whether the
person is realistically *available*, and refusing to be fooled by the dataset's
planted traps.

The ranking step runs **CPU-only, offline, in well under 5 minutes** — no GPU, no
hosted LLM, no network — exactly per the submission spec's compute constraints.

---

## TL;DR architecture

```
PRE-COMPUTE (offline, one-time, network OK)        RANK (graded step: CPU, offline, <5 min)
  build_artifacts.py                                  rank.py
   • model2vec static embeddings (numpy, no torch)     • load embeddings + JD vector (numpy)
   • embed 100k profiles + the distilled JD (~70s)     • brute-force cosine (no FAISS needed)
   • save float16 vectors  ───────────────────────►    • multi-factor scorer + JD-derived gates
                                                        • honeypot consistency filter
                                                        • top-100 + fact-grounded reasoning
                                                        • rejection notes for the near-miss pool
```

The only heavy dependency (the embedding model) lives in the **pre-compute** phase.
The graded `rank.py` needs only `numpy` + `pandas`.

## Why this design

The challenge is adversarial by construction. The organizers' own
`sample_submission.csv` ranks HR Managers and Graphic Designers at the top because
they have "8–9 AI core skills" — and label it *not* a good ranking. So we built
directly against the four traps:

| Trap | Our defense |
|---|---|
| **Keyword stuffer** (e.g. Marketing Manager with every AI skill) | Title is the decisive signal: `role_fit` + a hard `nontech` gate. Skills are trusted only when corroborated by endorsements + months-used + assessment scores. |
| **Plain-language Tier-5** (built a rec system, never says "RAG") | Semantic embeddings + concept-level `career_evidence` over job *descriptions* (weighted far above the gameable skills array). |
| **Behavioral twin** (identical on paper, different engagement) | An availability **multiplier** from the 23 redrob signals (recency, response rate, open-to-work, notice). |
| **Honeypot** (~80 impossible profiles) | Deterministic consistency checks (`src/honeypot.py`) force them out — keeps us under the >10% DQ threshold. |

The JD's explicit *"things we do NOT want"* list is encoded as multiplicative
**gates** in `src/scoring.py`: consulting-only careers, CV/speech/robotics-only,
research-only-no-production, recent-LangChain-only, tech-lead-no-recent-code,
title-chasers, and non-India (visa) candidates.

## Repository layout

```
config.py              # all weights, gates, paths, the embedding model name
build_artifacts.py     # PRE-COMPUTE: embed candidates + JD -> artifacts/
rank.py                # GRADED STEP: candidates.jsonl -> submission.csv (+ rejections)
src/
  io_utils.py          # streaming JSONL / docx reader
  lexicons.py          # JD intent encoded: role families, concept lexicon, firms, cities
  features.py          # per-candidate interpretable features
  honeypot.py          # impossible-profile consistency detector
  behavioral.py        # availability multiplier from the 23 signals
  scoring.py           # component scores + assembly + gates
  jd.py                # distilled JD query for embedding
  reasoning.py         # deterministic, fact-grounded, varied reasoning (Stage-4)
  rejection.py         # rejection notes + personalized email drafts
eval/
  metrics.py           # NDCG@k, MAP, P@k, composite (matches the spec's formula)
  evaluate.py          # score a submission vs gold + honeypot/composition audit
  ablation.py          # one-pass ablation across scorer variants
  gold_set.json        # hand-labeled relevance tiers (0–5) for validation
app.py                 # Streamlit dashboard / sandbox (browse shortlist, emails, live ranker)
make_pdf_deck.py       # regenerates the approach deck (REDROB_DECK.pdf)
artifacts/             # committed: candidate_embeddings.npy (fp16), jd_embedding.npy, ids
```

## Reproduce

```bash
# 0. install (Python 3.11 or 3.12 for the precompute libs)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                       # runtime: numpy, pandas, streamlit

# 1. PRE-COMPUTE embeddings (one-time; only if rebuilding artifacts/)
pip install -r requirements-precompute.txt            # model2vec (precompute only)
python build_artifacts.py --candidates ./candidates.jsonl

# 2. RANK — the single graded command (CPU only, offline, < 5 min)
python rank.py --candidates ./candidates.jsonl --out ./outputs/submission.csv

# 3. validate format with the organizers' validator
python validate_submission.py outputs/submission.csv

# 4. (optional) evaluate vs the gold set + ablations
python -m eval.evaluate --submission outputs/submission.csv
python -m eval.ablation
```

If `artifacts/` is present (committed), step 1 can be skipped — `rank.py` runs
straight from the saved vectors with no model and no network.

## Dashboard / sandbox (`app.py`)

A Streamlit app for browsing and demoing the system (also satisfies the
submission spec's sandbox requirement, Section 10.5 — it accepts a small
candidate sample and runs the ranker end-to-end on CPU).

```bash
pip install -r requirements.txt   # includes streamlit
streamlit run app.py              # opens http://localhost:8501
```

Three tabs:
- **Shortlist** — browse the produced top-100 (`outputs/submission.csv`) with scores + reasoning; download button. (Name/title are looked up from the data for readability; the downloaded CSV keeps the official `candidate_id,rank,score,reasoning` format — no names.)
- **Rejection emails** — pick any near-miss candidate and see the rendered draft email (subject + body), the recruiter-only internal note, and the reason category.
- **Live ranker** — upload your own candidates (or use the bundled sample) and watch the same pipeline rank them in real time.

### Using the Live ranker

It accepts a **JSONL** (one candidate JSON per line) or a **JSON array**, up to 100 candidates, matching `candidate_schema.json`. For each candidate it shows: rank, score, current title, years, country, honeypot flag, which **gates** fired, and the generated **reasoning**.

1. Open the **⚙️ Live ranker** tab.
2. Either tick **"Use bundled sample_candidates.json"** (the 50 provided sample profiles), or uncheck it and **upload a file**.
3. A ready-made test file is included — **`test_candidates.jsonl`** (3 contrasting candidates). Expected result: the Recommendation Systems Engineer ranks #1, the Data Engineer in the middle, and the Business Analyst at the bottom with `nontech_keyword_stuffer` in its gates.

> Semantic similarity is used when a candidate's `candidate_id` is in the precomputed `artifacts/` (true for the provided pool). For brand-new IDs not in the artifacts, the scorer still runs but without the embedding term.

For a hosted sandbox link (HuggingFace Spaces / Streamlit Community Cloud), deploy this same `app.py` with `requirements.txt` (which includes `streamlit`) and commit the `artifacts/` so semantic scoring works.

## Outputs

- `outputs/submission.csv` — the top-100 ranking in the required
  `candidate_id,rank,score,reasoning` format (scores non-increasing; ties broken
  by candidate_id ascending, per the validator).
- `outputs/rejections.csv` — **bonus product feature** (see below).

All text columns are written as plain ASCII so they render correctly in any
spreadsheet (no UTF-8 mojibake).

## Rejection notes (`outputs/rejections.csv`)

A real recruiter doesn't just need the shortlist — they need to *close the loop*
with everyone else. So alongside the top-100, we generate rejection notes for the
**near-miss pool** (the next 400 candidates by score — the strong-but-not-top
applicants a recruiter actually triages). Honeypots / impossible profiles are
flagged `do_not_contact` and never get an email.

Columns:

| Column | What it is |
|---|---|
| `candidate_id`, `name`, `current_title` | who the candidate is |
| `near_miss_rank` | their position just below the top-100 |
| `category` | structured reason code: `below_bar`, `experience_gap`, `role_mismatch`, `location_visa`, `consulting_only`, `research_only`, `cv_speech`, `availability`, `flagged_profile` |
| `contact` | `ok_to_contact` or `do_not_contact` |
| `internal_note` | candid, recruiter-only note with the actual data (score, role family, years, availability, which gates fired, days since last active) |
| `email_subject` | ready subject line |
| `email_body` | a complete, courteous draft email (it spans several paragraphs — in Excel the cell only previews the first line, but the full text is there) |

**Recommended way to actually send these:** the `email_body` is a safe deterministic
*draft*. For genuinely personalized rejection emails, feed each row to an LLM at
**send-time** (Claude / GPT) — pass the `category`, `near_miss_rank`, and the facts
in `internal_note` (plus anything from the candidate's profile) and ask it to write
a warm, specific message. This is perfectly fine: send-time is **not** the offline
ranking step, so the no-LLM/no-network compute constraint does not apply there. The
ranker itself stays LLM-free; personalization happens downstream when a recruiter
clicks "send".

## Notes on compute compliance

- `rank.py` makes **zero network calls** and uses **no GPU**, and needs only
  numpy + pandas. Full 100k ranking runs in ~90s on CPU.
- Embeddings are precomputed and committed (float16, ~98 MB). The embedding
  model (model2vec static embeddings by default; bge-small via fastembed/ONNX
  optional) is only used by `build_artifacts.py`, the documented pre-compute step.
- Measured on a hand-labeled gold set: composite 0.992; ablation shows the
  disqualifier gates are the decisive lever (P@10 1.0→0.6 without them).
