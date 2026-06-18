# Redrob Ranker — Deck content (convert to PDF for submission)

> Draft slide content. Metrics tables get filled from `eval/` after the run.

---

## Slide 1 — Title
**Redrob Ranker**
Ranking candidates the way a great recruiter would — not by keywords, but by understanding fit.
Senior AI Engineer (Founding Team) · 100,000-candidate pool · CPU-only, offline, < 5 min.

## Slide 2 — The real problem
- Keyword filters miss the right people and surface the wrong ones.
- The organizers prove it: their own `sample_submission.csv` ranks **HR Managers & Graphic Designers** #1–#10 because they have "8–9 AI core skills."
- This challenge is **adversarial**: keyword stuffers, plain-language stars, behavioral twins, and ~80 honeypots.
- So we didn't build a search engine. We built **judgment**.

## Slide 3 — What the JD actually means
The JD hands us the grading rubric. We encoded it:
- **Must-haves:** production embeddings retrieval, vector/hybrid search, strong Python, ranking-eval (NDCG/MRR/MAP).
- **Ideal:** 6–8 yrs, applied ML at *product* companies, shipped a ranking/search/rec system, Pune/Noida.
- **Explicit rejects:** consulting-only, CV/speech/robotics-only, research-only, LangChain-recent-only, tech-lead-no-code, title-chasers, non-India (no visa sponsorship).

## Slide 4 — Architecture
Two phases. The graded one is tiny.
- **Pre-compute (offline):** bge-small-en-v1.5 via fastembed (ONNX, no torch) → embed 100k profiles + distilled JD → float16 vectors.
- **Rank (graded, CPU, offline, <5min):** cosine (numpy, no FAISS) → multi-factor scorer → gates → honeypot filter → top-100 + reasoning.
- Only `numpy`+`pandas` at rank time. Fully reproducible in an offline Docker box.

## Slide 5 — The scorer (explainable)
`score = (Σ wᵢ · componentᵢ) × availability × Π gates`
- Components: semantic, role-fit, **career-evidence**, skill-trust, experience, product-vs-services, education, location.
- **Title is decisive** (anti-stuffer). **Descriptions > skills array** (anti-stuffer). **Skills trusted only when corroborated** (endorsements + months + assessment).

## Slide 6 — Beating the four traps
| Trap | Defense | Result |
|---|---|---|
| Keyword stuffer | nontech gate + corroborated skill-trust | stuffers sink to bottom |
| Plain-language Tier-5 | embeddings + concept evidence on descriptions | no-buzzword builders surface |
| Behavioral twin | availability multiplier (23 signals) | twins separated |
| Honeypot (~80) | deterministic consistency checks | **0% in top-100** |

## Slide 7 — Honeypot detector
Catches "subtly impossible" profiles with hard + soft checks:
- experience > career span; job duration > date range; end before start; last-active before signup; expert in many skills with 0 months used.
- Forced out of contention → keeps us under the >10% DQ threshold.

## Slide 8 — Behavioral availability
"A perfect-on-paper candidate who hasn't logged in for 6 months isn't available." (JD)
- Multiplier in [0.45, 1.05] from response rate, recency, open-to-work, interview-completion, notice, verification.

## Slide 9 — Evaluation (we built the eval the JD asks for)
- Hand-labeled **gold set** (62 candidates, tiers 0–5) across all archetypes.
- Metrics on the model's ranking of the gold set:
  **NDCG@10 = 0.991 · NDCG@50 = 0.989 · MAP = 1.000 · P@10 = 1.000 · composite = 0.992**
- **Ablation (composite on gold):**
  | variant | NDCG@10 | MAP | P@10 | composite |
  |---|---|---|---|---|
  | **full** | 0.991 | 1.000 | 1.000 | **0.992** |
  | no_behavioral | 0.988 | 1.000 | 1.000 | 0.990 |
  | **no_gates** | 0.871 | 0.810 | 0.600 | **0.878** |
  | keyword_only (naive) | 0.870 | 0.812 | 0.600 | 0.877 |
- **Takeaway:** the disqualifier **gates are the decisive lever** — without them P@10 collapses 1.00→0.60 as keyword-stuffers flood the top. That's the whole challenge, quantified.

## Slide 10 — Reasoning & rejection notes
- **Reasoning:** deterministic, fact-grounded, varied, honest about gaps → passes Stage-4's 6 checks, no hallucination, fully reproducible.
- **Bonus product feature:** personalized **rejection-email drafts** + internal reason codes for the near-miss pool (honeypots flagged do-not-contact).

## Slide 11 — Results snapshot
- Top-100 composition: **97 AI-core + 3 plain-language adjacents; 0 honeypots; 100% India**.
- Top titles: Recommendation Systems Engineer (17), Applied ML Engineer (12), ML Engineer (10), Senior Data Scientist (9), AI Engineer (8), Search/NLP Engineer (14).
- Runtime: **~90s** for 100k on CPU (Pass-1 82s + Pass-2 6s). Memory: well under 16 GB.
- Precompute (one-time, offline): 100k embeddings in **68s** via model2vec static embeddings.

## Slide 12 — Why this wins the later stages
- **Stage 3:** reproduces offline in <5 min; 0% honeypots.
- **Stage 4:** real git history, eval harness, explainable code, non-templated reasoning.
- **Stage 5:** every score is defensible — no black box.
