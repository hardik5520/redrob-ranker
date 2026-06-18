"""
Central configuration for the Redrob ranker.

Everything that a reviewer might want to tweak lives here: scoring weights,
the embedding model name, the behavioral multiplier band, and file paths.
Keeping it in one place makes the methodology auditable and the ablations
in eval/evaluate.py trivial to run.
"""
from __future__ import annotations
import os

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(ROOT, "artifacts")
OUTPUTS_DIR = os.path.join(ROOT, "outputs")
EMB_PATH = os.path.join(ARTIFACTS_DIR, "candidate_embeddings.npy")
EMB_IDS_PATH = os.path.join(ARTIFACTS_DIR, "candidate_ids.npy")
JD_EMB_PATH = os.path.join(ARTIFACTS_DIR, "jd_embedding.npy")
JD_TEXT_PATH = os.path.join(ARTIFACTS_DIR, "jd_query.txt")

# --------------------------------------------------------------------------
# Embedding model (precompute only; never loaded at rank time)
# --------------------------------------------------------------------------
# Backend "model2vec" = distilled STATIC embeddings (pure numpy, no torch, very
# fast on CPU) — chosen for practical precompute speed on a CPU-only box.
# Backend "bge" = BAAI/bge-small-en-v1.5 via fastembed (higher quality, much
# slower on CPU). Both produce L2-normalized vectors consumed identically by
# rank.py, so the rest of the pipeline is backend-agnostic.
EMB_BACKEND = "model2vec"
EMB_MODEL_M2V = "minishlab/potion-retrieval-32M"
EMB_MODEL_BGE = "BAAI/bge-small-en-v1.5"
EMB_DIM = 512  # potion-retrieval-32M = 512; bge-small = 384

# semantic_component rescales raw cosine into [0,1] via (cos - LO) / (HI - LO).
# Static embeddings produce lower cosines, so the band is tuned per backend.
SEM_LO = 0.10
SEM_HI = 0.55

# --------------------------------------------------------------------------
# Top-level score assembly weights (the "base" fit, before behavioral &
# penalties). Must sum to 1.0. Tuned against eval/gold_set.json.
# --------------------------------------------------------------------------
WEIGHTS = {
    "semantic": 0.22,        # cosine(JD, profile) — catches no-buzzword fits
    "role_fit": 0.20,        # is this genuinely an AI/ML/IR engineer?
    "career_evidence": 0.22, # shipped retrieval/ranking/rec systems (descriptions)
    "skill_trust": 0.10,     # corroborated relevant skills, not keyword count
    "experience": 0.10,      # soft 5-9yr band, ideal 6-8
    "product_vs_services": 0.08,  # product-company applied-ML weighting
    "education": 0.03,
    "location": 0.05,
}

# --------------------------------------------------------------------------
# Behavioral availability multiplier band.
# A perfect-on-paper but unavailable candidate (stale + low response) is
# multiplied down to BEHAVIORAL_FLOOR; a fully engaged one keeps ~1.0.
# --------------------------------------------------------------------------
BEHAVIORAL_FLOOR = 0.45
BEHAVIORAL_CEIL = 1.05

# Reference "today" for recency math. The dataset's latest activity is mid-2026;
# we use the challenge's stated current date.
REFERENCE_DATE = "2026-06-17"

# --------------------------------------------------------------------------
# Gate / penalty multipliers (applied multiplicatively to the base score).
# 0.0 = hard removal from contention; <1.0 = graduated penalty.
# --------------------------------------------------------------------------
GATE = {
    "honeypot": 0.0,                 # impossible profile -> forced out
    "nontech_keyword_stuffer": 0.05, # e.g. Marketing Manager w/ stuffed AI skills
    "consulting_entire_career": 0.12,
    "research_only_no_production": 0.35,
    "cv_speech_robotics_only": 0.40,
    "langchain_recent_only": 0.55,
    "tech_lead_no_recent_code": 0.65,
    "title_chaser": 0.70,
    "non_india": 0.45,               # visa: "case-by-case, no sponsorship"
    "junior_for_senior_role": 0.82,  # junior/intern title vs a Senior opening
}

# Retrieval shortlist size for the rerank stage (rank.py scores everyone,
# but this controls how many we keep detailed evidence for / report).
SHORTLIST_SIZE = 3000

# How many near-miss candidates to write rejection notes for (product feature).
REJECTION_POOL_SIZE = 400

TOP_K = 100
