#!/usr/bin/env python3
"""
PRE-COMPUTATION step (offline; network + time allowed).

Embeds all candidate profiles and the distilled JD with bge-small-en-v1.5 via
fastembed (ONNX runtime, CPU, no torch). Saves:
    artifacts/candidate_embeddings.npy   (N, 384) float32, L2-normalized
    artifacts/candidate_ids.npy          (N,)     str
    artifacts/jd_embedding.npy           (384,)   float32, L2-normalized
    artifacts/jd_query.txt               the distilled JD query (for the record)

These artifacts are committed so the graded ranking step (rank.py) never needs
a model, a GPU, or the network. Re-run this only if candidates.jsonl changes.

Usage:
    python build_artifacts.py --candidates ./candidates.jsonl
"""
from __future__ import annotations
import argparse
import os
import time
import numpy as np

import config as C
from src.io_utils import stream_candidates
from src.features import build_profile_doc
from src.jd import jd_query_text


def l2norm(a: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return a / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="./candidates.jsonl")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    os.makedirs(C.ARTIFACTS_DIR, exist_ok=True)

    print("Loading candidates and building profile docs...")
    t0 = time.time()
    ids, docs = [], []
    for c in stream_candidates(args.candidates):
        ids.append(c["candidate_id"])
        docs.append(build_profile_doc(c))
    print(f"  {len(ids):,} candidates in {time.time()-t0:.1f}s")

    q = jd_query_text()
    t0 = time.time()
    if C.EMB_BACKEND == "model2vec":
        from model2vec import StaticModel
        print(f"Loading static embedding model: {C.EMB_MODEL_M2V}")
        model = StaticModel.from_pretrained(C.EMB_MODEL_M2V)
        print("Embedding candidate profiles...")
        embs = np.asarray(model.encode(docs, show_progress_bar=True), dtype=np.float32)
        jd_vec = np.asarray(model.encode([q])[0], dtype=np.float32)
    else:
        from fastembed import TextEmbedding
        print(f"Loading embedding model: {C.EMB_MODEL_BGE}")
        model = TextEmbedding(model_name=C.EMB_MODEL_BGE)
        print("Embedding candidate profiles...")
        embs = np.zeros((len(docs), C.EMB_DIM), dtype=np.float32)
        for i, vec in enumerate(model.embed(docs, batch_size=args.batch_size)):
            embs[i] = vec
            if (i + 1) % 10000 == 0:
                print(f"  {i+1:,}/{len(docs):,}  ({time.time()-t0:.0f}s)")
        jd_vec = np.array(list(model.query_embed([q]))[0], dtype=np.float32)

    embs = l2norm(embs)
    jd_vec = l2norm(jd_vec.reshape(1, -1))[0]
    print(f"  embedded {len(docs):,} in {time.time()-t0:.0f}s")

    # store float16 so the artifact fits under GitHub's 100MB file limit
    # (cosine precision loss is negligible; rank.py upcasts on the dot product)
    np.save(C.EMB_PATH, embs.astype(np.float16))
    np.save(C.EMB_IDS_PATH, np.array(ids))
    np.save(C.JD_EMB_PATH, jd_vec)
    with open(C.JD_TEXT_PATH, "w") as f:
        f.write(q)
    print(f"Saved artifacts to {C.ARTIFACTS_DIR}/")
    print(f"  embeddings: {embs.shape}  jd: {jd_vec.shape}")


if __name__ == "__main__":
    main()
