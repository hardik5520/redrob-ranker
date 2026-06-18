"""
Job-description understanding.

The raw JD is mostly culture narrative ("the vibe check", "let's be honest...").
Embedding all of that dilutes the signal. Instead we distill the JD into a
focused query that captures what the role actually *needs* — the must-haves and
the "ideal candidate" profile — and embed that. This is the query side of the
semantic match.

The distilled query below is a faithful compression of job_description.docx
(Senior AI Engineer, founding team). It is intentionally written in the plain
language a strong candidate might use, so it sits near genuine fits (including
those who never type "RAG" or "Pinecone") in embedding space.
"""
from __future__ import annotations

DISTILLED_QUERY = (
    "Senior AI engineer who has built and shipped production retrieval, search, "
    "ranking, and recommendation systems for real users at meaningful scale. "
    "Hands-on with embeddings-based semantic retrieval (sentence-transformers, "
    "BGE, E5, OpenAI embeddings) and vector or hybrid search infrastructure "
    "(FAISS, Pinecone, Weaviate, Qdrant, Milvus, Elasticsearch, OpenSearch, BM25). "
    "Strong Python engineer who designs rigorous evaluation for ranking systems "
    "using NDCG, MRR, MAP, A/B testing and offline-to-online correlation. "
    "Applied machine learning experience at product companies, not pure research "
    "or pure consulting. Has shipped at least one end-to-end ranking, search, or "
    "recommendation system. Comfortable with LLM fine-tuning (LoRA, QLoRA, PEFT) "
    "and learning-to-rank models. About 5 to 9 years of experience, with several "
    "years of applied ML at product companies. Based in or willing to relocate to "
    "Pune or Noida, India. Writes production code and ships fast."
)


def jd_query_text() -> str:
    return DISTILLED_QUERY
