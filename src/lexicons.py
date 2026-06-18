"""
Domain knowledge that encodes the JD's *intent* (not just its words).

This module is the heart of "understanding the role". Every list here is a
deliberate reading of the Senior AI Engineer JD:
  - what counts as genuine AI/ML/IR work,
  - what the must-haves actually mean (retrieval, vector DBs, eval),
  - which careers the JD explicitly rejects (consulting-only, CV/speech-only,
    research-only, framework-only),
  - where the role is located.

We weight *concepts*, not exact keywords, so a candidate who wrote "built a
system that recommends products to users" scores on retrieval/recsys even
though they never typed "RAG" or "Pinecone".
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Role families (matched against current_title + career titles)
# ---------------------------------------------------------------------------
# Core AI/ML/IR titles — the natural home of this role.
AI_CORE_TITLES = [
    "ai engineer", "ml engineer", "machine learning engineer", "machine learning",
    "applied scientist", "applied ml", "research engineer", "research scientist",
    "data scientist", "nlp engineer", "nlp scientist", "search engineer",
    "search relevance", "relevance engineer", "recommendation", "recommender",
    "ranking engineer", "personalization", "deep learning", "ai/ml", "genai",
    "generative ai", "llm engineer", "mlops engineer", "ml platform",
    "information retrieval", "ir engineer",
]

# Adjacent engineering titles — can be a strong fit *if* career evidence shows
# they built retrieval/ranking/rec systems (the "plain-language Tier-5" path).
ADJACENT_TITLES = [
    "software engineer", "backend engineer", "back-end engineer", "full stack",
    "fullstack", "data engineer", "analytics engineer", "platform engineer",
    "staff engineer", "principal engineer", "senior engineer", "sde",
    "data analyst", "bi engineer", "devops", "cloud engineer",
]

# Clearly-not-this-role titles. A profile led by one of these whose *skills*
# are stuffed with AI keywords is the canonical keyword-stuffer trap.
NONTECH_TITLES = [
    "hr manager", "human resources", "recruiter", "talent acquisition",
    "accountant", "accounting", "finance manager", "auditor",
    "marketing manager", "content writer", "copywriter", "seo specialist",
    "sales executive", "sales manager", "business development",
    "graphic designer", "ui designer", "ux designer", "visual designer",
    "civil engineer", "mechanical engineer", "electrical engineer",
    "operations manager", "customer support", "customer success",
    "project manager", "program manager", "scrum master", "business analyst",
    "product manager", "office manager", "administrative",
]

# Management / non-IC titles used to detect "moved away from code" risk.
MANAGEMENT_TITLES = [
    "engineering manager", "director", "vp ", "vice president", "head of",
    "cto", "chief", "architect", "tech lead", "technical lead", "team lead",
]

# ---------------------------------------------------------------------------
# Concept lexicon for career-evidence scoring.
# Weighted by how decisive the concept is for THIS JD's must-haves.
# Matched (substring, word-ish) against career_history descriptions + summary.
# ---------------------------------------------------------------------------
EVIDENCE_CONCEPTS = {
    # --- retrieval / embeddings (must-have #1) ---
    "embedding": 3.0, "embeddings": 3.0, "semantic search": 3.5, "vector search": 3.5,
    "retrieval": 3.0, "rag ": 2.5, "retrieval-augmented": 3.0, "sentence-transformer": 3.5,
    "sentence transformers": 3.5, "bge": 2.5, "e5 ": 1.5, "nearest neighbor": 2.5,
    "approximate nearest": 2.5, "ann ": 1.5, "dense retrieval": 3.5, "bi-encoder": 3.0,
    "cross-encoder": 3.0, "two-tower": 3.0, "vector database": 3.5, "vector db": 3.5,
    # --- vector DB / hybrid search infra (must-have #2) ---
    "pinecone": 3.0, "weaviate": 3.0, "qdrant": 3.0, "milvus": 3.0, "faiss": 3.0,
    "elasticsearch": 2.5, "opensearch": 2.5, "solr": 2.0, "bm25": 2.5,
    "hybrid search": 3.5, "inverted index": 2.0, "lucene": 2.0,
    # --- ranking / recsys / matching (the core product) ---
    "ranking": 3.0, "re-ranking": 3.0, "reranking": 3.0, "learning to rank": 3.5,
    "learning-to-rank": 3.5, " ltr ": 2.0, "recommendation system": 3.5,
    "recommender system": 3.5, "recommendation engine": 3.5, "recommendations": 2.5,
    "recommender": 3.0, "relevance": 2.5, "personalization": 3.0, "personalisation": 3.0,
    "matching": 1.5, "candidate generation": 3.0, "search relevance": 3.5,
    # --- evaluation frameworks (must-have #4) ---
    "ndcg": 3.5, "mrr": 3.0, "mean reciprocal": 3.0, "mean average precision": 3.0,
    "map@": 2.5, "a/b test": 2.5, "ab test": 2.0, "offline evaluation": 3.0,
    "offline metric": 2.5, "online metric": 2.5, "precision@": 2.5, "recall@": 2.5,
    "evaluation framework": 3.0, "click-through": 2.0, " ctr ": 1.5,
    # --- LLM / fine-tuning (nice-to-have) ---
    "fine-tune": 2.0, "fine-tuning": 2.0, "finetuning": 2.0, "lora": 2.0,
    "qlora": 2.0, "peft": 2.0, "llm": 1.5, "large language model": 1.5,
    "transformer": 1.5, "bert": 1.5, "distillation": 1.5,
    # --- production / scale (the JD's "shipped to real users") ---
    "production": 1.5, "deployed": 1.5, "real users": 2.0, "at scale": 1.5,
    "serving": 1.5, "low latency": 1.5, "inference": 1.0, "throughput": 1.0,
    "millions of": 1.5, "high-traffic": 1.5, "pipeline": 0.8,
    # --- learning-to-rank models (nice-to-have) ---
    "xgboost": 1.5, "lightgbm": 1.5, "gradient boosting": 1.2, "catboost": 1.2,
    # --- HR-tech / marketplace (nice-to-have) ---
    "marketplace": 1.5, "hr-tech": 2.0, "hrtech": 2.0, "recruiting platform": 2.0,
    "talent": 1.0, "two-sided": 1.5,
    # --- open-source / external validation (nice-to-have) ---
    "open-source": 1.0, "open source": 1.0, "published": 1.0, "paper": 0.8,
}

# Concepts that, when dominant *without* NLP/IR, indicate a CV/speech/robotics
# specialist (JD explicitly de-prioritizes these without NLP/IR exposure).
CV_SPEECH_ROBOTICS = [
    "image classification", "object detection", "segmentation", "image recognition",
    "computer vision", "opencv", "yolo", "cnn", "facial recognition",
    "speech recognition", "text-to-speech", "tts", "asr ", "speech synthesis",
    "audio processing", "robotics", "slam", "lidar", "autonomous", "motion planning",
    "point cloud", "pose estimation",
]

# NLP / IR signal — presence rescues a CV-heavy profile from the CV-only gate.
NLP_IR_SIGNAL = [
    "nlp", "natural language", "text classification", "named entity", "ner ",
    "question answering", "summarization", "retrieval", "search", "ranking",
    "recommendation", "embedding", "information retrieval", "language model",
    "text mining", "sentiment",
]

# Framework-enthusiast signal (JD: "GitHub full of LangChain tutorials").
FRAMEWORK_ONLY_SIGNAL = ["langchain", "llamaindex", "llama-index", "autogpt", "crewai"]

# Research-only signal (academic environment, no production).
RESEARCH_SIGNAL = [
    "phd", "ph.d", "postdoc", "post-doc", "research lab", "research assistant",
    "academic", "university research", "thesis", "dissertation", "publication",
]

# ---------------------------------------------------------------------------
# Skills considered relevant to THIS role (for skill-trust scoring).
# Normalized lower-case substrings.
# ---------------------------------------------------------------------------
RELEVANT_SKILLS = [
    "machine learning", "deep learning", "nlp", "natural language", "information retrieval",
    "retrieval", "embedding", "embeddings", "semantic search", "vector", "faiss",
    "pinecone", "weaviate", "qdrant", "milvus", "elasticsearch", "opensearch",
    "ranking", "learning to rank", "recommendation", "recommender", "recsys",
    "personalization", "search", "relevance", "rag", "llm", "fine-tuning", "lora",
    "qlora", "peft", "transformer", "bert", "pytorch", "tensorflow", "sentence-transformers",
    "python", "xgboost", "lightgbm", "ndcg", "mrr", "a/b testing", "ab testing",
    "sql", "spark", "airflow", "mlops", "model serving", "feature engineering",
]

# Skills that are AI-flavored — used to detect keyword stuffing on non-tech profiles.
AI_FLAVORED_SKILLS = [
    "machine learning", "deep learning", "nlp", "natural language", "neural",
    "embedding", "rag", "llm", "fine-tuning", "lora", "qlora", "peft", "transformer",
    "bert", "gpt", "pytorch", "tensorflow", "retrieval", "vector", "recommendation",
    "ranking", "semantic search", "image classification", "speech recognition", "tts",
]

# ---------------------------------------------------------------------------
# Consulting / IT-services firms (JD: rejects *entire-career* consulting).
# ---------------------------------------------------------------------------
CONSULTING_FIRMS = [
    "tata consultancy", "tcs", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mindtree", "ltimindtree", "l&t infotech",
    "larsen & toubro infotech", "mphasis", "dxc", "deloitte", "pwc",
    "pricewaterhouse", "ernst & young", "ey ", "kpmg", "igate", "syntel",
    "hexaware", "birlasoft", "zensar", "cybage", "persistent systems",
    "nttdata", "ntt data", "atos", "virtusa", "happiest minds",
]

# ---------------------------------------------------------------------------
# Location: India Tier-1 / metro cities the JD welcomes.
# ---------------------------------------------------------------------------
TARGET_CITIES = [
    "pune", "noida", "delhi", "new delhi", "gurgaon", "gurugram", "ghaziabad",
    "faridabad", "ncr", "mumbai", "navi mumbai", "thane", "hyderabad",
    "bangalore", "bengaluru", "chennai", "kolkata", "ahmedabad",
]
PREFERRED_CITIES = ["pune", "noida"]  # JD's two offices
