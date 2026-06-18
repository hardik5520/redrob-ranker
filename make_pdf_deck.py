#!/usr/bin/env python3
"""Generate REDROB_DECK.pdf — a self-contained landscape slide deck (no LibreOffice
needed). Mirrors REDROB_DECK.pptx. Run: python make_pdf_deck.py"""
from reportlab.lib.pagesizes import landscape
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.lib.utils import simpleSplit

W, H = 13.33 * inch, 7.5 * inch
BG = (0.055, 0.102, 0.169); PANEL = (0.090, 0.157, 0.239); LIGHT = (0.957, 0.969, 0.984)
WHITE = (1, 1, 1); INK = (0.902, 0.933, 0.973); MUTED = (0.624, 0.702, 0.784)
TEAL = (0.008, 0.765, 0.604); BLUE = (0.216, 0.627, 0.788); RED = (0.976, 0.380, 0.404)
GOLD = (0.976, 0.780, 0.310); DARKINK = (0.149, 0.220, 0.298)
HF, HFB = "Times-Roman", "Times-Bold"; BF, BFB = "Helvetica", "Helvetica-Bold"
BI = "Helvetica-Oblique"; MONO = "Courier-Bold"

c = canvas.Canvas("REDROB_DECK.pdf", pagesize=(W, H))


def rect(x, y, w, h, col, fillalpha=1):
    c.saveState(); c.setFillColorRGB(*col); c.setFillAlpha(fillalpha)
    c.rect(x * inch, y * inch, w * inch, h * inch, stroke=0, fill=1); c.restoreState()


def text(x, y, s, font=BF, size=14, col=INK, align="l", maxw=None, leading=None):
    c.setFillColorRGB(*col); c.setFont(font, size)
    yy = H - y * inch
    if maxw:
        lines = simpleSplit(s, font, size, maxw * inch)
    else:
        lines = [s]
    lead = leading or size * 1.3
    for ln in lines:
        if align == "c":
            c.drawCentredString(x * inch, yy, ln)
        elif align == "r":
            c.drawRightString(x * inch, yy, ln)
        else:
            c.drawString(x * inch, yy, ln)
        yy -= lead
    return len(lines)


def bullets(x, y, items, size=13, col=INK, gap=0.30, maxw=5.2, font=BF):
    yy = y
    for it in items:
        c.setFillColorRGB(*TEAL); c.setFont(BFB, size)
        c.drawString(x * inch, H - yy * inch, "›")
        n = text(x + 0.25, yy, it, font=font, size=size, col=col, maxw=maxw)
        yy += gap + (n - 1) * (size * 1.18 / 72.0)
    return yy


def header(kicker, title, dark=False):
    text(0.6, 0.72, kicker.upper(), font=BFB, size=12, col=TEAL)
    text(0.6, 1.18, title, font=HFB, size=28, col=(BG if dark else WHITE), maxw=12.1)


def page_bg(col): rect(0, 0, 13.33, 7.5, col)


# ---- S1 title ----
page_bg(BG); rect(0, 0, 0.28, 7.5, TEAL)
text(0.9, 3.0, "REDROB RANKER", font=HFB, size=52, col=WHITE)
text(0.92, 3.85, "Ranking candidates the way a great recruiter would —", font=BF, size=19, col=INK)
text(0.92, 4.25, "by understanding fit, not matching keywords.", font=BF, size=19, col=INK)
text(0.92, 5.2, "Intelligent Candidate Discovery & Ranking Challenge", font=BF, size=14, col=MUTED)
text(0.92, 5.62, "Senior AI Engineer (Founding Team)  ·  100,000 candidates  ·  CPU-only, offline, < 5 min",
     font=BFB, size=14, col=TEAL)
c.showPage()

# ---- S2 problem ----
page_bg(LIGHT); header("The real problem", "It looks like search. It's actually trap-avoidance.", dark=True)
rect(0.6, 0.7, 6.0, 4.9, WHITE)
bullets(0.85, 2.25, [
    "Keyword filters miss the right people — and surface the wrong ones.",
    "The organizers prove it: their own sample_submission.csv ranks HR Managers & Graphic Designers in the top 10 — and label it NOT a good ranking.",
    "The dataset is adversarial: keyword stuffers, plain-language stars, behavioral twins, ~80 honeypots.",
    "So we built judgment, not a search engine.",
], size=13, col=DARKINK, gap=0.42, maxw=5.4)
rect(6.9, 0.7, 5.83, 4.9, BG)
text(7.2, 2.25, "WHAT A NAIVE RANKER DOES", font=BFB, size=12, col=RED)
naive = ["HR Manager — 9 AI skills", "Content Writer — 8 AI skills", "Graphic Designer — 9 AI skills",
         "Marketing Manager — 8 AI skills", "Accountant — 9 AI skills"]
yy = 2.95
for i, n in enumerate(naive, 1):
    text(7.3, yy, str(i), font=HFB, size=16, col=RED)
    text(7.75, yy, n, font=BF, size=14, col=INK); yy += 0.55
text(7.2, 6.05, "✕  None of them is a Senior AI Engineer.", font=BI, size=14, col=GOLD)
c.showPage()

# ---- S3 JD ----
page_bg(BG); header("Understanding the role", "The JD hands us the grading rubric")
rect(0.6, 0.7, 5.9, 4.95, PANEL)
text(0.85, 2.15, "WHAT THE ROLE NEEDS", font=BFB, size=13, col=TEAL)
bullets(0.95, 2.7, ["Production embeddings-based retrieval", "Vector / hybrid search infrastructure",
    "Shipped a ranking / search / rec system at a product company", "Rigorous eval (NDCG, MRR, MAP)",
    "6–8 yrs applied ML; Pune–Noida or relocate"], size=14, col=INK, gap=0.5, maxw=5.2)
rect(6.85, 0.7, 5.88, 4.95, PANEL)
text(7.1, 2.15, "WHAT THE JD EXPLICITLY REJECTS", font=BFB, size=13, col=RED)
bullets(7.2, 2.7, ["Keyword stuffers (title ≠ the work)", "Consulting-firm-only careers",
    "CV / speech / robotics without NLP-IR", "Pure research, no production",
    "LangChain-recent-only; tech-leads who don't code; title-chasers", "Non-India (no visa sponsorship)"],
    size=14, col=INK, gap=0.46, maxw=5.2)
c.showPage()

# ---- S4 architecture ----
page_bg(LIGHT); header("Architecture", "Two phases — the graded one is tiny", dark=True)
rect(0.6, 7.5 - 2.0 - 3.5, 5.8, 3.5, BG)  # top at 2.0, height 3.5
text(0.85, 2.5, "PRE-COMPUTE  ·  offline, one-time", font=BFB, size=13, col=BLUE)
bullets(0.95, 3.05, ["model2vec static embeddings (numpy, no torch, no GPU)",
    "Embed 100k profiles + the distilled JD in ~70s", "Save L2-normalized float16 vectors (~98 MB)",
    "Committed as artifacts → rank step needs no model"], size=13, col=INK, gap=0.55, maxw=5.1)
# arrow (drawn triangle, from-bottom coords)
c.setFillColorRGB(*TEAL)
tp = c.beginPath(); tp.moveTo(6.55 * inch, (7.5 - 3.55) * inch); tp.lineTo(6.55 * inch, (7.5 - 4.1) * inch)
tp.lineTo(7.0 * inch, (7.5 - 3.825) * inch); tp.close(); c.drawPath(tp, fill=1, stroke=0)
rect(7.15, 7.5 - 2.0 - 3.5, 5.6, 3.5, BG)
text(7.4, 2.5, "RANK  ·  graded step  ·  CPU, offline, < 5 min", font=BFB, size=12.5, col=TEAL)
bullets(7.5, 3.05, ["Load vectors → brute-force cosine (no FAISS)", "8-component explainable scorer",
    "Behavioral availability multiplier", "JD-derived gates + honeypot filter",
    "Top-100 + reasoning + rejection notes"], size=13, col=INK, gap=0.48, maxw=5.0)
text(6.66, 6.5, "Only numpy + pandas at rank time — reproducible in an offline Docker box.",
     font=BI, size=13, col=DARKINK, align="c")
c.showPage()

# ---- S5 scorer ----
page_bg(BG); header("The scorer", "Explainable, JD-encoded, trap-resistant")
rect(2.2, 7.5 - 1.9 - 0.6, 8.93, 0.6, PANEL)  # formula backing bar (top-aligned)
text(6.66, 2.16, "score  =  ( Σ wi · component_i )  ×  availability  ×  ∏ gates", font=MONO, size=16, col=TEAL, align="c")
comps = [("Semantic fit", "0.22", "catches no-buzzword stars"),
    ("Career evidence", "0.22", "shipped retrieval/ranking"), ("Role fit", "0.20", "genuine AI/ML/IR engineer?"),
    ("Skill trust", "0.10", "corroborated, not counted"), ("Experience", "0.10", "soft 5-9yr band"),
    ("Product vs svcs", "0.08", "product-company ML"), ("Location", "0.05", "Pune/Noida or relocate"),
    ("Education", "0.03", "tier-aware, minor")]
cw, ch, gap = 3.0, 1.05, 0.16; x0 = 0.6
row_top = [2.55, 3.76]  # top-edge (from page top) of each row
for i, (nm, wt, ds) in enumerate(comps):
    col, row = i % 4, i // 4
    x = x0 + col * (cw + gap); top = row_top[row]
    yb = 7.5 - top - ch  # rect bottom, from page bottom
    rect(x, yb, cw, ch, PANEL); rect(x, yb, 0.09, ch, TEAL)
    text(x + 0.22, top + 0.42, nm, font=BFB, size=13, col=WHITE)
    text(x + cw - 0.15, top + 0.42, wt, font=HFB, size=15, col=TEAL, align="r")
    text(x + 0.22, top + 0.78, ds, font=BF, size=10.5, col=MUTED, maxw=cw - 0.4)
text(6.66, 6.0, "Decisive: the TITLE (anti-stuffer) · DESCRIPTIONS outweigh the gameable skills array ·",
     font=BI, size=13, col=INK, align="c")
text(6.66, 6.35, "skills trusted only with endorsements + months + assessment.", font=BI, size=13, col=INK, align="c")
c.showPage()

# ---- S6 traps ----
page_bg(LIGHT); header("Defenses", "Beating the four traps", dark=True)
traps = [("Keyword stuffer", "Marketing Manager with every AI skill", "Title signal + nontech gate; skills need corroboration", TEAL),
    ("Plain-language Tier-5", "Built a rec system, never says 'RAG'", "Embeddings + concept evidence on descriptions", TEAL),
    ("Behavioral twin", "Identical on paper, different engagement", "Availability multiplier from 23 signals", TEAL),
    ("Honeypot (~80)", "8 yrs at a 3-yr-old company", "Deterministic consistency checks → forced out", RED)]
ty = 1.95  # top-edge of each row, from page top
for nm, ex, df, ac in traps:
    yb = 7.5 - ty - 1.12  # rect bottom, from page bottom
    rect(0.6, yb, 12.13, 1.12, WHITE); rect(0.6, yb, 0.12, 1.12, ac)
    text(0.85, ty + 0.66, nm, font=HFB, size=15, col=BG)
    text(4.1, ty + 0.66, ex, font=BI, size=12.5, col=(0.353, 0.420, 0.490), maxw=3.9)
    text(8.2, ty + 0.62, df, font=BF, size=12.5, col=DARKINK, maxw=4.4)
    ty += 1.22
c.showPage()

# ---- S7 honeypot + behavioral ----
page_bg(BG); header("Two pillars", "Honeypot defense & availability")
rect(0.6, 0.7, 6.0, 4.9, PANEL)
text(0.85, 2.15, "HONEYPOT DETECTOR", font=BFB, size=13, col=RED)
text(0.95, 2.6, "Deterministic internal-consistency checks (no ID special-casing):", font=BF, size=13, col=INK, maxw=5.3)
bullets(0.95, 3.15, ["experience exceeds total career span", "job duration longer than its own dates",
    "expert in many skills with 0 months used", "last-active before signup; end before start"],
    size=12.5, col=MUTED, gap=0.42, maxw=5.2)
text(0.95, 5.15, "Result: 0 honeypots in our top-100 (DQ threshold > 10).", font=BFB, size=13, col=TEAL, maxw=5.3)
rect(6.85, 0.7, 5.88, 4.9, PANEL)
text(7.1, 2.15, "BEHAVIORAL AVAILABILITY", font=BFB, size=13, col=BLUE)
text(7.2, 2.65, "\"A perfect-on-paper candidate who hasn't logged in for 6 months isn't available.\" — the JD",
     font=BI, size=13, col=INK, maxw=5.3)
text(7.2, 3.55, "A multiplier in [0.45, 1.05] from response rate, recency, open-to-work, interview completion, notice & verification.",
     font=BF, size=13, col=MUTED, maxw=5.3)
text(7.2, 4.85, "Separates behavioral twins and down-weights the unreachable — without discarding genuine fit.",
     font=BFB, size=13, col=TEAL, maxw=5.3)
c.showPage()

# ---- S8 metrics ----
page_bg(LIGHT); header("Evaluation", "We built the eval the JD asks for", dark=True)
text(0.6, 2.0, "Hand-labeled gold set (62 candidates, tiers 0-5) across every archetype — the model's ranking of it scores:",
     font=BF, size=15, col=DARKINK, maxw=12.1)
stats = [("NDCG@10", "0.991"), ("NDCG@50", "0.989"), ("MAP", "1.000"), ("P@10", "1.000"), ("composite", "0.992")]
sw, sgap = 2.3, 0.18
for i, (lbl, val) in enumerate(stats):
    x = 0.6 + i * (sw + sgap)
    rect(x, 2.9, sw, 1.9, BG)
    text(x + sw / 2, 4.0, val, font=HFB, size=38, col=(TEAL if i == 4 else WHITE), align="c")
    text(x + sw / 2, 4.55, lbl, font=BF, size=13, col=MUTED, align="c")
text(6.66, 5.65, "composite = 0.50·NDCG@10 + 0.30·NDCG@50 + 0.15·MAP + 0.05·P@10  — the challenge's own formula.",
     font=MONO, size=12, col=(0.267, 0.345, 0.424), align="c")
text(6.66, 6.2, "Small set, near-perfect separation: a sanity check on the rubric — not a leaderboard prediction.",
     font=BI, size=13, col=(0.353, 0.420, 0.490), align="c")
c.showPage()

# ---- S9 ablation ----
page_bg(BG); header("Ablation", "The gates are the decisive lever")
abl = [("full", 0.992, TEAL), ("no_behavioral", 0.990, TEAL), ("no_gates", 0.878, RED), ("keyword_only", 0.877, RED)]
bx, bw = 1.2, 1.5
base = 0.80
baseline = 1.6      # bar bottoms, inches from page bottom
axis_h = 3.3        # height (inches) representing value = 1.0
for i, (nm, v, col) in enumerate(abl):
    x = bx + i * 1.85
    h = (v - base) / (1.0 - base) * axis_h
    rect(x, baseline, bw, h, col)
    # single value label just above the bar top (y measured from page TOP)
    text(x + bw / 2, 7.5 - (baseline + h) - 0.22, f"{v:.3f}", font=BFB, size=13, col=INK, align="c")
    # category label below the baseline
    text(x + bw / 2, 7.5 - baseline + 0.32, nm, font=BF, size=11.5, col=MUTED, align="c")
rect(8.3, 1.9, 4.45, 5.0, PANEL)
text(8.55, 2.4, "WHAT IT SHOWS", font=BFB, size=13, col=TEAL)
bullets(8.6, 2.95, ["Remove the gates and P@10 collapses 1.00 → 0.60 — stuffers flood the top 10.",
    "keyword_only (no semantic, no behavioral, no gates) is the naive baseline.",
    "The judgment layer is what beats the challenge — quantified."],
    size=12.5, col=INK, gap=0.5, maxw=3.9)
c.showPage()

# ---- S10 results ----
page_bg(LIGHT); header("Results", "Top-100 snapshot", dark=True)
rstats = [("97 + 3", "AI-core + adjacents"), ("0", "honeypots (DQ if >10)"), ("100%", "India (visa-aware)"), ("~90s", "to rank 100k on CPU")]
for i, (v, l) in enumerate(rstats):
    x = 0.6 + i * 3.05
    rect(x, 7.5 - 2.0 - 1.95, 2.85, 1.95, BG)  # top at 2.0 from page top
    text(x + 1.42, 3.05, v, font=HFB, size=33, col=TEAL, align="c")
    text(x + 1.42, 3.6, l, font=BF, size=12, col=MUTED, align="c", maxw=2.6)
rect(0.6, 7.5 - 4.25 - 2.5, 12.13, 2.5, WHITE)  # top at 4.25 from page top
text(0.85, 4.75, "TOP TITLES IN THE SHORTLIST", font=BFB, size=13, col=BLUE)
text(0.85, 5.4, "Recommendation Systems Engineer (17) · Applied ML Engineer (12) · Machine Learning Engineer (10)",
     font=BF, size=15, col=DARKINK, maxw=11.6)
text(0.85, 5.9, "Senior Data Scientist (9) · AI Engineer (8) · Search Engineer (7) · NLP Engineer (7) · Senior AI Engineer (4)",
     font=BF, size=15, col=DARKINK, maxw=11.6)
c.showPage()

# ---- S11 reasoning + rejection ----
page_bg(BG); header("Beyond the ranking", "Trust & a product feature")
rect(0.6, 0.7, 6.0, 4.9, PANEL)
text(0.85, 2.15, "FACT-GROUNDED REASONING", font=BFB, size=13, col=TEAL)
text(0.95, 2.65, "Deterministic, varied, built only from real fields — passes all six Stage-4 checks by construction:",
     font=BF, size=13, col=INK, maxw=5.3)
text(0.95, 3.55, "specific facts · JD connection · honest concerns · no hallucination · variation · rank-consistent tone",
     font=BF, size=12.5, col=MUTED, maxw=5.3)
text(0.95, 4.6, "\"Strong fit: Search Engineer with 7.6 yrs; built recommendation systems, used learning-to-rank; responsive to recruiters (94%).\"",
     font=BI, size=12.5, col=GOLD, maxw=5.3)
rect(6.85, 0.7, 5.88, 4.9, PANEL)
text(7.1, 2.15, "PERSONALIZED REJECTION NOTES", font=BFB, size=13, col=BLUE)
text(7.2, 2.65, "For the near-miss pool, every candidate gets a reason code + a courteous, specific rejection-email draft.",
     font=BF, size=13, col=INK, maxw=5.3)
text(7.2, 3.55, "Internal note stays candid; candidate email never exposes gate names. Honeypots flagged do-not-contact.",
     font=BF, size=13, col=MUTED, maxw=5.3)
text(7.2, 4.6, "400 notes generated alongside the ranking — closing the recruiting loop, not just the search.",
     font=BFB, size=13, col=TEAL, maxw=5.3)
c.showPage()

# ---- S12 closing ----
page_bg(BG); rect(0, 7.22, 13.33, 0.28, TEAL)
text(0.9, 2.0, "Built to win every stage", font=HFB, size=36, col=WHITE)
wins = [("Stage 3", "Reproduces offline in < 5 min; 0% honeypots."),
    ("Stage 4", "Real eval harness, explainable code, non-templated reasoning."),
    ("Stage 5", "Every score is defensible — no black box.")]
wy = 3.2
for a, b in wins:
    text(0.9, wy, a, font=HFB, size=20, col=TEAL)
    text(3.0, wy, b, font=BF, size=16, col=INK); wy += 0.85
text(0.9, 6.3, "Semantic recall + an explainable, JD-encoded scorer + trap gates + behavioral availability —",
     font=BI, size=14, col=MUTED)
text(0.9, 6.7, "nothing hosted, nothing on a GPU.", font=BI, size=14, col=MUTED)
c.showPage()

c.save()
print("wrote REDROB_DECK.pdf")
