#!/usr/bin/env python3
"""
rank.py — Intelligent Candidate Ranking System
Redrob AI Hackathon 2026

Pipeline
────────
 1. Parse job description → extract role requirements (YOE, skill keywords)
 2. Build TF-IDF index over all N candidates          (sklearn sparse matrix)
 3. Feature-based scoring for every candidate:
       skills fit · experience fit · engagement · quality
 4. Combined pre-filter → top-K candidates            (default K = 1 000)
 5. Semantic re-ranking on top-K via sentence-transformers (all-MiniLM-L6-v2)
       Falls back gracefully to TF-IDF if the library is absent / offline.
 6. Weighted ensemble → final scores → top-100 CSV output

Submission contract (validate_submission.py):
  - Exactly 100 data rows
  - candidate_id  CAND_XXXXXXX
  - rank          1–100, no duplicates, every value present
  - score         float, strictly non-increasing by rank;
                  ties broken by candidate_id ascending
  - reasoning     free text

Run:
  python rank.py --candidates ./candidates.jsonl --out ./submission.csv
  python rank.py --candidates ./candidates.jsonl --jd ./job_description.txt --out ./submission.csv
  python rank.py --candidates ./candidates.jsonl --no-embed --out ./submission.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
import warnings
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

PREFILTER_K = 1_000      # candidates forwarded to semantic re-ranker
OUTPUT_N    = 100        # rows in final CSV
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_BATCH = 128
EVAL_DATE   = date(2026, 6, 18)   # reference date for recency calculations

# Ensemble weights — tuned for the actual Redrob JD (must sum to 1.0)
# Career quality gets large weight because the JD explicitly disqualifies
# consulting-only backgrounds and rewards product-company experience.
W_TFIDF          = 0.12
W_SEMANTIC       = 0.18
W_SKILLS         = 0.18
W_EXPERIENCE     = 0.10
W_ENGAGEMENT     = 0.15
W_QUALITY        = 0.05
W_CAREER_QUALITY = 0.17
W_LOCATION       = 0.05

assert abs(W_TFIDF + W_SEMANTIC + W_SKILLS + W_EXPERIENCE
           + W_ENGAGEMENT + W_QUALITY + W_CAREER_QUALITY
           + W_LOCATION - 1.0) < 1e-9, "Weights must sum to 1.0"

# ── JD-specific constants ────────────────────────────────────────────────────
# Consulting/IT-services firms whose candidates are disqualified if they have
# *only* worked there (per explicit JD rule).
_CONSULTING_NAMES: set[str] = {
    "tcs", "tata consultancy", "infosys", "wipro", "accenture",
    "cognizant", "capgemini", "hcl technologies", "tech mahindra",
    "mphasis", "l&t infotech", "ltimindtree",
    "ibm global services", "dxc technology", "hp enterprise",
    "cgi group", "unisys", "hexaware", "niit technologies",
    "zensar", "syntel", "mastech",
}
_CONSULTING_INDUSTRIES: set[str] = {
    "IT Services", "IT Consulting", "BPO", "Business Process Services",
}

# India cities mentioned in the JD as preferred/acceptable
_INDIA_PREFERRED: set[str] = {
    "pune", "noida", "delhi", "ncr", "gurugram", "gurgaon",
    "hyderabad", "mumbai", "bangalore", "bengaluru",
    "chennai", "kolkata",
}

# AI / NLP / IR skills that are core to this JD (used for skills scoring)
_JD_CORE_SKILLS: set[str] = {
    "nlp", "embeddings", "vector search", "semantic search", "retrieval",
    "ranking", "recommendation", "information retrieval",
    "rag", "retrieval augmented", "fine-tuning", "fine tuning",
    "sentence transformers", "huggingface", "transformers",
    "faiss", "pinecone", "weaviate", "milvus", "qdrant", "elasticsearch",
    "pytorch", "tensorflow", "scikit-learn", "xgboost", "lightgbm",
    "lora", "qlora", "peft", "llm", "large language model",
    "bm25", "hybrid search", "dense retrieval", "ndcg", "mrr", "map",
    "mlops", "mlflow", "bento", "bentoml", "kubeflow",
    "python", "machine learning", "deep learning",
}


# ═══════════════════════════════════════════════════════════════════════════════
# TEXT UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

_PUNCT = re.compile(r"[^a-zA-Z0-9\s\+#\./\-]")


def clean_text(text: str) -> str:
    return _PUNCT.sub(" ", text)


def build_candidate_blob(c: dict) -> str:
    """
    Concatenate all semantically meaningful text from a candidate record into
    a single string for TF-IDF / embedding.  Skills are repeated proportional
    to proficiency level so the vectoriser reflects actual depth.
    """
    p = c.get("profile", {})
    parts: List[str] = [
        p.get("headline", ""),
        p.get("summary", ""),
        p.get("current_title", ""),
        p.get("current_industry", ""),
    ]
    for job in c.get("career_history", []):
        parts += [
            job.get("title", ""),
            job.get("description", ""),
            job.get("industry", ""),
        ]
    for s in c.get("skills", []):
        name = s.get("name", "")
        if not name:
            continue
        repeats = {"beginner": 1, "intermediate": 2,
                   "advanced": 3, "expert": 4}.get(s.get("proficiency", "beginner"), 1)
        parts.extend([name] * repeats)
    for cert in c.get("certifications", []):
        parts += [cert.get("name", ""), cert.get("issuer", "")]
    for edu in c.get("education", []):
        parts += [edu.get("field_of_study", ""), edu.get("degree", "")]
    return clean_text(" ".join(x for x in parts if x))


# ═══════════════════════════════════════════════════════════════════════════════
# JOB DESCRIPTION PARSER
# ═══════════════════════════════════════════════════════════════════════════════

_YOE_PATTERNS = [
    re.compile(r"(\d+)\s*[-–to]+\s*(\d+)\s*years?", re.I),
    re.compile(r"(\d+)\+\s*years?",                   re.I),
    re.compile(r"at\s+least\s+(\d+)\s*years?",        re.I),
    re.compile(r"minimum\s+(\d+)\s*years?",            re.I),
    re.compile(r"(\d+)\s*years?\s+of\s+exp",           re.I),
]


def parse_jd(text: str) -> dict:
    """
    Extract structured requirements from a free-text job description.

    Returns a dict with keys:
        raw       – original text
        blob      – cleaned text for TF-IDF
        skill_kws – set[str] of likely tech-skill keywords
        yoe_min   – float  minimum years of experience
        yoe_max   – float  maximum years of experience
    """
    # ── Years of experience ────────────────────────────────────────────────
    yoe_min, yoe_max = 0.0, 15.0
    for pat in _YOE_PATTERNS:
        m = pat.search(text)
        if m:
            g = m.groups()
            yoe_min = float(g[0])
            yoe_max = float(g[1]) if len(g) > 1 and g[1] else yoe_min + 6.0
            break

    # ── Skill keywords ─────────────────────────────────────────────────────
    skill_kws: set[str] = set()

    # CamelCase / acronym / versioned-tool names (e.g. PyTorch, GPT-4, C++)
    for tok in re.findall(r'\b[A-Z][a-zA-Z0-9\.\-\+#]{1,30}\b', text):
        # skip generic ALL-CAPS words that are too short
        if len(tok) > 2:
            skill_kws.add(tok.lower())

    # Terms following skill-indicator phrases
    _INDICATORS = [
        "experience with", "experience in",
        "proficiency in", "knowledge of", "expertise in",
        "skilled in", "familiarity with", "background in",
        "using", "including",
    ]
    tl = text.lower()
    for kw in _INDICATORS:
        idx = tl.find(kw)
        while idx != -1:
            snippet = tl[idx + len(kw): idx + len(kw) + 100]
            for tok in re.findall(r'\b[a-z][a-z0-9\-\._\+#]{2,25}\b', snippet):
                skill_kws.add(tok)
            idx = tl.find(kw, idx + 1)

    return {
        "raw":      text,
        "blob":     clean_text(text),
        "skill_kws": skill_kws,
        "yoe_min":  yoe_min,
        "yoe_max":  yoe_max,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE SCORERS  (all return float in [0, 1])
# ═══════════════════════════════════════════════════════════════════════════════

_PROF_W = {
    "beginner":     0.25,
    "intermediate": 0.55,
    "advanced":     0.80,
    "expert":       1.00,
}
_TIER_W = {
    "tier_1": 1.00, "tier_2": 0.75, "tier_3": 0.55,
    "tier_4": 0.35, "unknown": 0.50,
}

# ── Consulting firm helper ────────────────────────────────────────────────────
def _is_consulting_role(company: str, industry: str) -> bool:
    """Return True if this role is at a consulting/IT-services firm."""
    c = company.lower()
    return (
        industry in _CONSULTING_INDUSTRIES
        or any(cn in c for cn in _CONSULTING_NAMES)
    )


def _days_since(date_str: str) -> int:
    """Return calendar days between date_str and EVAL_DATE. Returns 999 on error."""
    try:
        parts = date_str.split("-")
        d = date(int(parts[0]), int(parts[1]), int(parts[2]))
        return (EVAL_DATE - d).days
    except Exception:
        return 999


def score_skills(c: dict, skill_kws: set) -> float:
    """
    Proficiency-weighted skills score, boosted by:
      - JD keyword overlap
      - peer endorsement count
      - time spent using the skill
      - platform assessment score (if available)

    Honeypot guard: skills claimed as 'expert' or 'advanced' with
    duration_months == 0 are heavily discounted (impossible profile signal).
    """
    skills = c.get("skills", [])
    if not skills:
        return 0.0

    assessments: Dict[str, float] = {
        k.lower(): v / 100.0
        for k, v in c.get("redrob_signals", {})
                      .get("skill_assessment_scores", {}).items()
    }

    # Honeypot guard: count how many skills are suspiciously impossible
    impossible = sum(
        1 for s in skills
        if s.get("proficiency") in ("expert", "advanced")
        and s.get("duration_months", 1) == 0
    )
    # If >30% of skills are impossible, this is likely a honeypot
    honeypot_penalty = min(impossible / max(len(skills), 1) / 0.30, 1.0) * 0.60

    total, n = 0.0, len(skills)
    for s in skills:
        name  = s.get("name", "").lower()
        prof  = _PROF_W.get(s.get("proficiency", "beginner"), 0.25)
        endr  = min(s.get("endorsements", 0) / 60.0, 1.0)
        dur_m = s.get("duration_months", 0)
        dur   = min(dur_m / 48.0, 1.0)
        asses = assessments.get(name, 0.0)

        # Penalise expert/advanced with zero duration (honeypot signal)
        if s.get("proficiency") in ("expert", "advanced") and dur_m == 0:
            prof = prof * 0.20   # heavily discount this skill

        jd_boost = 1.0
        if skill_kws and any(
            kw == name or name.startswith(kw) or kw in name
            for kw in skill_kws
        ):
            jd_boost = 1.6

        raw = prof * 0.50 + endr * 0.20 + dur * 0.15 + asses * 0.15
        total += raw * jd_boost

    # Log-normalise so padding a profile with irrelevant skills doesn't help
    base = min(total / (n + math.log1p(n)), 1.0)
    return max(0.0, base * (1.0 - honeypot_penalty))


def score_experience(c: dict, yoe_min: float, yoe_max: float) -> float:
    """
    Rewards candidates whose years-of-experience fall within [yoe_min, yoe_max].
    Adds a career-stability bonus for candidates with low job-change frequency.
    """
    yoe = c.get("profile", {}).get("years_of_experience", 0.0)
    if yoe_max <= 0:
        yoe_max = 15.0

    if yoe < yoe_min:
        fit = max(0.0, yoe / max(yoe_min, 1.0))
    elif yoe <= yoe_max:
        fit = 1.0
    else:
        excess = yoe - yoe_max
        fit = max(0.65, 1.0 - 0.025 * excess)   # mild over-qualification penalty

    career = c.get("career_history", [])
    if len(career) >= 2 and yoe > 0:
        changes_per_yr = (len(career) - 1) / yoe
        stability = max(0.0, 1.0 - 0.15 * changes_per_yr)
    else:
        stability = 0.7

    return min(0.80 * fit + 0.20 * stability, 1.0)


def score_engagement(c: dict) -> float:
    """
    Behavioural and engagement signals from the Redrob platform.
    Uses all relevant signals from the 23-signal spec:
      - recruiter_response_rate          (signal 7)  — most predictive
      - last_active_date                 (signal 3)  — recency of activity
      - open_to_work_flag                (signal 4)  — explicit availability
      - profile_completeness_score       (signal 1)  — profile quality
      - interview_completion_rate        (signal 19) — follow-through
      - offer_acceptance_rate            (signal 20) — seriousness (-1 = no offers → neutral)
      - avg_response_time_hours          (signal 8)  — faster = better
      - saved_by_recruiters_30d          (signal 18) — market validation
      - applications_submitted_30d       (signal 6)  — active job-seeking
      - linkedin_connected               (signal 23) — credibility
    """
    sig = c.get("redrob_signals", {})

    rr          = sig.get("recruiter_response_rate", 0.0)           # 0–1
    last_active = sig.get("last_active_date", "")
    days_ago    = _days_since(last_active) if last_active else 365
    recency     = max(0.0, 1.0 - days_ago / 270.0)                  # 9-month decay
    otw         = 1.0 if sig.get("open_to_work_flag") else 0.35
    complete    = sig.get("profile_completeness_score", 50.0) / 100.0
    icr         = sig.get("interview_completion_rate", 0.50)

    # Signal 20: offer_acceptance_rate can be -1 (no prior offers) → treat as neutral
    oar_raw     = sig.get("offer_acceptance_rate", -1)
    oar         = 0.50 if oar_raw < 0 else float(oar_raw)

    # Signal 8: avg_response_time_hours — shorter is better; cap at 168h (1 week)
    rth_raw     = sig.get("avg_response_time_hours", 48.0)
    rth         = max(0.0, 1.0 - min(rth_raw, 168.0) / 168.0)

    # Signal 18: saved_by_recruiters_30d — market validation proxy
    saved       = min(sig.get("saved_by_recruiters_30d", 0) / 10.0, 1.0)

    # Signal 6: applications_submitted_30d — active job-seeker (cap at 10)
    apps        = min(sig.get("applications_submitted_30d", 0) / 10.0, 1.0)

    # Signal 23: linkedin_connected — credibility boost
    li          = 0.10 if sig.get("linkedin_connected") else 0.0

    return min(
        0.30 * rr
        + 0.15 * recency
        + 0.12 * otw
        + 0.10 * complete
        + 0.08 * icr
        + 0.08 * oar
        + 0.07 * rth
        + 0.05 * saved
        + 0.03 * apps
        + li,
        1.0,
    )


def score_quality(c: dict) -> float:
    """
    Proxy for candidate credibility: education prestige, account verification,
    network size, and GitHub activity.
    Signal 16: github_activity_score is -1 when no GitHub is linked — treat as 0.
    """
    sig = c.get("redrob_signals", {})
    edu = c.get("education", [])

    edu_score   = max((_TIER_W.get(e.get("tier", "unknown"), 0.50)
                       for e in edu), default=0.50)
    verified    = (0.5 * int(sig.get("verified_email",  False))
                 + 0.5 * int(sig.get("verified_phone", False)))
    connections = min(sig.get("connection_count", 0) / 500.0, 1.0)
    # github_activity_score: -1 means no GitHub linked → treat as 0, not negative
    github_raw  = sig.get("github_activity_score", 0.0)
    github      = max(0.0, min(github_raw / 100.0, 1.0))

    return 0.30 * edu_score + 0.25 * verified + 0.20 * connections + 0.25 * github


def score_career_quality(c: dict) -> float:
    """
    JD-specific career quality scorer.

    Rewards:
      - Product-company experience (non-consulting)
      - AI / ML / NLP / IR roles in career history
      - Reasonable tenure (not a title-chaser)

    Penalises (hard):
      - Candidates whose ENTIRE career is at consulting / IT-services firms
        (explicit JD disqualifier: TCS, Infosys, Wipro, Accenture, etc.)
      - Careers spent entirely in pure research without production deployment
    """
    career = c.get("career_history", [])
    if not career:
        return 0.30

    # ── Consulting ratio ───────────────────────────────────────────────────
    n_consulting = sum(
        1 for job in career
        if _is_consulting_role(job.get("company", ""), job.get("industry", ""))
    )
    consulting_ratio = n_consulting / len(career)

    # Hard disqualifier: 100 % consulting history → near-zero score
    if consulting_ratio >= 1.0:
        return 0.04

    # Soft penalty for high (but not complete) consulting exposure
    consulting_penalty = max(0.0, consulting_ratio - 0.4) * 0.35

    # ── AI / ML / NLP / IR role ratio ─────────────────────────────────────
    _AI_TITLES = {
        "ml", "machine learning", "ai ", "artificial intelligence",
        "data scientist", "nlp", "natural language", "research engineer",
        "applied scientist", "ml engineer", "ai engineer",
        "recommendation", "ranking", "retrieval", "search", "information",
        "deep learning", "cv engineer",  # cv/speech penalised elsewhere
    }
    n_ai = sum(
        1 for job in career
        if any(t in job.get("title", "").lower() for t in _AI_TITLES)
    )
    ai_ratio = n_ai / len(career)

    # ── Career stability ───────────────────────────────────────────────────
    # Penalise very short average tenure (title-chaser signal)
    avg_tenure = sum(job.get("duration_months", 12) for job in career) / len(career)
    stability  = min(avg_tenure / 24.0, 1.0)   # ≥ 24 months avg → 1.0

    # ── Production experience signal ──────────────────────────────────────
    # Career descriptions mentioning production/shipped/deployed = good signal
    prod_keywords = {
        "production", "deployed", "shipped", "real users", "at scale",
        "live", "launched", "release", "serving",
    }
    n_prod = sum(
        1 for job in career
        if any(kw in job.get("description", "").lower() for kw in prod_keywords)
    )
    prod_ratio = min(n_prod / max(len(career), 1), 1.0)

    raw = (
        0.35 * (1.0 - consulting_ratio)   # product-company weight
        + 0.25 * ai_ratio
        + 0.20 * stability
        + 0.20 * prod_ratio
        - consulting_penalty
    )
    return max(0.0, min(raw, 1.0))


def score_location(c: dict) -> float:
    """
    Score location fit for this India-based hybrid role.
    Preferred: Pune, Noida, Hyderabad, Mumbai, Delhi NCR, Bengaluru, Chennai.
    Acceptable: anywhere in India.
    Out of scope: outside India (mild penalty — not a hard filter).
    """
    country  = c.get("profile", {}).get("country", "").lower()
    location = c.get("profile", {}).get("location", "").lower()

    if country == "india":
        if any(city in location for city in _INDIA_PREFERRED):
            return 1.0
        return 0.80   # India, non-preferred city
    else:
        # JD explicitly says no visa sponsorship; non-India = strong deprioritisation
        willing = c.get("redrob_signals", {}).get(
            "willing_to_relocate", False
        )
        return 0.25 if willing else 0.15


def score_availability(c: dict) -> float:
    """
    Notice period scoring: sub-30 days is ideal, 30+ days is discounted.
    Also factors in open_to_work flag and preferred work mode.
    Signal 14: preferred_work_mode — JD role is hybrid; onsite/hybrid fit well,
               remote-only is a mild mismatch.
    """
    sig    = c.get("redrob_signals", {})
    notice = sig.get("notice_period_days", 60)
    otw    = sig.get("open_to_work_flag", False)

    if notice <= 15:
        notice_score = 1.00
    elif notice <= 30:
        notice_score = 0.85
    elif notice <= 60:
        notice_score = 0.65
    elif notice <= 90:
        notice_score = 0.45
    else:
        notice_score = 0.25

    otw_boost = 0.10 if otw else 0.0

    # Work mode fit: hybrid/flexible/onsite work well with a hybrid role
    mode = sig.get("preferred_work_mode", "flexible")
    mode_score = {"hybrid": 1.0, "flexible": 0.95, "onsite": 0.85, "remote": 0.65}.get(
        mode, 0.80
    )

    return min(0.75 * (notice_score + otw_boost) + 0.25 * mode_score, 1.0)


# ═══════════════════════════════════════════════════════════════════════════════
# SEMANTIC EMBEDDINGS  (sentence-transformers, optional)
# ═══════════════════════════════════════════════════════════════════════════════

def embed_and_score(jd_text: str, texts: List[str]) -> np.ndarray:
    """
    Cosine similarity between the JD embedding and each candidate text.
    Returns an array in [0, 1].  Falls back to 0.5 if sentence-transformers
    is not installed or the model cannot be loaded (e.g. offline environment).
    """
    try:
        from sentence_transformers import SentenceTransformer   # type: ignore
    except ImportError:
        print("  [WARN] sentence-transformers not installed — falling back to TF-IDF.",
              flush=True)
        return np.full(len(texts), 0.5)

    try:
        print(f"  Loading model '{EMBED_MODEL}' …", flush=True)
        model = SentenceTransformer(EMBED_MODEL)

        print("  Encoding job description …", flush=True)
        jd_emb = model.encode(
            [jd_text], batch_size=1,
            normalize_embeddings=True, show_progress_bar=False,
        )
        print(f"  Encoding {len(texts):,} candidate texts …", flush=True)
        cand_embs = model.encode(
            texts,
            batch_size=EMBED_BATCH,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        sims: np.ndarray = cand_embs @ jd_emb[0]   # dot product of L2-normalised vecs
        return (sims + 1.0) / 2.0                   # map [-1, 1] → [0, 1]

    except Exception as exc:
        print(f"  [WARN] Embedding failed ({exc}) — falling back to TF-IDF.", flush=True)
        return np.full(len(texts), 0.5)


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def minmax_norm(arr: np.ndarray) -> np.ndarray:
    lo, hi = arr.min(), arr.max()
    if hi == lo:
        return np.full_like(arr, 0.5, dtype=float)
    return (arr - lo) / (hi - lo)


def build_reasoning(c: dict, components: dict, jd_parsed: dict) -> str:
    """Short human-readable explanation for the recruiter."""
    p     = c.get("profile", {})
    sig   = c.get("redrob_signals", {})
    title = p.get("current_title", "Professional")
    yoe   = p.get("years_of_experience", 0.0)
    rr    = sig.get("recruiter_response_rate", 0.0)
    cty   = p.get("country", "")
    loc   = p.get("location", "")

    jd_kws = jd_parsed.get("skill_kws", set()) | _JD_CORE_SKILLS
    rel_skills = sum(
        1 for s in c.get("skills", [])
        if any(kw in s.get("name", "").lower() for kw in jd_kws)
    )

    assessments = sig.get("skill_assessment_scores", {})
    assess_note = ""
    if assessments:
        best_k, best_v = max(assessments.items(), key=lambda x: x[1])
        assess_note = f"; top assessment {best_k}: {best_v:.0f}/100"

    notice  = sig.get("notice_period_days", 60)
    otw     = "; open to work" if sig.get("open_to_work_flag") else ""
    loc_str = f"{loc}, {cty}" if loc and cty else (loc or cty)
    cq      = components.get("career_qual", 0.0)
    cq_note = " [consulting bg]" if cq < 0.15 else ""

    return (
        f"{title}, {yoe:.1f} yrs, {loc_str}; "
        f"{rel_skills} core skills"
        f"{assess_note}; "
        f"response rate {rr:.2f}; notice {notice}d"
        f"{otw}"
        f"{cq_note}."
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN RANKING PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def rank_candidates(
    candidates: List[dict],
    jd_parsed:  dict,
    use_embeddings: bool = True,
    prefilter_k:    int  = PREFILTER_K,
) -> List[Tuple[dict, float, dict]]:
    """
    Returns a list of (candidate, normalised_score, component_scores) tuples,
    sorted by score descending, length = OUTPUT_N.
    """
    N  = len(candidates)
    t0 = time.time()

    def log(msg: str) -> None:
        print(msg, flush=True)

    # ── Stage 1: build text blobs ──────────────────────────────────────────
    log(f"\n[1/5] Building text blobs for {N:,} candidates …")
    blobs = [build_candidate_blob(c) for c in candidates]

    # ── Stage 2: TF-IDF vectorisation ─────────────────────────────────────
    log(f"[2/5] TF-IDF vectorisation  ({time.time()-t0:.0f}s elapsed) …")
    jd_blob = jd_parsed["blob"]
    vec = TfidfVectorizer(
        max_features=60_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )
    all_texts  = blobs + [jd_blob]
    tfidf_mat  = vec.fit_transform(all_texts)       # (N+1) × vocab sparse matrix
    jd_vec     = tfidf_mat[-1]
    cand_mat   = tfidf_mat[:-1]
    tfidf_raw: np.ndarray = cosine_similarity(jd_vec, cand_mat)[0]   # shape (N,)

    # ── Stage 3: feature scoring ───────────────────────────────────────────
    log(f"[3/5] Feature scoring       ({time.time()-t0:.0f}s elapsed) …")
    skill_kws = jd_parsed.get("skill_kws", set()) | _JD_CORE_SKILLS
    yoe_min   = jd_parsed.get("yoe_min", 5.0)
    yoe_max   = jd_parsed.get("yoe_max", 9.0)

    skills_arr       = np.empty(N, dtype=float)
    exp_arr          = np.empty(N, dtype=float)
    engage_arr       = np.empty(N, dtype=float)
    quality_arr      = np.empty(N, dtype=float)
    career_qual_arr  = np.empty(N, dtype=float)
    location_arr     = np.empty(N, dtype=float)
    avail_arr        = np.empty(N, dtype=float)

    for i, c in enumerate(candidates):
        skills_arr[i]      = score_skills(c, skill_kws)
        exp_arr[i]         = score_experience(c, yoe_min, yoe_max)
        engage_arr[i]      = score_engagement(c)
        quality_arr[i]     = score_quality(c)
        career_qual_arr[i] = score_career_quality(c)
        location_arr[i]    = score_location(c)
        avail_arr[i]       = score_availability(c)

    tfidf_norm = minmax_norm(tfidf_raw)

    # Merged engagement = 60% raw engagement + 40% availability
    combined_engage = 0.60 * engage_arr + 0.40 * avail_arr

    # Pre-rank: TF-IDF + features (semantic placeholder = tfidf for now)
    pre_score = (
        (W_TFIDF + W_SEMANTIC) * tfidf_norm
        + W_SKILLS         * minmax_norm(skills_arr)
        + W_EXPERIENCE     * minmax_norm(exp_arr)
        + W_ENGAGEMENT     * minmax_norm(combined_engage)
        + W_QUALITY        * minmax_norm(quality_arr)
        + W_CAREER_QUALITY * minmax_norm(career_qual_arr)
        + W_LOCATION       * minmax_norm(location_arr)
    )
    top_k = int(min(prefilter_k, N))
    top_k_idx: np.ndarray = np.argsort(pre_score)[::-1][:top_k]

    # ── Stage 4: semantic embeddings on top-K only ─────────────────────────
    log(f"[4/5] Semantic scoring top {top_k:,} candidates  "
        f"({time.time()-t0:.0f}s elapsed) …")
    top_k_blobs = [blobs[i] for i in top_k_idx]

    if use_embeddings:
        sem_scores_k = embed_and_score(jd_parsed["raw"], top_k_blobs)
    else:
        # Fallback: use normalised TF-IDF as proxy
        sem_scores_k = tfidf_norm[top_k_idx].copy()

    # ── Stage 5: weighted ensemble within top-K ────────────────────────────
    log(f"[5/5] Ensemble ranking       ({time.time()-t0:.0f}s elapsed) …")

    # Extract sub-arrays for the top-K pool
    tfidf_k        = tfidf_norm[top_k_idx]
    skills_k       = skills_arr[top_k_idx]
    exp_k          = exp_arr[top_k_idx]
    engage_k       = combined_engage[top_k_idx]
    qual_k         = quality_arr[top_k_idx]
    career_qual_k  = career_qual_arr[top_k_idx]
    location_k     = location_arr[top_k_idx]

    final_k = (
        W_TFIDF          * minmax_norm(tfidf_k)
        + W_SEMANTIC       * minmax_norm(sem_scores_k)
        + W_SKILLS         * minmax_norm(skills_k)
        + W_EXPERIENCE     * minmax_norm(exp_k)
        + W_ENGAGEMENT     * minmax_norm(engage_k)
        + W_QUALITY        * minmax_norm(qual_k)
        + W_CAREER_QUALITY * minmax_norm(career_qual_k)
        + W_LOCATION       * minmax_norm(location_k)
    )

    # Sort top-K by final score, then by candidate_id ascending (tie-break rule)
    cid_arr = np.array([candidates[i]["candidate_id"] for i in top_k_idx])
    sort_order = np.lexsort((cid_arr, -final_k))    # primary: -score, secondary: cid

    selected = sort_order[:OUTPUT_N]
    top_scores = final_k[selected]

    # Normalise display scores to (0.5, 0.999] then round to 4 dp
    top_scores_raw  = 0.5 + 0.499 * minmax_norm(top_scores)
    top_scores_norm = [round(float(s), 4) for s in top_scores_raw]

    # Guarantee strictly non-increasing at 4 dp precision
    # (two candidates may have the same raw score after rounding even though
    #  their unrounded values differ slightly; nudge the lower-ranked one down)
    eps4 = 0.0001
    for j in range(1, len(top_scores_norm)):
        if top_scores_norm[j] >= top_scores_norm[j - 1]:
            top_scores_norm[j] = round(top_scores_norm[j - 1] - eps4, 4)

    results: List[Tuple[dict, float, dict]] = []
    for j, orig_k_pos in enumerate(selected):
        orig_global_idx = int(top_k_idx[orig_k_pos])
        c = candidates[orig_global_idx]
        component = {
            "tfidf":        float(tfidf_k[orig_k_pos]),
            "semantic":     float(sem_scores_k[orig_k_pos]),
            "skills":       float(skills_k[orig_k_pos]),
            "experience":   float(exp_k[orig_k_pos]),
            "engagement":   float(engage_k[orig_k_pos]),
            "quality":      float(qual_k[orig_k_pos]),
            "career_qual":  float(career_qual_k[orig_k_pos]),
            "location":     float(location_k[orig_k_pos]),
        }
        results.append((c, float(top_scores_norm[j]), component))

    log(f"\nRanking complete in {time.time()-t0:.1f}s — "
        f"top {len(results)} candidates selected.")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# I/O
# ═══════════════════════════════════════════════════════════════════════════════

def load_candidates(path: str) -> List[dict]:
    candidates: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    print(f"Loaded {len(candidates):,} candidates from {path}")
    return candidates


def write_submission(
    results:   List[Tuple[dict, float, dict]],
    jd_parsed: dict,
    out_path:  str,
) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank_num, (c, score, comp) in enumerate(results[:OUTPUT_N], start=1):
            writer.writerow([
                c["candidate_id"],
                rank_num,
                f"{score:.4f}",
                build_reasoning(c, comp, jd_parsed),
            ])
    print(f"Submission saved → {out_path}  ({min(len(results), OUTPUT_N)} rows)")


# ═══════════════════════════════════════════════════════════════════════════════
# DEFAULT JOB DESCRIPTION  (Senior AI / ML Engineer)
# ═══════════════════════════════════════════════════════════════════════════════

DEFAULT_JD = """\
Job Description: Senior AI Engineer — Founding Team
Company: Redrob AI (Series A AI-native talent intelligence platform)
Location: Pune/Noida, India (Hybrid) | Open to relocation from Tier-1 Indian cities
Employment Type: Full-time
Experience Required: 5–9 years

What you'd actually be doing
-----------------------------
Own the intelligence layer of Redrob's product — the ranking, retrieval, and matching
systems that decide what recruiters see when they search for candidates.
- Audit existing BM25 + rule-based scoring and identify top leverage improvements
- Ship a v2 ranking system using embeddings, hybrid retrieval, and LLM-based re-ranking
- Build evaluation infrastructure: offline benchmarks (NDCG, MRR, MAP), A/B testing,
  recruiter feedback loops
- Drive long-term architecture for candidate-JD matching at scale
- Mentor next-round engineering hires

Things you absolutely need
---------------------------
- Production experience with embeddings-based retrieval (sentence-transformers, OpenAI
  embeddings, BGE, E5) deployed to real users — embedding drift, index refresh,
  retrieval-quality regression in production
- Production experience with vector databases or hybrid search infrastructure:
  Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS
- Strong Python — code quality matters
- Hands-on experience designing evaluation frameworks for ranking systems:
  NDCG, MRR, MAP, offline-to-online correlation, A/B test interpretation

Nice to have
-------------
- LLM fine-tuning experience: LoRA, QLoRA, PEFT
- Learning-to-rank models (XGBoost-based or neural)
- Prior exposure to HR-tech, recruiting tech, or marketplace products
- Distributed systems or large-scale inference optimisation
- Open-source AI/ML contributions

Explicit disqualifiers
-----------------------
- Candidates whose entire career is at consulting/IT-services firms:
  TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini — without product-company experience
- Pure research environments with no production deployment
- Primary expertise in computer vision, speech, or robotics without significant NLP/IR
- Senior engineers who have not written production code in the last 18 months
- AI experience only from LangChain/OpenAI API demos (< 12 months, no pre-LLM background)

Ideal candidate profile
------------------------
- 6-8 years total, of which 4-5 are at product companies (not pure IT services)
- Has shipped at least one end-to-end ranking, search, or recommendation system at scale
- Strong opinions on retrieval (hybrid vs dense), evaluation (offline vs online),
  and LLM integration (fine-tune vs prompt)
- Located in or willing to relocate to Pune, Noida, Delhi NCR, Hyderabad, or Mumbai
- Active on platform; sub-30 day notice period preferred
"""


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Rank candidates against a job description (Redrob AI Hackathon 2026).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--candidates", default="./candidates.jsonl",
        help="Path to candidates JSONL file.",
    )
    parser.add_argument(
        "--jd", default=None,
        help="Path to a plain-text job description file. "
             "Omit to use the built-in default (Senior AI/ML Engineer).",
    )
    parser.add_argument(
        "--out", default="./submission.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--no-embed", action="store_true",
        help="Skip sentence-transformer embeddings (TF-IDF only, faster, no GPU/model needed).",
    )
    parser.add_argument(
        "--top-k", type=int, default=PREFILTER_K,
        help="Number of candidates forwarded to semantic re-ranker.",
    )
    args = parser.parse_args(argv)

    # ── Load job description ───────────────────────────────────────────────
    if args.jd:
        jd_path = Path(args.jd)
        if not jd_path.exists():
            sys.exit(f"[ERROR] Job description file not found: {args.jd}")
        jd_text = jd_path.read_text(encoding="utf-8")
        print(f"Job description loaded from: {args.jd}")
    else:
        jd_text = DEFAULT_JD
        print("Job description: built-in default (Senior AI/ML Engineer).")

    jd_parsed = parse_jd(jd_text)
    print(
        f"JD parsed  →  YOE range: [{jd_parsed['yoe_min']:.0f}, {jd_parsed['yoe_max']:.0f}]  |  "
        f"{len(jd_parsed['skill_kws'])} skill keywords extracted"
    )

    # ── Load candidates ────────────────────────────────────────────────────
    candidates = load_candidates(args.candidates)

    # ── Run pipeline ───────────────────────────────────────────────────────
    results = rank_candidates(
        candidates,
        jd_parsed,
        use_embeddings=not args.no_embed,
        prefilter_k=args.top_k,
    )

    # ── Write output ───────────────────────────────────────────────────────
    write_submission(results, jd_parsed, args.out)


if __name__ == "__main__":
    main()
