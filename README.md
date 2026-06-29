# Redrob AI Hackathon 2026 — Candidate Ranking System

**Team:** Shankaracharya  
**Leader:** Sana Venkata Brahmaiah  
**GitHub:** https://github.com/Brammaayya/redrob-hackathon  
**Sandbox:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Brammaayya/redrob-hackathon/blob/main/sandbox_demo.ipynb)

---

## Overview

An intelligent candidate ranking pipeline that ranks 100,000 candidates against a job description in **~35 seconds on CPU — no GPU required**. The system goes beyond keyword matching by scoring candidates across 7 independent dimensions and integrating all 23 Redrob behavioral signals.

---

## Reproduce the Submission (Single Command)

```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

With optional JD file:
```bash
python rank.py --candidates ./candidates.jsonl --jd ./job_description.txt --out ./submission.csv
```

TF-IDF only mode (fastest, no model download needed):
```bash
python rank.py --candidates ./candidates.jsonl --no-embed --out ./submission.csv
```

---

## Setup

**Requirements:** Python 3.11+, 16 GB RAM, CPU-only (no GPU needed).

```bash
pip install -r requirements.txt
```

**Dependencies** (`requirements.txt`):
```
numpy>=1.24.0
scikit-learn>=1.4.0
sentence-transformers>=2.7.0   # optional — falls back to TF-IDF if unavailable
tqdm>=4.66.0
```

On first run `sentence-transformers` downloads `all-MiniLM-L6-v2` (~90 MB). If the download fails (e.g. no network), the system automatically falls back to TF-IDF scoring — no action needed.

---

## Pipeline Architecture

```
candidates.jsonl (100K)  +  job_description.txt
         │
         ▼
Stage 1  TF-IDF Pre-filter   (sklearn bigram TF-IDF, 60K features)
         → cosine similarity → Top-1000 candidates  [O(n)]
         │
         ▼
Stage 2  Semantic Re-rank    (all-MiniLM-L6-v2, 384-dim)
         → cosine similarity on Top-1000
         │
         ▼
Stage 3  Feature Scoring     (7 independent scorers)
         Skills (0.18) · Experience (0.10) · Engagement (0.15)
         CareerQuality (0.17) · Location (0.05) · Quality (0.05)
         + TF-IDF (0.12) + Semantic (0.18)
         │
         ▼
Stage 4  Weighted Ensemble   → raw score per candidate
         │
         ▼
Stage 5  Normalise to (0.5, 0.999] + ε-nudge for strict non-increase
         + build_reasoning() → traceable explanation per candidate
         │
         ▼
submission.csv  (100 rows: rank · score · reasoning)
```

**Ensemble weights** (sum = 1.0):

| Component      | Weight |
|----------------|--------|
| Semantic       | 0.18   |
| Skills         | 0.18   |
| Career Quality | 0.17   |
| Engagement     | 0.15   |
| TF-IDF         | 0.12   |
| Experience     | 0.10   |
| Quality        | 0.05   |
| Location       | 0.05   |

---

## Key Design Decisions

| Signal | Implementation |
|--------|---------------|
| **Consulting disqualifier** | Candidates whose entire career is at TCS/Infosys/Wipro/Accenture/Cognizant etc. receive `career_quality = 0.04` (effectively last) |
| **Honeypot detection** | Expert/Advanced skills with `duration_months = 0` flagged; >30% such skills → 0.5× penalty |
| **Sentinel correction** | `offer_acceptance_rate = -1` treated as 0.50 neutral; `github_activity_score = -1` treated as 0.0 |
| **23 Redrob signals** | All behavioral signals integrated: `recruiter_response_rate`, `open_to_work`, `interview_completion_rate`, `avg_response_time_hours`, `saved_by_recruiters_30d`, etc. |
| **Tie-breaking** | `numpy.lexsort` — primary: `-score`, secondary: `candidate_id` ascending (deterministic) |

---

## Output Validation

```bash
python validate_submission.py submission.csv
# → Submission is valid.
```

Verified stats on `Shankaracharya.csv` / `Shankaracharya_ranked_candidates.xlsx`:
- 100 rows, ranks 1–100, all unique candidate IDs
- All IDs exist in `candidates.jsonl`
- Scores strictly non-increasing (100/100 distinct values at 4dp)
- 100/100 unique reasoning strings
- 0% honeypot rate in Top-100 (limit: ≤10%)
- 95/100 candidates in India
- Runtime: ~35 seconds on CPU

The XLSX file (`Shankaracharya_ranked_candidates.xlsx`) contains two sheets:
- **Ranked Candidates** — all 100 rows with purple header, top-10 highlighted in green, frozen header, auto-filter
- **Summary** — team info, score range, top candidate, key quality metrics

---

## Files

| File | Description |
|------|-------------|
| `rank.py` | Main ranking script (~600 lines) |
| `Shankaracharya.csv` | Top-100 ranked candidates — CSV submission file |
| `Shankaracharya_ranked_candidates.xlsx` | Top-100 ranked candidates — styled XLSX with Summary sheet |
| `requirements.txt` | Python dependencies |
| `job_description.txt` | Redrob JD used for scoring |
| `submission_metadata.yaml` | Submission portal metadata |
| `sandbox_demo.ipynb` | Google Colab sandbox notebook |
| `validate_submission.py` | Official validator (provided by Redrob) |

---

## Compute Constraints

- **No hosted LLM API calls** (no OpenAI, Anthropic, Gemini, Cohere)
- **No GPU** — fully CPU-only
- **Runtime:** ~35 s on CPU (TF-IDF mode); ~80 s with embedding attempt + fallback
- **Memory:** <4 GB peak (TF-IDF sparse matrix on 100K candidates)
- Tested on 16 GB CPU-only machine — well within the 5-minute constraint
