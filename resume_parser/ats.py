"""
ats.py — ATS (Applicant Tracking System) scoring engine.

Compares a parsed resume against a job description and returns:
- ATS score  (0–100)
- Skill match percentage
- Matched skills
- Missing skills
- Keyword density breakdown
- Section completeness score
"""

import re
import math
import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Weight configuration (must sum to 100)
# ---------------------------------------------------------------------------
WEIGHTS = {
    "skill_match": 45,       # Skills found in both resume and JD
    "keyword_density": 25,   # General keyword overlap (non-skill words)
    "section_completeness": 20,  # Presence of key resume sections
    "contact_info": 10,      # Completeness of contact information
}

IMPORTANT_SECTIONS = ["education", "experience", "skills", "certifications"]
CONTACT_FIELDS = ["name", "email", "phone"]


# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------
def _tokenize(text: str) -> list[str]:
    """Lowercase, remove punctuation, split into tokens. Filter short words."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    return [t for t in tokens if len(t) > 2]


def _extract_jd_skills(jd_text: str, skills_list: list[str]) -> list[str]:
    """Extract skills mentioned in the job description."""
    jd_lower = jd_text.lower()
    found = []
    for skill in skills_list:
        escaped = re.escape(skill.lower())
        pattern = r"(?<![a-z0-9\-])" + escaped + r"(?![a-z0-9\-])"
        if re.search(pattern, jd_lower):
            found.append(skill)
    return found


# ---------------------------------------------------------------------------
# Scoring sub-functions
# ---------------------------------------------------------------------------
def _score_skill_match(
    resume_skills: list[str], jd_skills: list[str]
) -> tuple[float, list[str], list[str]]:
    """
    Returns (raw_score 0-1, matched_skills, missing_skills).
    Uses Jaccard-style: matched / total_jd_skills.
    """
    if not jd_skills:
        return 1.0, resume_skills, []

    resume_set = {s.lower() for s in resume_skills}
    jd_set = {s.lower() for s in jd_skills}

    matched = [s for s in jd_skills if s.lower() in resume_set]
    missing = [s for s in jd_skills if s.lower() not in resume_set]

    score = len(matched) / len(jd_set) if jd_set else 0.0
    return score, matched, missing


def _score_keyword_density(resume_text: str, jd_text: str) -> float:
    """
    TF-IDF-inspired keyword overlap.
    Returns a score 0–1 based on what fraction of JD's important keywords
    appear in the resume.
    """
    STOPWORDS = {
        "the", "and", "for", "are", "with", "you", "will", "this", "that",
        "have", "has", "been", "our", "your", "their", "from", "into",
        "more", "can", "all", "any", "but", "not", "its", "also",
        "new", "use", "used", "using", "able", "may", "well", "must",
        "work", "role", "team", "strong", "good", "experience", "skills",
    }

    jd_tokens = set(_tokenize(jd_text)) - STOPWORDS
    resume_tokens = set(_tokenize(resume_text))

    if not jd_tokens:
        return 1.0

    overlap = jd_tokens & resume_tokens
    return len(overlap) / len(jd_tokens)


def _score_section_completeness(parsed: dict) -> float:
    """Score based on how many important sections are non-empty."""
    filled = sum(
        1 for sec in IMPORTANT_SECTIONS
        if parsed.get(sec) and str(parsed[sec]).strip()
    )
    return filled / len(IMPORTANT_SECTIONS)


def _score_contact_info(parsed: dict) -> float:
    """Score based on how many contact fields are present."""
    filled = sum(
        1 for field in CONTACT_FIELDS
        if parsed.get(field) and str(parsed[field]).strip()
    )
    return filled / len(CONTACT_FIELDS)


# ---------------------------------------------------------------------------
# Keyword frequency breakdown (for UI display)
# ---------------------------------------------------------------------------
def keyword_frequency(jd_text: str, resume_text: str, top_n: int = 15) -> pd.DataFrame:
    """
    Return a DataFrame showing top JD keywords and whether they appear in resume.
    Columns: keyword, in_resume (bool), jd_count (int).
    """
    STOPWORDS = {
        "the", "and", "for", "are", "with", "you", "will", "this", "that",
        "have", "has", "been", "our", "your", "their", "from", "into",
        "more", "can", "all", "any", "but", "not", "its", "also",
        "new", "use", "used", "using", "able", "may", "well", "must",
        "work", "role", "team", "strong", "good", "experience", "skills",
    }

    jd_tokens = [t for t in _tokenize(jd_text) if t not in STOPWORDS]
    resume_set = set(_tokenize(resume_text))

    # Count frequencies in JD
    freq: dict[str, int] = {}
    for tok in jd_tokens:
        freq[tok] = freq.get(tok, 0) + 1

    rows = [
        {"keyword": k, "jd_count": v, "in_resume": k in resume_set}
        for k, v in sorted(freq.items(), key=lambda x: -x[1])[:top_n]
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Master ATS scoring function
# ---------------------------------------------------------------------------
def compute_ats_score(
    parsed_resume: dict,
    jd_text: str,
    skills_list: list[str],
) -> dict:
    """
    Compute ATS score and all sub-metrics.

    Args:
        parsed_resume: Output of parser.parse_resume()
        jd_text:       Raw job description text
        skills_list:   Master skills vocabulary

    Returns:
        Dict with keys: ats_score, skill_match_pct, matched_skills,
        missing_skills, keyword_score, section_score, contact_score,
        jd_skills, keyword_df
    """
    resume_text = parsed_resume.get("raw_text", "")
    resume_skills = parsed_resume.get("skills", [])

    # Extract JD skills
    jd_skills = _extract_jd_skills(jd_text, skills_list)

    # Sub-scores (0.0 – 1.0)
    skill_score, matched_skills, missing_skills = _score_skill_match(
        resume_skills, jd_skills
    )
    kw_score = _score_keyword_density(resume_text, jd_text)
    sec_score = _score_section_completeness(parsed_resume)
    contact_score = _score_contact_info(parsed_resume)

    # Weighted total (0–100)
    ats_score = (
        skill_score * WEIGHTS["skill_match"]
        + kw_score * WEIGHTS["keyword_density"]
        + sec_score * WEIGHTS["section_completeness"]
        + contact_score * WEIGHTS["contact_info"]
    )
    ats_score = round(min(max(ats_score, 0), 100), 1)

    # Skill match percentage
    skill_match_pct = round(skill_score * 100, 1)

    # Keyword DataFrame for chart
    kw_df = keyword_frequency(jd_text, resume_text)

    return {
        "ats_score": ats_score,
        "skill_match_pct": skill_match_pct,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "keyword_score": round(kw_score * 100, 1),
        "section_score": round(sec_score * 100, 1),
        "contact_score": round(contact_score * 100, 1),
        "jd_skills": jd_skills,
        "keyword_df": kw_df,
    }


# ---------------------------------------------------------------------------
# Candidate ranking
# ---------------------------------------------------------------------------
def rank_candidates(results: list[dict]) -> list[dict]:
    """
    Sort a list of ATS result dicts (each with 'filename' and 'ats_score')
    by ATS score descending. Adds a 'rank' field.
    """
    sorted_results = sorted(results, key=lambda x: x.get("ats_score", 0), reverse=True)
    for i, r in enumerate(sorted_results, start=1):
        r["rank"] = i
    return sorted_results
