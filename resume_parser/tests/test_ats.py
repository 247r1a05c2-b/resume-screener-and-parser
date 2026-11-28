import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ats import compute_ats_score


def test_contact_and_section_completeness_do_not_change_candidate_score():
    jd = "We need a Python developer with SQL and Flask experience."
    skills = ["Python", "SQL", "Flask"]

    sparse_profile = {
        "raw_text": "Python SQL Flask developer",
        "skills": ["Python", "SQL", "Flask"],
        "education": "",
        "experience": "",
        "certifications": "",
        "name": "",
        "email": "",
        "phone": "",
    }
    complete_profile = {
        **sparse_profile,
        "education": "B.Tech Computer Science",
        "experience": "Software Developer",
        "certifications": "Python certificate",
        "name": "Candidate",
        "email": "candidate@example.com",
        "phone": "+911234567890",
    }

    sparse_score = compute_ats_score(sparse_profile, jd, skills)
    complete_score = compute_ats_score(complete_profile, jd, skills)

    assert sparse_score["ats_score"] == complete_score["ats_score"]
    assert 0 <= sparse_score["ats_score"] <= 100


def test_skill_and_keyword_scores_are_exposed():
    parsed = {
        "raw_text": "Python developer using SQL and Flask",
        "skills": ["Python", "SQL"],
        "education": "",
        "experience": "",
        "certifications": "",
        "name": "",
        "email": "",
        "phone": "",
    }
    result = compute_ats_score(
        parsed,
        "Python developer with SQL and Flask",
        ["Python", "SQL", "Flask"],
    )

    assert result["matched_skills"] == ["Python", "SQL"]
    assert result["missing_skills"] == ["Flask"]
    assert 0 <= result["keyword_score"] <= 100
    assert 0 <= result["section_score"] <= 100
    assert 0 <= result["contact_score"] <= 100


def test_no_known_jd_skills_uses_text_similarity_without_perfect_skill_credit():
    parsed = {
        "raw_text": "A completely unrelated document about gardening.",
        "skills": [],
        "education": "",
        "experience": "",
        "certifications": "",
        "name": "",
        "email": "",
        "phone": "",
    }
    result = compute_ats_score(parsed, "Quantum flux architecture", ["Python", "SQL"])
    assert result["jd_skills"] == []
    assert result["ats_score"] == result["keyword_score"]
