"""
parser.py — Resume text extraction and structured field parsing.

Supports PDF (pdfplumber + PyPDF2 fallback) and DOCX files.
Uses spaCy for NER and regex for structured fields.
"""

import re
import io
import logging
from pathlib import Path
from typing import Optional

import pdfplumber
import PyPDF2
import spacy
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Load spaCy model (falls back gracefully if not installed)
# ---------------------------------------------------------------------------
try:
    nlp = spacy.load("en_core_web_sm")
    SPACY_AVAILABLE = True
except OSError:
    logger.warning(
        "spaCy model 'en_core_web_sm' not found. "
        "Run: python -m spacy download en_core_web_sm"
    )
    nlp = None
    SPACY_AVAILABLE = False


# ---------------------------------------------------------------------------
# Skills list loader
# ---------------------------------------------------------------------------
def load_skills(csv_path: str = "skills.csv") -> list[str]:
    """Load skill keywords from a CSV file (one skill per row, column 'skill')."""
    try:
        df = pd.read_csv(csv_path)
        skills = df["skill"].dropna().str.strip().tolist()
        return [s for s in skills if s]
    except Exception as e:
        logger.warning(f"Could not load skills.csv: {e}. Using built-in fallback list.")
        return _fallback_skills()


def _fallback_skills() -> list[str]:
    return [
        "Python", "Java", "JavaScript", "TypeScript", "C", "C++", "C#",
        "React", "Angular", "Vue", "Node.js", "Django", "Flask", "FastAPI",
        "SQL", "NoSQL", "PostgreSQL", "MySQL", "MongoDB", "Redis",
        "Docker", "Kubernetes", "AWS", "Azure", "GCP", "Terraform",
        "Machine Learning", "Deep Learning", "NLP", "TensorFlow", "PyTorch",
        "Scikit-learn", "Pandas", "NumPy", "Spark", "Hadoop", "Kafka",
        "Git", "Linux", "Agile", "Scrum", "REST", "GraphQL", "Microservices",
        "CI/CD", "Jenkins", "Ansible", "Tableau", "Power BI",
    ]


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------
def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract raw text from a PDF.
    Tries pdfplumber first; falls back to PyPDF2 if pdfplumber yields nothing.
    """
    text = ""

    # Attempt 1: pdfplumber (better layout preservation)
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        logger.warning(f"pdfplumber extraction failed: {e}")

    # Attempt 2: PyPDF2 fallback
    if not text.strip():
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except Exception as e:
            logger.error(f"PyPDF2 extraction also failed: {e}")

    return text.strip()


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract raw text from a DOCX file."""
    try:
        from docx import Document
        doc = Document(io.BytesIO(file_bytes))
        return "\n".join(para.text for para in doc.paragraphs if para.text.strip())
    except Exception as e:
        logger.error(f"DOCX extraction failed: {e}")
        return ""


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Route extraction to the correct handler based on file extension."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_bytes)
    elif ext in (".doc", ".docx"):
        return extract_text_from_docx(file_bytes)
    else:
        # Try decoding as plain text
        try:
            return file_bytes.decode("utf-8", errors="ignore")
        except Exception:
            return ""


# ---------------------------------------------------------------------------
# Field extraction helpers
# ---------------------------------------------------------------------------
def extract_email(text: str) -> str:
    """Return the first email address found in text."""
    pattern = r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"
    match = re.search(pattern, text)
    return match.group(0) if match else ""


def extract_phone(text: str) -> str:
    """Return the first phone number found in text (various formats)."""
    patterns = [
        r"\+?\d{1,3}[-.\s]?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}",
        r"\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}",
        r"\d{10,12}",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(0).strip()
    return ""


def extract_linkedin(text: str) -> str:
    """Return the first LinkedIn profile URL found in text."""
    pattern = r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_\-]+"
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(0) if match else ""


def extract_github(text: str) -> str:
    """Return the first GitHub profile URL found in text."""
    pattern = r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_\-]+"
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(0) if match else ""


def extract_name(text: str) -> str:
    """
    Attempt to extract the candidate's name.
    Strategy: spaCy PERSON entity on first ~300 chars, fallback to first non-blank line.
    """
    header = text[:300]

    if SPACY_AVAILABLE and nlp:
        doc = nlp(header)
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                return ent.text.strip()

    # Fallback: return first non-blank line that isn't an email/phone
    for line in text.splitlines():
        line = line.strip()
        if (
            line
            and not re.search(r"[@\d\(\)\+\-\.]", line[:6])
            and len(line.split()) <= 6
            and len(line) > 3
        ):
            return line
    return ""


def extract_skills(text: str, skills_list: list[str]) -> list[str]:
    """
    Return skills from skills_list that appear in the resume text.
    Case-insensitive whole-word matching.
    """
    text_lower = text.lower()
    found = []
    for skill in skills_list:
        # Build a pattern that handles multi-word skills
        escaped = re.escape(skill.lower())
        pattern = r"(?<![a-z0-9\-])" + escaped + r"(?![a-z0-9\-])"
        if re.search(pattern, text_lower):
            found.append(skill)
    return list(dict.fromkeys(found))  # preserve order, deduplicate


def extract_section(text: str, section_names: list[str]) -> str:
    """
    Generic section extractor.
    Finds a section header and returns everything until the next section header.
    """
    section_pattern = "|".join(re.escape(s) for s in section_names)
    next_section_pattern = (
        r"\n(?:EDUCATION|EXPERIENCE|WORK EXPERIENCE|EMPLOYMENT|SKILLS|PROJECTS|"
        r"CERTIFICATIONS|CERTIFICATES|AWARDS|PUBLICATIONS|INTERESTS|SUMMARY|"
        r"OBJECTIVE|PROFILE|CONTACT|REFERENCES|LANGUAGES|VOLUNTEER)\b"
    )

    # Find the start of the requested section
    match = re.search(
        rf"(?i)(?:^|\n)({section_pattern})[:\s]*\n", text
    )
    if not match:
        return ""

    start = match.end()
    end_match = re.search(next_section_pattern, text[start:], re.IGNORECASE)
    end = start + end_match.start() if end_match else len(text)
    return text[start:end].strip()


def extract_education(text: str) -> str:
    return extract_section(
        text,
        ["EDUCATION", "ACADEMIC BACKGROUND", "ACADEMIC QUALIFICATIONS", "QUALIFICATIONS"],
    )


def extract_experience(text: str) -> str:
    return extract_section(
        text,
        [
            "EXPERIENCE", "WORK EXPERIENCE", "PROFESSIONAL EXPERIENCE",
            "EMPLOYMENT HISTORY", "EMPLOYMENT", "WORK HISTORY",
        ],
    )


def extract_certifications(text: str) -> str:
    return extract_section(
        text,
        [
            "CERTIFICATIONS", "CERTIFICATES", "LICENSES",
            "PROFESSIONAL CERTIFICATIONS", "ACCREDITATIONS",
        ],
    )


# ---------------------------------------------------------------------------
# Main parse function
# ---------------------------------------------------------------------------
def parse_resume(file_bytes: bytes, filename: str, skills_list: Optional[list[str]] = None) -> dict:
    """
    Full resume parse pipeline.

    Returns a dict with all extracted fields.
    """
    if skills_list is None:
        skills_list = load_skills()

    raw_text = extract_text(file_bytes, filename)
    if not raw_text:
        return {
            "raw_text": "",
            "name": "",
            "email": "",
            "phone": "",
            "linkedin": "",
            "github": "",
            "skills": [],
            "education": "",
            "experience": "",
            "certifications": "",
            "error": "Could not extract text from file.",
        }

    return {
        "raw_text": raw_text,
        "filename": filename,
        "name": extract_name(raw_text),
        "email": extract_email(raw_text),
        "phone": extract_phone(raw_text),
        "linkedin": extract_linkedin(raw_text),
        "github": extract_github(raw_text),
        "skills": extract_skills(raw_text, skills_list),
        "education": extract_education(raw_text),
        "experience": extract_experience(raw_text),
        "certifications": extract_certifications(raw_text),
        "error": None,
    }
