# AI Resume Intelligence & ATS Screener

An integrated resume parsing and candidate-to-job matching application built with Streamlit. It accepts PDF/DOCX resumes, extracts structured candidate information, compares job-related skills and text against a job description, ranks candidates, and generates downloadable PDF reports.

## Features

| Feature | Details |
|---|---|
| Resume parsing | PDF and DOCX extraction; name, email, phone, LinkedIn, GitHub, skills, education, experience and certifications |
| Skill matching | Job-description skills, matched skills and missing skills |
| TF-IDF matching | Word and bigram TF-IDF cosine similarity between resume text and job description |
| Explainable score | 65% job-related skill match + 35% TF-IDF similarity when JD skills are identified |
| Candidate ranking | Multi-resume ranking with score breakdowns |
| Document quality | Section completeness and contact-field presence shown separately; not included in candidate ranking |
| Reports | Per-candidate PDF report and interactive charts |
| Privacy controls | Session-only analysis, clear-results control, 25-file cap and 10 MB per-file cap |

## Scoring methodology

When the job description contains skills from the configured skills vocabulary, the score is:

- **65% Skill match:** proportion of JD skills found in the resume.
- **35% TF-IDF similarity:** cosine similarity between resume text and job-description text.

When no known skills are found in the JD, the application uses TF-IDF similarity alone instead of incorrectly awarding a perfect skill score. Contact information and section completeness are displayed as document-quality indicators and do not influence candidate ranking.

This is a decision-support prototype, not an automated hiring decision-maker. Scores can reflect vocabulary and formatting differences and should never be used as the sole basis for hiring. Do not add protected characteristics or proxies to the scoring vocabulary. Review results with a human and validate the system on representative, consented resumes before operational use.

## Run locally

```bash
cd resume_parser
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

The spaCy model is optional for name extraction; the parser falls back to the first suitable non-empty line when it is unavailable.

## Deploy on Streamlit Community Cloud

1. Select this repository.
2. Set **Main file path** to `resume_parser/app.py`.
3. Set the app's Python version to 3.11 or a version supported by the pinned dependencies.
4. Streamlit installs dependencies from `resume_parser/requirements.txt`.
5. After deployment, upload a text-based PDF or DOCX and test against a sample job description.

Existing deployment: https://resume-screener-1st.streamlit.app/

## Project structure

```
resume_parser/
├── app.py
├── parser.py
├── ats.py
├── utils.py
├── skills.csv
└── requirements.txt
```

## Known limitations

- Scanned/image-only PDFs are not OCR-processed; use selectable-text PDFs or OCR them before upload.
- Parsing accuracy varies with resume layout, columns, tables and unusual formatting.
- spaCy NER is optional; name extraction uses a heuristic fallback.
- The Streamlit session is temporary. Do not upload sensitive candidate documents to a public demonstration without consent and an appropriate retention policy.
- No resumes are intentionally written to persistent storage by the app.

## Related original screening implementation

The companion repository `Resume-Screening-For-Company-s` contains a separate PDF screening prototype with TF-IDF and optional Sentence Transformers. This deployed parser/ATS app is the integrated portfolio entry point; the companion repository is retained as related implementation history.

## License

MIT
