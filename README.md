# 🎯 AI Resume Parser & ATS Screener

A production-ready Streamlit application for parsing resumes and screening candidates against a job description using an ATS (Applicant Tracking System) scoring engine.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Resume Parsing** | Extracts name, email, phone, LinkedIn, GitHub, skills, education, experience, certifications |
| **ATS Scoring** | Weighted score (0–100) across skill match, keyword density, section completeness, contact info |
| **Multi-resume Upload** | Upload and compare multiple candidates at once |
| **Candidate Ranking** | Auto-ranks all candidates by ATS score |
| **Interactive Charts** | Gauge, radar, skill match bar, keyword coverage, ranking bar |
| **PDF Report Download** | Per-candidate professional PDF report |
| **Dark Mode UI** | Sleek dark gradient design with responsive layout |

---

## 📁 Project Structure

```
resume_parser/
├── app.py              ← Streamlit UI & orchestration
├── parser.py           ← Resume text extraction & field parsing
├── ats.py              ← ATS scoring engine
├── utils.py            ← Charts, PDF generation, helpers
├── skills.csv          ← Skills vocabulary (~150 skills)
├── requirements.txt    ← Python dependencies
├── assets/             ← (optional) logo / images
└── README.md
```

---

## ⚙️ Setup & Installation (Anaconda)

### Step 1 — Create a conda environment

```bash
conda create -n ats_env python=3.11 -y
conda activate ats_env
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Download the spaCy language model

```bash
python -m spacy download en_core_web_sm
```

### Step 4 — Run the app

```bash
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`

---

## 🚀 Usage

1. **Upload** one or more resume files (PDF or DOCX) using the sidebar uploader.
2. **Paste** the full job description into the text area.
3. Click **Analyze Resumes**.
4. View:
   - ATS Score gauge + sub-score radar chart
   - Skill match overview (matched vs. missing)
   - JD keyword coverage chart
   - Candidate ranking (multi-upload)
   - Education / Experience / Certifications sections
5. Click **Download PDF Report** to save a full analysis report.

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `streamlit` | Web UI framework |
| `pdfplumber` | Primary PDF text extraction |
| `PyPDF2` | PDF fallback extractor |
| `spacy` | NER for candidate name extraction |
| `pandas` | Data handling |
| `numpy` | Numerical utilities |
| `plotly` | Interactive charts |
| `reportlab` | PDF report generation |
| `python-docx` | DOCX file support |

---

## 🔧 Customization

### Add more skills
Edit `skills.csv` — one skill per row under the `skill` column.

### Adjust ATS weights
In `ats.py`, edit the `WEIGHTS` dictionary:
```python
WEIGHTS = {
    "skill_match": 45,
    "keyword_density": 25,
    "section_completeness": 20,
    "contact_info": 10,
}
```
Values must sum to 100.

### Change the color theme
In `utils.py`, edit the color constants at the top:
```python
BRAND_COLOR = "#4F46E5"
SUCCESS_COLOR = "#10B981"
WARNING_COLOR = "#F59E0B"
DANGER_COLOR  = "#EF4444"
```

---

## 🛠️ Troubleshooting

| Problem | Solution |
|---|---|
| `OSError: [E050] Can't find model 'en_core_web_sm'` | Run `python -m spacy download en_core_web_sm` |
| `ModuleNotFoundError: No module named 'pdfplumber'` | Run `pip install -r requirements.txt` |
| PDF shows no text | The PDF may be image-based (scanned). Try a text-based PDF. |
| Name not detected | Check if the first lines of your resume contain a clear name. |
| Low ATS score | Tailor your resume to include more keywords from the job description. |

---
## Live Deployment

https://resume-screener-1st.streamlit.app/

## 📄 License

MIT — free to use and modify.
