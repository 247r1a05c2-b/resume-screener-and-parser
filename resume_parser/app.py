"""
app.py — Main Streamlit entry point for the AI Resume Parser & ATS Screener.

Run with:  streamlit run app.py
"""

import io
import time
import logging
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

from parser import parse_resume, load_skills
from ats import compute_ats_score, rank_candidates
from utils import (
    gauge_chart,
    skill_match_bar,
    keyword_frequency_chart,
    radar_chart,
    ranking_bar,
    generate_pdf_report,
    format_skills_chips,
    score_label,
    score_color,
    BRAND_COLOR,
    SUCCESS_COLOR,
    DANGER_COLOR,
    WARNING_COLOR,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Resume ATS Screener",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — dark-mode-aware, responsive, professional
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* ---- Import font ---- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ---- Hide default Streamlit chrome ---- */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }

    /* ---- Page background ---- */
    .stApp { background: linear-gradient(135deg, #0F0C29, #302B63, #24243E); }
    .main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px; }

    /* ---- Sidebar ---- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        border-right: 1px solid rgba(255,255,255,0.07);
    }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }

    /* ---- Metric cards ---- */
    .metric-card {
        background: rgba(255,255,255,0.06);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 16px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover { transform: translateY(-3px); box-shadow: 0 8px 30px rgba(79,70,229,0.35); }
    .metric-card h1 { font-size: 2.6rem; font-weight: 700; margin: 0; line-height: 1.1; }
    .metric-card p  { font-size: 0.85rem; opacity: 0.75; margin: 0.3rem 0 0; }
    .metric-card .label { font-size: 0.78rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.55; }

    /* ---- Section headers ---- */
    .section-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #a5b4fc;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
        margin-top: 0.2rem;
        border-bottom: 1px solid rgba(165,180,252,0.2);
        padding-bottom: 0.35rem;
    }

    /* ---- Info card ---- */
    .info-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 1rem 1.3rem;
        margin-bottom: 0.7rem;
    }
    .info-row { display: flex; gap: 8px; margin-bottom: 6px; align-items: baseline; }
    .info-label { font-size: 0.78rem; font-weight: 600; color: #818cf8; min-width: 90px; text-transform: uppercase; letter-spacing: 0.06em; }
    .info-value { font-size: 0.93rem; color: #e2e8f0; word-break: break-all; }

    /* ---- Skill chips ---- */
    .chip-matched { background:#065f46!important; color:#6ee7b7!important; border:1px solid #34d399!important; }
    .chip-missing  { background:#7f1d1d!important; color:#fca5a5!important; border:1px solid #f87171!important; }
    .chip {
        display: inline-block; padding: 3px 12px; border-radius: 999px;
        margin: 3px; font-size: 0.82rem; font-weight: 500;
    }

    /* ---- Upload zone ---- */
    [data-testid="stFileUploader"] {
        border: 2px dashed rgba(99,102,241,0.5);
        border-radius: 12px;
        padding: 0.5rem;
        background: rgba(99,102,241,0.06);
    }

    /* ---- Buttons ---- */
    .stButton > button {
        background: linear-gradient(135deg, #4F46E5, #7C3AED);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.95rem;
        padding: 0.55rem 1.6rem;
        transition: all 0.2s;
        box-shadow: 0 4px 15px rgba(79,70,229,0.4);
    }
    .stButton > button:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(79,70,229,0.55); }

    /* ---- Tabs ---- */
    .stTabs [data-baseweb="tab-list"] { gap: 6px; background: transparent; }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255,255,255,0.06);
        border-radius: 8px;
        color: #a5b4fc;
        font-weight: 500;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #4F46E5, #7C3AED) !important;
        color: white !important;
        border: none !important;
    }

    /* ---- Text inputs & textareas ---- */
    .stTextArea textarea, .stTextInput input {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
    }

    /* ---- Expander ---- */
    .streamlit-expanderHeader {
        background: rgba(255,255,255,0.04);
        border-radius: 8px;
        color: #a5b4fc !important;
        font-weight: 500;
    }

    /* ---- Progress bar ---- */
    .stProgress > div > div { background: linear-gradient(90deg, #4F46E5, #7C3AED); border-radius: 999px; }

    /* ---- Divider ---- */
    hr { border-color: rgba(255,255,255,0.08) !important; }

    /* ---- Responsive ---- */
    @media (max-width: 768px) {
        .metric-card h1 { font-size: 1.8rem; }
        .main .block-container { padding-left: 0.8rem; padding-right: 0.8rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
def _init_state():
    defaults = {
        "results": [],          # list of {parsed, ats, filename}
        "ranking": [],
        "jd_text": "",
        "analyzed": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()

# ---------------------------------------------------------------------------
# Load skills (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_skills():
    return load_skills("skills.csv")


SKILLS_LIST = get_skills()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎯 ATS Screener")
    st.markdown("---")

    st.markdown("### 📄 Upload Resumes")
    uploaded_files = st.file_uploader(
        "PDF or DOCX (multiple allowed)",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    st.markdown("### 📋 Job Description")
    jd_text = st.text_area(
        "Paste the full job description here",
        height=220,
        placeholder="Paste job description here...\n\nInclude required skills, responsibilities, and qualifications for the best ATS match.",
        label_visibility="collapsed",
    )
    st.session_state["jd_text"] = jd_text

    analyze_btn = st.button("🔍 Analyze Resumes", use_container_width=True, type="primary")
    if st.button("🧹 Clear session results", use_container_width=True):
        st.session_state["results"] = []
        st.session_state["ranking"] = []
        st.session_state["jd_text"] = ""
        st.session_state["analyzed"] = False
        st.rerun()

    st.caption("Maximum 25 files · 10 MB per file · PDF/DOCX only")
    st.caption("Results are session-only. Clear them before leaving a shared device.")

    st.markdown("---")
    st.markdown("#### ℹ️ How it works")
    st.markdown(
        """
        1. **Upload** one or more resumes
        2. **Paste** the job description
        3. **Click Analyze** to score
        4. **Download** the PDF report
        """,
        unsafe_allow_html=False,
    )

    st.markdown("---")
    st.caption("AI Resume Intelligence v2.0  •  Parsing · TF-IDF · Skill Matching · Streamlit")


# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div style="text-align:center;padding:1.2rem 0 0.5rem;">
        <h1 style="font-size:2.4rem;font-weight:800;
                   background:linear-gradient(135deg,#a5b4fc,#818cf8,#c4b5fd);
                   -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                   margin:0;">
            AI Resume Parser & ATS Screener
        </h1>
        <p style="color:#94a3b8;font-size:1rem;margin-top:0.4rem;">
            Upload resumes · Match against job descriptions · Rank candidates instantly
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("<br>", unsafe_allow_html=True)
st.info(
    "Decision-support prototype only. Scores reflect job-related skill overlap and "
    "TF-IDF text similarity; they are not a measure of a person's overall ability. "
    "Contact details and section completeness are shown separately and do not affect ranking. "
    "Do not use this score as the sole basis for hiring."
)


# ---------------------------------------------------------------------------
# Analysis pipeline
# ---------------------------------------------------------------------------
def run_analysis(files, jd: str):
    """Parse resumes and compute ATS scores; store results in session_state."""
    if len(files) > 25:
        st.error("Please upload no more than 25 resumes at a time.")
        return

    results = []
    progress = st.progress(0, text="Parsing resumes…")

    for i, f in enumerate(files):
        file_bytes = f.getvalue()
        if len(file_bytes) > 10 * 1024 * 1024:
            st.warning(f"Skipped {f.name}: file exceeds the 10 MB limit.")
            continue
        progress.progress(
            int((i / len(files)) * 60),
            text=f"Parsing {f.name} ({i+1}/{len(files)})…",
        )
        parsed = parse_resume(file_bytes, f.name, SKILLS_LIST)
        if parsed.get("error"):
            st.warning(f"Skipped {f.name}: {parsed['error']}")
            continue

        progress.progress(
            int((i / len(files)) * 60 + 30),
            text=f"Scoring {f.name}…",
        )
        ats = compute_ats_score(parsed, jd, SKILLS_LIST)

        results.append({
            "filename": f.name,
            "parsed": parsed,
            "ats": ats,
        })

    progress.progress(100, text="Done!")
    time.sleep(0.4)
    progress.empty()

    if not results:
        st.session_state["results"] = []
        st.session_state["ranking"] = []
        st.session_state["analyzed"] = False
        st.error("No readable PDF/DOCX resumes were found. Scanned PDFs without selectable text need OCR before upload.")
        return

    ranked = rank_candidates(
        [{"filename": r["filename"], "name": r["parsed"].get("name", ""), "ats_score": r["ats"]["ats_score"]}
         for r in results]
    )

    # Attach rank back to results
    rank_map = {r["filename"]: r["rank"] for r in ranked}
    for r in results:
        r["rank"] = rank_map.get(r["filename"], 0)

    st.session_state["results"] = sorted(results, key=lambda x: x["rank"])
    st.session_state["ranking"] = ranked
    st.session_state["analyzed"] = True


if analyze_btn:
    if not uploaded_files:
        st.warning("⚠️  Please upload at least one resume.")
    elif not jd_text.strip():
        st.warning("⚠️  Please paste a job description.")
    else:
        run_analysis(uploaded_files, jd_text)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
if st.session_state["analyzed"] and st.session_state["results"]:
    results = st.session_state["results"]
    num = len(results)

    # ---- Summary metrics ----
    avg_ats = round(sum(r["ats"]["ats_score"] for r in results) / num, 1)
    top_score = max(r["ats"]["ats_score"] for r in results)
    top_candidate = next(
        r["parsed"].get("name") or r["filename"]
        for r in results if r["ats"]["ats_score"] == top_score
    )
    avg_skill_match = round(sum(r["ats"]["skill_match_pct"] for r in results) / num, 1)

    c1, c2, c3, c4 = st.columns(4)
    for col, val, label, sub in [
        (c1, num, "Resumes Analyzed", "uploaded"),
        (c2, f"{avg_ats}", "Avg ATS Score", "out of 100"),
        (c3, f"{top_score}", "Top Score", top_candidate),
        (c4, f"{avg_skill_match}%", "Avg Skill Match", "vs job description"),
    ]:
        col.markdown(
            f"""<div class="metric-card">
                <div class="label">{label}</div>
                <h1 style="color:{BRAND_COLOR};">{val}</h1>
                <p>{sub}</p>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ---- Ranking chart (multi-resume only) ----
    if num > 1:
        st.markdown('<div class="section-header">📊 Candidate Ranking</div>', unsafe_allow_html=True)
        st.plotly_chart(
            ranking_bar(st.session_state["ranking"]),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("<br>", unsafe_allow_html=True)

    # ---- Per-candidate tabs ----
    tab_labels = [
        f"{'🥇' if r['rank']==1 else '📄'} {r['parsed'].get('name') or r['filename']}"
        for r in results
    ]
    tabs = st.tabs(tab_labels)

    for tab, result in zip(tabs, results):
        parsed = result["parsed"]
        ats = result["ats"]
        fname = result["filename"]

        with tab:
            # Error guard
            if parsed.get("error"):
                st.error(f"❌ Could not parse this file: {parsed['error']}")
                continue

            # ── Row 1: Gauge + Info ──
            col_gauge, col_info = st.columns([1, 1.4], gap="large")

            with col_gauge:
                st.plotly_chart(
                    gauge_chart(ats["ats_score"]),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
                # Score label badge
                label = score_label(ats["ats_score"])
                color = score_color(ats["ats_score"])
                st.markdown(
                    f'<div style="text-align:center;">'
                    f'<span style="background:{color};color:white;padding:4px 18px;'
                    f'border-radius:999px;font-weight:600;font-size:0.95rem;">'
                    f'{label}</span></div>',
                    unsafe_allow_html=True,
                )
                st.markdown("<br>", unsafe_allow_html=True)

                # Radar sub-scores
                st.plotly_chart(
                    radar_chart({
                        "Skill Match": ats["skill_match_pct"],
                        "Keywords": ats["keyword_score"],
                        "Sections": ats["section_score"],
                        "Contact": ats["contact_score"],
                    }),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

            with col_info:
                # ── Candidate info card ──
                st.markdown('<div class="section-header">👤 Candidate Profile</div>', unsafe_allow_html=True)
                fields = [
                    ("Name", parsed.get("name") or "—"),
                    ("Email", parsed.get("email") or "—"),
                    ("Phone", parsed.get("phone") or "—"),
                    ("LinkedIn", parsed.get("linkedin") or "—"),
                    ("GitHub", parsed.get("github") or "—"),
                ]
                rows_html = "".join(
                    f'<div class="info-row"><span class="info-label">{lbl}</span>'
                    f'<span class="info-value">{val}</span></div>'
                    for lbl, val in fields
                )
                st.markdown(f'<div class="info-card">{rows_html}</div>', unsafe_allow_html=True)

                # ── Sub-score breakdown ──
                st.markdown('<div class="section-header">📈 Score Breakdown</div>', unsafe_allow_html=True)
                for metric, val in [
                    ("Skill Match", ats["skill_match_pct"]),
                    ("Keyword Density", ats["keyword_score"]),
                    ("Section Completeness", ats["section_score"]),
                    ("Contact Info", ats["contact_score"]),
                ]:
                    pct = int(val)
                    bar_color = score_color(pct)
                    st.markdown(
                        f'<div style="margin-bottom:10px;">'
                        f'<div style="display:flex;justify-content:space-between;'
                        f'font-size:0.85rem;color:#c7d2fe;margin-bottom:3px;">'
                        f'<span>{metric}</span><span style="font-weight:600;color:{bar_color};">{val:.1f}%</span>'
                        f'</div>'
                        f'<div style="background:rgba(255,255,255,0.08);border-radius:999px;height:7px;">'
                        f'<div style="width:{pct}%;background:{bar_color};height:7px;'
                        f'border-radius:999px;transition:width 0.5s;"></div></div></div>',
                        unsafe_allow_html=True,
                    )

            st.markdown("---")

            # ── Row 2: Skill Match Chart ──
            st.markdown('<div class="section-header">🎯 Skill Match Overview</div>', unsafe_allow_html=True)
            st.plotly_chart(
                skill_match_bar(ats["matched_skills"], ats["missing_skills"]),
                use_container_width=True,
                config={"displayModeBar": False},
            )

            # ── Skill chips ──
            skill_col1, skill_col2 = st.columns(2)
            with skill_col1:
                st.markdown("**✅ Matched Skills**")
                if ats["matched_skills"]:
                    chips = "".join(
                        f'<span class="chip chip-matched">{s}</span>'
                        for s in ats["matched_skills"]
                    )
                    st.markdown(chips, unsafe_allow_html=True)
                else:
                    st.markdown("_No matched skills from job description._")

            with skill_col2:
                st.markdown("**❌ Missing Skills**")
                if ats["missing_skills"]:
                    chips = "".join(
                        f'<span class="chip chip-missing">{s}</span>'
                        for s in ats["missing_skills"]
                    )
                    st.markdown(chips, unsafe_allow_html=True)
                else:
                    st.markdown("_All required skills matched! 🎉_")

            st.markdown("---")

            # ── Row 3: Keyword frequency chart ──
            if not ats["keyword_df"].empty:
                st.markdown('<div class="section-header">🔑 JD Keyword Coverage</div>', unsafe_allow_html=True)
                st.plotly_chart(
                    keyword_frequency_chart(ats["keyword_df"]),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

            st.markdown("---")

            # ── Row 4: Resume sections ──
            exp_col1, exp_col2 = st.columns(2)
            with exp_col1:
                with st.expander("🎓 Education", expanded=False):
                    content = parsed.get("education", "").strip()
                    st.markdown(content if content else "_Not detected_")

                with st.expander("📜 Certifications", expanded=False):
                    content = parsed.get("certifications", "").strip()
                    st.markdown(content if content else "_Not detected_")

            with exp_col2:
                with st.expander("💼 Work Experience", expanded=False):
                    content = parsed.get("experience", "").strip()
                    st.markdown(content if content else "_Not detected_")

                with st.expander("🛠️ All Skills on Resume", expanded=False):
                    skills = parsed.get("skills", [])
                    if skills:
                        chips = "".join(
                            f'<span class="chip" style="background:rgba(99,102,241,0.25);'
                            f'color:#a5b4fc;border:1px solid rgba(99,102,241,0.4);">{s}</span>'
                            for s in skills
                        )
                        st.markdown(chips, unsafe_allow_html=True)
                    else:
                        st.markdown("_No skills detected_")

            st.markdown("---")

            # ── Row 5: Raw text & Download ──
            dl_col, raw_col = st.columns([1, 2])
            with dl_col:
                st.markdown("#### 📥 Download Report")
                st.markdown("Get a full PDF summary of this analysis.")
                try:
                    pdf_bytes = generate_pdf_report(parsed, ats, fname)
                    st.download_button(
                        label="⬇️ Download PDF Report",
                        data=pdf_bytes,
                        file_name=f"ATS_Report_{Path(fname).stem}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                except Exception as e:
                    st.error(f"PDF generation error: {e}")

            with raw_col:
                with st.expander("📄 View Raw Extracted Text", expanded=False):
                    raw = parsed.get("raw_text", "")
                    st.text_area(
                        "Extracted Text",
                        value=raw[:3000] + ("…" if len(raw) > 3000 else ""),
                        height=200,
                        label_visibility="collapsed",
                    )

elif not st.session_state["analyzed"]:
    # ---- Landing placeholder ----
    st.markdown(
        """
        <div style="text-align:center;padding:3rem 1rem;
                    background:rgba(255,255,255,0.03);
                    border:1px dashed rgba(255,255,255,0.12);
                    border-radius:16px;">
            <div style="font-size:4rem;">🎯</div>
            <h3 style="color:#a5b4fc;margin:0.5rem 0;">Ready to screen resumes?</h3>
            <p style="color:#64748b;max-width:480px;margin:0.5rem auto;">
                Upload one or more resumes (PDF/DOCX) and paste a job description
                in the sidebar, then hit <strong style="color:#818cf8;">Analyze</strong>.
            </p>
            <br>
            <div style="display:flex;justify-content:center;gap:2rem;flex-wrap:wrap;">
                <div style="color:#64748b;font-size:0.9rem;">📄 Multi-resume upload</div>
                <div style="color:#64748b;font-size:0.9rem;">📊 ATS scoring</div>
                <div style="color:#64748b;font-size:0.9rem;">🏆 Candidate ranking</div>
                <div style="color:#64748b;font-size:0.9rem;">⬇️ PDF report</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
