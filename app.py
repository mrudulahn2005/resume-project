"""Simple Streamlit UI for CampusPe Candidate-JD Fit Classification with PDF support."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pdf_utils import extract_text_from_pdf  # noqa: E402
from predict import BUNDLE_PATH, load_bundle, predict  # noqa: E402

EVAL_PATH = PROJECT_ROOT / "models" / "eval_results.json"

PRESETS = {
    "Strong Emerging-Tech Match (Suitable)": (
        "Aarav Nair | Bengaluru | B.Tech CS, IIIT Hyderabad\n"
        "Experience: 3 years building production agentic AI services.\n"
        "Skills: Python, LangGraph, MCP (Model Context Protocol), Qdrant, FastAPI, Docker.\n"
        "Highlights: Deployed RAG + tool-calling pipelines reducing p95 latency by 35%.",
        "Hiring Agentic AI Engineer (Bengaluru)\n"
        "Requirements:\n"
        "- 2+ years software/AI engineering experience.\n"
        "- Hands-on Python, LangGraph, MCP, Qdrant, FastAPI, Docker.",
    ),
    "Missing YoE in Resume (Edge Case)": (
        "Priya Iyer | Pune | B.Tech in Computer Science\n"
        "Skills: Python, FastAPI, PostgreSQL, Docker, Redis, Pytest.\n"
        "Projects: Built low-latency REST microservices handling 15k RPM.\n"
        "Note: Exact tenure duration and start/end dates omitted.",
        "Backend Software Engineer | Hyderabad\n"
        "Mandatory Requirements:\n"
        "- Minimum 4+ years of professional experience.\n"
        "- B.Tech in Computer Science.\n"
        "- Production proficiency in Python, FastAPI, PostgreSQL, Docker.",
    ),
    "Confirmed Qualification Mismatch (Unsuitable)": (
        "Rohan Mehta | Mumbai\n"
        "Education: B.A. in History\n"
        "Experience: 1 year retail store cashier and MS Word data entry.",
        "Senior Tax & Audit Manager\n"
        "Mandatory Credentials:\n"
        "- Active CPA certification and 6+ years audit & GAAP compliance experience.",
    ),
    "Overqualified Exec for Junior IC (Edge Case)": (
        "Vikram Kulkarni | VP of Engineering | Bengaluru\n"
        "Experience: 18 years in executive P&L ownership, board reporting, managing 180+ staff.\n"
        "Note: Has not written production code in over 12 years; focused exclusively on executive leadership.",
        "Junior Hands-On Backend Developer (Entry Level, 0-1 yrs)\n"
        "Day-to-Day: 100% individual contributor coding, bug triage, unit tests in Python, FastAPI, PostgreSQL.",
    ),
}

BADGE_STYLES = {
    "Suitable": ("#e8f5e9", "#1b5e20", "Strong fit across skills, role, and eligibility (Score 70-100)."),
    "Partially Suitable": ("#fff8e1", "#8d5b00", "Partial or unverified match; review missing info or gaps (Score 40-69)."),
    "Unsuitable": ("#fdecea", "#96281b", "Confirmed mismatch on core requirements, experience, or credentials (Score 0-39)."),
}


@st.cache_resource(show_spinner="Loading CampusPe model bundle...")
def get_bundle():
    return load_bundle(BUNDLE_PATH)


@st.cache_data
def get_eval_summary():
    if EVAL_PATH.exists():
        return json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data(show_spinner="Converting PDF to text...")
def convert_pdf_cached(pdf_bytes: bytes) -> Tuple[str, Dict[str, Any]]:
    return extract_text_from_pdf(pdf_bytes)


def _handle_pdf_upload(uploaded_file, text_key: str, hash_key: str, meta_key: str) -> None:
    """Convert newly uploaded PDF in background and sync extracted text to session state."""
    if uploaded_file is None:
        st.session_state.pop(hash_key, None)
        st.session_state.pop(meta_key, None)
        return

    pdf_bytes = uploaded_file.getvalue()
    file_hash = hashlib.md5(pdf_bytes).hexdigest()
    if st.session_state.get(hash_key) != file_hash:
        try:
            text, meta = convert_pdf_cached(pdf_bytes)
            st.session_state[text_key] = text
            st.session_state[hash_key] = file_hash
            st.session_state[meta_key] = {"filename": uploaded_file.name, **meta, "error": None}
        except ValueError as err:
            st.session_state[hash_key] = file_hash
            st.session_state[meta_key] = {"filename": uploaded_file.name, "error": str(err)}


def main() -> None:
    st.set_page_config(page_title="CampusPe Candidate-JD Fit", page_icon="🎯", layout="wide")
    st.title("CampusPe Candidate–JD Fit Classifier")
    st.caption(
        "Paste text or upload PDFs (converted to cleaned text in the background) to evaluate suitability "
        "(`Suitable`, `Partially Suitable`, `Unsuitable`), matching score (0-100), and requirement gaps."
    )

    bundle = get_bundle()

    with st.sidebar:
        st.header("Settings")
        model_choice = st.radio(
            "Model",
            options=["pure_align_xgb", "pure_align_logreg"],
            format_func=lambda m: (
                "PureAlign XGBoost (Best Edge Cases)" if m == "pure_align_xgb" else "PureAlign LogReg (Best HF Macro F1)"
            ),
        )
        preset_name = st.selectbox("Load Sample Preset", options=["Custom"] + list(PRESETS.keys()), index=1)
        if st.button("Apply Preset", width="stretch") and preset_name != "Custom":
            st.session_state["resume_input"], st.session_state["jd_input"] = PRESETS[preset_name]

    if "resume_input" not in st.session_state:
        first_key = list(PRESETS.keys())[0]
        st.session_state["resume_input"], st.session_state["jd_input"] = PRESETS[first_key]

    col1, col2 = st.columns(2)
    with col1:
        resume_pdf = st.file_uploader(
            "Upload Resume PDF (optional)",
            type=["pdf"],
            key="resume_pdf_uploader",
            help="Automatically converted to cleaned text in the background.",
        )
        _handle_pdf_upload(resume_pdf, "resume_input", "last_resume_pdf_hash", "resume_pdf_meta")
        r_meta = st.session_state.get("resume_pdf_meta")
        if r_meta:
            if r_meta.get("error"):
                st.error(f"{r_meta['filename']}: {r_meta['error']}")
            else:
                st.caption(f"Converted `{r_meta['filename']}` ({r_meta['pages']} pages, {r_meta['words']} words)")
        resume_text = st.text_area("Resume Text", key="resume_input", height=230, placeholder="Paste candidate resume text or upload a PDF above...")

    with col2:
        jd_pdf = st.file_uploader(
            "Upload Job Description PDF (optional)",
            type=["pdf"],
            key="jd_pdf_uploader",
            help="Automatically converted to cleaned text in the background.",
        )
        _handle_pdf_upload(jd_pdf, "jd_input", "last_jd_pdf_hash", "jd_pdf_meta")
        j_meta = st.session_state.get("jd_pdf_meta")
        if j_meta:
            if j_meta.get("error"):
                st.error(f"{j_meta['filename']}: {j_meta['error']}")
            else:
                st.caption(f"Converted `{j_meta['filename']}` ({j_meta['pages']} pages, {j_meta['words']} words)")
        jd_text = st.text_area("Job Description Text", key="jd_input", height=230, placeholder="Paste job description text or upload a PDF above...")

    analyze_clicked = st.button("Evaluate Fit", type="primary")

    if analyze_clicked:
        if not resume_text.strip() or not jd_text.strip():
            st.warning("Please provide both Resume Text and Job Description Text (via paste or PDF upload).")
            return

        result = predict(resume_text, jd_text, model_choice=model_choice, bundle=bundle)
        pred = result["suitability"]
        score = result["matching_score"]
        probs = result["probabilities"]
        diag = result["diagnostics"]
        exp_qual = result["experience_and_qualification_assessment"]
        bg, fg, note = BADGE_STYLES[pred]

        top_l, top_r = st.columns([3, 1])
        with top_l:
            st.markdown(
                f"""
                <div style="padding: 1rem 1.25rem; border-radius: 0.6rem; background-color: {bg}; border-left: 6px solid {fg}; margin: 0.5rem 0;">
                    <div style="font-size: 0.85rem; color: {fg}; font-weight: 600;">SUITABILITY ASSESSMENT</div>
                    <div style="font-size: 1.6rem; color: {fg}; font-weight: 700;">{pred}</div>
                    <div style="font-size: 0.9rem; color: #333333; margin-top: 0.2rem;">{note}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with top_r:
            st.metric("Matching Score", f"{score:.1f} / 100")
            st.progress(min(1.0, max(0.0, score / 100.0)))

        st.subheader("Prediction Explanation")
        st.info(result["explanation"])

        sk_col, miss_col = st.columns(2)
        with sk_col:
            st.subheader("Matched Skills")
            if result["matched_skills"]:
                st.write(", ".join(f"`{s}`" for s in result["matched_skills"]))
            else:
                st.write("None detected from skill taxonomy or shared technical terms.")
        with miss_col:
            st.subheader("Missing Mandatory Requirements")
            if result["missing_mandatory_requirements"]:
                for item in result["missing_mandatory_requirements"]:
                    st.markdown(f"- {item}")
            else:
                st.success("No missing mandatory requirements detected.")

        st.subheader("Experience & Qualification Assessment")
        eq1, eq2, eq3, eq4 = st.columns(4)
        eq1.metric("Assessment Status", exp_qual["status"].replace("_", " ").title())
        eq2.metric("Resume Experience", "Not Stated" if exp_qual["resume_yoe_years"] is None else f"{exp_qual['resume_yoe_years']:g} yrs")
        eq3.metric("JD Required Experience", "Not Stated" if exp_qual["jd_required_yoe_years"] is None else f"{exp_qual['jd_required_yoe_years']:g}+ yrs")
        eq4.metric("Education Match", f"{exp_qual['resume_education']}")
        st.caption(exp_qual["summary"])

        st.subheader("Class Probabilities & Alignment Diagnostics")
        p_cols = st.columns(3)
        for col, cls_name in zip(p_cols, ["Suitable", "Partially Suitable", "Unsuitable"]):
            with col:
                st.metric(cls_name, f"{probs[cls_name]*100:.1f}%")
                st.progress(min(1.0, max(0.0, float(probs[cls_name]))))

        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("Word Cosine", f"{diag['word_cosine']:.3f}")
        d2.metric("Skill Coverage", f"{diag['skill_coverage']*100:.0f}%")
        d3.metric("YoE Gap", "N/A" if (diag["resume_missing_yoe"] or diag["jd_missing_yoe"]) else f"{diag['yoe_gap']:+.1f} yrs")
        d4.metric("Missing Resume YoE", "Yes" if diag["resume_missing_yoe"] else "No")
        d5.metric("Statutory Mismatch", "Yes" if diag["statutory_mismatch"] else "No")

    eval_data = get_eval_summary()
    if eval_data:
        with st.expander("Benchmark Summary (Entity-Disjoint Test Sets)"):
            rows = []
            for mname, mvals in eval_data["models"].items():
                rows.append({
                    "Model": mname,
                    "HF Test Acc": mvals["hf_test"]["accuracy"],
                    "HF Test Macro F1": mvals["hf_test"]["macro_f1"],
                    "Synthetic Test Acc": mvals["syn_test"]["accuracy"],
                    "Synthetic Macro F1": mvals["syn_test"]["macro_f1"],
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
