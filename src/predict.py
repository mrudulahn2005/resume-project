"""Inference utility and callable `predict(resume, job_description)` API for CampusPe.

Returns a JSON-serializable dictionary containing:
- matching_score (0-100)
- suitability ("Suitable", "Partially Suitable", or "Unsuitable")
- matched_skills
- missing_mandatory_requirements
- experience_and_qualification_assessment
- explanation
- probabilities & alignment diagnostics
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import (  # noqa: E402
    ROLE_NOUNS,
    STATUTORY_REQUIREMENTS,
    TECH_DOMAIN_SKILLS,
    PairwiseFeatureExtractor,
    _tokenize_alpha,
    extract_edu_tier,
    extract_yoe_features,
)

BUNDLE_PATH = PROJECT_ROOT / "models" / "campuspe_fit_bundle.joblib"

EDU_TIER_NAMES = {
    0: "Not Stated",
    1: "Diploma / High School",
    2: "Bachelor's Degree",
    3: "Master's Degree",
    4: "Doctorate / PhD",
}


def load_bundle(bundle_path: Path = BUNDLE_PATH) -> Dict[str, Any]:
    """Load the serialized CampusPe feature extractor and trained models."""
    return joblib.load(bundle_path)


def _extract_skill_comparison(resume_text: str, jd_text: str) -> tuple[List[str], List[str]]:
    """Identify matched skills and JD skills missing from the resume."""
    r_tokens = set(_tokenize_alpha(resume_text))
    j_tokens = set(_tokenize_alpha(jd_text))

    r_known = r_tokens & TECH_DOMAIN_SKILLS
    j_known = j_tokens & TECH_DOMAIN_SKILLS

    # Also capture capitalized/acronym technical terms present in both texts (handles unseen skills)
    r_caps = set(re.findall(r"\b[A-Z][A-Za-z0-9\+\#\.\-]{1,20}\b", resume_text))
    j_caps = set(re.findall(r"\b[A-Z][A-Za-z0-9\+\#\.\-]{1,20}\b", jd_text))
    stop_caps = {
        "The", "And", "For", "With", "You", "Our", "Role", "Team", "About", "Skills",
        "Experience", "Education", "Requirements", "Qualifications", "Summary", "Location",
        "Note", "Must", "Have", "Strong", "Minimum", "Years", "Hiring", "Looking",
        "Remote", "Hybrid", "Candidate", "Position", "Responsibilities", "Preferred",
    }
    shared_caps = {t.lower() for t in (r_caps & j_caps) if t not in stop_caps and len(t) >= 2}

    matched = sorted(r_known & j_known | shared_caps)
    missing_skills = sorted(j_known - r_known)
    return matched, missing_skills


def _assess_experience_and_qualification(
    resume_text: str,
    jd_text: str,
) -> Dict[str, Any]:
    """Evaluate experience and education alignment, separating missing info from confirmed mismatches."""
    r_yoe, r_miss_yoe = extract_yoe_features(resume_text, use_date_ranges=True)
    j_yoe, j_miss_yoe = extract_yoe_features(jd_text, use_date_ranges=False)
    r_edu = extract_edu_tier(resume_text)
    j_edu = extract_edu_tier(jd_text)

    r_low = resume_text.lower()
    j_low = jd_text.lower()

    stat_missing: List[str] = []
    for label, kws in STATUTORY_REQUIREMENTS.items():
        if any(k in j_low for k in kws) and not any(k in r_low for k in kws):
            stat_missing.append(label.upper())

    jd_entry = bool(re.search(r"\b(intern|junior|entry[- ]?level|0\s*-\s*[12]\s*yrs|fresher|campus)\b", j_low))
    res_exec = bool(re.search(r"\b(principal|staff|vp|vice president|director|executive|head of)\b", r_low))

    yoe_gap: Optional[float] = None
    if r_miss_yoe == 0 and j_miss_yoe == 0:
        yoe_gap = round(float(r_yoe - j_yoe), 2)

    missing_flags: List[str] = []
    mismatch_flags: List[str] = []

    if r_miss_yoe == 1 and j_miss_yoe == 0:
        missing_flags.append(f"Years of experience not stated in resume (JD requires {j_yoe:g}+ yrs)")
    elif yoe_gap is not None and yoe_gap < -1.0:
        mismatch_flags.append(f"Experience deficit: resume shows {r_yoe:g} yrs vs. {j_yoe:g}+ yrs required")
    elif yoe_gap is not None and yoe_gap >= 5.0 and jd_entry:
        mismatch_flags.append(f"Overqualified seniority: {r_yoe:g} yrs experience for entry/junior role ({j_yoe:g} yrs)")

    if r_edu == 0 and j_edu > 0:
        missing_flags.append(f"Formal degree not stated in resume (JD specifies {EDU_TIER_NAMES[j_edu]})")
    elif r_edu > 0 and j_edu > 0 and r_edu < j_edu:
        mismatch_flags.append(
            f"Qualification gap: resume has {EDU_TIER_NAMES[r_edu]} vs. {EDU_TIER_NAMES[j_edu]} required"
        )

    if stat_missing:
        mismatch_flags.append(f"Missing statutory/licensed credential: {', '.join(stat_missing)}")
    if jd_entry and res_exec:
        mismatch_flags.append("Executive/senior leadership profile applying to entry-level IC role")

    if mismatch_flags:
        status = "confirmed_mismatch"
    elif missing_flags:
        status = "missing_information"
    elif yoe_gap is not None and yoe_gap >= 5.0:
        status = "overqualified"
    else:
        status = "aligned"

    summary_parts = []
    if yoe_gap is not None:
        summary_parts.append(f"Experience: {r_yoe:g} yrs vs. {j_yoe:g} yrs required (gap {yoe_gap:+g} yrs).")
    elif j_miss_yoe == 0:
        summary_parts.append(f"Experience: unstated in resume (JD requires {j_yoe:g}+ yrs).")
    else:
        summary_parts.append(f"Experience: {r_yoe:g} yrs in resume (no explicit YoE cutoff in JD)." if r_miss_yoe == 0 else "Experience duration unstated in both.")

    summary_parts.append(f"Qualification: {EDU_TIER_NAMES[r_edu]} vs. {EDU_TIER_NAMES[j_edu]} requested.")
    if stat_missing:
        summary_parts.append(f"Statutory credential gap: {', '.join(stat_missing)}.")

    return {
        "status": status,
        "resume_yoe_years": None if r_miss_yoe else round(float(r_yoe), 2),
        "jd_required_yoe_years": None if j_miss_yoe else round(float(j_yoe), 2),
        "yoe_gap_years": yoe_gap,
        "resume_education": EDU_TIER_NAMES[r_edu],
        "jd_required_education": EDU_TIER_NAMES[j_edu],
        "statutory_mismatch": bool(stat_missing),
        "missing_info_items": missing_flags,
        "confirmed_mismatch_items": mismatch_flags,
        "summary": " ".join(summary_parts),
    }


def predict(
    resume: str,
    job_description: str,
    model_choice: str = "pure_align_xgb",
    bundle_path: Path = BUNDLE_PATH,
    bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate candidate-job suitability and return a JSON-serializable assessment dictionary."""
    if not isinstance(resume, str) or not isinstance(job_description, str):
        raise TypeError("Both `resume` and `job_description` must be strings.")
    if not resume.strip() or not job_description.strip():
        raise ValueError("Both `resume` and `job_description` must be non-empty.")

    if bundle is None:
        bundle = load_bundle(bundle_path)
    ext: PairwiseFeatureExtractor = bundle["feature_extractor"]
    class_order: List[str] = bundle["class_order"]  # ["Unsuitable", "Partially Suitable", "Suitable"]

    df_pair = pd.DataFrame([{"resume_text": resume, "job_description_text": job_description}])
    Xp_scaled = ext.transform_pure_align(df_pair, scaled=True)
    Xp_raw = ext.transform_pure_align(df_pair, scaled=False)[0]

    if model_choice == "pure_align_logreg":
        probs = bundle["pure_align_logreg"].predict_proba(Xp_scaled)[0]
    else:
        probs = bundle["pure_align_xgb"].predict_proba(Xp_scaled)[0]

    probs_dict = {cls: round(float(p), 4) for cls, p in zip(class_order, probs)}
    raw_pred_idx = int(np.argmax(probs))
    suitability = class_order[raw_pred_idx]

    # Expected ordinal score on [0, 100]: 0*P(Unsuitable) + 50*P(Partially Suitable) + 100*P(Suitable)
    matching_score = round(
        float((0.0 * probs[0] + 0.5 * probs[1] + 1.0 * probs[2]) * 100.0),
        1,
    )

    names = PairwiseFeatureExtractor.pure_feature_names()
    diag = {k: round(float(v), 4) for k, v in zip(names, Xp_raw)}

    matched_skills, missing_skills = _extract_skill_comparison(resume, job_description)
    exp_qual = _assess_experience_and_qualification(resume, job_description)

    missing_mandatory: List[str] = []
    for sk in missing_skills:
        missing_mandatory.append(f"Skill: {sk}")
    missing_mandatory.extend(exp_qual["missing_info_items"])
    missing_mandatory.extend(exp_qual["confirmed_mismatch_items"])

    # Eligibility guardrails separating missing information from confirmed mismatches
    guardrail_note = ""
    if exp_qual["statutory_mismatch"]:
        suitability = "Unsuitable"
        matching_score = min(matching_score, 35.0)
        guardrail_note = "Capped to Unsuitable due to confirmed missing statutory license/degree."
    elif exp_qual["status"] == "confirmed_mismatch" and (
        diag["severe_under_yoe"] == 1.0 or diag["under_edu"] == 1.0 or diag["overqual_exec_junior"] == 1.0
    ):
        if suitability == "Suitable":
            suitability = "Partially Suitable" if diag["overqual_exec_junior"] == 0.0 and diag["severe_under_yoe"] == 0.0 else "Unsuitable"
            matching_score = min(matching_score, 58.0 if suitability == "Partially Suitable" else 35.0)
            guardrail_note = f"Adjusted to {suitability} due to confirmed experience/qualification mismatch."
    elif exp_qual["status"] == "missing_information" and suitability == "Suitable":
        suitability = "Partially Suitable"
        matching_score = min(matching_score, 68.0)
        guardrail_note = "Capped to Partially Suitable because required experience/education is unstated in the resume."

    explanation_parts = [
        f"Assessed as {suitability} (matching score {matching_score}/100) using {model_choice}.",
        f"Matched {len(matched_skills)} skill/domain terms ({', '.join(matched_skills[:8]) if matched_skills else 'none detected'}) "
        f"with word cosine {diag['word_cos']:.3f} and skill coverage {diag['sk_cov']*100:.0f}%.",
        exp_qual["summary"],
    ]
    if missing_mandatory:
        explanation_parts.append(f"Gaps / unverified items: {'; '.join(missing_mandatory[:5])}.")
    if guardrail_note:
        explanation_parts.append(guardrail_note)

    return {
        "matching_score": matching_score,
        "suitability": suitability,
        "predicted_class": suitability,
        "matched_skills": matched_skills,
        "missing_mandatory_requirements": missing_mandatory,
        "experience_and_qualification_assessment": exp_qual,
        "explanation": " ".join(explanation_parts),
        "probabilities": probs_dict,
        "diagnostics": {
            "word_cosine": diag["word_cos"],
            "char_cosine": diag["char_cos"],
            "svd_word_cosine": diag["svd_word_cos"],
            "skill_coverage": diag["sk_cov"],
            "role_coverage": diag["role_cov"],
            "yoe_gap": diag["yoe_gap"],
            "resume_missing_yoe": bool(diag["r_miss_yoe"]),
            "jd_missing_yoe": bool(diag["j_miss_yoe"]),
            "statutory_mismatch": bool(diag["stat_mismatch"]),
        },
    }


def predict_pair(
    resume_text: str,
    job_description_text: str,
    model_choice: str = "pure_align_xgb",
    bundle_path: Path = BUNDLE_PATH,
    bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Alias for `predict(resume, job_description)` kept for internal compatibility."""
    return predict(
        resume=resume_text,
        job_description=job_description_text,
        model_choice=model_choice,
        bundle_path=bundle_path,
        bundle=bundle,
    )


if __name__ == "__main__":
    from pdf_utils import extract_text_from_pdf

    parser = argparse.ArgumentParser(description="Score a Resume-JD pair using CampusPe Fit Classifier.")
    parser.add_argument("--resume", default="", help="Resume text")
    parser.add_argument("--resume-pdf", default="", help="Path to Resume PDF file")
    parser.add_argument("--jd", default="", help="Job description text")
    parser.add_argument("--jd-pdf", default="", help="Path to Job Description PDF file")
    parser.add_argument("--model", default="pure_align_xgb", choices=["pure_align_xgb", "pure_align_logreg"])
    args = parser.parse_args()

    r_text = args.resume
    if args.resume_pdf:
        r_text, _ = extract_text_from_pdf(Path(args.resume_pdf).read_bytes())

    j_text = args.jd
    if args.jd_pdf:
        j_text, _ = extract_text_from_pdf(Path(args.jd_pdf).read_bytes())

    if not r_text.strip() or not j_text.strip():
        parser.error("Provide both resume (--resume or --resume-pdf) and JD (--jd or --jd-pdf).")

    res = predict(r_text, j_text, model_choice=args.model)
    print(json.dumps(res, indent=2))
