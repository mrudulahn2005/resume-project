"""Exploratory Data Analysis (EDA) for CampusPe Candidate-JD Fit Dataset.

Inspects `data/processed/train.csv`, `data/processed/test.csv`, and
`data/synthetic_edge_cases.csv`, computes lexical, structural, experience,
and similarity signals by class, generates figures in `reports/figures/`,
and writes `reports/eda_summary.json`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SYNTHETIC_PATH = PROJECT_ROOT / "data" / "synthetic_edge_cases.csv"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
REPORT_PATH = PROJECT_ROOT / "reports" / "eda_summary.json"

CLASS_ORDER = ["Unsuitable", "Partially Suitable", "Suitable"]
PALETTE = {
    "Unsuitable": "#d9534f",
    "Partially Suitable": "#f0ad4e",
    "Suitable": "#2e8b57",
}

YOE_PATTERN = re.compile(
    r"(?:minimum|min\.?|at\s+least|strictly|exp[:\s]*)?"
    r"(\d+(?:\.\d+)?)\s*(?:\+|to\s*\d+(?:\.\d+)?|-\s*\d+(?:\.\d+)?)?\s*"
    r"(?:years?|yrs?|y\b)(?:\s+(?:of\s+)?(?:experience|exp))?",
    re.IGNORECASE,
)

TECH_SKILLS = {
    "python", "java", "javascript", "typescript", "sql", "react", "angular", "vue",
    "node", "fastapi", "django", "flask", "spring", "aws", "azure", "gcp", "docker",
    "kubernetes", "terraform", "kafka", "spark", "airflow", "snowflake", "postgresql",
    "mysql", "mongodb", "redis", "pytorch", "tensorflow", "scikit-learn", "xgboost",
    "tableau", "powerbi", "excel", "salesforce", "sap", "selenium", "playwright",
    "git", "ci/cd", "linux", "c++", "c#", "rust", "go", "graphql", "rest", "html", "css",
    "langgraph", "vllm", "duckdb", "polars", "dbt", "qdrant", "dspy", "svelte",
}


def extract_max_yoe(text: str) -> Optional[float]:
    matches = YOE_PATTERN.findall(text)
    vals = []
    for m in matches:
        try:
            v = float(m)
            if 0 <= v <= 40:
                vals.append(v)
        except ValueError:
            pass
    return max(vals) if vals else None


def tokenize_alpha(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9\+\#\.]{2,}", text.lower()))


def compute_pair_signals(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, stop_words="english", sublinear_tf=True)
    combined_corpus = pd.concat([out["resume_text"], out["job_description_text"]], ignore_index=True)
    vec.fit(combined_corpus)

    r_mat = vec.transform(out["resume_text"])
    j_mat = vec.transform(out["job_description_text"])
    # Row-wise cosine similarity (TF-IDF rows are already L2-normalized)
    out["tfidf_cosine_12"] = np.asarray(r_mat.multiply(j_mat).sum(axis=1)).ravel()

    jaccard_list: List[float] = []
    jd_cov_list: List[float] = []
    skill_cov_list: List[float] = []
    r_yoe_list: List[float] = []
    j_yoe_list: List[float] = []

    for r_txt, j_txt in zip(out["resume_text"], out["job_description_text"]):
        r_tok = tokenize_alpha(r_txt)
        j_tok = tokenize_alpha(j_txt)
        inter = len(r_tok & j_tok)
        union = len(r_tok | j_tok)
        jaccard_list.append(inter / union if union else 0.0)
        jd_cov_list.append(inter / len(j_tok) if j_tok else 0.0)

        r_sk = r_tok & TECH_SKILLS
        j_sk = j_tok & TECH_SKILLS
        skill_cov_list.append(len(r_sk & j_sk) / len(j_sk) if j_sk else np.nan)

        ry = extract_max_yoe(r_txt)
        jy = extract_max_yoe(j_txt)
        r_yoe_list.append(ry if ry is not None else np.nan)
        j_yoe_list.append(jy if jy is not None else np.nan)

    out["token_jaccard"] = jaccard_list
    out["jd_token_coverage"] = jd_cov_list
    out["tech_skill_coverage"] = skill_cov_list
    out["resume_yoe"] = r_yoe_list
    out["jd_yoe"] = j_yoe_list
    out["yoe_gap"] = out["resume_yoe"] - out["jd_yoe"]
    out["len_ratio_r_to_j"] = out["resume_word_len"] / out["jd_word_len"].clip(lower=1)
    return out


def make_plots(hf_train: pd.DataFrame, hf_test: pd.DataFrame, syn_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Class balance across splits
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
    for ax, (title, d) in zip(
        axes,
        [("HF Train (n=5,783)", hf_train), ("HF Test (n=1,406)", hf_test), ("Synthetic Edge Cases (n=300)", syn_df)],
    ):
        counts = d["label"].value_counts().reindex(CLASS_ORDER, fill_value=0)
        bars = ax.bar(counts.index, counts.values, color=[PALETTE[c] for c in counts.index])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", rotation=18)
        for b, val in zip(bars, counts.values):
            ax.text(b.get_x() + b.get_width() / 2, val + max(counts.values) * 0.02, f"{val}\n({val/len(d)*100:.1f}%)", ha="center", va="bottom", fontsize=8.5)
        ax.set_ylim(0, max(counts.values) * 1.22)
    axes[0].set_ylabel("Pair Count")
    fig.suptitle("CampusPe Class Distribution Across Splits", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_class_distribution.png", dpi=160)
    plt.close(fig)

    # 2. Text length & length ratio by class (HF Train)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    sns.boxplot(data=hf_train, x="label", y="resume_word_len", order=CLASS_ORDER, palette=PALETTE, hue="label", legend=False, ax=axes[0], showfliers=False)
    axes[0].set_title("Resume Word Count by Class")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=15)

    sns.boxplot(data=hf_train, x="label", y="jd_word_len", order=CLASS_ORDER, palette=PALETTE, hue="label", legend=False, ax=axes[1], showfliers=False)
    axes[1].set_title("JD Word Count by Class")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=15)

    sns.boxplot(data=hf_train, x="label", y="len_ratio_r_to_j", order=CLASS_ORDER, palette=PALETTE, hue="label", legend=False, ax=axes[2], showfliers=False)
    axes[2].set_title("Resume / JD Length Ratio by Class")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=15)
    fig.suptitle("Document Length Distributions on HF Train (Outliers Hidden)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_length_by_class.png", dpi=160)
    plt.close(fig)

    # 3. Lexical & TF-IDF similarity signals by class
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    sns.violinplot(data=hf_train, x="label", y="tfidf_cosine_12", order=CLASS_ORDER, palette=PALETTE, hue="label", legend=False, ax=axes[0], inner="quartile")
    axes[0].set_title("TF-IDF (1-2gram) Cosine Sim")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=15)

    sns.violinplot(data=hf_train, x="label", y="jd_token_coverage", order=CLASS_ORDER, palette=PALETTE, hue="label", legend=False, ax=axes[1], inner="quartile")
    axes[1].set_title("JD Token Coverage by Resume")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=15)

    valid_sk = hf_train.dropna(subset=["tech_skill_coverage"])
    sns.boxplot(data=valid_sk, x="label", y="tech_skill_coverage", order=CLASS_ORDER, palette=PALETTE, hue="label", legend=False, ax=axes[2])
    axes[2].set_title("Matched Tech-Skill Coverage")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=15)

    fig.suptitle("Pairwise Similarity & Skill Overlap Signals (HF Train)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_similarity_signals.png", dpi=160)
    plt.close(fig)

    # 4. Synthetic Edge-Case Breakdown (Category x Label & Length comparison)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    ct = pd.crosstab(syn_df["edge_case_category"], syn_df["label"])[CLASS_ORDER]
    ct.plot(kind="barh", stacked=True, color=[PALETTE[c] for c in CLASS_ORDER], ax=axes[0])
    axes[0].set_title("Synthetic Edge Cases: Category x Label")
    axes[0].set_xlabel("Count")
    axes[0].set_ylabel("")

    valid_yoe = syn_df.dropna(subset=["yoe_gap"])
    sns.boxplot(data=valid_yoe, x="label", y="yoe_gap", order=CLASS_ORDER, palette=PALETTE, hue="label", legend=False, ax=axes[1])
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Synthetic YoE Gap (Resume - JD) by Class")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_synthetic_edge_cases.png", dpi=160)
    plt.close(fig)


def run_eda() -> Dict[str, Any]:
    hf_train = pd.read_csv(PROCESSED_DIR / "train.csv")
    hf_test = pd.read_csv(PROCESSED_DIR / "test.csv")
    syn_df = pd.read_csv(SYNTHETIC_PATH)
    syn_df["resume_word_len"] = syn_df["resume_text"].str.split().str.len()
    syn_df["jd_word_len"] = syn_df["job_description_text"].str.split().str.len()

    hf_train_sig = compute_pair_signals(hf_train)
    hf_test_sig = compute_pair_signals(hf_test)
    syn_sig = compute_pair_signals(syn_df)

    make_plots(hf_train_sig, hf_test_sig, syn_sig)

    def summarize_by_class(df: pd.DataFrame) -> Dict[str, Any]:
        cols = ["resume_word_len", "jd_word_len", "tfidf_cosine_12", "token_jaccard", "jd_token_coverage", "tech_skill_coverage", "yoe_gap"]
        summary: Dict[str, Any] = {}
        for cls in CLASS_ORDER:
            sub = df[df["label"] == cls]
            summary[cls] = {
                "count": int(len(sub)),
                **{f"{c}_mean": round(float(sub[c].mean()), 4) if sub[c].notna().any() else None for c in cols},
                **{f"{c}_median": round(float(sub[c].median()), 4) if sub[c].notna().any() else None for c in cols},
            }
        return summary

    # Entity degree skew & label entropy per entity on HF Train
    r_deg = hf_train.groupby("resume_text")["label"].agg(["count", "nunique"])
    j_deg = hf_train.groupby("job_description_text")["label"].agg(["count", "nunique"])

    eda_summary = {
        "hf_train_by_class": summarize_by_class(hf_train_sig),
        "hf_test_by_class": summarize_by_class(hf_test_sig),
        "synthetic_by_class": summarize_by_class(syn_sig),
        "hf_train_entity_stats": {
            "unique_resumes": int(len(r_deg)),
            "resume_degree_median": float(r_deg["count"].median()),
            "resume_degree_max": int(r_deg["count"].max()),
            "resumes_with_multiple_labels_pct": round(float((r_deg["nunique"] > 1).mean() * 100), 2),
            "unique_jds": int(len(j_deg)),
            "jd_degree_median": float(j_deg["count"].median()),
            "jd_degree_max": int(j_deg["count"].max()),
            "jds_with_multiple_labels_pct": round(float((j_deg["nunique"] > 1).mean() * 100), 2),
        },
        "missing_yoe_rates_hf_train": {
            "resume_missing_yoe_pct": round(float(hf_train_sig["resume_yoe"].isna().mean() * 100), 2),
            "jd_missing_yoe_pct": round(float(hf_train_sig["jd_yoe"].isna().mean() * 100), 2),
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    return eda_summary


if __name__ == "__main__":
    res = run_eda()
    print("=== EDA SUMMARY (HF TRAIN BY CLASS) ===")
    for cls, metrics in res["hf_train_by_class"].items():
        print(
            f"{cls:18s} | n={metrics['count']:4d} | "
            f"res_words={metrics['resume_word_len_median']:5.1f} | jd_words={metrics['jd_word_len_median']:5.1f} | "
            f"tfidf_cos={metrics['tfidf_cosine_12_mean']:.4f} | jd_cov={metrics['jd_token_coverage_mean']:.4f} | "
            f"skill_cov={metrics['tech_skill_coverage_mean']}"
        )
    print("\nEntity stats:", res["hf_train_entity_stats"])
    print("Missing YoE rates:", res["missing_yoe_rates_hf_train"])
