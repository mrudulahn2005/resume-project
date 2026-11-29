"""Reproducible data preparation pipeline for CampusPe Candidate-JD Fit Classification.

Responsibilities:
1. Load `cnamuangtoun/resume-job-description-fit` from local `data/raw/` (or download from HF if absent).
2. Inspect and clean nulls, duplicates, conflicting-label pairs, encoding/mojibake artifacts,
   and extreme text lengths.
3. Map labels to CampusPe's taxonomy:
   - "Good Fit"      -> "Suitable"
   - "Potential Fit" -> "Partially Suitable"
   - "No Fit"        -> "Unsuitable"
4. Prevent data leakage via deterministic bipartite community partitioning so that BOTH
   resume texts AND job description texts have zero overlap between train and test splits.
5. Generate/integrate the 300 controlled synthetic edge-case pairs (`data/synthetic_edge_cases.csv`)
   into leakage-free augmented splits (`data/processed/train_augmented.csv`, `test_augmented.csv`).
6. Save processed datasets + `data/processed/data_prep_report.json` and print summary stats.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import requests

# Ensure sibling import works regardless of working directory
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from generate_synthetic import SEED, generate_synthetic_edge_cases  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SYNTHETIC_PATH = PROJECT_ROOT / "data" / "synthetic_edge_cases.csv"

HF_BASE_URL = "https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit/resolve/main"

LABEL_MAP: Dict[str, str] = {
    "Good Fit": "Suitable",
    "Potential Fit": "Partially Suitable",
    "No Fit": "Unsuitable",
}

MOJIBAKE_REPLACEMENTS: Tuple[Tuple[str, str], ...] = (
    ("â€™", "'"),
    ("â€˜", "'"),
    ("â€œ", '"'),
    ("â€\x9d", '"'),
    ("â€\"", '"'),
    ("â€“", "-"),
    ("â€”", "-"),
    ("â€¢", "- "),
    ("â€¦", "..."),
    ("Â\xa0", " "),
    ("Â ", " "),
)

UNICODE_PUNCT_TRANS = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u2026": "...",
    "\xa0": " ",
})

BULLET_PATTERN = re.compile(r"[•·➢❖●♦▪◦‣⁃\uf0d8\uf0b7\uf0a7\uf076\uf0fc]+")
ZERO_WIDTH_AND_CTRL_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\ufeff\xad\ufffd]")


def ensure_raw_dataset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw HF splits from `data/raw/`, downloading if missing."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    train_path = RAW_DIR / "train.csv"
    test_path = RAW_DIR / "test.csv"

    for split_name, out_path in (("train.csv", train_path), ("test.csv", test_path)):
        if not out_path.exists():
            url = f"{HF_BASE_URL}/{split_name}"
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            out_path.write_bytes(resp.content)

    return pd.read_csv(train_path), pd.read_csv(test_path)


def clean_text(text: Any) -> str:
    """Normalize encoding, repair mojibake, strip control/PUA glyphs, and normalize whitespace."""
    if not isinstance(text, str):
        if pd.isna(text):
            return ""
        text = str(text)

    for bad, good in MOJIBAKE_REPLACEMENTS:
        if bad in text:
            text = text.replace(bad, good)

    # NFKC resolves ligatures (e.g. 'ﬁ' -> 'fi') and compatibility characters
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(UNICODE_PUNCT_TRANS)
    text = BULLET_PATTERN.sub(" - ", text)
    text = ZERO_WIDTH_AND_CTRL_PATTERN.sub("", text)

    # Normalize line breaks and excessive inline spaces while keeping paragraph breaks
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _text_issue_stats(series: pd.Series) -> Dict[str, int]:
    s = series.fillna("").astype(str)
    return {
        "null_count": int(series.isna().sum()),
        "empty_or_ws": int((s.str.strip() == "").sum()),
        "has_non_ascii": int(s.apply(lambda x: any(ord(c) > 127 for c in x)).sum()),
        "has_ctrl_or_replacement": int(
            s.apply(lambda x: bool(re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]", x))).sum()
        ),
        "has_mojibake": int(
            s.apply(lambda x: any(p in x for p, _ in MOJIBAKE_REPLACEMENTS)).sum()
        ),
    }


def _length_stats(df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for col, prefix in (("resume_text", "resume"), ("job_description_text", "jd")):
        chars = df[col].str.len()
        words = df[col].str.split().str.len()
        pcts = [0, 1, 5, 50, 95, 99, 100]
        out[prefix] = {
            "char_percentiles": {str(p): float(v) for p, v in zip(pcts, np.percentile(chars, pcts).round(1))},
            "word_percentiles": {str(p): float(v) for p, v in zip(pcts, np.percentile(words, pcts).round(1))},
            "lt_20_words": int((words < 20).sum()),
            "gt_1500_words": int((words > 1500).sum()),
            "gt_2000_words": int((words > 2000).sum()),
        }
    return out


def _add_length_metadata(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["resume_char_len"] = out["resume_text"].str.len()
    out["resume_word_len"] = out["resume_text"].str.split().str.len()
    out["jd_char_len"] = out["job_description_text"].str.len()
    out["jd_word_len"] = out["job_description_text"].str.split().str.len()
    out["is_extreme_length"] = (
        (out["resume_word_len"] < 20)
        | (out["resume_word_len"] > 1500)
        | (out["jd_word_len"] < 20)
        | (out["jd_word_len"] > 1000)
    )
    return out


def bipartite_leakage_free_split(df: pd.DataFrame, seed: int = SEED) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Partition `(resume_text, job_description_text)` pairs into disjoint train & test sets.

    Guarantees:
    - Zero overlap of identical or normalized `resume_text` between train and test.
    - Zero overlap of identical or normalized `job_description_text` between train and test.
    - Maximizes retained pairs by aligning the cut with Louvain communities on the bipartite graph.
    """
    G = nx.Graph()
    # Sort pairs lexicographically so graph construction and Louvain are 100% deterministic
    pairs_sorted = sorted(zip(df["resume_text"], df["job_description_text"]))
    for r_txt, j_txt in pairs_sorted:
        G.add_edge(("R", r_txt), ("J", j_txt))

    communities = list(nx.community.louvain_communities(G, seed=seed))
    overall_dist = df["label"].value_counts(normalize=True)

    best_candidate = None
    best_score = float("inf")

    for idx, comm in enumerate(communities):
        test_r = {n[1] for n in comm if n[0] == "R"}
        test_j = {n[1] for n in comm if n[0] == "J"}
        if not test_r or not test_j:
            continue

        tr_mask = (~df["resume_text"].isin(test_r)) & (~df["job_description_text"].isin(test_j))
        te_mask = df["resume_text"].isin(test_r) & df["job_description_text"].isin(test_j)
        n_tr = int(tr_mask.sum())
        n_te = int(te_mask.sum())
        kept = n_tr + n_te
        if n_te < 200 or kept == 0:
            continue

        test_ratio = n_te / kept
        te_dist = df.loc[te_mask, "label"].value_counts(normalize=True).reindex(overall_dist.index, fill_value=0.0)
        dist_l1 = float((te_dist - overall_dist).abs().sum())
        dropped_frac = 1.0 - (kept / len(df))

        # Balance closeness to 20% test size, minimal dropped cross-edges, and label distribution match
        score = abs(test_ratio - 0.20) * 3.0 + dropped_frac * 2.0 + dist_l1 * 1.5
        if score < best_score:
            best_score = score
            best_candidate = (idx, test_r, test_j, tr_mask, te_mask)

    assert best_candidate is not None, "Failed to find a valid bipartite train/test partition."
    chosen_idx, test_r, test_j, tr_mask, te_mask = best_candidate

    train_df = df.loc[tr_mask].copy().reset_index(drop=True)
    test_df = df.loc[te_mask].copy().reset_index(drop=True)

    # Strict zero-overlap verification (exact AND normalized keys)
    assert set(train_df["resume_text"]).isdisjoint(set(test_df["resume_text"])), "Resume overlap detected!"
    assert set(train_df["job_description_text"]).isdisjoint(set(test_df["job_description_text"])), "JD overlap detected!"
    assert set(train_df["resume_text"].map(_norm_key)).isdisjoint(set(test_df["resume_text"].map(_norm_key))), "Normalized resume overlap detected!"
    assert set(train_df["job_description_text"].map(_norm_key)).isdisjoint(set(test_df["job_description_text"].map(_norm_key))), "Normalized JD overlap detected!"

    split_meta = {
        "connected_components": int(nx.number_connected_components(G)),
        "louvain_communities": len(communities),
        "selected_test_community_idx": int(chosen_idx),
        "total_dedup_rows": int(len(df)),
        "retained_rows": int(len(train_df) + len(test_df)),
        "dropped_cross_edges": int(len(df) - len(train_df) - len(test_df)),
        "retention_pct": round((len(train_df) + len(test_df)) / len(df) * 100.0, 2),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "test_share_of_retained_pct": round(len(test_df) / (len(train_df) + len(test_df)) * 100.0, 2),
        "train_unique_resumes": int(train_df["resume_text"].nunique()),
        "test_unique_resumes": int(test_df["resume_text"].nunique()),
        "train_unique_jds": int(train_df["job_description_text"].nunique()),
        "test_unique_jds": int(test_df["job_description_text"].nunique()),
        "resume_overlap_count": 0,
        "jd_overlap_count": 0,
    }
    return train_df, test_df, split_meta


def run_pipeline() -> Dict[str, Any]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw_train, raw_test = ensure_raw_dataset()
    raw_combined = pd.concat(
        [raw_train.assign(orig_split="train"), raw_test.assign(orig_split="test")],
        ignore_index=True,
    )

    # 1. Audit raw issues and raw split leakage
    raw_audit = {
        "raw_train_rows": int(len(raw_train)),
        "raw_test_rows": int(len(raw_test)),
        "raw_total_rows": int(len(raw_combined)),
        "raw_train_unique_resumes": int(raw_train["resume_text"].nunique()),
        "raw_test_unique_resumes": int(raw_test["resume_text"].nunique()),
        "raw_resume_overlap_train_test": int(len(set(raw_train["resume_text"]) & set(raw_test["resume_text"]))),
        "raw_jd_overlap_train_test": int(len(set(raw_train["job_description_text"]) & set(raw_test["job_description_text"]))),
        "raw_resume_issues": _text_issue_stats(raw_combined["resume_text"]),
        "raw_jd_issues": _text_issue_stats(raw_combined["job_description_text"]),
        "raw_exact_duplicate_rows": int(raw_combined.duplicated(subset=["resume_text", "job_description_text", "label"]).sum()),
        "raw_duplicate_pairs": int(raw_combined.duplicated(subset=["resume_text", "job_description_text"]).sum()),
        "raw_length_stats": _length_stats(raw_combined.fillna("")),
    }

    # 2. Clean text, map labels, drop nulls/trivial texts, deduplicate & resolve label conflicts
    df = raw_combined.copy()
    df = df.dropna(subset=["resume_text", "job_description_text", "label"]).copy()
    df["resume_text"] = df["resume_text"].map(clean_text)
    df["job_description_text"] = df["job_description_text"].map(clean_text)

    # Filter out any empty or near-empty (< 3 words) rows after cleaning
    valid_mask = (df["resume_text"].str.split().str.len() >= 3) & (df["job_description_text"].str.split().str.len() >= 3)
    dropped_empty = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()

    # Map labels to CampusPe classes
    unmapped = set(df["label"].unique()) - set(LABEL_MAP.keys())
    assert not unmapped, f"Unexpected raw labels found: {unmapped}"
    df["raw_label"] = df["label"]
    df["label"] = df["raw_label"].map(LABEL_MAP)

    # Remove exact duplicate (resume, jd, label) rows first
    before_exact_dedup = len(df)
    df = df.drop_duplicates(subset=["resume_text", "job_description_text", "label"]).copy()
    exact_dups_removed = before_exact_dedup - len(df)

    # Remove conflicting-label duplicate (resume, jd) pairs
    label_nunique = df.groupby(["resume_text", "job_description_text"])["label"].transform("nunique")
    conflict_rows = int((label_nunique > 1).sum())
    conflict_pairs = int(
        df.loc[label_nunique > 1, ["resume_text", "job_description_text"]].drop_duplicates().shape[0]
    )
    df = df.loc[label_nunique == 1].drop_duplicates(subset=["resume_text", "job_description_text"]).reset_index(drop=True)

    # Also ensure normalized-text pairs have no remaining duplicates
    df["_rk"] = df["resume_text"].map(_norm_key)
    df["_jk"] = df["job_description_text"].map(_norm_key)
    df = df.drop_duplicates(subset=["_rk", "_jk"]).drop(columns=["_rk", "_jk"]).reset_index(drop=True)

    cleaned_audit = {
        "dropped_empty_or_trivial": dropped_empty,
        "exact_dups_removed": exact_dups_removed,
        "conflicting_pairs_removed": conflict_pairs,
        "conflicting_rows_removed": conflict_rows,
        "cleaned_total_rows": int(len(df)),
        "cleaned_unique_resumes": int(df["resume_text"].nunique()),
        "cleaned_unique_jds": int(df["job_description_text"].nunique()),
        "cleaned_resume_issues": _text_issue_stats(df["resume_text"]),
        "cleaned_jd_issues": _text_issue_stats(df["job_description_text"]),
        "cleaned_length_stats": _length_stats(df),
        "cleaned_class_counts": df["label"].value_counts().to_dict(),
    }

    # 3. Leakage-free bipartite split on cleaned HF dataset
    hf_train, hf_test, split_meta = bipartite_leakage_free_split(df, seed=SEED)
    hf_train = _add_length_metadata(hf_train.assign(source="hf_resume_jd_fit", edge_case_group="none", edge_case_category="none"))
    hf_test = _add_length_metadata(hf_test.assign(source="hf_resume_jd_fit", edge_case_group="none", edge_case_category="none"))

    # Save cleaned full HF dataset + pure leakage-free HF splits
    df_full_out = _add_length_metadata(df)
    df_full_out.to_csv(PROCESSED_DIR / "hf_cleaned_all.csv", index=False, encoding="utf-8")
    hf_train.to_csv(PROCESSED_DIR / "train.csv", index=False, encoding="utf-8")
    hf_test.to_csv(PROCESSED_DIR / "test.csv", index=False, encoding="utf-8")

    # 4. Generate and clean synthetic edge-case pairs
    syn_df = generate_synthetic_edge_cases(seed=SEED)
    syn_df["resume_text"] = syn_df["resume_text"].map(clean_text)
    syn_df["job_description_text"] = syn_df["job_description_text"].map(clean_text)
    syn_df.to_csv(SYNTHETIC_PATH, index=False, encoding="utf-8")

    syn_train = syn_df[syn_df["split"] == "train"].copy()
    syn_test = syn_df[syn_df["split"] == "test"].copy()
    syn_train = _add_length_metadata(syn_train.assign(source="synthetic_edge_case", raw_label="N/A", orig_split="synthetic"))
    syn_test = _add_length_metadata(syn_test.assign(source="synthetic_edge_case", raw_label="N/A", orig_split="synthetic"))

    common_cols = [
        "resume_text",
        "job_description_text",
        "label",
        "source",
        "edge_case_group",
        "edge_case_category",
        "resume_char_len",
        "resume_word_len",
        "jd_char_len",
        "jd_word_len",
        "is_extreme_length",
    ]
    train_aug = pd.concat([hf_train[common_cols], syn_train[common_cols]], ignore_index=True)
    test_aug = pd.concat([hf_test[common_cols], syn_test[common_cols]], ignore_index=True)

    # Final leakage assertions on augmented splits
    assert set(train_aug["resume_text"]).isdisjoint(set(test_aug["resume_text"])), "Augmented resume leakage!"
    assert set(train_aug["job_description_text"]).isdisjoint(set(test_aug["job_description_text"])), "Augmented JD leakage!"
    assert set(train_aug["resume_text"].map(_norm_key)).isdisjoint(set(test_aug["resume_text"].map(_norm_key))), "Augmented normalized resume leakage!"
    assert set(train_aug["job_description_text"].map(_norm_key)).isdisjoint(set(test_aug["job_description_text"].map(_norm_key))), "Augmented normalized JD leakage!"

    train_aug.to_csv(PROCESSED_DIR / "train_augmented.csv", index=False, encoding="utf-8")
    test_aug.to_csv(PROCESSED_DIR / "test_augmented.csv", index=False, encoding="utf-8")

    report = {
        "raw_audit": raw_audit,
        "cleaned_audit": cleaned_audit,
        "leakage_free_split": split_meta,
        "hf_train_class_counts": hf_train["label"].value_counts().to_dict(),
        "hf_test_class_counts": hf_test["label"].value_counts().to_dict(),
        "synthetic_summary": {
            "total_rows": int(len(syn_df)),
            "train_rows": int(len(syn_train)),
            "test_rows": int(len(syn_test)),
            "class_counts": syn_df["label"].value_counts().to_dict(),
            "category_counts": syn_df["edge_case_category"].value_counts().to_dict(),
            "length_stats": _length_stats(syn_df),
        },
        "augmented_splits": {
            "train_augmented_rows": int(len(train_aug)),
            "test_augmented_rows": int(len(test_aug)),
            "train_augmented_class_counts": train_aug["label"].value_counts().to_dict(),
            "test_augmented_class_counts": test_aug["label"].value_counts().to_dict(),
            "resume_overlap_count": 0,
            "jd_overlap_count": 0,
        },
    }

    (PROCESSED_DIR / "data_prep_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def print_report(report: Dict[str, Any]) -> None:
    ra = report["raw_audit"]
    ca = report["cleaned_audit"]
    sp = report["leakage_free_split"]
    sy = report["synthetic_summary"]
    au = report["augmented_splits"]

    print("=" * 72)
    print("CAMPUSPE DATA PREPARATION & LEAKAGE AUDIT SUMMARY")
    print("=" * 72)
    print(f"Raw HF Dataset       : train={ra['raw_train_rows']}, test={ra['raw_test_rows']}, total={ra['raw_total_rows']}")
    print(
        f"Raw Split Leakage    : {ra['raw_resume_overlap_train_test']}/{ra['raw_test_unique_resumes']} "
        f"test resumes appeared in raw train! (JD overlap={ra['raw_jd_overlap_train_test']})"
    )
    print(
        f"Cleaning Summary     : exact_dups_removed={ca['exact_dups_removed']}, "
        f"conflicting_pairs_removed={ca['conflicting_pairs_removed']} ({ca['conflicting_rows_removed']} rows), "
        f"empty_dropped={ca['dropped_empty_or_trivial']}"
    )
    print(
        f"Encoding Fixes       : mojibake_resumes {ra['raw_resume_issues']['has_mojibake']}->{ca['cleaned_resume_issues']['has_mojibake']}, "
        f"ctrl_or_FFFD_resumes {ra['raw_resume_issues']['has_ctrl_or_replacement']}->{ca['cleaned_resume_issues']['has_ctrl_or_replacement']}"
    )
    print(f"Cleaned HF Unique    : {ca['cleaned_total_rows']} pairs ({ca['cleaned_unique_resumes']} resumes x {ca['cleaned_unique_jds']} JDs)")
    print("-" * 72)
    print("Bipartite Leakage-Free HF Split (Louvain Community Partition):")
    print(
        f"  Retained={sp['retained_rows']}/{sp['total_dedup_rows']} ({sp['retention_pct']}%), "
        f"Dropped cross-edges={sp['dropped_cross_edges']}"
    )
    print(
        f"  HF Train={sp['train_rows']} rows ({sp['train_unique_resumes']} resumes, {sp['train_unique_jds']} JDs) -> {report['hf_train_class_counts']}"
    )
    print(
        f"  HF Test ={sp['test_rows']} rows ({sp['test_unique_resumes']} resumes, {sp['test_unique_jds']} JDs, {sp['test_share_of_retained_pct']}%) -> {report['hf_test_class_counts']}"
    )
    print(f"  Verified Overlap: resumes={sp['resume_overlap_count']}, JDs={sp['jd_overlap_count']}")
    print("-" * 72)
    print(f"Synthetic Edge Cases : {sy['total_rows']} pairs (train={sy['train_rows']}, test={sy['test_rows']})")
    print(f"  Class counts       : {sy['class_counts']}")
    print(f"  Category counts    : {sy['category_counts']}")
    print("-" * 72)
    print(f"Augmented Train      : {au['train_augmented_rows']} rows -> {au['train_augmented_class_counts']}")
    print(f"Augmented Test       : {au['test_augmented_rows']} rows -> {au['test_augmented_class_counts']}")
    print(f"Verified Aug Overlap : resumes={au['resume_overlap_count']}, JDs={au['jd_overlap_count']}")
    print("=" * 72)


if __name__ == "__main__":
    rep = run_pipeline()
    print_report(rep)
