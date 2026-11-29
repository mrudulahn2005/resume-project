"""Leakage-free pairwise feature engineering for CampusPe Candidate-JD Fit.

Provides two clean feature views:
1. `transform_pure_align(df)` (~55 dims): Strictly entity-invariant cross-text alignment
   features with NO raw TF-IDF/SVD coordinates and NO raw document lengths, preventing
   memorization of training resumes/JDs and length shortcuts:
   - Word unigram, bigram, and char-wb cosine similarities
   - Multi-scale SVD cosines (k=32, 64, 128 word + k=48 char)
   - Section-aware cosines: Resume Head / Body / Tail vs. JD Head (role title) & JD Requirements
   - Role-family / title keyword match between JD header and Resume header
   - Lexical Jaccard & JD/resume containment ratios
   - Expanded cross-industry skill coverage (Tech, AI/ML, Finance/Accounting, Business/BI,
     Sales/Ops, Healthcare, Engineering)
   - YoE extraction (numeric + spelled-out + employment date spans), missing flags & gap
   - Education tier + statutory credential mismatch detection
   - Seniority / overqualification / formatting-noise cues

2. `transform_all(df)` -> `(dense_328, hybrid_sparse)` for benchmarking against full
   coordinate-based and bag-of-words baselines.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}

YOE_NUM_PATTERN = re.compile(
    r"(?:minimum|min\.?|at\s+least|strictly|exp[:\s]*)?"
    r"(\d+(?:\.\d+)?)\s*(?:\+|to\s*\d+(?:\.\d+)?|-\s*\d+(?:\.\d+)?)?\s*"
    r"(?:years?|yrs?|y\b)(?:\s+(?:of\s+)?(?:post[-\w]*\s*)?(?:experience|exp|work))?",
    re.IGNORECASE,
)

YOE_WORD_PATTERN = re.compile(
    r"\b(" + "|".join(NUMBER_WORDS.keys()) + r")\s*(?:\+\s*)?(?:years?|yrs?)\b",
    re.IGNORECASE,
)

DATE_RANGE_PATTERN = re.compile(
    r"\b(19[89]\d|20[0-2]\d)\s*(?:-|to|–|until)\s*(present|current|now|19[89]\d|20[0-2]\d)\b",
    re.IGNORECASE,
)

TECH_DOMAIN_SKILLS = {
    # Software, Cloud, Data & AI
    "python", "java", "javascript", "typescript", "sql", "c++", "c#", "rust", "go", "scala", "r",
    "react", "angular", "vue", "svelte", "next.js", "astro", "bun", "node.js", "tailwind",
    "fastapi", "django", "flask", "spring", "axum", "tokio", "graphql", "rest", "grpc",
    "postgresql", "mysql", "mongodb", "redis", "snowflake", "bigquery", "duckdb", "polars",
    "spark", "pyspark", "airflow", "kafka", "dbt", "dbt-core", "iceberg", "delta",
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "opentofu", "helm", "ci/cd",
    "jenkins", "linux", "git", "prometheus", "grafana", "opentelemetry",
    "pytorch", "tensorflow", "scikit-learn", "xgboost", "lightgbm", "cuda", "onnx", "triton",
    "selenium", "playwright", "pytest", "postman", "tableau", "powerbi", "looker", "amplitude",
    "langgraph", "langchain", "mcp", "pydanticai", "vllm", "tensorrt-llm", "tensorrt", "dspy",
    "qdrant", "faiss", "milvus", "lora", "qlora", "dpo", "huggingface", "rag", "eval",
    # Finance, Accounting, Business Analysis, Sales & Operations (prominent in HF dataset)
    "salesforce", "sap", "excel", "accounting", "tax", "audit", "cpa", "gaap", "compliance",
    "reconciliation", "ledger", "payables", "receivables", "payroll", "forecasting", "budgeting",
    "variance", "financial", "erp", "jde", "quickbooks", "oracle", "peoplesoft",
    "agile", "scrum", "sdlc", "jira", "confluence", "stakeholder", "requirements", "kpi", "roi",
    "crm", "b2b", "b2c", "merchandising", "procurement", "inventory", "logistics", "supply",
    "pmp", "six sigma", "lean", "bi", "etl", "warehousing", "validation",
    # Healthcare, Bioinformatics, Legal, Robotics & Core Engineering
    "nextflow", "snakemake", "genomics", "rna-seq", "hl7", "fhir", "hipaa", "clinical",
    "epidemiology", "biostatistics", "sas", "spss", "ros2", "opencv", "lidar", "autocad",
    "electrical", "plc", "hvac", "osha", "cad", "solidworks", "figma", "prd", "a/b",
    "ner", "ocr", "elasticsearch", "nursing", "b.pharm", "pharm.d", "structural", "basel",
    "scorecard",
}

ROLE_NOUNS = {
    "engineer", "developer", "programmer", "architect", "analyst", "scientist", "accountant",
    "auditor", "manager", "director", "consultant", "specialist", "administrator", "coordinator",
    "representative", "associate", "intern", "technician", "foreman", "electrician",
    "nurse", "pharmacist", "epidemiologist", "researcher", "designer", "tester", "qa",
}

STATUTORY_REQUIREMENTS = {
    "cpa": ("cpa", "chartered accountant", "certified public accountant"),
    "pharmacy": ("b.pharm", "pharm.d", "pharmacist", "pharmacy registration"),
    "nursing": ("b.sc. nursing", "registered nurse", "nursing council"),
    "civil_pe": ("pe civil", "structural engineer", "b.e. civil", "civil engineering"),
    "iso26262": ("iso 26262", "autosar"),
}

REQ_SECTION_PATTERN = re.compile(
    r"(requirements|qualifications|must have|required skills|what you bring|who you are)(.*)",
    re.IGNORECASE | re.DOTALL,
)

CURRENT_YEAR = 2026


def extract_yoe_features(text: str, use_date_ranges: bool = True) -> Tuple[float, int]:
    vals: List[float] = []
    for m in YOE_NUM_PATTERN.findall(text):
        try:
            v = float(m)
            if 0.0 <= v <= 40.0:
                vals.append(v)
        except ValueError:
            pass

    for w in YOE_WORD_PATTERN.findall(text):
        v = NUMBER_WORDS.get(w.lower())
        if v is not None:
            vals.append(float(v))

    if use_date_ranges:
        years_covered: List[Tuple[int, int]] = []
        for start_s, end_s in DATE_RANGE_PATTERN.findall(text):
            start_y = int(start_s)
            end_y = CURRENT_YEAR if end_s.lower() in {"present", "current", "now"} else int(end_s)
            if 1985 <= start_y <= end_y <= CURRENT_YEAR:
                years_covered.append((start_y, end_y))
        if years_covered:
            min_y = min(s for s, _ in years_covered)
            max_y = max(e for _, e in years_covered)
            span = float(max(0, max_y - min_y))
            if span <= 40.0:
                vals.append(span)

    if not vals:
        return 0.0, 1
    return float(max(vals)), 0


def extract_edu_tier(text: str) -> int:
    low = text.lower()
    if re.search(r"\b(ph\.?d|doctorate)\b", low):
        return 4
    if re.search(r"\b(m\.?tech|m\.?s\.?|m\.?sc|mca|mba|master(?:'s)?|post[- ]?grad)\b", low):
        return 3
    if re.search(r"\b(b\.?tech|b\.?e\.?|b\.?sc|b\.?a\.?|b\.?com|b\.?f\.?a|b\.?pharm|bca|bba|bachelor(?:'s)?|undergraduate|graduat(?:e|ing))\b", low):
        return 2
    if re.search(r"\b(diploma|associate(?:'s)?|high school|ged)\b", low):
        return 1
    return 0


def _tokenize_alpha(text: str) -> List[str]:
    return re.findall(r"[a-z0-9\+\#\.\-]{2,}", text.lower())


def _word_slice(text: str, start_frac: float, end_frac: float, max_words: int = 160) -> str:
    words = text.split()
    if not words:
        return ""
    i0 = int(len(words) * start_frac)
    i1 = max(i0 + 1, int(len(words) * end_frac))
    return " ".join(words[i0:min(i1, i0 + max_words)])


def _safe_head(text: str, max_words: int = 40) -> str:
    return " ".join(text.split()[:max_words])


def _extract_jd_req_section(text: str) -> str:
    m = REQ_SECTION_PATTERN.search(text)
    if m:
        return m.group(0)[:2500]
    return text


class PairwiseFeatureExtractor(BaseEstimator, TransformerMixin):
    """Generates entity-invariant alignment features + full dense/sparse feature views."""

    def __init__(
        self,
        svd_word_dims: int = 96,
        svd_char_dims: int = 48,
        max_word_features: int = 20000,
        max_char_features: int = 12000,
        random_state: int = 42,
    ) -> None:
        self.svd_word_dims = svd_word_dims
        self.svd_char_dims = svd_char_dims
        self.max_word_features = max_word_features
        self.max_char_features = max_char_features
        self.random_state = random_state

    def fit(self, df: pd.DataFrame, y=None):  # noqa: ANN001
        unique_resumes = df["resume_text"].drop_duplicates().tolist()
        unique_jds = df["job_description_text"].drop_duplicates().tolist()
        corpus = unique_resumes + unique_jds

        self.uni_vec_ = TfidfVectorizer(
            ngram_range=(1, 1),
            max_features=15000,
            min_df=2,
            sublinear_tf=True,
            stop_words="english",
        )
        u_mat = self.uni_vec_.fit_transform(corpus)

        self.word_vec_ = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=self.max_word_features,
            min_df=2,
            sublinear_tf=True,
            stop_words="english",
        )
        w_mat = self.word_vec_.fit_transform(corpus)

        self.char_vec_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 4),
            max_features=self.max_char_features,
            min_df=2,
            sublinear_tf=True,
        )
        c_mat = self.char_vec_.fit_transform(corpus)

        n_w = min(self.svd_word_dims, max(2, w_mat.shape[1] - 1))
        n_c = min(self.svd_char_dims, max(2, c_mat.shape[1] - 1))

        self.word_svd_ = TruncatedSVD(n_components=n_w, random_state=self.random_state)
        self.word_svd_.fit(w_mat)

        self.uni_svd_ = TruncatedSVD(n_components=min(64, max(2, u_mat.shape[1] - 1)), random_state=self.random_state)
        self.uni_svd_.fit(u_mat)

        self.char_svd_ = TruncatedSVD(n_components=n_c, random_state=self.random_state)
        self.char_svd_.fit(c_mat)

        pure, full, _ = self._compute_blocks(df)
        self.pure_scaler_ = StandardScaler().fit(pure)
        self.full_scaler_ = StandardScaler().fit(full)
        return self

    def _encode_unique_resumes(self, texts: List[str]) -> Dict[str, Any]:
        uniq, inv = np.unique(np.asarray(texts, dtype=object), return_inverse=True)
        ulist = uniq.tolist()
        u_mat = self.uni_vec_.transform(ulist)
        w_mat = self.word_vec_.transform(ulist)
        c_mat = self.char_vec_.transform(ulist)
        w_head = self.word_vec_.transform([_word_slice(t, 0.0, 0.30, 150) for t in ulist])
        w_mid = self.word_vec_.transform([_word_slice(t, 0.30, 0.70, 200) for t in ulist])
        w_tail = self.word_vec_.transform([_word_slice(t, 0.70, 1.0, 150) for t in ulist])

        u_svd = normalize(self.uni_svd_.transform(u_mat))
        w_svd = normalize(self.word_svd_.transform(w_mat))
        c_svd = normalize(self.char_svd_.transform(c_mat))

        parsed = []
        for txt in ulist:
            low = txt.lower()
            toks = _tokenize_alpha(txt)
            tok_set = set(toks)
            bi_set = set(zip(toks, toks[1:]))
            sk_set = tok_set & TECH_DOMAIN_SKILLS
            head_roles = set(_tokenize_alpha(_safe_head(txt, 50))) & ROLE_NOUNS
            yoe, miss_yoe = extract_yoe_features(txt, use_date_ranges=True)
            edu = extract_edu_tier(txt)
            words = max(1, len(txt.split()))
            parsed.append((low, tok_set, bi_set, sk_set, head_roles, yoe, miss_yoe, edu, words, txt.count("|") + txt.count("===")))

        return {
            "inv": inv, "u": u_mat, "w": w_mat, "c": c_mat,
            "w_head": w_head, "w_mid": w_mid, "w_tail": w_tail,
            "u_svd": u_svd, "w_svd": w_svd, "c_svd": c_svd,
            "parsed": parsed,
        }

    def _encode_unique_jds(self, texts: List[str]) -> Dict[str, Any]:
        uniq, inv = np.unique(np.asarray(texts, dtype=object), return_inverse=True)
        ulist = uniq.tolist()
        u_mat = self.uni_vec_.transform(ulist)
        w_mat = self.word_vec_.transform(ulist)
        c_mat = self.char_vec_.transform(ulist)
        w_head = self.word_vec_.transform([_safe_head(t, 40) for t in ulist])
        w_req = self.word_vec_.transform([_extract_jd_req_section(t) for t in ulist])

        u_svd = normalize(self.uni_svd_.transform(u_mat))
        w_svd = normalize(self.word_svd_.transform(w_mat))
        c_svd = normalize(self.char_svd_.transform(c_mat))

        parsed = []
        for txt in ulist:
            low = txt.lower()
            toks = _tokenize_alpha(txt)
            tok_set = set(toks)
            bi_set = set(zip(toks, toks[1:]))
            sk_set = tok_set & TECH_DOMAIN_SKILLS
            head_roles = set(_tokenize_alpha(_safe_head(txt, 40))) & ROLE_NOUNS
            yoe, miss_yoe = extract_yoe_features(txt, use_date_ranges=False)
            edu = extract_edu_tier(txt)
            words = max(1, len(txt.split()))
            parsed.append((low, tok_set, bi_set, sk_set, head_roles, yoe, miss_yoe, edu, words))

        return {
            "inv": inv, "u": u_mat, "w": w_mat, "c": c_mat,
            "w_head": w_head, "w_req": w_req,
            "u_svd": u_svd, "w_svd": w_svd, "c_svd": c_svd,
            "parsed": parsed,
        }

    def _compute_blocks(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Tuple[Any, Any, Any, Any]]:
        r_enc = self._encode_unique_resumes(df["resume_text"].tolist())
        j_enc = self._encode_unique_jds(df["job_description_text"].tolist())
        ri_arr, ji_arr = r_enc["inv"], j_enc["inv"]

        ru_tf, ju_tf = r_enc["u"][ri_arr], j_enc["u"][ji_arr]
        rw, jw = r_enc["w"][ri_arr], j_enc["w"][ji_arr]
        rc, jc = r_enc["c"][ri_arr], j_enc["c"][ji_arr]

        r_head, r_mid, r_tail = r_enc["w_head"][ri_arr], r_enc["w_mid"][ri_arr], r_enc["w_tail"][ri_arr]
        j_head, j_req = j_enc["w_head"][ji_arr], j_enc["w_req"][ji_arr]

        uni_cos = np.asarray(ru_tf.multiply(ju_tf).sum(axis=1)).ravel()
        word_cos = np.asarray(rw.multiply(jw).sum(axis=1)).ravel()
        char_cos = np.asarray(rc.multiply(jc).sum(axis=1)).ravel()

        cos_rfull_jhead = np.asarray(rw.multiply(j_head).sum(axis=1)).ravel()
        cos_rfull_jreq = np.asarray(rw.multiply(j_req).sum(axis=1)).ravel()
        cos_rhead_jhead = np.asarray(r_head.multiply(j_head).sum(axis=1)).ravel()
        cos_rhead_jfull = np.asarray(r_head.multiply(jw).sum(axis=1)).ravel()
        cos_rmid_jfull = np.asarray(r_mid.multiply(jw).sum(axis=1)).ravel()
        cos_rtail_jreq = np.asarray(r_tail.multiply(j_req).sum(axis=1)).ravel()
        max_sec_cos = np.maximum.reduce([cos_rhead_jfull, cos_rmid_jfull, cos_rtail_jreq])

        ru_s, ju_s = r_enc["u_svd"][ri_arr], j_enc["u_svd"][ji_arr]
        rw_s, jw_s = r_enc["w_svd"][ri_arr], j_enc["w_svd"][ji_arr]
        rc_s, jc_s = r_enc["c_svd"][ri_arr], j_enc["c_svd"][ji_arr]

        svd_uni_cos = np.sum(ru_s * ju_s, axis=1)
        svd_word_cos = np.sum(rw_s * jw_s, axis=1)
        svd_char_cos = np.sum(rc_s * jc_s, axis=1)
        svd_word32_cos = np.sum(normalize(rw_s[:, :32]) * normalize(jw_s[:, :32]), axis=1)

        r_parsed = r_enc["parsed"]
        j_parsed = j_enc["parsed"]

        pure_rows: List[List[float]] = []
        extra_shape_rows: List[List[float]] = []

        for idx, (ri, ji) in enumerate(zip(ri_arr, ji_arr)):
            r_low, r_set, r_bi, r_sk, r_roles, r_yoe, r_miss_yoe, r_edu, r_words, r_pipes = r_parsed[ri]
            j_low, j_set, j_bi, j_sk, j_roles, j_yoe, j_miss_yoe, j_edu, j_words = j_parsed[ji]

            inter_1 = len(r_set & j_set)
            union_1 = len(r_set | j_set)
            jacc_1 = inter_1 / union_1 if union_1 else 0.0
            jd_cov_1 = inter_1 / len(j_set) if j_set else 0.0
            res_cov_1 = inter_1 / len(r_set) if r_set else 0.0

            inter_2 = len(r_bi & j_bi)
            union_2 = len(r_bi | j_bi)
            jacc_2 = inter_2 / union_2 if union_2 else 0.0
            jd_cov_2 = inter_2 / len(j_bi) if j_bi else 0.0

            matched_sk = len(r_sk & j_sk)
            sk_cov = matched_sk / len(j_sk) if j_sk else 0.0
            sk_jacc = matched_sk / len(r_sk | j_sk) if (r_sk | j_sk) else 0.0
            missing_sk_ratio = (len(j_sk) - matched_sk) / len(j_sk) if j_sk else 0.0

            role_inter = len(r_roles & j_roles)
            role_cov = role_inter / len(j_roles) if j_roles else 0.0
            role_any_match = 1.0 if role_inter > 0 else 0.0

            both_yoe = 1.0 if (r_miss_yoe == 0 and j_miss_yoe == 0) else 0.0
            yoe_gap = (r_yoe - j_yoe) if both_yoe else 0.0
            under_yoe = 1.0 if (both_yoe and yoe_gap < -1.0) else 0.0
            severe_under_yoe = 1.0 if (both_yoe and yoe_gap <= -3.0) else 0.0
            borderline_yoe = 1.0 if (both_yoe and -1.5 <= yoe_gap < 0.0) else 0.0
            over_yoe = 1.0 if (both_yoe and yoe_gap >= 5.0) else 0.0

            r_miss_edu = 1.0 if r_edu == 0 else 0.0
            j_miss_edu = 1.0 if j_edu == 0 else 0.0
            both_edu = 1.0 if (r_edu > 0 and j_edu > 0) else 0.0
            edu_gap = float(r_edu - j_edu) if both_edu else 0.0
            under_edu = 1.0 if (both_edu and edu_gap < 0) else 0.0

            stat_mismatch = 0.0
            for _, kws in STATUTORY_REQUIREMENTS.items():
                if any(k in j_low for k in kws) and not any(k in r_low for k in kws):
                    stat_mismatch = 1.0
                    break

            jd_entry = 1.0 if re.search(r"\b(intern|junior|entry[- ]?level|0\s*-\s*[12]\s*yrs|fresher|campus)\b", j_low) else 0.0
            res_senior_exec = 1.0 if re.search(r"\b(principal|staff|vp|vice president|director|executive|head of)\b", r_low) else 0.0
            no_coding_cue = 1.0 if ("not written production code" in r_low or "zero coding" in r_low or "without prior programming" in r_low) else 0.0
            overqual_exec_junior = 1.0 if (jd_entry and res_senior_exec) else 0.0
            pipe_density = r_pipes / r_words

            # Partial-match interaction cues: high lexical/skill alignment BUT missing YoE/Edu or slight gap
            high_skill_missing_info = 1.0 if (sk_cov >= 0.6 and (r_miss_yoe == 1 or r_miss_edu == 1)) else 0.0
            high_skill_but_overqual = 1.0 if (sk_cov >= 0.6 and (over_yoe == 1.0 or overqual_exec_junior == 1.0)) else 0.0

            pure_rows.append([
                float(uni_cos[idx]),
                float(word_cos[idx]),
                float(char_cos[idx]),
                float(cos_rfull_jhead[idx]),
                float(cos_rfull_jreq[idx]),
                float(cos_rhead_jhead[idx]),
                float(cos_rhead_jfull[idx]),
                float(cos_rmid_jfull[idx]),
                float(cos_rtail_jreq[idx]),
                float(max_sec_cos[idx]),
                float(svd_uni_cos[idx]),
                float(svd_word_cos[idx]),
                float(svd_word32_cos[idx]),
                float(svd_char_cos[idx]),
                jacc_1,
                jd_cov_1,
                res_cov_1,
                jacc_2,
                jd_cov_2,
                float(matched_sk),
                sk_cov,
                sk_jacc,
                missing_sk_ratio,
                role_cov,
                role_any_match,
                float(r_miss_yoe),
                float(j_miss_yoe),
                both_yoe,
                yoe_gap,
                abs(yoe_gap),
                under_yoe,
                severe_under_yoe,
                borderline_yoe,
                over_yoe,
                r_miss_edu,
                j_miss_edu,
                both_edu,
                edu_gap,
                under_edu,
                stat_mismatch,
                jd_entry,
                res_senior_exec,
                no_coding_cue,
                overqual_exec_junior,
                high_skill_missing_info,
                high_skill_but_overqual,
                pipe_density,
            ])

            extra_shape_rows.append([
                float(len(j_sk)),
                float(len(r_sk)),
                r_yoe,
                j_yoe,
                float(r_edu),
                float(j_edu),
                float(np.log1p(r_words)),
                float(np.log1p(j_words)),
                float(np.log1p(r_words) - np.log1p(j_words)),
            ])

        pure_arr = np.asarray(pure_rows, dtype=np.float32)
        extra_arr = np.asarray(extra_shape_rows, dtype=np.float32)
        full_arr = np.hstack([
            pure_arr,
            extra_arr,
            (rw_s * jw_s).astype(np.float32),
            np.abs(rw_s - jw_s).astype(np.float32),
            (rc_s * jc_s).astype(np.float32),
            np.abs(rc_s - jc_s).astype(np.float32),
        ])
        return pure_arr, full_arr, (rw, jw, rc, jc)

    def transform_pure_align(self, df: pd.DataFrame, scaled: bool = True) -> np.ndarray:
        pure, _, _ = self._compute_blocks(df)
        if scaled:
            return self.pure_scaler_.transform(pure).astype(np.float32)
        return pure

    def transform_all(self, df: pd.DataFrame, scaled: bool = True) -> Tuple[np.ndarray, np.ndarray, sparse.csr_matrix]:
        """Return `(pure_align, full_dense, hybrid_sparse)` in one vectorized pass."""
        pure, full, (rw, jw, rc, jc) = self._compute_blocks(df)
        if scaled:
            pure = self.pure_scaler_.transform(pure).astype(np.float32)
            full = self.full_scaler_.transform(full).astype(np.float32)
        hybrid_sparse = sparse.hstack([rw, jw, rc, jc, sparse.csr_matrix(full)], format="csr")
        return pure, full, hybrid_sparse

    def transform_sparse_texts(self, df: pd.DataFrame) -> sparse.csr_matrix:
        r_uniq, r_inv = np.unique(np.asarray(df["resume_text"].tolist(), dtype=object), return_inverse=True)
        j_uniq, j_inv = np.unique(np.asarray(df["job_description_text"].tolist(), dtype=object), return_inverse=True)
        rw = self.word_vec_.transform(r_uniq.tolist())[r_inv]
        jw = self.word_vec_.transform(j_uniq.tolist())[j_inv]
        rc = self.char_vec_.transform(r_uniq.tolist())[r_inv]
        jc = self.char_vec_.transform(j_uniq.tolist())[j_inv]
        return sparse.hstack([rw, jw, rc, jc], format="csr")

    @staticmethod
    def pure_feature_names() -> List[str]:
        return [
            "uni_cos", "word_cos", "char_cos",
            "cos_rfull_jhead", "cos_rfull_jreq", "cos_rhead_jhead",
            "cos_rhead_jfull", "cos_rmid_jfull", "cos_rtail_jreq", "max_sec_cos",
            "svd_uni_cos", "svd_word_cos", "svd_word32_cos", "svd_char_cos",
            "jacc_1", "jd_cov_1", "res_cov_1", "jacc_2", "jd_cov_2",
            "matched_sk", "sk_cov", "sk_jacc", "missing_sk_ratio",
            "role_cov", "role_any_match",
            "r_miss_yoe", "j_miss_yoe", "both_yoe", "yoe_gap", "abs_yoe_gap",
            "under_yoe", "severe_under_yoe", "borderline_yoe", "over_yoe",
            "r_miss_edu", "j_miss_edu", "both_edu", "edu_gap", "under_edu", "stat_mismatch",
            "jd_entry", "res_senior_exec", "no_coding_cue", "overqual_exec_junior",
            "high_skill_missing_info", "high_skill_but_overqual", "pipe_density",
        ]

    @staticmethod
    def extra_shape_names() -> List[str]:
        return [
            "jd_skill_count", "res_skill_count", "r_yoe", "j_yoe",
            "r_edu", "j_edu", "log_r_words", "log_j_words", "log_len_diff",
        ]
