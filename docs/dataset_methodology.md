# CampusPe Candidate–Job Description Fit: Dataset Methodology & Leakage Audit

## 1. Data Sources & Offline Reproducibility
The primary benchmark dataset is the public Hugging Face dataset [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit), stored locally in `data/raw/` (`train.csv` and `test.csv`) so the entire pipeline runs reproducibly offline.

| Artifact | Path | Description | Rows |
| :--- | :--- | :--- | ---: |
| Raw HF Train | `data/raw/train.csv` | Unmodified Hugging Face `train` split | 6,241 |
| Raw HF Test | `data/raw/test.csv` | Unmodified Hugging Face `test` split | 1,759 |
| Cleaned Full HF | `data/processed/hf_cleaned_all.csv` | Cleaned, deduplicated, conflict-free HF pairs | 7,987 |
| Leakage-Free HF Train | `data/processed/train.csv` | Entity-disjoint HF training split | 5,783 |
| Leakage-Free HF Test | `data/processed/test.csv` | Entity-disjoint HF evaluation split | 1,406 |
| Synthetic Edge Cases | `data/synthetic_edge_cases.csv` | Controlled 3-group edge-case stress suite | 300 |
| Augmented Train | `data/processed/train_augmented.csv` | `train.csv` + synthetic train slice (`split == "train"`) | 5,986 |
| Augmented Test | `data/processed/test_augmented.csv` | `test.csv` + synthetic test slice (`split == "test"`) | 1,503 |
| Audit Report | `data/processed/data_prep_report.json` | Machine-readable cleaning & split audit metrics | — |

`src/data_prep.py` reads directly from `data/raw/` when present and automatically downloads `train.csv` and `test.csv` from Hugging Face only if missing.

---

## 2. Label Mapping to CampusPe Taxonomy
Raw Hugging Face labels are mapped 1-to-1 to CampusPe's suitability classes:

| Raw HF Label | CampusPe Class | Meaning | Raw Combined Count |
| :--- | :--- | :--- | ---: |
| `Good Fit` | `Suitable` | Strong alignment on required skills, domain, and qualifications | 2,000 (25.0%) |
| `Potential Fit` | `Partially Suitable` | Partial/adjacent match or unverified constraint (e.g., missing info / borderline tenure) | 2,000 (25.0%) |
| `No Fit` | `Unsuitable` | Clear mismatch on core skills, experience level, or mandatory credentials | 4,000 (50.0%) |

---

## 3. Data Quality Inspection & Cleaning (`src/data_prep.py`)
Inspecting the combined 8,000 raw pairs revealed the following issues and deterministic fixes:

1. **Nulls & Empty Strings**: `0` null values and `0` empty/whitespace-only entries in both `resume_text` and `job_description_text` (`0` rows dropped for emptiness).
2. **Duplicates & Conflicting Labels**:
   - **1 exact duplicate** `(resume_text, job_description_text, label)` row in raw `train.csv` was removed.
   - **6 duplicate `(resume_text, job_description_text)` pairs (12 rows)** in raw `train.csv` carried **conflicting labels** (`No Fit` paired with `Good Fit` or `Potential Fit`). All 6 conflicting pairs (12 rows) were removed rather than keeping an arbitrary label, yielding **7,987** conflict-free unique pairs composed of **643 unique resumes** and **351 unique job descriptions**.
3. **Encoding, Mojibake & Control-Character Artifacts**:
   - Raw resumes contained **18 rows with UTF-8/CP1252 mojibake** (e.g., `â€™`), **25 rows with control or Unicode replacement characters** (`\x9d`, `\ufffd`), and **6,847 rows with non-ASCII symbols** such as non-breaking spaces (`\xa0`), zero-width spaces (`\u200b`), soft hyphens (`\xad`), ligatures (`ﬁ`), fancy/Wingdings bullets (`•`, `➢`, `❖`, `\uf0d8`), and smart quotes/dashes.
   - Raw JDs contained **20 rows with non-ASCII `\xa0`** spaces.
   - `clean_text()` repairs mojibake sequences, applies `NFKC` normalization, maps smart punctuation and `\xa0` to standard ASCII equivalents, normalizes decorative/PUA bullets to ` - `, strips zero-width/control/replacement characters, and collapses redundant whitespace while preserving paragraph structure. After cleaning: **0 mojibake rows** and **0 control/`\ufffd` rows** remain.
4. **Extreme Text Lengths**:
   - Cleaned HF resumes range from **84 to 3,134 words** (median **618**, 95th percentile **1,591**, 99th percentile **2,156**; **465** rows exceed 1,500 words and **152** exceed 2,000 words).
   - Cleaned HF JDs range from **11 to 1,254 words** (median **326**, 95th percentile **811**, 99th percentile **1,067**; **23** rows are under 20 words, e.g., a 72-char / 11-word small-business bookkeeping posting).
   - Rather than discarding valid long resumes or valid short JDs, length metadata columns (`resume_char_len`, `resume_word_len`, `jd_char_len`, `jd_word_len`, `is_extreme_length`) are attached so downstream EDA and models can evaluate truncation sensitivity explicitly.

---

## 4. Data Leakage Audit & Entity-Disjoint Partitioning

### 4.1 Severe Leakage in the Original Hugging Face Split
Auditing the raw Hugging Face `train.csv` (642 unique resumes, 280 unique JDs) against `test.csv` (477 unique resumes, 71 unique JDs) uncovered severe entity overlap:
- **476 out of 477 unique resumes in `test.csv` (99.8%) also appear verbatim in `train.csv`**, even though job descriptions had 0 overlap.
- Evaluating on the raw HF split lets a model memorize candidate-level priors/identities from training rather than generalizing to unseen applicants.

### 4.2 Bipartite Community Partitioning
The 7,987 cleaned `(resume_text, job_description_text)` pairs form a bipartite graph $G = (R, J, E)$ with **1 single connected component** (643 resume nodes, 351 JD nodes). Because every entity cannot be isolated by simple connected-component grouping, strict entity-disjointness ($R_{\text{train}} \cap R_{\text{test}} = \emptyset$ **and** $J_{\text{train}} \cap J_{\text{test}} = \emptyset$) requires partitioning both node sets and discarding cross-edges between $(R_{\text{train}}, J_{\text{test}})$ and $(R_{\text{test}}, J_{\text{train}})$.

To minimize discarded cross-edges while preserving a ~20% test split and balanced class proportions:
1. `bipartite_leakage_free_split()` builds $G$ deterministically (sorted edges) and runs **Louvain community detection** (`seed=42`, finding **9 communities**).
2. It selects the community whose internal subgraph best matches the ~20% test target, minimizes dropped cross-edges, and preserves the global label distribution.
3. Only internal edges inside $(R_{\text{train}}, J_{\text{train}})$ and $(R_{\text{test}}, J_{\text{test}})$ are kept:
   - **Retained**: **7,189 / 7,987 pairs (90.01%)**; **798 cross-edges dropped**.
   - **HF Train**: **5,783 rows** (525 unique resumes, 285 unique JDs).
   - **HF Test**: **1,406 rows** (118 unique resumes, 66 unique JDs; **19.56%** of retained pairs).
   - **Verified Overlap**: **0 identical or normalized resumes** and **0 identical or normalized JDs** overlap between train and test.

---

## 5. Synthetic Edge-Case Augmentation (`data/synthetic_edge_cases.csv`)
To probe failure modes absent or underrepresented in public US staffing resumes, `src/generate_synthetic.py` deterministically (`seed=42`) generates **300 controlled pairs** (50 per subcategory, 100 per group), each with a distinct resume and JD (`300` unique resumes, `300` unique JDs):

| Edge-Case Group | Subcategory | Count | Label Breakdown (`Suitable` / `Partially Suitable` / `Unsuitable`) |
| :--- | :--- | ---: | :--- |
| `1_missing_vs_mismatch` | `missing_info` | 50 | 15 / 25 / 10 |
| `1_missing_vs_mismatch` | `confirmed_mismatch` | 50 | 0 / 12 / 38 |
| `2_emerging_and_cross_domain` | `emerging_skills` | 50 | 20 / 16 / 14 |
| `2_emerging_and_cross_domain` | `cross_domain` | 50 | 18 / 18 / 14 |
| `3_short_noisy_and_overqualified` | `short_noisy` | 50 | 18 / 18 / 14 |
| `3_short_noisy_and_overqualified` | `overqualified` | 50 | 10 / 25 / 15 |
| **Total Synthetic** | **All 6 subcategories** | **300** | **81 / 114 / 105** |

### Synthetic Labeling Assumptions
1. **Missing Information vs. Confirmed Mismatch**:
   - When a candidate clearly proves the core technical stack in projects/skills but **omits** formal degree or explicit years of experience required by the JD, the pair is labeled **`Partially Suitable`** (unverified eligibility, not automatic rejection). When the JD itself omits years/degree constraints and the resume satisfies all stated requirements, it is **`Suitable`**. When the resume omits core technical evidence altogether (generic soft skills only), it is **`Unsuitable`**.
   - Conversely, **confirmed mismatches**—explicit 0–1 year fresher profiles for 5–8+ year senior roles, or explicitly non-qualifying degrees for statutory/licensed roles (CPA, B.Pharm, Nursing, Civil PE)—are labeled **`Unsuitable`**, while narrow tenure shortfalls (e.g., ~2.3 yrs vs. 3–4 yrs preferred with full stack match) are **`Partially Suitable`**.
2. **Emerging Skills & Cross-Domain Roles**:
   - Covers 2024–2026 stacks absent from older datasets (e.g., `LangGraph`, `MCP`, `PydanticAI`, `vLLM`, `TensorRT-LLM`, `Polars`, `DuckDB`, `dbt-core`, `Apache Iceberg`, `Rust/Axum`, `Svelte 5`, `DSPy/QLoRA/DPO`) and hybrid verticals (Bioinformatics, LegalTech NLP, Clinical HL7/FHIR AI, FinTech Credit Risk, ROS2 Robotics, CampusEd Product).
   - Direct dual match -> `Suitable`; adjacent transferable stack lacking target domain/framework specifics -> `Partially Suitable`; legacy/non-technical background with superficial domain keywords -> `Unsuitable`.
3. **Short/Noisy & Overqualified**:
   - `short_noisy` deliberately tests terse pipe-delimited PDF dumps, shorthand (`exp:3y`, `BTech`), and realistic typos (`Pythn`, `Kubernetis`, `Postgress`), where label depends on actual skill/domain alignment rather than formatting polish.
   - `overqualified` distinguishes **senior IC technical matches** facing severe seniority/pay-band mismatch for 0–1 yr campus roles (`Partially Suitable`, 25 pairs), **pure executive/VP profiles with >12 yrs away from hands-on coding** applying to 100% coding junior IC roles (`Unsuitable`, 15 pairs), and **senior ICs explicitly seeking IC tracks** where the JD welcomes experienced ICs (`Suitable`, 10 pairs).

To avoid template leakage in `train_augmented.csv` / `test_augmented.csv`, synthetic pairs are split by `scenario_id` stratified across `(edge_case_category, label)` into **203 train** and **97 test** pairs with zero `scenario_id`, resume, or JD overlap.

---

## 6. Class Balance Across Splits

| Split | Total | `Unsuitable` | `Partially Suitable` | `Suitable` |
| :--- | ---: | ---: | ---: | ---: |
| Raw HF Combined | 8,000 | 4,000 (50.0%) | 2,000 (25.0%) | 2,000 (25.0%) |
| Cleaned HF Unique | 7,987 | 3,993 (50.0%) | 1,998 (25.0%) | 1,996 (25.0%) |
| **HF Train (`processed/train.csv`)** | **5,783** | **2,715 (46.9%)** | **1,509 (26.1%)** | **1,559 (27.0%)** |
| **HF Test (`processed/test.csv`)** | **1,406** | **626 (44.5%)** | **418 (29.7%)** | **362 (25.7%)** |
| Synthetic Edge Cases | 300 | 105 (35.0%) | 114 (38.0%) | 81 (27.0%) |
| **Augmented Train (`train_augmented.csv`)** | **5,986** | **2,787 (46.6%)** | **1,586 (26.5%)** | **1,613 (27.0%)** |
| **Augmented Test (`test_augmented.csv`)** | **1,503** | **659 (43.8%)** | **455 (30.3%)** | **389 (25.9%)** |

---

## 7. Known Biases & Limitations
1. **Geography & Hiring Context Skew**: The raw HF dataset reflects predominantly US corporate and staffing-agency postings (e.g., W2/visa clauses, US state/city names, US-style multi-page resumes), whereas CampusPe serves campus and early-career hiring workflows (primarily Indian engineering/management cohorts, CGPA/B.Tech/MCA conventions). Synthetic augmentation partially introduces Indian campus/tech contexts, but domain shift remains.
2. **Domain & Role Concentration**: The HF dataset only spans 643 unique resumes and 351 unique JDs concentrated in IT/Software, Business Analysis, Accounting/Finance, Sales, and Electrical/Operations roles; underrepresented domains (e.g., core manufacturing, design, healthcare) may exhibit weaker generalization.
3. **Class Imbalance (2:1:1)**: Half of HF pairs are `Unsuitable`, while `Partially Suitable` and `Suitable` are ~25% each. Training should use class weights or focal/macro-F1-oriented tuning so `Partially Suitable` is not collapsed into the extremes.
4. **PDF-Extraction Concatenation Artifacts**: Raw HF resumes and JDs frequently contain missing spaces at section/line boundaries from upstream PDF parsing (e.g., `SummaryHighly`, `Foremanwith`, `RoleThe`). Aggressive regex word-splitting risks breaking valid camelCase identifiers (`FastAPI`, `PyTorch`, `LangGraph`), so `clean_text()` preserves token boundaries and leaves subword tokenization / normalization choices to modeling.
5. **Long-Document Truncation Risk**: Because 50% of HF resumes exceed 618 words (and 95th percentile reaches 1,591 words), standard 512-token cross-encoders will truncate later resume sections (often education/projects/certifications) unless chunking, section extraction, or longer-context models are used.
6. **Synthetic Distribution Gap**: Non-short synthetic pairs (10–133 words for resumes, median 45; 19–106 words for JDs, median 37) are shorter and more structured than HF documents (median 618 and 326 words). Models trained on `train_augmented.csv` must be audited against length/formatting shortcuts, and metrics should always be reported separately on pure `data/processed/test.csv` and the synthetic edge-case test slice.
7. **Entity-Disjointness Trade-off**: Enforcing zero overlap on both resumes and JDs required dropping 798 cross-edges (9.99% of cleaned HF pairs). Although class proportions stay well aligned, cross-community pairings are excluded from both splits.
