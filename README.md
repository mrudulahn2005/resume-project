# CampusPe Candidate–Job Description Fit Classifier

An offline-reproducible, entity-invariant machine learning solution that evaluates candidate–job suitability (`Suitable`, `Partially Suitable`, `Unsuitable`), computes a calibrated `0–100` matching score, extracts matched skills and missing mandatory requirements, assesses experience/qualification alignment (distinguishing missing information from confirmed mismatches), and provides an interactive Streamlit UI with PDF upload support.

---

## Quickstart (Local Setup & Execution)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit UI (with PDF Resume/JD Upload)
The trained model bundle (`models/campuspe_fit_bundle.joblib`, 35.2 MB) is included so the UI and `predict()` API work immediately after cloning:
```bash
streamlit run app.py
```
Then open `http://localhost:8501`. You can upload a **Resume PDF** and/or **Job Description PDF** (converted to cleaned text in the background via `src/pdf_utils.py`) or paste plain text / load sidebar presets.

### 3. Use the Callable Python API (`predict(resume, job_description)`)
```python
from src.predict import predict

result = predict(
    resume="B.Tech CS | 3 yrs Python, FastAPI, PostgreSQL, Docker, LangGraph.",
    job_description="Backend Engineer: 2+ yrs Python, FastAPI, PostgreSQL, Docker.",
)
print(result["suitability"], result["matching_score"])
```
Or via CLI (plain text or PDF):
```bash
python src/predict.py --resume "B.Tech CS, 3 yrs Python, FastAPI, Docker." --jd "Backend Engineer: 2+ yrs Python, FastAPI, Docker."
python src/predict.py --resume-pdf path/to/resume.pdf --jd-pdf path/to/jd.pdf
```

### 4. Reproduce Data Prep, EDA, and Training from Scratch
Raw HF CSVs (>50 MB) are excluded from Git via `.gitignore`; `src/data_prep.py` automatically downloads `cnamuangtoun/resume-job-description-fit` into `data/raw/` if missing and builds all leakage-free processed splits:
```bash
python src/data_prep.py     # Downloads/cleans HF data, builds Louvain entity-disjoint splits + 300 synthetic edge cases
python src/eda.py           # Generates EDA summary stats and figures in reports/figures/
python src/train_eval.py    # Runs bipartite-disjoint CV, benchmarks all models, saves bundle & plots
```

---

## Output Contract & Score Meaning (`src/predict.py`)

`predict(resume, job_description)` returns a JSON-serializable dictionary with:
- **`matching_score` (`0–100`)**: Expected ordinal fit score `round((0 * P(Unsuitable) + 50 * P(Partially Suitable) + 100 * P(Suitable)), 1)` with eligibility guardrails:
  - **`70–100` (`Suitable`)**: Core skills, domain, experience, and mandatory credentials align.
  - **`40–69` (`Partially Suitable`)**: Strong partial/adjacent alignment, borderline experience gap, or **missing required information** in the resume (e.g., unstated tenure or degree) requiring recruiter verification.
  - **`0–39` (`Unsuitable`)**: **Confirmed mismatch** on core skills, severe experience deficit, executive-to-intern mismatch, or missing statutory degree/license (e.g., CPA, B.Pharm, Nursing, Civil PE).
- **`suitability`**: `"Suitable"`, `"Partially Suitable"`, or `"Unsuitable"`.
- **`matched_skills`**: Overlap of domain/technical taxonomy terms plus shared capitalized technical identifiers (supports unseen emerging tools).
- **`missing_mandatory_requirements`**: Unmatched JD skills, missing required YoE/education details, and confirmed experience/credential gaps.
- **`experience_and_qualification_assessment`**: Structured object (`status`: `aligned` | `missing_information` | `confirmed_mismatch` | `overqualified`, numeric YoE comparison, education tiers, statutory check, and summary).
- **`explanation`**: Human-readable summary of fit, gaps, and any guardrail applied.

---

## Data Preparation & Leakage Prevention (`docs/dataset_methodology.md`)

- **Primary Source**: Public Hugging Face dataset [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) (`8,000` raw pairs: `Good Fit` -> `Suitable`, `Potential Fit` -> `Partially Suitable`, `No Fit` -> `Unsuitable`).
- **Critical Leakage Audit**: In the original HF split, **476 of 477 unique resumes in `test.csv` (99.8%) also appeared verbatim in `train.csv`**. Because the cleaned graph (`7,987` pairs across `643` resumes and `351` JDs after removing `1` exact duplicate and `6` conflicting-label pairs) forms **1 connected component**, we applied **Louvain bipartite community partitioning** (`src/data_prep.py`), retaining **7,189 / 7,987 pairs (90.01%)** with **0 overlapping resumes** and **0 overlapping JDs** (`HF Train = 5,783`, `HF Test = 1,406`).
- **Controlled Synthetic Edge Cases (`data/synthetic_edge_cases.csv`)**: **300** deterministic pairs (`50` each across `missing_info`, `confirmed_mismatch`, `emerging_skills`, `cross_domain`, `short_noisy`, `overqualified`), split by `scenario_id` into `203` train / `97` test with zero template or entity overlap.

---

## EDA & Feature Engineering Highlights (`docs/eda_and_modeling_report.md`)

| Class Distribution Across Splits | Similarity & Skill Overlap Signals |
| :---: | :---: |
| ![Class Distribution](reports/figures/01_class_distribution.png) | ![Similarity Signals](reports/figures/03_similarity_signals.png) |

1. **Pairwise Interaction Is Essential**: `72.95%` of resumes and `83.16%` of JDs appear with multiple labels across pairings.
2. **`Partially Suitable` vs. `Suitable` Overlap**: Coarse `TF-IDF` cosine separates `Unsuitable` (`0.0434`) from `{Partially Suitable: 0.0573, Suitable: 0.0565}`, requiring fine-grained experience/credential features.
3. **Tenure Parsing**: Numeric `\d+ years` regex missed `56.55%` of HF resumes; `src/features.py` combines numeric, spelled-out (`"thirteen years"`), and employment date spans (`2017 - 2022`).
4. **Entity-Invariant Feature Set (`PureAlign-47`)**: Uses `47` alignment features (multi-scale word/char/SVD cosines, Resume Head/Body/Tail vs. JD Head/Requirements cosines, skill/role coverage, YoE/education gaps, statutory checks, seniority cues) with **zero** raw bag-of-words tokens, raw SVD coordinates, or raw text lengths.

---

## Model Benchmark & Error Analysis

Evaluated on strictly entity-disjoint **HF Test (`n=1,406`)** and unseen-scenario **Synthetic Edge-Case Test (`n=97`)**:

| Model | Training Split | HF Acc | HF Macro F1 | HF Ordinal MAE | Syn Acc | Syn Macro F1 | Aug Macro F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `majority_baseline` | — | 0.4452 | 0.2054 | 0.8122 | 0.3402 | 0.1692 | 0.2032 |
| `tfidf_logreg_hf` | HF Train | 0.4303 | 0.2218 | 0.8257 | 0.4948 | 0.3798 | 0.2523 |
| `pure_align_logreg_hf` | HF Train | 0.3698 | 0.3461 | 0.8926 | 0.3402 | 0.3245 | 0.3472 |
| `pure_align_xgb_hf` | HF Train | 0.3791 | 0.3710 | 0.8229 | 0.5258 | 0.5215 | 0.3801 |
| **`pure_align_logreg_aug`** | **Aug Train** | **0.4054** | **0.3901** | **0.8016** | 0.7423 | 0.7358 | **0.4125** |
| **`pure_align_xgb_aug`** | **Aug Train** | 0.3720 | 0.3690 | 0.8115 | **0.9381** | **0.9389** | 0.4055 |
| `pure_align_mlp_aug` | Aug Train | 0.3421 | 0.3395 | 0.8876 | 0.9588 | 0.9604 | 0.3795 |
| `full_svd_xgb_aug` | Aug Train | 0.4431 | 0.3224 | 0.7575 | 1.0000 | 1.0000 | 0.3832 |
| `pure_align_ensemble` | Aug Train | 0.3570 | 0.3527 | 0.8578 | 0.9588 | 0.9607 | 0.3918 |

| Model Benchmark Comparison | Edge-Case Breakdown (HF-Only vs. Augmented) |
| :---: | :---: |
| ![Model Comparison](reports/figures/05_model_comparison.png) | ![Edge-Case Breakdown](reports/figures/07_edge_case_breakdown.png) |

- **Why `PureAlign-47` Wins**: Raw bag-of-words (`tfidf_logreg_hf`: `0.2218`) and coordinate-based SVD (`full_svd_xgb_aug`: `0.3224`) memorize training entities. Entity-invariant `PureAlign-47` matches **bipartite-disjoint CV (`0.3786–0.3934`)** directly to unseen `HF Test` (`0.3901`), while synthetic augmentation boosts edge-case Macro F1 from `0.5215` to `0.9389` (`pure_align_xgb_aug`).
- **Detailed Reports**:
  - [Dataset Methodology & Leakage Audit](docs/dataset_methodology.md)
  - [EDA & Modeling Report](docs/eda_and_modeling_report.md)
  - [Critical Thinking Responses](docs/critical_thinking.md)

---

## Assumptions, Limitations & AI Usage Disclosure

### Key Assumptions & Limitations
- Public HF ground-truth labels contain substantial noise (e.g., `"Clerk"` labeled `Suitable` for `"10+ yrs SFDC Architect"` in `models/eval_results.json`) and US corporate/staffing skew, capping clean entity-disjoint HF Macro F1 near `0.39`.
- Skill matching relies on lexical taxonomy + capitalized acronym overlap rather than pretrained dense embeddings, which caused 3 `cross_domain` synthetic errors (`HL7/FHIR` vs. transferable Python/XGBoost).
- `pypdf` extracts selectable text layers only; image-only scanned PDFs require an OCR fallback.

### AI Usage Disclosure
An AI coding assistant (Antigravity / Gemini) was used to accelerate boilerplate generation for data-cleaning scripts, synthetic edge-case templates, visualization code, Streamlit UI layout, and documentation structure. All data-leakage discoveries (476/477 HF test resume overlap, bipartite Louvain partitioning), feature engineering ablations (`PureAlign-47` vs. `Full-344` and `TF-IDF`), model evaluations, error analyses, and `predict()` validation tests were independently executed and verified against local deterministic runs.
