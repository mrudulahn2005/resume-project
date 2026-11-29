# Critical Thinking Responses (Section 4)

## 1. How would you verify whether a model reporting 98% accuracy is reliable?
High accuracy on candidate-job matching frequently hides **data leakage, class imbalance, or shortcut memorization**:
1. **Audit Entity-Disjoint Splits (Resumes AND JDs)**: Verify zero overlap of resumes and job descriptions across train and test. In our audit of `cnamuangtoun/resume-job-description-fit`, **476 of 477 unique test resumes (99.8%) also appeared verbatim in raw `train.csv`**. Even in CV, grouping only by `resume_text` (leaving JDs shared across folds) produced an inflated **0.6848 Macro F1**, whereas full bipartite-disjoint Louvain CV (**0.3920**) matched true unseen-entity test performance (**0.3901**).
2. **Check Beyond-Accuracy Metrics**: Evaluate **Macro F1**, per-class Precision/Recall, and **Ordinal MAE** (`Unsuitable=0, Partially Suitable=1, Suitable=2`) against a majority dummy. With 50% `Unsuitable` prevalence, a trivial classifier achieves ~45% accuracy (`0.2054` Macro F1).
3. **Shortcut & Feature Ablation**: Strip entity-specific coordinates and raw text lengths. Removing raw SVD coordinates and document lengths (`Full-344` -> `PureAlign-47`) dropped synthetic test accuracy from a shortcut-inflated `100%` to `93.81%` while improving unseen-entity HF Macro F1 from `0.3224` to `0.3901`.
4. **Controlled Edge-Case Stress Testing**: Benchmark separately across `missing_info`, `confirmed_mismatch`, `emerging_skills`, `cross_domain`, `short_noisy`, and `overqualified` slices and audit confidence calibration.

---

## 2. How would you identify the root cause of incorrect predictions?
1. **Confusion Matrix & Ordinal Severity**: Distinguish adjacent boundary errors (`Suitable <-> Partially Suitable`) from severe inversions (`Suitable <-> Unsuitable`).
2. **High-Confidence Error Inspection (Data vs. Model Triage)**: Inspect top-confidence misclassifications (`models/eval_results.json`). On `HF Test`, confidence >0.72 errors revealed **upstream label noise** (e.g., a `"Dedicated and focused Clerk"` resume labeled `Suitable` for a `"10+ yrs SFDC Telecom Architect"` JD, and PII-replacement corruption like `"SummaryDedi100 Montgomery St. 10th Floorted..."`).
3. **Subgroup Attribution**: Slice accuracy across edge-case categories. On the 97 synthetic test pairs, `pure_align_xgb_aug` made 6 errors—3 `missing_info` `Suitable` pairs (where the JD omitted YoE/degree) predicted `Partially Suitable`, and 3 `cross_domain` `Partially Suitable` pairs (transferable Python/ML applying to Clinical HL7/FHIR AI) predicted `Unsuitable`.
4. **Per-Pair Diagnostic Inspection**: Inspect `PureAlign-47` signals (`word_cosine`, `skill_coverage`, `yoe_gap`, `resume_missing_yoe`, `statutory_mismatch`). Live smoke testing showed `resume_missing_yoe=True` was extracted accurately, pinpointing an over-optimistic decision boundary when `skill_coverage=1.0`, which we fixed via explicit eligibility guardrails in `src/predict.py`.

---

## 3. How would you improve performance without collecting additional data?
1. **Remove Memorization-Prone Features**: Dropping raw sparse bag-of-words (`tfidf_logreg_hf`: `0.2218` HF Macro F1) and raw SVD/length coordinates (`full_svd_xgb_aug`: `0.3224`) in favor of `PureAlign-47` raised HF Macro F1 to **`0.3901`**.
2. **Better Signal Extraction from Existing Text**: Numeric-only YoE regex missed **56.55%** of HF Train resumes. Adding spelled-out numbers (`"thirteen years"`), date-range tenure spans (`2017 - 2022`), and section-aware cosines (Resume Head/Body/Tail vs. JD Head/Requirements) extracts stronger signal from identical text.
3. **Data Hygiene**: Removing 6 conflicting-label duplicate pairs (12 rows) and repairing 18 mojibake + 25 control-character resume rows eliminates label contradictions.
4. **Probability Calibration & Eligibility Guardrails**: Tune class thresholds on bipartite-disjoint CV and enforce domain constraints separating missing information (`Partially Suitable`) from confirmed statutory/credential mismatches (`Unsuitable`).
5. **Skill Alias Normalization**: Map common typos and adjacent tools (`Pythn -> Python`, `Postgress -> PostgreSQL`) without extra labels.

---

## 4. How would your solution handle unseen skills, job roles, and candidate profiles?
1. **Entity-Invariant Feature Space (`PureAlign-47`)**: Excludes raw resume/JD vocabulary and raw SVD topic coordinates so unseen candidate names, companies, or rare role titles never suffer out-of-vocabulary failure.
2. **Character n-gram (`char_wb` 3–4) Similarity**: Captures typos (`Kubernetis`), PDF-extraction concatenations (`SummaryHighly`), and morphological variants.
3. **Query-Time Dynamic Overlap & Acronym Matching**: Measures lexical containment (`jd_cov_1`, `word_cos`, `cos_rfull_jreq`) and shared capitalized technical terms directly between the incoming resume and JD, recognizing brand-new frameworks (`LangGraph`, `MCP`, `Mojo`) immediately at inference time (`100%` accuracy on `emerging_skills` test cases).
4. **Role-Agnostic Eligibility & Seniority Signals**: Role-noun overlap (`role_cov`), YoE gap, education tier gap, statutory license checks, and overqualification cues transfer across industries.

---

## 5. How would you monitor model performance and detect degradation after deployment?
1. **Input & Extraction Drift**: Track rolling distributions of `resume_word_len`, `jd_word_len`, PDF-extraction failure rates, `resume_missing_yoe` rates, and `skill_coverage == 0` rates.
2. **Prediction & Calibration Drift**: Monitor daily class shares (`Suitable` / `Partially Suitable` / `Unsuitable`) via Population Stability Index (PSI) and mean entropy to catch collapse toward a single class.
3. **Synthetic Canary Regression Suite**: Re-score the deterministic edge-case test slice after every code, skill-taxonomy, or model update.
4. **Delayed Ground-Truth Feedback Loop**: Join logged predictions and diagnostics against CampusPe recruiter outcomes (`shortlisted`, `interviewed`, `rejected`) to compute weekly Macro F1 and subgroup calibration error.

---

## 6. What are the three most significant limitations of your implementation, and how would you address them?
1. **Upstream HF Label Noise & Geography Skew (`HF Macro F1` capped at `~0.39`)**:
   - *Evidence*: `cnamuangtoun/resume-job-description-fit` reflects US corporate/staffing postings and contains noisy cross-paired labels (e.g., `Clerk` -> `Suitable` for `10+ yrs SFDC Architect` in `models/eval_results.json`).
   - *Mitigation*: Collect recruiter-verified CampusPe campus hiring labels and filter noisy public pairs using cross-encoder consensus / confident learning (`cleanlab`).
2. **Lexical Skill Intersection vs. Soft Semantic Equivalence**:
   - *Evidence*: The 3 `cross_domain` synthetic errors (`row_idx 54, 56, 58`) occurred when transferable skills (`XGBoost`, `Time-Series Forecasting`) did not lexically overlap with domain terms (`HL7/FHIR`), and `3` `missing_info` `Suitable` pairs were flagged `Partially Suitable` when the JD omitted YoE/degree constraints.
   - *Mitigation*: Add local pretrained sentence/skill embeddings (`bge-small-en` / `all-MiniLM-L6-v2`) for requirement-by-requirement semantic matching and refine asymmetric `jd_missing_yoe` handling.
3. **Long-Resume Cosine Dilution & No Scanned-PDF OCR**:
   - *Evidence*: 50% of HF resumes exceed 618 words (up to 3,134 words), diluting global TF-IDF cosines, and `pypdf` rejects image-only scanned PDFs.
   - *Mitigation*: Add bullet-level requirement-to-experience max-similarity pooling and an offline OCR fallback (`pytesseract`).
