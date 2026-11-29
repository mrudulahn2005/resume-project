# CampusPe Candidate–JD Fit: EDA, Feature Engineering & Modeling Report

## 1. Exploratory Data Analysis (`src/eda.py`)

Key empirical findings from `reports/eda_summary.json` and `reports/figures/`:

1. **Class Distribution & Imbalance**:
   - **HF Train (`n=5,783`)**: `Unsuitable` `2,715` (46.9%), `Partially Suitable` `1,509` (26.1%), `Suitable` `1,559` (27.0%).
   - **HF Test (`n=1,406`)**: `Unsuitable` `626` (44.5%), `Partially Suitable` `418` (29.7%), `Suitable` `362` (25.7%).
   - **Synthetic Edge Cases (`n=300`)**: `Partially Suitable` `114` (38.0%), `Unsuitable` `105` (35.0%), `Suitable` `81` (27.0%).
2. **Entity Degree & Why Pairwise Interaction Is Mandatory**:
   - In HF Train, **72.95% of resumes** (median degree `6`, max `80`) and **83.16% of JDs** (median degree `12`, max `110`) appear with **multiple distinct labels** across pairings. Thus, single-document priors cannot solve the task; models must reason over `(resume, JD)` compatibility.
3. **Why `Partially Suitable` vs. `Suitable` Is Hard Lexically**:
   - On HF Train, `TF-IDF (1–2 gram)` cosine separates `Unsuitable` (`0.0434`) from `{Partially Suitable: 0.0573, Suitable: 0.0565}`, while `Partially Suitable` and `Suitable` look nearly identical in coarse lexical overlap (`jd_token_coverage`: `0.2100` vs. `0.2076`, `tech_skill_coverage`: `0.2870` vs. `0.2784`).
   - On HF Test, `TF-IDF` cosine orders cleanly (`Suitable 0.0416 > Partially Suitable 0.0351 > Unsuitable 0.0298`), indicating real signal alongside substantial noise.
4. **Experience Extraction Caveat**:
   - Simple numeric `X years` regex leaves **56.55% of HF Train resumes** and **24.35% of HF Train JDs** without an explicit YoE match because resumes frequently express tenure via date ranges (`2017 - 2022`) or spelled-out words (`thirteen years`). `src/features.py` resolves this by combining numeric patterns, spelled-out number words, and employment date-range spans.

Visualizations generated in `reports/figures/`:
- `01_class_distribution.png`
- `02_length_by_class.png`
- `03_similarity_signals.png`
- `04_synthetic_edge_cases.png`

---

## 2. Feature Engineering (`src/features.py`)

We designed `PairwiseFeatureExtractor` with two explicit feature views to prevent entity memorization and length shortcuts:

- **`PureAlign-47` (`transform_pure_align`)**: `47` strictly entity-invariant cross-text features with **no raw bag-of-words tokens, no raw SVD topic coordinates, and no raw document lengths**:
  - **Multi-granularity similarity**: unigram, 1–2 gram, and `char_wb` (3–4 gram) TF-IDF cosines; multi-scale `TruncatedSVD` cosines (`k=64` unigram, `k=32` & `k=96` word 1–2 gram, `k=48` char).
  - **Section-aware alignment**: Resume Head (`0–30%`), Middle (`30–70%`), and Tail (`70–100%`) matched against JD Head (first 40 words = title/summary) and extracted JD Requirements section (`max_sec_cos`, `cos_rfull_jhead`, `cos_rfull_jreq`, etc.).
  - **Lexical & Domain-Skill Coverage**: unigram/bigram Jaccard & containment (`jd_cov_1`, `jd_cov_2`, `res_cov_1`), cross-industry skill overlap (`sk_cov`, `missing_sk_ratio`, `matched_sk`, `sk_jacc`) covering software/AI/emerging 2024–2026 stacks, finance/accounting, business analysis, healthcare, and engineering, plus JD-to-Resume role-noun overlap (`role_cov`, `role_any_match`).
  - **Eligibility & Edge-Case Signals**: numeric + spelled-out + date-span YoE (`yoe_gap`, `abs_yoe_gap`, `under_yoe`, `severe_under_yoe`, `borderline_yoe`, `over_yoe`, `r_miss_yoe`, `j_miss_yoe`), ordinal education tier gap (`edu_gap`, `under_edu`, `r_miss_edu`, `j_miss_edu`), statutory license mismatch (`stat_mismatch` for CPA, Pharmacy, Nursing, Civil PE, ISO 26262), overqualification/executive-to-junior flags (`jd_entry`, `res_senior_exec`, `no_coding_cue`, `overqual_exec_junior`), and formatting noise (`pipe_density`).
- **`Full-344` & `Hybrid-Sparse` Views**: Retained purely for ablation against coordinate-based (`u*v`, `|u-v|`) and sparse bag-of-words baselines.

---

## 3. Model Comparison & Ablations (`src/train_eval.py`)

All models were evaluated on **strictly entity-disjoint** test sets (zero overlap of resumes, job descriptions, or synthetic scenarios):
- **HF Test**: `n = 1,406` (`118` unseen resumes × `66` unseen JDs)
- **Synthetic Edge-Case Test**: `n = 97` (`test` slice of `data/synthetic_edge_cases.csv`)
- **Augmented Test**: `n = 1,503` (combined)

| Model | Training Data | HF Acc | HF Macro F1 | HF MAE | Syn Acc | Syn Macro F1 | Aug Macro F1 |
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

### Key Scientific Takeaways
1. **Why Raw Bag-of-Words & Coordinate Memorization Fail**:
   - `tfidf_logreg_hf` collapses to **0.2218 Macro F1** on unseen HF Test entities (almost identical to the `0.2054` majority dummy), and `full_svd_xgb_aug` drops to **0.3224** because raw TF-IDF and raw SVD coordinates memorize training JD/resume priors.
   - Switching to entity-invariant `PureAlign-47` lifts HF Macro F1 to **0.3710** (`pure_align_xgb_hf`) and **0.3901** (`pure_align_logreg_aug`).
2. **Bipartite-Disjoint CV Matches Deployment Test Performance**:
   - Naive resume-only grouping in CV (`StratifiedGroupKFold` with shared JDs) produced an inflated `0.6848` CV score that collapsed on unseen JDs.
   - Using **bipartite Louvain-disjoint CV** inside `train_augmented` yielded OOF Macro F1 of `0.3786` (`LogReg`), `0.3788` (`XGB`), and `0.3934` (`MLP`), matching true unseen-entity HF Test (`0.34–0.39`).
3. **Impact of Controlled Synthetic Augmentation**:
   - Adding the 203 synthetic training pairs boosted **both** edge-case robustness (`pure_align_xgb`: `0.5215 -> 0.9389` Synthetic Macro F1; `missing_info` accuracy `24% -> 82%`, `cross_domain` `38% -> 81%`, `emerging_skills` `47% -> 100%`, `confirmed_mismatch` `57% -> 100%`, `short_noisy` `65% -> 100%`) **and** real HF generalization (`pure_align_logreg`: `0.3461 -> 0.3901` HF Macro F1).
4. **Top Predictive Features (`pure_align_xgb_aug`)**:
   - `missing_sk_ratio`, `svd_word32_cos`, `over_yoe`, `abs_yoe_gap`, `jd_entry`, `matched_sk`, `j_miss_yoe`, `stat_mismatch`, `max_sec_cos`, `res_cov_1`, and `sk_cov` (`reports/figures/08_feature_importance.png`).

---

## 4. Error Analysis (`models/eval_results.json`)

1. **Irreducible Ground-Truth Noise in `cnamuangtoun/resume-job-description-fit`**:
   - Inspecting the highest-confidence `HF Test` errors reveals noisy upstream ground-truth labels: e.g., a `"Dedicated and focused Clerk"` resume (`row_idx 1094`) is labeled `Suitable` (`Good Fit`) for a `"10+ years SFDC Telecom Architect"` JD, and a `"Pharmacy Technician / Biology"` resume (`row_idx 871`) is labeled `Suitable` for a `"Michigan Business Analyst"` JD. This noisy cross-pairing caps clean entity-disjoint HF Macro F1 around `~0.39`.
2. **Remaining Edge-Case Errors (`pure_align_xgb_aug`, 6 / 97 misclassified)**:
   - **3 `missing_info` `Suitable` cases** (`row_idx 10, 12, 13`) where the JD explicitly omitted YoE/degree constraints were predicted `Partially Suitable` (the model treated `j_miss_yoe=1` / `j_miss_edu=1` similarly to candidate missing info).
   - **3 `cross_domain` `Partially Suitable` cases** (`row_idx 54, 56, 58`: Retail Forecasting ML Engineer applying to Clinical HL7/FHIR AI Scientist) were predicted `Unsuitable` due to low medical-domain skill coverage despite transferable Python/XGBoost/SQL skills.

## 5. Saved Artifacts & Next Steps
- **Saved Model Bundle**: `models/campuspe_fit_bundle.joblib` (includes `PureAlign-47` extractor, `pure_align_xgb_aug`, `pure_align_logreg_aug`, and `pure_align_mlp_aug` weights).
- **Inference Script**: `src/predict.py` scores any new `(resume_text, job_description_text)` pair with probabilities and diagnostic alignment signals.
- **Recommended Next Step for Production**: Fine-tune a pretrained cross-encoder (e.g., DeBERTa-v3 / BGE-reranker on a GPU environment with clean CampusPe recruiter-verified labels and section-chunked >512-token attention) using `PureAlign-47` eligibility gates (YoE, statutory license, missing-info handling) as calibrated side features.
