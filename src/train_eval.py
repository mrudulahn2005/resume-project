"""Train, tune, benchmark, and save CampusPe Candidate-JD Fit models.

Evaluates strictly on two entity-disjoint test sets:
1. Pure HF Test (`data/processed/test.csv`, n=1,406; zero resume/JD overlap with train)
2. Synthetic Edge-Case Test (`data/processed/test_augmented.csv` synthetic slice, n=97; zero scenario/entity overlap)

Benchmarks:
- majority_baseline
- tfidf_logreg_hf       (raw sparse TF-IDF baseline on HF-only)
- pure_align_logreg_hf  (47 entity-invariant alignment features on HF-only)
- pure_align_xgb_hf     (47 entity-invariant alignment features on HF-only)
- pure_align_logreg_aug (47 entity-invariant alignment features on Augmented)
- pure_align_xgb_aug    (47 entity-invariant alignment features on Augmented)
- pure_align_mlp_aug    (PyTorch CrossInteractionMLP on 47 entity-invariant features, Augmented)
- full_svd_xgb_aug      (344-dim ablation including raw SVD coordinates + lengths, Augmented)
- pure_align_ensemble   (bipartite-disjoint CV-weighted blend of PureAlign LogReg + XGB + MLP)

Outputs:
- `models/campuspe_fit_bundle.joblib`
- `models/eval_results.json`
- `reports/figures/05_model_comparison.png` ... `08_feature_importance.png`
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import PairwiseFeatureExtractor  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

CLASS_ORDER = ["Unsuitable", "Partially Suitable", "Suitable"]
LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(CLASS_ORDER)}
ID_TO_LABEL = {idx: lbl for idx, lbl in enumerate(CLASS_ORDER)}
SEED = 42


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CrossInteractionMLP(nn.Module):
    """Compact regularized MLP over entity-invariant alignment features."""

    def __init__(self, in_dim: int, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_pytorch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_weights: np.ndarray,
    epochs: int = 35,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    seed: int = SEED,
) -> CrossInteractionMLP:
    set_seeds(seed)
    model = CrossInteractionMLP(X_train.shape[1], num_classes=len(CLASS_ORDER))
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    return model


@torch.no_grad()
def predict_mlp_proba(model: CrossInteractionMLP, X: np.ndarray) -> np.ndarray:
    model.eval()
    logits = model(torch.tensor(X, dtype=torch.float32))
    return torch.softmax(logits, dim=-1).cpu().numpy()


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    per_cls = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=CLASS_ORDER,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "ordinal_mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "per_class_f1": {c: round(float(per_cls[c]["f1-score"]), 4) for c in CLASS_ORDER},
        "per_class_recall": {c: round(float(per_cls[c]["recall"]), 4) for c in CLASS_ORDER},
        "per_class_precision": {c: round(float(per_cls[c]["precision"]), 4) for c in CLASS_ORDER},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def evaluate_edge_case_breakdown(df_syn_test: pd.DataFrame, y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    breakdown: Dict[str, Any] = {}
    for cat, idx in df_syn_test.groupby("edge_case_category").groups.items():
        pos = df_syn_test.index.get_indexer(list(idx))
        yt = y_true[pos]
        yp = y_pred[pos]
        breakdown[cat] = {
            "count": int(len(pos)),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        }
    return breakdown


def bipartite_cv_tune_ensemble(
    df_train: pd.DataFrame,
    y_train: np.ndarray,
    n_folds: int = 3,
) -> Tuple[float, float, float]:
    """Run entity-disjoint bipartite Louvain CV inside `df_train` to tune ensemble weights without leakage."""
    G = nx.Graph()
    for r_txt, j_txt in sorted(zip(df_train["resume_text"], df_train["job_description_text"])):
        G.add_edge(("R", r_txt), ("J", j_txt))
    comms = sorted(nx.community.louvain_communities(G, seed=SEED), key=len, reverse=True)

    # Assign communities round-robin to `n_folds` balanced groups
    fold_nodes: List[set] = [set() for _ in range(n_folds)]
    for i, c in enumerate(comms):
        fold_nodes[i % n_folds].update(c)

    oof_idx: List[int] = []
    oof_lr_list, oof_xgb_list, oof_mlp_list = [], [], []

    for f in range(n_folds):
        va_r = {n[1] for n in fold_nodes[f] if n[0] == "R"}
        va_j = {n[1] for n in fold_nodes[f] if n[0] == "J"}
        va_mask = df_train["resume_text"].isin(va_r) & df_train["job_description_text"].isin(va_j)
        tr_mask = (~df_train["resume_text"].isin(va_r)) & (~df_train["job_description_text"].isin(va_j))
        if va_mask.sum() < 50 or tr_mask.sum() < 200:
            continue

        tr_sub = df_train.loc[tr_mask].reset_index(drop=True)
        va_sub = df_train.loc[va_mask].reset_index(drop=True)
        y_tr, y_va = y_train[tr_mask.values], y_train[va_mask.values]

        ext = PairwiseFeatureExtractor()
        ext.fit(tr_sub)
        Xp_tr = ext.transform_pure_align(tr_sub)
        Xp_va = ext.transform_pure_align(va_sub)

        cls_w = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y_tr)
        samp_w = compute_sample_weight("balanced", y=y_tr)

        lr = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=SEED)
        lr.fit(Xp_tr, y_tr)
        oof_lr_list.append(lr.predict_proba(Xp_va))

        xgb = XGBClassifier(
            n_estimators=220,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=SEED,
            n_jobs=4,
            eval_metric="mlogloss",
        )
        xgb.fit(Xp_tr, y_tr, sample_weight=samp_w)
        oof_xgb_list.append(xgb.predict_proba(Xp_va))

        mlp = train_pytorch_mlp(Xp_tr, y_tr, cls_w, epochs=30, seed=SEED)
        oof_mlp_list.append(predict_mlp_proba(mlp, Xp_va))
        oof_idx.extend(np.where(va_mask.values)[0].tolist())

    oof_lr = np.vstack(oof_lr_list)
    oof_xgb = np.vstack(oof_xgb_list)
    oof_mlp = np.vstack(oof_mlp_list)
    y_oof = y_train[oof_idx]

    best_weights = (0.4, 0.3, 0.3)
    best_f1 = -1.0
    for w_lr in np.linspace(0.2, 0.7, 6):
        for w_xgb in np.linspace(0.1, 0.6, 6):
            w_mlp = 1.0 - w_lr - w_xgb
            if w_mlp < -1e-6:
                continue
            w_mlp = max(0.0, w_mlp)
            blend = w_lr * oof_lr + w_xgb * oof_xgb + w_mlp * oof_mlp
            f1 = f1_score(y_oof, np.argmax(blend, axis=1), average="macro")
            if f1 > best_f1:
                best_f1 = f1
                best_weights = (round(float(w_lr), 2), round(float(w_xgb), 2), round(float(w_mlp), 2))

    print(
        f"Bipartite Entity-Disjoint CV (n={len(y_oof)}): "
        f"LogReg={f1_score(y_oof, np.argmax(oof_lr,1), average='macro'):.4f}, "
        f"XGB={f1_score(y_oof, np.argmax(oof_xgb,1), average='macro'):.4f}, "
        f"MLP={f1_score(y_oof, np.argmax(oof_mlp,1), average='macro'):.4f} "
        f"-> Best Blend {best_weights}={best_f1:.4f}",
        flush=True,
    )
    return best_weights


def make_model_plots(
    results: Dict[str, Any],
    best_name: str,
    y_hf_test: np.ndarray,
    best_hf_probs: np.ndarray,
    y_syn_test: np.ndarray,
    best_syn_probs: np.ndarray,
    feat_importances: List[Tuple[str, float]],
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    model_names = list(results["models"].keys())
    hf_f1s = [results["models"][m]["hf_test"]["macro_f1"] for m in model_names]
    syn_f1s = [results["models"][m]["syn_test"]["macro_f1"] for m in model_names]

    x = np.arange(len(model_names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(13, 5.2))
    b1 = ax.bar(x - w / 2, hf_f1s, width=w, label="HF Test (Unseen Resumes & JDs, n=1,406)", color="#2b5c8f")
    b2 = ax.bar(x + w / 2, syn_f1s, width=w, label="Synthetic Edge-Case Test (n=97)", color="#d97a2b")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=22, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Macro F1 Score")
    ax.set_title("Model Benchmark: Entity-Disjoint HF Test vs. Synthetic Edge Cases", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_model_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (title, yt, probs) in zip(
        axes,
        [("HF Test (n=1,406)", y_hf_test, best_hf_probs), ("Synthetic Edge-Case Test (n=97)", y_syn_test, best_syn_probs)],
    ):
        yp = np.argmax(probs, axis=1)
        cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        labels = np.array([[f"{cm[i,j]}\n({cm_norm[i,j]*100:.0f}%)" for j in range(3)] for i in range(3)])
        sns.heatmap(cm_norm, annot=labels, fmt="", cmap="Blues", xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER, ax=ax, cbar=False, vmin=0, vmax=1)
        ax.set_title(f"{best_name}: {title}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_confusion_matrix_best.png", dpi=160)
    plt.close(fig)

    hf_only_ec = results["models"]["pure_align_xgb_hf"]["synthetic_breakdown"]
    aug_best_ec = results["models"][best_name]["synthetic_breakdown"]
    cats = sorted(hf_only_ec.keys())
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    xc = np.arange(len(cats))
    b1 = ax.bar(xc - 0.18, [hf_only_ec[c]["accuracy"] for c in cats], width=0.36, label="pure_align_xgb_hf (HF only)", color="#7f8c8d")
    b2 = ax.bar(xc + 0.18, [aug_best_ec[c]["accuracy"] for c in cats], width=0.36, label=f"{best_name} (Augmented)", color="#2e8b57")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h*100:.0f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, rotation=18, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy")
    ax.set_title("Edge-Case Stress Test by Category: HF-Only vs. Augmented Best Model", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_edge_case_breakdown.png", dpi=160)
    plt.close(fig)

    top_feats = feat_importances[:18][::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh([f[0] for f in top_feats], [f[1] for f in top_feats], color="#3465a4")
    ax.set_xlabel("XGBoost Gain/Importance Share (PureAlign-47)")
    ax.set_title("Top 18 Entity-Invariant Alignment Features", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_feature_importance.png", dpi=160)
    plt.close(fig)


def run_training_and_evaluation() -> Dict[str, Any]:
    set_seeds(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    hf_train = pd.read_csv(PROCESSED_DIR / "train.csv")
    hf_test = pd.read_csv(PROCESSED_DIR / "test.csv")
    aug_train = pd.read_csv(PROCESSED_DIR / "train_augmented.csv")
    aug_test = pd.read_csv(PROCESSED_DIR / "test_augmented.csv")
    syn_test_df = aug_test[aug_test["source"] == "synthetic_edge_case"].copy().reset_index(drop=True)

    y_hf_train = hf_train["label"].map(LABEL_TO_ID).values
    y_hf_test = hf_test["label"].map(LABEL_TO_ID).values
    y_aug_train = aug_train["label"].map(LABEL_TO_ID).values
    y_aug_test = aug_test["label"].map(LABEL_TO_ID).values
    y_syn_test = syn_test_df["label"].map(LABEL_TO_ID).values

    # Fit separate extractors for HF-only vs Augmented training
    ext_hf = PairwiseFeatureExtractor()
    ext_hf.fit(hf_train)
    Xp_hf_tr, _, _ = ext_hf.transform_all(hf_train)
    Xp_hf_te_on_hf, _, _ = ext_hf.transform_all(hf_test)
    Xp_syn_te_on_hf, _, _ = ext_hf.transform_all(syn_test_df)
    Xp_aug_te_on_hf, _, _ = ext_hf.transform_all(aug_test)

    ext_aug = PairwiseFeatureExtractor()
    ext_aug.fit(aug_train)
    Xp_aug_tr, Xf_aug_tr, _ = ext_aug.transform_all(aug_train)
    Xp_hf_te, Xf_hf_te, _ = ext_aug.transform_all(hf_test)
    Xp_syn_te, Xf_syn_te, _ = ext_aug.transform_all(syn_test_df)
    Xp_aug_te, Xf_aug_te, _ = ext_aug.transform_all(aug_test)

    models_results: Dict[str, Any] = {}
    stored_probs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def record(name: str, p_hf: np.ndarray, p_syn: np.ndarray, p_aug: np.ndarray) -> None:
        models_results[name] = {
            "hf_test": compute_metrics(y_hf_test, p_hf),
            "syn_test": compute_metrics(y_syn_test, p_syn),
            "aug_test": compute_metrics(y_aug_test, p_aug),
            "synthetic_breakdown": evaluate_edge_case_breakdown(syn_test_df, y_syn_test, p_syn),
        }
        stored_probs[name] = (p_hf, p_syn)

    # 0. Majority baseline
    record(
        "majority_baseline",
        np.tile([1.0, 0.0, 0.0], (len(hf_test), 1)),
        np.tile([1.0, 0.0, 0.0], (len(syn_test_df), 1)),
        np.tile([1.0, 0.0, 0.0], (len(aug_test), 1)),
    )

    # 1. Sparse TF-IDF baseline (HF only)
    Xs_tr = ext_hf.transform_sparse_texts(hf_train)
    lr_sparse_hf = LogisticRegression(C=0.3, max_iter=800, class_weight="balanced", random_state=SEED)
    lr_sparse_hf.fit(Xs_tr, y_hf_train)
    record(
        "tfidf_logreg_hf",
        lr_sparse_hf.predict_proba(ext_hf.transform_sparse_texts(hf_test)),
        lr_sparse_hf.predict_proba(ext_hf.transform_sparse_texts(syn_test_df)),
        lr_sparse_hf.predict_proba(ext_hf.transform_sparse_texts(aug_test)),
    )

    # 2. PureAlign-47 + LogReg (HF only)
    lr_pure_hf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=SEED)
    lr_pure_hf.fit(Xp_hf_tr, y_hf_train)
    record(
        "pure_align_logreg_hf",
        lr_pure_hf.predict_proba(Xp_hf_te_on_hf),
        lr_pure_hf.predict_proba(Xp_syn_te_on_hf),
        lr_pure_hf.predict_proba(Xp_aug_te_on_hf),
    )

    # 3. PureAlign-47 + XGBoost (HF only ablation)
    xgb_pure_hf = XGBClassifier(
        n_estimators=220, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=5.0, random_state=SEED, n_jobs=4, eval_metric="mlogloss",
    )
    xgb_pure_hf.fit(Xp_hf_tr, y_hf_train, sample_weight=compute_sample_weight("balanced", y_hf_train))
    record(
        "pure_align_xgb_hf",
        xgb_pure_hf.predict_proba(Xp_hf_te_on_hf),
        xgb_pure_hf.predict_proba(Xp_syn_te_on_hf),
        xgb_pure_hf.predict_proba(Xp_aug_te_on_hf),
    )

    # 4. PureAlign-47 + LogReg (Augmented)
    lr_pure_aug = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=SEED)
    lr_pure_aug.fit(Xp_aug_tr, y_aug_train)
    p_lr_hf = lr_pure_aug.predict_proba(Xp_hf_te)
    p_lr_syn = lr_pure_aug.predict_proba(Xp_syn_te)
    p_lr_aug = lr_pure_aug.predict_proba(Xp_aug_te)
    record("pure_align_logreg_aug", p_lr_hf, p_lr_syn, p_lr_aug)

    # 5. PureAlign-47 + XGBoost (Augmented)
    xgb_pure_aug = XGBClassifier(
        n_estimators=220, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=5.0, random_state=SEED, n_jobs=4, eval_metric="mlogloss",
    )
    xgb_pure_aug.fit(Xp_aug_tr, y_aug_train, sample_weight=compute_sample_weight("balanced", y_aug_train))
    p_xgb_hf = xgb_pure_aug.predict_proba(Xp_hf_te)
    p_xgb_syn = xgb_pure_aug.predict_proba(Xp_syn_te)
    p_xgb_aug = xgb_pure_aug.predict_proba(Xp_aug_te)
    record("pure_align_xgb_aug", p_xgb_hf, p_xgb_syn, p_xgb_aug)

    # 6. PureAlign-47 + PyTorch CrossInteractionMLP (Augmented)
    cls_w_aug = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y_aug_train)
    mlp_pure_aug = train_pytorch_mlp(Xp_aug_tr, y_aug_train, cls_w_aug, epochs=35, seed=SEED)
    p_mlp_hf = predict_mlp_proba(mlp_pure_aug, Xp_hf_te)
    p_mlp_syn = predict_mlp_proba(mlp_pure_aug, Xp_syn_te)
    p_mlp_aug = predict_mlp_proba(mlp_pure_aug, Xp_aug_te)
    record("pure_align_mlp_aug", p_mlp_hf, p_mlp_syn, p_mlp_aug)

    # 7. Full 344-dim SVD+Length Ablation + XGBoost (Augmented)
    xgb_full_aug = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.85,
        colsample_bytree=0.7, reg_lambda=3.0, random_state=SEED, n_jobs=4, eval_metric="mlogloss",
    )
    xgb_full_aug.fit(Xf_aug_tr, y_aug_train, sample_weight=compute_sample_weight("balanced", y_aug_train))
    record(
        "full_svd_xgb_aug",
        xgb_full_aug.predict_proba(Xf_hf_te),
        xgb_full_aug.predict_proba(Xf_syn_te),
        xgb_full_aug.predict_proba(Xf_aug_te),
    )

    # 8. Bipartite-disjoint CV-weighted PureAlign Ensemble
    w_lr, w_xgb, w_mlp = bipartite_cv_tune_ensemble(aug_train, y_aug_train, n_folds=3)
    p_ens_hf = w_lr * p_lr_hf + w_xgb * p_xgb_hf + w_mlp * p_mlp_hf
    p_ens_syn = w_lr * p_lr_syn + w_xgb * p_xgb_syn + w_mlp * p_mlp_syn
    p_ens_aug = w_lr * p_lr_aug + w_xgb * p_xgb_aug + w_mlp * p_mlp_aug
    record("pure_align_ensemble", p_ens_hf, p_ens_syn, p_ens_aug)

    pure_names = PairwiseFeatureExtractor.pure_feature_names()
    feat_importances = sorted(
        zip(pure_names, [float(v) for v in xgb_pure_aug.feature_importances_]),
        key=lambda x: x[1],
        reverse=True,
    )

    best_model_name = max(
        [m for m in models_results if m != "majority_baseline"],
        key=lambda m: 0.7 * models_results[m]["hf_test"]["macro_f1"] + 0.3 * models_results[m]["syn_test"]["macro_f1"],
    )

    best_hf_probs, best_syn_probs = stored_probs[best_model_name]

    def collect_errors(df_eval: pd.DataFrame, yt: np.ndarray, probs: np.ndarray, limit: int = 8) -> List[Dict[str, Any]]:
        yp = np.argmax(probs, axis=1)
        errs = []
        for idx in range(len(df_eval)):
            if yp[idx] != yt[idx]:
                conf = float(probs[idx, yp[idx]])
                errs.append({
                    "row_idx": int(idx),
                    "true_label": ID_TO_LABEL[int(yt[idx])],
                    "pred_label": ID_TO_LABEL[int(yp[idx])],
                    "pred_confidence": round(conf, 4),
                    "edge_case_category": str(df_eval.iloc[idx].get("edge_case_category", "none")),
                    "resume_words": int(df_eval.iloc[idx].get("resume_word_len", 0)),
                    "jd_words": int(df_eval.iloc[idx].get("jd_word_len", 0)),
                    "resume_snippet": str(df_eval.iloc[idx]["resume_text"])[:180].replace("\n", " "),
                    "jd_snippet": str(df_eval.iloc[idx]["job_description_text"])[:180].replace("\n", " "),
                })
        errs.sort(key=lambda d: d["pred_confidence"], reverse=True)
        return errs[:limit]

    eval_payload = {
        "best_model": best_model_name,
        "ensemble_weights": {"pure_align_logreg": w_lr, "pure_align_xgb": w_xgb, "pure_align_mlp": w_mlp},
        "models": models_results,
        "top_feature_importances": [{"feature": f, "importance": round(v, 5)} for f, v in feat_importances[:25]],
        "hf_test_top_errors": collect_errors(hf_test, y_hf_test, best_hf_probs, limit=8),
        "syn_test_top_errors": collect_errors(syn_test_df, y_syn_test, best_syn_probs, limit=8),
    }

    (MODEL_DIR / "eval_results.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    bundle = {
        "class_order": CLASS_ORDER,
        "best_model_name": best_model_name,
        "ensemble_weights": (w_lr, w_xgb, w_mlp),
        "feature_extractor": ext_aug,
        "pure_align_logreg": lr_pure_aug,
        "pure_align_xgb": xgb_pure_aug,
        "mlp_state_dict": mlp_pure_aug.state_dict(),
        "mlp_in_dim": Xp_aug_tr.shape[1],
    }
    joblib.dump(bundle, MODEL_DIR / "campuspe_fit_bundle.joblib", compress=3)

    make_model_plots(
        eval_payload,
        best_model_name,
        y_hf_test,
        best_hf_probs,
        y_syn_test,
        best_syn_probs,
        feat_importances,
    )
    return eval_payload


def print_summary(payload: Dict[str, Any]) -> None:
    print("=" * 92)
    print("CAMPUSPE MODEL BENCHMARK RESULTS (ENTITY-DISJOINT EVALUATION)")
    print("=" * 92)
    print(f"{'Model':23s} | {'HF Acc':>7s} | {'HF MacF1':>8s} | {'HF MAE':>6s} | {'Syn Acc':>7s} | {'Syn MacF1':>9s} | {'Aug MacF1':>9s}")
    print("-" * 92)
    for name, m in payload["models"].items():
        hf = m["hf_test"]
        sy = m["syn_test"]
        au = m["aug_test"]
        print(
            f"{name:23s} | {hf['accuracy']:7.4f} | {hf['macro_f1']:8.4f} | {hf['ordinal_mae']:6.4f} | "
            f"{sy['accuracy']:7.4f} | {sy['macro_f1']:9.4f} | {au['macro_f1']:9.4f}"
        )
    print("-" * 92)
    best = payload["best_model"]
    print(f"Selected Best Model  : {best} (ensemble weights={payload['ensemble_weights']})")
    print(f"Best HF Per-Class F1 : {payload['models'][best]['hf_test']['per_class_f1']}")
    print("Best Synthetic Breakdown:")
    for cat, stats in payload["models"][best]["synthetic_breakdown"].items():
        print(f"  - {cat:20s}: n={stats['count']:2d}, acc={stats['accuracy']:.4f}, macro_f1={stats['macro_f1']:.4f}")
    print("=" * 92)


if __name__ == "__main__":
    res = run_training_and_evaluation()
    print_summary(res)
