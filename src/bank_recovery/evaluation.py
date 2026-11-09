"""Model evaluation: metrics, decision-policy cost, CV comparison, calibration,
leakage ablation and per-group metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from bank_recovery.business_rules import should_act
from bank_recovery.config import (
    DELINQUENCY_STATE_FEATURES,
    EARLY_ACTION_SAVED_SHARE,
    FEATURES,
    INTERVENTION_COST_FCFA,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
)
from bank_recovery.model import build_pipeline


def classification_metrics(y: np.ndarray, proba: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    """Ranking and probability metrics on `proba`; decision metrics on the `flagged` actions."""
    pred = np.asarray(flagged).astype(int)
    return {
        "auc_roc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "brier": float(brier_score_loss(y, proba)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "flagged_rate": float(pred.mean()),
    }


# ── Decision policies and their cost ──────────────────────────────────────
def policy_cost(
    y: np.ndarray,
    flagged: np.ndarray,
    balances: np.ndarray,
    intervention_cost: float = INTERVENTION_COST_FCFA,
    saved_share: float = EARLY_ACTION_SAVED_SHARE,
) -> dict[str, float]:
    """Realised portfolio cost (FCFA) of a set of interventions.

    Every flagged client costs one intervention. Every missed default costs the share of
    its balance an early intervention would have saved.
    """
    y = np.asarray(y)
    flagged = np.asarray(flagged, dtype=bool)
    loss_if_missed = np.asarray(balances, dtype=float) * saved_share
    intervention = flagged.sum() * intervention_cost
    missed_loss = loss_if_missed[(~flagged) & (y == 1)].sum()
    return {
        "intervention_cost": float(intervention),
        "missed_default_loss": float(missed_loss),
        "total_cost": float(intervention + missed_loss),
        "recall": float(flagged[y == 1].mean()) if (y == 1).any() else 0.0,
        "flagged_rate": float(flagged.mean()),
    }


def cost_curve(
    y: np.ndarray,
    proba: np.ndarray,
    balances: np.ndarray,
    thresholds: np.ndarray | None = None,
    intervention_cost: float = INTERVENTION_COST_FCFA,
    saved_share: float = EARLY_ACTION_SAVED_SHARE,
) -> pd.DataFrame:
    """Cost of the global-threshold policy (act when p >= t) for a range of thresholds."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.02, 0.96, 0.01), 2)
    proba = np.asarray(proba)
    return pd.DataFrame(
        [
            {"threshold": float(t), **policy_cost(y, proba >= t, balances, intervention_cost, saved_share)}
            for t in thresholds
        ]
    )


def expected_value_policy(
    y: np.ndarray,
    proba: np.ndarray,
    balances: np.ndarray,
    intervention_cost: float = INTERVENTION_COST_FCFA,
    saved_share: float = EARLY_ACTION_SAVED_SHARE,
) -> dict[str, float]:
    """Cost of the production rule: act when p x balance x saved_share > cost."""
    flagged = should_act(proba, balances, intervention_cost, saved_share)
    return policy_cost(y, flagged, balances, intervention_cost, saved_share)


def _cheapest_row(curve: pd.DataFrame) -> pd.Series:
    return curve.iloc[int(np.argmin(np.asarray(curve["total_cost"], dtype=float)))]


def optimal_threshold(curve: pd.DataFrame) -> float:
    return float(_cheapest_row(curve)["threshold"])


def cost_sensitivity(
    y: np.ndarray,
    proba: np.ndarray,
    balances: np.ndarray,
    intervention_costs: tuple[float, ...] = (25_000, 75_000, 150_000, 300_000),
    saved_shares: tuple[float, ...] = (0.05, 0.10, 0.15),
) -> pd.DataFrame:
    """Expected-value policy vs. the best global threshold under a grid of cost assumptions."""
    rows = []
    for cost in intervention_costs:
        for share in saved_shares:
            ev_policy = expected_value_policy(y, proba, balances, cost, share)
            best = _cheapest_row(cost_curve(y, proba, balances, intervention_cost=cost, saved_share=share))
            rows.append(
                {
                    "intervention_cost_fcfa": cost,
                    "early_action_saved_share": share,
                    "ev_recall": ev_policy["recall"],
                    "ev_flagged_rate": ev_policy["flagged_rate"],
                    "ev_total_cost": ev_policy["total_cost"],
                    "best_global_threshold": float(best["threshold"]),
                    "global_total_cost": float(best["total_cost"]),
                }
            )
    return pd.DataFrame(rows)


# ── Model comparison ──────────────────────────────────────────────────────
def candidate_models() -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(max_iter=5000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "xgboost": build_pipeline().named_steps["classifier"],
    }


def precision_at_recall(y: np.ndarray, proba: np.ndarray, target_recall: float = 0.70) -> float:
    precisions, recalls, _ = precision_recall_curve(y, proba)
    idx = int(np.argmin(np.abs(recalls[:-1] - target_recall)))
    return float(precisions[idx])


def compare_models_cv(X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> pd.DataFrame:
    """Stratified K-fold comparison on ranking metrics (threshold-free)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, clf in candidate_models().items():
        for fold, (tr, va) in enumerate(cv.split(X, y)):
            pipe = build_pipeline(clone(clf)).fit(X.iloc[tr][FEATURES], y.iloc[tr])
            proba = pipe.predict_proba(X.iloc[va][FEATURES])[:, 1]
            rows.append(
                {
                    "model": name,
                    "fold": fold,
                    "auc_roc": roc_auc_score(y.iloc[va], proba),
                    "pr_auc": average_precision_score(y.iloc[va], proba),
                    "precision_at_70_recall": precision_at_recall(y.iloc[va].to_numpy(), proba),
                }
            )
    folds = pd.DataFrame(rows)
    summary = folds.groupby("model").agg(["mean", "std"]).drop(columns="fold")
    summary.columns = ["_".join(map(str, col)) for col in summary.columns]
    return summary.reset_index()


# ── Leakage checks ────────────────────────────────────────────────────────
def single_feature_auc(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """AUC of each numeric feature used alone (direction-agnostic). Values near 1.0
    flag features that almost encode the target."""
    rows = []
    for col in NUMERICAL_FEATURES:
        auc = roc_auc_score(y, X[col])
        rows.append({"feature": col, "auc": max(auc, 1 - auc)})
    return pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)


def feature_ablation(
    X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, float]:
    """Test AUC with all features, without the current-delinquency features, and without age."""

    def auc_without(dropped: list[str]) -> float:
        kept = [f for f in NUMERICAL_FEATURES if f not in dropped]
        pipe = build_pipeline(numerical_features=kept).fit(X_train, y_train)
        return float(roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]))

    return {
        "auc_all_features": auc_without([]),
        "auc_without_delinquency_state": auc_without(DELINQUENCY_STATE_FEATURES),
        "auc_without_age": auc_without(["age"]),
    }


# ── Per-group metrics ─────────────────────────────────────────────────────
def group_metrics(
    groups: pd.Series, y: np.ndarray, proba: np.ndarray, flagged: np.ndarray, min_size: int = 30
) -> pd.DataFrame:
    """Default rate, flag rate, recall and precision per group."""
    y = np.asarray(y)
    pred = np.asarray(flagged, dtype=bool)
    rows = []
    for group in sorted(groups.unique(), key=str):
        mask = (groups == group).to_numpy()
        if mask.sum() < min_size:
            continue
        y_g, pred_g = y[mask], pred[mask]
        positives = y_g == 1
        rows.append(
            {
                "group": group,
                "n": int(mask.sum()),
                "default_rate": float(y_g.mean()),
                "flag_rate": float(pred_g.mean()),
                "recall": float(pred_g[positives].mean()) if positives.any() else np.nan,
                "precision": float(y_g[pred_g].mean()) if pred_g.any() else np.nan,
                "mean_predicted": float(np.asarray(proba)[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[0, 29, 39, 49, 120], labels=["18-29", "30-39", "40-49", "50+"]).astype(str)
