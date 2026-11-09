"""Report figures saved as PNG under reports/figures/."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

from bank_recovery.config import FEATURES  # noqa: E402
from bank_recovery.model import BankRecoveryModel  # noqa: E402

logger = logging.getLogger(__name__)

BLUE, PURPLE, RED, GREEN, GREY = "#2563eb", "#7c3aed", "#dc2626", "#059669", "#64748b"


def _save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / name, dpi=130, bbox_inches="tight")
    plt.close(fig)


def roc_pr(y: np.ndarray, proba: np.ndarray, flagged: np.ndarray, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fpr, tpr, _ = roc_curve(y, proba)
    ax1.plot(fpr, tpr, color=BLUE, lw=2, label=f"AUC = {roc_auc_score(y, proba):.3f}")
    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    ax1.legend(loc="lower right")

    precision, recall, _ = precision_recall_curve(y, proba)
    ax2.plot(recall, precision, color=PURPLE, lw=2)
    op_recall = flagged[y == 1].mean()
    ax2.axvline(op_recall, color=RED, ls="--", label=f"Operating point (recall {op_recall:.0%})")
    ax2.axhline(y.mean(), color=GREY, ls=":", label=f"Base rate {y.mean():.0%}")
    ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    ax2.legend()
    for ax in (ax1, ax2):
        ax.grid(alpha=0.25)
    _save(fig, out_dir, "roc_pr.png")


def calibration(y: np.ndarray, proba: np.ndarray, raw_proba: np.ndarray, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for p, label, color in [(raw_proba, "Raw XGBoost", RED), (proba, "Calibrated (Platt)", BLUE)]:
        frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        brier = np.mean((p - y) ** 2)
        ax.plot(mean, frac, "o-", color=color, label=f"{label} (Brier {brier:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Perfect calibration")
    ax.set(xlabel="Predicted default probability", ylabel="Observed default rate", title="Calibration")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, out_dir, "calibration.png")


def cost(curve: pd.DataFrame, impact: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    m = 1e6
    ax.plot(curve["threshold"], curve["total_cost"] / m, color=BLUE, lw=2.5, label="Global threshold: total cost")
    ax.plot(curve["threshold"], curve["intervention_cost"] / m, color=GREEN, ls="--", label="  of which interventions")
    ax.plot(
        curve["threshold"], curve["missed_default_loss"] / m, color=RED, ls="--", label="  of which missed defaults"
    )
    ev_cost = impact["expected_value_rule"]["total_cost"] / m
    ax.axhline(ev_cost, color="black", lw=2, label=f"Expected-value rule ({ev_cost:.1f}M)")
    ax.axhline(impact["contact_everyone"]["total_cost"] / m, color=GREY, ls=":", label="Contact everyone")
    ax.set(
        xlabel="Global decision threshold", ylabel="Million FCFA (test portfolio)", title="Cost of decision policies"
    )
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, out_dir, "cost_curve.png")


def confusion(y: np.ndarray, flagged: np.ndarray, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y,
        flagged.astype(int),
        display_labels=["Performing", "Default"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set(title="Confusion matrix (expected-value rule)", xlabel="Flagged for action")
    _save(fig, out_dir, "confusion_matrix.png")


def shap_summary(model: BankRecoveryModel, X: pd.DataFrame, out_dir: Path) -> None:
    import shap

    assert model.pipeline is not None
    preprocessor = model.pipeline.named_steps["preprocessor"]
    clf = model.pipeline.named_steps["classifier"]
    Xt = preprocessor.transform(X[FEATURES])
    names = [n.split("__", 1)[1] for n in preprocessor.get_feature_names_out()]
    values = shap.TreeExplainer(clf).shap_values(Xt)

    plt.figure()
    shap.summary_plot(values, Xt, feature_names=names, show=False, max_display=15)
    plt.title("SHAP: feature impact on default risk")
    _save(plt.gcf(), out_dir, "shap_summary.png")


def groups(by_sector: pd.DataFrame, by_age: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [2, 1]})
    for ax, df, title in [(axes[0], by_sector, "By business sector"), (axes[1], by_age, "By age band")]:
        x = np.arange(len(df))
        w = 0.38
        ax.bar(x - w / 2, df["default_rate"], w, color=GREY, label="Observed default rate")
        ax.bar(x + w / 2, df["flag_rate"], w, color=BLUE, label="Flagged by model")
        ax.set_xticks(x, df["group"], rotation=35, ha="right")
        ax.set(title=title, ylabel="Share of clients")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend()
    _save(fig, out_dir, "group_metrics.png")


def make_all(
    model: BankRecoveryModel,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    proba: np.ndarray,
    raw_proba: np.ndarray,
    flagged: np.ndarray,
    cost_curve: pd.DataFrame,
    impact: dict,
    by_sector: pd.DataFrame,
    by_age: pd.DataFrame,
    out_dir: Path,
) -> None:
    roc_pr(y_test, proba, flagged, out_dir)
    calibration(y_test, proba, raw_proba, out_dir)
    cost(cost_curve, impact, out_dir)
    confusion(y_test, flagged, out_dir)
    groups(by_sector, by_age, out_dir)
    try:
        shap_summary(model, X_test, out_dir)
    except ImportError:
        logger.warning("shap not installed, skipping SHAP summary plot")
    logger.info("Figures written to %s", out_dir)
