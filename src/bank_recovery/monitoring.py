"""Data drift monitoring with the Population Stability Index (PSI).

A reference profile (quantile bins for numeric features, category shares for
categorical ones) is stored in the model artifact at training time. New batches are
compared against it. Usual reading: PSI < 0.1 stable, 0.1-0.25 moderate shift,
> 0.25 significant shift (investigate / retrain).
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import numpy as np
import pandas as pd

from bank_recovery.config import CATEGORICAL_FEATURES, MODEL_PATH, NUMERICAL_FEATURES, setup_logging

logger = logging.getLogger(__name__)

PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25
_EPS = 1e-4


def reference_profile(df: pd.DataFrame, n_bins: int = 10) -> dict[str, Any]:
    profile: dict[str, Any] = {"numerical": {}, "categorical": {}}
    for col in NUMERICAL_FEATURES:
        edges = np.unique(np.quantile(df[col], np.linspace(0, 1, n_bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        counts = np.histogram(df[col], bins=edges)[0]
        profile["numerical"][col] = {"edges": edges.tolist(), "shares": (counts / counts.sum()).tolist()}
    for col in CATEGORICAL_FEATURES:
        profile["categorical"][col] = df[col].value_counts(normalize=True).to_dict()
    return profile


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    expected = np.clip(expected, _EPS, None)
    actual = np.clip(actual, _EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_report(profile: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, ref in profile["numerical"].items():
        counts = np.histogram(df[col], bins=np.array(ref["edges"]))[0]
        rows.append({"feature": col, "psi": _psi(np.array(ref["shares"]), counts / max(counts.sum(), 1))})
    for col, ref_shares in profile["categorical"].items():
        cats = sorted(set(ref_shares) | set(df[col].unique()))
        actual = df[col].value_counts(normalize=True)
        rows.append(
            {
                "feature": col,
                "psi": _psi(
                    np.array([ref_shares.get(c, 0.0) for c in cats]), np.array([actual.get(c, 0.0) for c in cats])
                ),
            }
        )
    report = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    report["status"] = pd.cut(
        report["psi"],
        bins=[-np.inf, PSI_MODERATE, PSI_SIGNIFICANT, np.inf],
        labels=["stable", "moderate", "significant"],
    ).astype(str)
    return report


def main() -> None:
    from bank_recovery.model import BankRecoveryModel

    setup_logging()
    parser = argparse.ArgumentParser(description="PSI drift report for a CSV batch vs. the training data")
    parser.add_argument("csv", help="CSV file with the same columns as the training data")
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--json", action="store_true", help="Print the report as JSON")
    args = parser.parse_args()

    profile = BankRecoveryModel.load(args.model).metadata["reference_profile"]
    report = psi_report(profile, pd.read_csv(args.csv))
    if args.json:
        print(json.dumps(report.to_dict(orient="records"), indent=2))
    else:
        print(report.to_string(index=False))
    drifted = report[report["status"] == "significant"]
    if not drifted.empty:
        logger.warning("Significant drift on: %s", ", ".join(drifted["feature"]))


if __name__ == "__main__":
    main()
