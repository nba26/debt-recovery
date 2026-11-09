"""Benchmark the modelling approach on real data: "Default of Credit Card Clients"
(Yeh & Lien, 2009; 30,000 Taiwanese card holders, UCI / OpenML id 42477).

The simulated BCEAO dataset is generated from a hidden risk segment, so its scores
mostly measure how well a model recovers the generator. This script runs the same
model families, calibration and cost-based threshold on real repayment data.

    python benchmarks/taiwan_credit.py
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bank_recovery.config import PROJECT_ROOT, RANDOM_STATE, REPORTS_DIR, XGB_PARAMS, setup_logging
from bank_recovery.evaluation import group_metrics, precision_at_recall

logger = logging.getLogger(__name__)

COLUMNS = {
    "x1": "limit_bal",
    "x2": "sex",
    "x3": "education",
    "x4": "marriage",
    "x5": "age",
    **{f"x{6 + i}": f"pay_status_{i + 1}" for i in range(6)},
    **{f"x{12 + i}": f"bill_amt_{i + 1}" for i in range(6)},
    **{f"x{18 + i}": f"pay_amt_{i + 1}" for i in range(6)},
}
CATEGORICAL = ["education", "marriage"]
PROTECTED = "sex"  # excluded from the features, used only for the fairness check


def load() -> tuple[pd.DataFrame, pd.Series]:
    try:
        import certifi

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    except ImportError:
        pass
    data = fetch_openml(data_id=42477, as_frame=True, data_home=str(PROJECT_ROOT / "data" / "openml"))
    df = data.frame.rename(columns=COLUMNS)
    y = df.pop("y").astype(int)
    df = df.apply(pd.to_numeric)
    return df, y


def pipeline(clf, numeric: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )
    return Pipeline([("preprocessor", pre), ("classifier", clf)])


def main() -> None:
    setup_logging()
    X, y = load()
    features = [c for c in X.columns if c != PROTECTED]
    numeric = [c for c in features if c not in CATEGORICAL]
    logger.info("Loaded %d clients, default rate %.1f%%", len(X), 100 * y.mean())

    xgb_params = {**XGB_PARAMS, "scale_pos_weight": float((y == 0).sum() / (y == 1).sum())}
    models = {
        "logistic_regression": LogisticRegression(max_iter=5000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "xgboost": xgb.XGBClassifier(objective="binary:logistic", eval_metric="auc", **xgb_params),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, clf in models.items():
        for tr, va in cv.split(X, y):
            pipe = pipeline(clone(clf), numeric).fit(X.iloc[tr][features], y.iloc[tr])
            p = pipe.predict_proba(X.iloc[va][features])[:, 1]
            rows.append(
                {
                    "model": name,
                    "auc_roc": roc_auc_score(y.iloc[va], p),
                    "pr_auc": average_precision_score(y.iloc[va], p),
                    "precision_at_70_recall": precision_at_recall(y.iloc[va].to_numpy(), p),
                }
            )
        logger.info("CV done: %s", name)
    folds = pd.DataFrame(rows)
    summary = folds.groupby("model").agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    print("\n5-fold CV on real data:\n" + summary.round(4).to_string(index=False))

    # Calibration + fairness check on a held-out split with the XGBoost pipeline
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_tr, y_tr, test_size=0.25, random_state=RANDOM_STATE, stratify=y_tr)
    pipe = pipeline(clone(models["xgboost"]), numeric).fit(X_fit[features], y_fit)
    calibrated = CalibratedClassifierCV(FrozenEstimator(pipe), method="sigmoid").fit(X_cal[features], y_cal)
    raw = pipe.predict_proba(X_te[features])[:, 1]
    cal = calibrated.predict_proba(X_te[features])[:, 1]
    threshold = float(np.quantile(cal, 1 - y_te.mean()))  # flag as many clients as there are defaults
    sex = X_te[PROTECTED].map({1: "male", 2: "female"})
    fairness = group_metrics(sex, y_te.to_numpy(), cal, threshold)
    print(f"\nBrier raw {brier_score_loss(y_te, raw):.4f} -> calibrated {brier_score_loss(y_te, cal):.4f}")
    print("\nBy sex (not a model input):\n" + fairness.round(3).to_string(index=False))

    out = Path(REPORTS_DIR) / "benchmark_taiwan.json"
    out.write_text(
        json.dumps(
            {
                "dataset": {
                    "name": "Default of Credit Card Clients (UCI / OpenML 42477)",
                    "rows": len(X),
                    "default_rate": float(y.mean()),
                },
                "cv_comparison": summary.to_dict(orient="records"),
                "calibration": {
                    "brier_raw_xgboost": float(brier_score_loss(y_te, raw)),
                    "brier_calibrated": float(brier_score_loss(y_te, cal)),
                },
                "fairness_by_sex": {"threshold": threshold, "groups": fairness.to_dict(orient="records")},
            },
            indent=2,
        )
    )
    logger.info("Wrote %s", out)


if __name__ == "__main__":
    main()
