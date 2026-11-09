"""Train, evaluate and save the recovery model.

python -m bank_recovery.train            # full run: CV comparison, figures, report
python -m bank_recovery.train --fast     # skip CV and figures (CI / Docker build)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from bank_recovery import evaluation as ev
from bank_recovery.config import (
    DATA_PATH,
    EARLY_ACTION_SAVED_SHARE,
    INTERVENTION_COST_FCFA,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    MODEL_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET,
    XGB_PARAMS,
    setup_logging,
)
from bank_recovery.data_generation import generate_ml_dataset
from bank_recovery.model import BankRecoveryModel
from bank_recovery.monitoring import reference_profile

logger = logging.getLogger(__name__)


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        logger.info("%s not found, generating the simulated dataset", path)
        path.parent.mkdir(parents=True, exist_ok=True)
        generate_ml_dataset().to_csv(path, index=False)
    return pd.read_csv(path)


def run(data_path: Path, model_path: Path, reports_dir: Path, fast: bool = False) -> dict[str, Any]:
    df = load_dataset(data_path)
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    X_fit, X_cal, y_fit, y_cal = BankRecoveryModel.calibration_split(X_train, y_train)
    logger.info("Split: fit=%d calibration=%d test=%d", len(X_fit), len(X_cal), len(X_test))

    report: dict[str, Any] = {
        "dataset": {"rows": len(df), "default_rate": float(y.mean()), "source": "simulated"},
        "hyperparameters": XGB_PARAMS,
        "cost_assumptions": {
            "intervention_cost_fcfa": INTERVENTION_COST_FCFA,
            "early_action_saved_share": EARLY_ACTION_SAVED_SHARE,
        },
    }

    if not fast:
        logger.info("5-fold CV model comparison on the training set")
        cv = ev.compare_models_cv(X_train, y_train)
        report["cv_comparison"] = cv.to_dict(orient="records")
        logger.info("\n%s", cv.round(4).to_string(index=False))

    model = BankRecoveryModel().fit(X_fit, y_fit, X_cal, y_cal)

    y_te = y_test.to_numpy()
    balances = X_test["remaining_balance"].to_numpy()
    proba = model.predict_proba(X_test)
    raw_proba = model.predict_raw_proba(X_test)
    flagged = model.flag(proba, balances)
    test_metrics = ev.classification_metrics(y_te, proba, flagged)

    # Baseline policy: one global threshold, chosen on the calibration split (test set untouched)
    cal_proba = model.predict_proba(X_cal)
    cal_balances = X_cal["remaining_balance"].to_numpy()
    global_threshold = ev.optimal_threshold(ev.cost_curve(y_cal.to_numpy(), cal_proba, cal_balances))
    test_curve = ev.cost_curve(y_te, proba, balances)

    report["test_metrics"] = test_metrics
    report["calibration"] = {
        "brier_raw_xgboost": float(np.mean((raw_proba - y_te) ** 2)),
        "brier_calibrated": test_metrics["brier"],
    }
    report["business_impact_test_set_fcfa"] = {
        "contact_no_one": ev.policy_cost(y_te, np.zeros_like(flagged), balances),
        "contact_everyone": ev.policy_cost(y_te, np.ones_like(flagged), balances),
        "global_threshold": {
            "threshold": global_threshold,
            **ev.policy_cost(y_te, proba >= global_threshold, balances),
        },
        "expected_value_rule": ev.policy_cost(y_te, flagged, balances),
    }
    report["cost_sensitivity"] = ev.cost_sensitivity(y_te, proba, balances).to_dict(orient="records")
    if "true_default_prob" in X_test:
        report["oracle_auc_test"] = float(roc_auc_score(y_test, X_test["true_default_prob"]))

    report["leakage"] = {
        "top_single_feature_auc": ev.single_feature_auc(X_train, y_train).head(5).to_dict(orient="records"),
        **ev.feature_ablation(X_train, y_train, X_test, y_test),
    }
    by_sector = ev.group_metrics(X_test["business_sector"], y_te, proba, flagged)
    by_age = ev.group_metrics(ev.age_band(X_test["age"]), y_te, proba, flagged)
    report["groups"] = {
        "business_sector": by_sector.to_dict(orient="records"),
        "age_band": by_age.to_dict(orient="records"),
    }

    model.metadata = {
        "test_metrics": test_metrics,
        "decision_rule": "act when P(default) x balance x early_action_saved_share > intervention_cost",
        "cost_assumptions": report["cost_assumptions"],
        "training_rows": len(X_train),
        "reference_profile": reference_profile(X_train),
    }
    model.save(model_path)

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(report, indent=2, default=float))

    if not fast:
        from bank_recovery import figures

        figures.make_all(
            model,
            X_test,
            y_te,
            proba,
            raw_proba,
            flagged,
            test_curve,
            report["business_impact_test_set_fcfa"],
            by_sector,
            by_age,
            reports_dir / "figures",
        )

    _log_to_mlflow(report, model_path, reports_dir)
    logger.info("Test metrics: %s", {k: round(v, 3) for k, v in test_metrics.items()})
    return report


def _log_to_mlflow(report: dict[str, Any], model_path: Path, reports_dir: Path) -> None:
    if not MLFLOW_TRACKING_URI:
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name="xgboost_calibrated"):
            mlflow.log_params(report["hyperparameters"])
            mlflow.log_params(report["cost_assumptions"])
            mlflow.log_metrics(report["test_metrics"])
            mlflow.log_artifact(str(model_path))
            mlflow.log_artifact(str(reports_dir / "metrics.json"))
            if (reports_dir / "figures").exists():
                mlflow.log_artifacts(str(reports_dir / "figures"), artifact_path="figures")
    except Exception as exc:  # tracking must never break training
        logger.warning("MLflow logging skipped: %s", exc)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--reports", type=Path, default=REPORTS_DIR)
    parser.add_argument("--fast", action="store_true", help="Skip CV comparison and figures")
    args = parser.parse_args()
    run(args.data, args.model, args.reports, fast=args.fast)


if __name__ == "__main__":
    main()
