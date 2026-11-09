"""Default-risk model: preprocessing + XGBoost + probability calibration, plus the
business layer that turns a probability into a BCEAO classification and an action."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from bank_recovery import business_rules as rules
from bank_recovery.config import (
    CATEGORICAL_FEATURES,
    EARLY_ACTION_SAVED_SHARE,
    FEATURES,
    INTERVENTION_COST_FCFA,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    RISK_BANDS,
    XGB_PARAMS,
)

logger = logging.getLogger(__name__)

MODEL_VERSION = "2.0.0"


def build_pipeline(
    classifier: ClassifierMixin | None = None,
    numerical_features: list[str] = NUMERICAL_FEATURES,
) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), numerical_features),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    if classifier is None:
        classifier = xgb.XGBClassifier(objective="binary:logistic", eval_metric="auc", **XGB_PARAMS)
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


class BankRecoveryModel:
    """Calibrated default-probability model with BCEAO business rules on top."""

    def __init__(
        self,
        intervention_cost: float = INTERVENTION_COST_FCFA,
        saved_share: float = EARLY_ACTION_SAVED_SHARE,
    ) -> None:
        self.pipeline: Pipeline | None = None
        self.calibrator: CalibratedClassifierCV | None = None
        self.intervention_cost = intervention_cost
        self.saved_share = saved_share
        self.metadata: dict[str, Any] = {}

    # ── Training ──────────────────────────────────────────────────────────
    def fit(self, X_fit: pd.DataFrame, y_fit: pd.Series, X_cal: pd.DataFrame, y_cal: pd.Series) -> BankRecoveryModel:
        """Fit XGBoost on `X_fit`, then calibrate probabilities on the held-out `X_cal`.

        `scale_pos_weight` boosts recall but inflates raw scores, so the probabilities are
        recalibrated (Platt scaling) on data the trees have not seen.
        """
        self.pipeline = build_pipeline().fit(X_fit[FEATURES], y_fit)
        self.calibrator = CalibratedClassifierCV(FrozenEstimator(self.pipeline), method="sigmoid")
        self.calibrator.fit(X_cal[FEATURES], y_cal)
        return self

    @staticmethod
    def calibration_split(
        X: pd.DataFrame, y: pd.Series, calibration_size: float = 0.25
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        return train_test_split(X, y, test_size=calibration_size, random_state=RANDOM_STATE, stratify=y)

    # ── Scoring ───────────────────────────────────────────────────────────
    def _require_fitted(self) -> tuple[Pipeline, CalibratedClassifierCV]:
        if self.pipeline is None or self.calibrator is None:
            raise RuntimeError("Model is not fitted")
        return self.pipeline, self.calibrator

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of payment default."""
        _, calibrator = self._require_fitted()
        return calibrator.predict_proba(X[FEATURES])[:, 1]

    def predict_raw_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Uncalibrated XGBoost score (kept to show the effect of calibration)."""
        pipeline, _ = self._require_fitted()
        return pipeline.predict_proba(X[FEATURES])[:, 1]

    def flag(self, proba: np.ndarray, balances: np.ndarray) -> np.ndarray:
        """Clients worth an intervention under the expected-value rule."""
        return rules.should_act(proba, balances, self.intervention_cost, self.saved_share)

    @staticmethod
    def risk_level(prob: float) -> str:
        if prob >= RISK_BANDS["High"]:
            return "High"
        if prob >= RISK_BANDS["Medium"]:
            return "Medium"
        return "Low"

    # ── Explanations ──────────────────────────────────────────────────────
    def explain(self, X: pd.DataFrame, top_k: int = 5) -> list[list[dict[str, Any]]]:
        """Top feature contributions per row, in log-odds of the XGBoost score.

        Uses XGBoost's exact TreeSHAP (`pred_contribs`); one-hot columns are summed back
        into their original categorical feature.
        """
        pipeline, _ = self._require_fitted()
        preprocessor = pipeline.named_steps["preprocessor"]
        booster = pipeline.named_steps["classifier"].get_booster()

        Xt = preprocessor.transform(X[FEATURES])
        contribs = booster.predict(xgb.DMatrix(Xt), pred_contribs=True)[:, :-1]  # drop bias

        groups = [self._source_feature(name) for name in preprocessor.get_feature_names_out()]
        explanations = []
        for row_idx in range(len(X)):
            totals: dict[str, float] = {}
            for feature, value in zip(groups, contribs[row_idx], strict=True):
                totals[feature] = totals.get(feature, 0.0) + float(value)
            ranked = sorted(totals.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
            row = X.iloc[row_idx]
            explanations.append(
                [
                    {
                        "feature": feature,
                        "value": _to_builtin(row[feature]),
                        "contribution": round(value, 4),
                        "effect": "increases risk" if value > 0 else "decreases risk",
                    }
                    for feature, value in ranked
                ]
            )
        return explanations

    @staticmethod
    def _source_feature(transformed_name: str) -> str:
        prefix, _, name = transformed_name.partition("__")
        if prefix == "cat":
            for cat in CATEGORICAL_FEATURES:
                if name.startswith(cat + "_"):
                    return cat
        return name

    # ── Business layer ────────────────────────────────────────────────────
    def predict_recovery(self, clients: pd.DataFrame, explain: bool = True) -> list[dict[str, Any]]:
        """Full recovery assessment for each row of `clients`."""
        probs = self.predict_proba(clients)
        explanations = self.explain(clients) if explain else [None] * len(clients)

        results = []
        for (_, row), prob, factors in zip(clients.iterrows(), probs, explanations, strict=True):
            prob = float(prob)
            current_days = int(row["days_since_last_payment"])
            current_class = rules.classify_by_delay(current_days)
            future_days = rules.project_delay_30d(prob, current_days)
            future_class = rules.classify_by_delay(future_days)
            future_provision_rate = rules.provision_rate(future_class)
            balance = float(row["remaining_balance"])

            rate = rules.recovery_rate(
                classification=future_class,
                collateral=row["collateral_type"],
                sector=row["business_sector"],
                debt_ratio=float(row["debt_ratio"]),
                seniority_months=float(row["seniority_months"]),
                monthly_income=float(row["monthly_income"]),
                num_incidents=int(row["payment_incidents"]),
                account_balance=float(row["main_account_balance"]),
                on_time_payment_rate=float(row["on_time_payment_rate"]),
                consecutive_delays=int(row["consecutive_delays"]),
            )
            strategy = rules.determine_strategy(current_class, future_class, current_days)

            result: dict[str, Any] = {
                "client_id": row.get("client_id"),
                "current_delay_days": current_days,
                "current_classification": current_class,
                "remaining_balance_fcfa": int(balance),
                "business_sector": row["business_sector"],
                "collateral_type": row["collateral_type"],
                "deterioration_probability": round(prob, 4),
                "expected_saving_fcfa": int(rules.expected_saving(prob, balance, self.saved_share)),
                "intervention_cost_fcfa": int(self.intervention_cost),
                "break_even_probability": round(
                    rules.break_even_probability(balance, self.intervention_cost, self.saved_share), 4
                ),
                "flagged_for_action": bool(self.flag(np.array([prob]), np.array([balance]))[0]),
                "ml_risk": self.risk_level(prob),
                "estimated_delay_days_30d": future_days,
                "future_classification_30d": future_class,
                "estimated_recoverable_amount": int(balance * rate),
                "recovery_rate": round(rate, 4),
                "provision_to_set": int(balance * future_provision_rate),
                "provision_rate": future_provision_rate,
                "strategy": strategy["strategy"],
                "immediate_action": strategy["action"],
                "urgency": strategy["urgency"],
                "channel": strategy["channel"],
            }
            if factors is not None:
                result["top_risk_factors"] = factors
            results.append(result)
        return results

    # ── Persistence ───────────────────────────────────────────────────────
    def save(self, path: str | Path) -> None:
        pipeline, calibrator = self._require_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata.setdefault("model_version", MODEL_VERSION)
        self.metadata.setdefault("trained_at", datetime.now(UTC).isoformat(timespec="seconds"))
        joblib.dump(
            {
                "pipeline": pipeline,
                "calibrator": calibrator,
                "intervention_cost": self.intervention_cost,
                "saved_share": self.saved_share,
                "features": FEATURES,
                "metadata": self.metadata,
            },
            path,
        )
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> BankRecoveryModel:
        data = joblib.load(path)
        if data.get("features") != FEATURES:
            raise ValueError("Saved model was trained on a different feature set; retrain it")
        model = cls(intervention_cost=data["intervention_cost"], saved_share=data["saved_share"])
        model.pipeline = data["pipeline"]
        model.calibrator = data["calibrator"]
        model.metadata = data.get("metadata", {})
        return model


def _to_builtin(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value
