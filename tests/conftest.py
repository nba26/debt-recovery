from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bank_recovery.config import TARGET
from bank_recovery.data_generation import generate_ml_dataset
from bank_recovery.model import BankRecoveryModel


@pytest.fixture(scope="session")
def dataset() -> pd.DataFrame:
    return generate_ml_dataset(n=1500, seed=7)


@pytest.fixture(scope="session")
def trained_model(dataset: pd.DataFrame) -> BankRecoveryModel:
    X, y = dataset.drop(columns=TARGET), dataset[TARGET]
    X_fit, X_cal, y_fit, y_cal = BankRecoveryModel.calibration_split(X, y)
    model = BankRecoveryModel().fit(X_fit, y_fit, X_cal, y_cal)
    model.metadata = {"test_metrics": {"auc_roc": 0.9}, "decision_rule": "ev", "reference_profile": {}}
    return model


@pytest.fixture(scope="session")
def model_path(trained_model: BankRecoveryModel, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("models") / "model.joblib"
    trained_model.save(path)
    return path
