import joblib
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from bank_recovery.config import FEATURES, TARGET
from bank_recovery.model import BankRecoveryModel


def test_probabilities_are_valid(trained_model, dataset):
    proba = trained_model.predict_proba(dataset)
    assert proba.shape == (len(dataset),)
    assert np.all((proba >= 0) & (proba <= 1))


def test_model_learns_signal(trained_model, dataset):
    assert roc_auc_score(dataset[TARGET], trained_model.predict_proba(dataset)) > 0.8


def test_calibration_lowers_inflated_scores(trained_model, dataset):
    # scale_pos_weight inflates raw scores; calibrated mean should sit near the base rate
    calibrated = trained_model.predict_proba(dataset).mean()
    raw = trained_model.predict_raw_proba(dataset).mean()
    assert abs(calibrated - dataset[TARGET].mean()) < abs(raw - dataset[TARGET].mean())


def test_predict_recovery_output(trained_model, dataset):
    clients = dataset[dataset["num_active_loans"] > 0].head(5)
    results = trained_model.predict_recovery(clients)
    expected_flags = trained_model.flag(trained_model.predict_proba(clients), clients["remaining_balance"].to_numpy())
    assert len(results) == 5
    assert [r["flagged_for_action"] for r in results] == list(expected_flags)
    for r in results:
        assert r["ml_risk"] in {"Low", "Medium", "High"}
        assert 0 <= r["break_even_probability"] <= 1
        assert 0 <= r["estimated_recoverable_amount"] <= r["remaining_balance_fcfa"]
        assert len(r["top_risk_factors"]) == 5


def test_explanations_map_back_to_input_features(trained_model, dataset):
    factors = trained_model.explain(dataset.head(3), top_k=len(FEATURES))
    for row in factors:
        names = {f["feature"] for f in row}
        assert names <= set(FEATURES)
        assert not any(n.startswith("business_sector_") for n in names)


def test_save_and_load_roundtrip(trained_model, model_path, dataset):
    loaded = BankRecoveryModel.load(model_path)
    assert loaded.intervention_cost == trained_model.intervention_cost
    assert loaded.saved_share == trained_model.saved_share
    np.testing.assert_allclose(loaded.predict_proba(dataset.head(20)), trained_model.predict_proba(dataset.head(20)))
    assert "model_version" in loaded.metadata


def test_load_rejects_different_feature_set(model_path, tmp_path):
    data = joblib.load(model_path)
    data["features"] = data["features"][:-1]
    bad = tmp_path / "bad.joblib"
    joblib.dump(data, bad)
    with pytest.raises(ValueError, match="different feature set"):
        BankRecoveryModel.load(bad)


def test_unfitted_model_raises(dataset):
    with pytest.raises(RuntimeError):
        BankRecoveryModel().predict_proba(dataset)
