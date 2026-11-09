import numpy as np
import pandas as pd

from bank_recovery import evaluation as ev

y = np.array([0, 0, 0, 0, 1, 1])
proba = np.array([0.05, 0.1, 0.2, 0.6, 0.7, 0.9])
balances = np.full(6, 1_000_000.0)


def test_cost_curve_components():
    curve = ev.cost_curve(
        y, proba, balances, thresholds=np.array([0.0, 0.65, 1.01]), intervention_cost=10_000, saved_share=0.5
    )
    everyone, middle, no_one = curve.to_dict(orient="records")
    assert everyone["intervention_cost"] == 6 * 10_000 and everyone["missed_default_loss"] == 0
    assert middle["intervention_cost"] == 2 * 10_000 and middle["recall"] == 1.0
    assert no_one["intervention_cost"] == 0 and no_one["missed_default_loss"] == 2 * 500_000


def test_optimal_threshold_separates_classes():
    curve = ev.cost_curve(y, proba, balances, intervention_cost=10_000, saved_share=0.5)
    t = ev.optimal_threshold(curve)
    assert 0.6 < t <= 0.7


def test_expensive_interventions_raise_the_threshold():
    cheap = ev.optimal_threshold(ev.cost_curve(y, proba, balances, intervention_cost=1, saved_share=0.5))
    costly = ev.optimal_threshold(ev.cost_curve(y, proba, balances, intervention_cost=400_000, saved_share=0.5))
    assert costly >= cheap


def test_expected_value_policy_flags_only_profitable_clients():
    result = ev.expected_value_policy(y, proba, balances, intervention_cost=300_000, saved_share=0.5)
    # p * 500k > 300k only for p > 0.6
    assert result["flagged_rate"] == 2 / 6
    assert result["recall"] == 1.0


def test_policy_cost_extremes():
    nobody = ev.policy_cost(y, np.zeros(6, bool), balances, intervention_cost=10_000, saved_share=0.5)
    everyone = ev.policy_cost(y, np.ones(6, bool), balances, intervention_cost=10_000, saved_share=0.5)
    assert nobody["total_cost"] == 2 * 500_000 and nobody["recall"] == 0
    assert everyone["total_cost"] == 6 * 10_000 and everyone["recall"] == 1


def test_classification_metrics_keys():
    m = ev.classification_metrics(y, proba, proba >= 0.5)
    assert {"auc_roc", "pr_auc", "brier", "recall", "precision", "f1", "f2"} <= set(m)
    assert m["auc_roc"] == 1.0
    assert m["precision"] == 2 / 3


def test_cost_sensitivity_grid():
    out = ev.cost_sensitivity(y, proba, balances, intervention_costs=(1_000, 400_000), saved_shares=(0.5,))
    assert len(out) == 2
    assert out["ev_flagged_rate"].iloc[0] >= out["ev_flagged_rate"].iloc[1]


def test_group_metrics():
    groups = pd.Series(["a", "a", "b", "b", "a", "b"])
    out = ev.group_metrics(groups, y, proba, proba >= 0.5, min_size=1)
    assert list(out["group"]) == ["a", "b"]
    assert out["n"].sum() == 6


def test_age_band():
    assert list(ev.age_band(pd.Series([25, 29, 30, 45, 70]))) == ["18-29", "18-29", "30-39", "40-49", "50+"]
