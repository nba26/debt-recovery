from bank_recovery.config import COLLATERALS, FEATURES, SECTORS, TARGET
from bank_recovery.data_generation import generate_ml_dataset


def test_schema(dataset):
    assert set(FEATURES) <= set(dataset.columns)
    assert TARGET in dataset.columns
    assert dataset[TARGET].isin([0, 1]).all()
    assert dataset["business_sector"].isin(SECTORS).all()
    assert dataset["collateral_type"].isin(COLLATERALS).all()


def test_interest_rate_is_a_fraction(dataset):
    # The API accepts 0-1; training data must use the same unit
    assert dataset["avg_interest_rate"].between(0, 1).all()


def test_clients_without_loans_never_default(dataset):
    no_loans = dataset[dataset["num_active_loans"] == 0]
    assert not no_loans.empty
    assert (no_loans[TARGET] == 0).all()
    assert (no_loans["on_time_payment_rate"] == 1.0).all()
    assert (no_loans["consecutive_delays"] == 0).all()
    assert (no_loans["max_historical_delay_days"] == 0).all()


def test_true_probability_is_consistent(dataset):
    assert dataset["true_default_prob"].between(0, 1).all()
    assert dataset.groupby(TARGET)["true_default_prob"].mean().is_monotonic_increasing


def test_seed_is_reproducible():
    a = generate_ml_dataset(n=50, seed=3)
    b = generate_ml_dataset(n=50, seed=3)
    assert a.equals(b)
