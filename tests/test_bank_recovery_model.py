import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
from bank_recovery_model import BankRecoveryModel


@pytest.fixture
def model():
    return BankRecoveryModel()



class TestClassifyByDelay:

    def test_day_0_is_performing(self, model):
        assert model._classify_by_delay(0) == 'PERFORMING'

    def test_day_30_is_performing(self, model):
        assert model._classify_by_delay(30) == 'PERFORMING'

    def test_day_31_is_watch_list(self, model):
        assert model._classify_by_delay(31) == 'WATCH_LIST'

    def test_day_90_is_watch_list(self, model):
        assert model._classify_by_delay(90) == 'WATCH_LIST'

    def test_day_91_is_substandard(self, model):
        assert model._classify_by_delay(91) == 'SUBSTANDARD'

    def test_day_180_is_substandard(self, model):
        assert model._classify_by_delay(180) == 'SUBSTANDARD'

    def test_day_181_is_doubtful(self, model):
        assert model._classify_by_delay(181) == 'DOUBTFUL'

    def test_day_360_is_doubtful(self, model):
        assert model._classify_by_delay(360) == 'DOUBTFUL'

    def test_day_361_is_loss(self, model):
        assert model._classify_by_delay(361) == 'LOSS'

    def test_very_large_delay_is_loss(self, model):
        assert model._classify_by_delay(9999) == 'LOSS'



class TestCalculateProvisionRate:

    def test_performing_provision(self, model):
        assert model._calculate_provision_rate('PERFORMING') == 0.01

    def test_watch_list_provision(self, model):
        assert model._calculate_provision_rate('WATCH_LIST') == 0.20

    def test_substandard_provision(self, model):
        assert model._calculate_provision_rate('SUBSTANDARD') == 0.50

    def test_doubtful_provision(self, model):
        assert model._calculate_provision_rate('DOUBTFUL') == 0.75

    def test_loss_provision(self, model):
        assert model._calculate_provision_rate('LOSS') == 1.00

    def test_unknown_classification_defaults_to_full_provision(self, model):
        # Unknown classifications should default to 100% (safest assumption)
        assert model._calculate_provision_rate('UNKNOWN') == 1.0



class TestDetermineStrategy:

    def test_loss_future_triggers_litigation(self, model):
        result = model._determine_strategy('DOUBTFUL', 'LOSS', 200)
        assert result['urgency'] == 'Critical'
        assert 'Legal' in result['channel'] or 'Lawyer' in result['channel']

    def test_doubtful_future_triggers_pre_litigation(self, model):
        result = model._determine_strategy('SUBSTANDARD', 'DOUBTFUL', 120)
        assert result['urgency'] == 'Very High'

    def test_substandard_future_triggers_urgent_intervention(self, model):
        result = model._determine_strategy('WATCH_LIST', 'SUBSTANDARD', 60)
        assert result['urgency'] == 'High'

    def test_watch_list_with_high_delay_is_medium_high(self, model):
        result = model._determine_strategy('WATCH_LIST', 'WATCH_LIST', 65)
        assert result['urgency'] == 'Medium-High'

    def test_watch_list_with_low_delay_is_medium(self, model):
        result = model._determine_strategy('WATCH_LIST', 'WATCH_LIST', 40)
        assert result['urgency'] == 'Medium'

    def test_performing_future_is_standard_followup(self, model):
        result = model._determine_strategy('PERFORMING', 'PERFORMING', 10)
        assert result['urgency'] == 'Low'

    def test_strategy_always_returns_all_keys(self, model):
        result = model._determine_strategy('PERFORMING', 'LOSS', 0)
        assert all(k in result for k in ['strategy', 'action', 'urgency', 'channel'])



class TestCalculateRecoveryRate:

    BASE = dict(
        collateral='GUARANTEE',
        sector='PUBLIC_SECTOR',
        debt_ratio=0.30,
        seniority_months=60,
        monthly_income=500000,
        num_incidents=0,
        account_balance=200000,
        on_time_payment_rate=0.90,
        consecutive_delays=0
    )

    def test_result_always_between_0_and_1(self, model):
        rate = model._calculate_recovery_rate(classification='PERFORMING', **self.BASE)
        assert 0.0 <= rate <= 1.0

    def test_performing_higher_than_loss(self, model):
        rate_performing = model._calculate_recovery_rate(classification='PERFORMING', **self.BASE)
        rate_loss = model._calculate_recovery_rate(classification='LOSS', **self.BASE)
        assert rate_performing > rate_loss

    def test_mortgage_higher_than_no_collateral(self, model):
        rate_mortgage = model._calculate_recovery_rate(
            classification='DOUBTFUL', **{**self.BASE, 'collateral': 'MORTGAGE'})
        rate_none = model._calculate_recovery_rate(
            classification='DOUBTFUL', **{**self.BASE, 'collateral': 'NONE'})
        assert rate_mortgage > rate_none

    def test_public_sector_higher_than_informal(self, model):
        rate_public = model._calculate_recovery_rate(
            classification='WATCH_LIST', **{**self.BASE, 'sector': 'PUBLIC_SECTOR'})
        rate_informal = model._calculate_recovery_rate(
            classification='WATCH_LIST', **{**self.BASE, 'sector': 'INFORMAL'})
        assert rate_public > rate_informal

    def test_high_debt_ratio_reduces_rate(self, model):
        rate_low_debt = model._calculate_recovery_rate(
            classification='WATCH_LIST', **{**self.BASE, 'debt_ratio': 0.20})
        rate_high_debt = model._calculate_recovery_rate(
            classification='WATCH_LIST', **{**self.BASE, 'debt_ratio': 0.90})
        assert rate_low_debt > rate_high_debt

    def test_many_incidents_reduces_rate(self, model):
        rate_clean = model._calculate_recovery_rate(
            classification='SUBSTANDARD', **{**self.BASE, 'num_incidents': 0})
        rate_bad = model._calculate_recovery_rate(
            classification='SUBSTANDARD', **{**self.BASE, 'num_incidents': 5})
        assert rate_clean > rate_bad

    def test_result_never_below_minimum(self, model):
        # Worst possible inputs should still be >= 0.01 (the clamped minimum)
        rate = model._calculate_recovery_rate(
            classification='LOSS',
            collateral='NONE',
            sector='INFORMAL',
            debt_ratio=2.0,
            seniority_months=1,
            monthly_income=100000,
            num_incidents=10,
            account_balance=-500000,
            on_time_payment_rate=0.0,
            consecutive_delays=20
        )
        assert rate >= 0.01
