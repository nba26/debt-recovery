import pytest

from bank_recovery import business_rules as rules


class TestClassifyByDelay:
    @pytest.mark.parametrize(
        ("days", "expected"),
        [
            (0, "PERFORMING"),
            (30, "PERFORMING"),
            (31, "WATCH_LIST"),
            (90, "WATCH_LIST"),
            (91, "SUBSTANDARD"),
            (180, "SUBSTANDARD"),
            (181, "DOUBTFUL"),
            (360, "DOUBTFUL"),
            (361, "LOSS"),
            (9999, "LOSS"),
        ],
    )
    def test_bceao_boundaries(self, days, expected):
        assert rules.classify_by_delay(days) == expected


class TestProvisionRate:
    @pytest.mark.parametrize(
        ("classification", "rate"),
        [("PERFORMING", 0.01), ("WATCH_LIST", 0.20), ("SUBSTANDARD", 0.50), ("DOUBTFUL", 0.75), ("LOSS", 1.00)],
    )
    def test_regulatory_rates(self, classification, rate):
        assert rules.provision_rate(classification) == rate

    def test_unknown_classification_defaults_to_full_provision(self):
        assert rules.provision_rate("UNKNOWN") == 1.0


class TestDecisionRule:
    def test_expected_saving(self):
        assert rules.expected_saving(0.2, 5_000_000, 0.1) == pytest.approx(100_000)

    def test_act_only_when_saving_exceeds_cost(self):
        assert rules.should_act(0.2, 5_000_000, 75_000, 0.1)  # saves 100k > 75k
        assert not rules.should_act(0.1, 5_000_000, 75_000, 0.1)  # saves 50k < 75k

    def test_larger_balances_justify_action_at_lower_probability(self):
        assert rules.break_even_probability(20_000_000, 75_000, 0.1) < rules.break_even_probability(
            2_000_000, 75_000, 0.1
        )

    def test_break_even_is_consistent_with_should_act(self):
        p = rules.break_even_probability(3_000_000, 75_000, 0.1)
        assert rules.should_act(p + 0.01, 3_000_000, 75_000, 0.1)
        assert not rules.should_act(p - 0.01, 3_000_000, 75_000, 0.1)

    def test_zero_balance_never_worth_acting(self):
        assert rules.break_even_probability(0, 75_000, 0.1) == 1.0
        assert not rules.should_act(1.0, 0, 75_000, 0.1)


class TestProjectDelay:
    def test_low_risk_improves(self):
        assert rules.project_delay_30d(0.05, 40) < 40

    def test_high_risk_worsens(self):
        assert rules.project_delay_30d(0.9, 40) > 40

    def test_never_negative(self):
        assert rules.project_delay_30d(0.0, 3) == 0

    def test_monotonic_in_probability(self):
        days = [rules.project_delay_30d(p / 10, 60) for p in range(11)]
        assert days == sorted(days)


class TestDetermineStrategy:
    def test_loss_future_triggers_litigation(self):
        result = rules.determine_strategy("DOUBTFUL", "LOSS", 200)
        assert result["urgency"] == "Critical"
        assert "Lawyer" in result["channel"]

    def test_doubtful_future_triggers_pre_litigation(self):
        assert rules.determine_strategy("SUBSTANDARD", "DOUBTFUL", 120)["urgency"] == "Very High"

    def test_substandard_future_triggers_urgent_intervention(self):
        assert rules.determine_strategy("WATCH_LIST", "SUBSTANDARD", 60)["urgency"] == "High"

    def test_watch_list_with_high_delay_is_medium_high(self):
        assert rules.determine_strategy("WATCH_LIST", "WATCH_LIST", 65)["urgency"] == "Medium-High"

    def test_watch_list_with_low_delay_is_medium(self):
        assert rules.determine_strategy("WATCH_LIST", "WATCH_LIST", 40)["urgency"] == "Medium"

    def test_performing_future_is_standard_followup(self):
        assert rules.determine_strategy("PERFORMING", "PERFORMING", 10)["urgency"] == "Low"

    def test_improving_from_substandard_returns_a_strategy(self):
        # Regression: this combination used to fall through and return None
        result = rules.determine_strategy("SUBSTANDARD", "WATCH_LIST", 95)
        assert result is not None
        assert result["urgency"] == "Medium-High"

    @pytest.mark.parametrize("current", ["PERFORMING", "WATCH_LIST", "SUBSTANDARD", "DOUBTFUL", "LOSS"])
    @pytest.mark.parametrize("future", ["PERFORMING", "WATCH_LIST", "SUBSTANDARD", "DOUBTFUL", "LOSS"])
    def test_every_combination_returns_all_keys(self, current, future):
        result = rules.determine_strategy(current, future, 50)
        assert set(result) == {"strategy", "action", "urgency", "channel"}


class TestRecoveryRate:
    BASE = dict(
        collateral="GUARANTEE",
        sector="PUBLIC_SECTOR",
        debt_ratio=0.30,
        seniority_months=60,
        monthly_income=500000,
        num_incidents=0,
        account_balance=200000,
        on_time_payment_rate=0.90,
        consecutive_delays=0,
    )

    def rate(self, classification="WATCH_LIST", **overrides):
        return rules.recovery_rate(classification=classification, **{**self.BASE, **overrides})

    def test_result_between_0_and_1(self):
        assert 0.0 <= self.rate("PERFORMING") <= 1.0

    def test_performing_higher_than_loss(self):
        assert self.rate("PERFORMING") > self.rate("LOSS")

    def test_mortgage_higher_than_no_collateral(self):
        assert self.rate("DOUBTFUL", collateral="MORTGAGE") > self.rate("DOUBTFUL", collateral="NONE")

    def test_public_sector_higher_than_informal(self):
        assert self.rate(sector="PUBLIC_SECTOR") > self.rate(sector="INFORMAL")

    def test_high_debt_ratio_reduces_rate(self):
        assert self.rate(debt_ratio=0.20) > self.rate(debt_ratio=0.90)

    def test_many_incidents_reduces_rate(self):
        assert self.rate("SUBSTANDARD", num_incidents=0) > self.rate("SUBSTANDARD", num_incidents=5)

    def test_result_never_below_minimum(self):
        rate = rules.recovery_rate(
            classification="LOSS",
            collateral="NONE",
            sector="INFORMAL",
            debt_ratio=2.0,
            seniority_months=1,
            monthly_income=100000,
            num_incidents=10,
            account_balance=-500000,
            on_time_payment_rate=0.0,
            consecutive_delays=20,
        )
        assert rate >= 0.01
