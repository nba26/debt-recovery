from bank_recovery.monitoring import psi_report, reference_profile


def test_same_data_is_stable(dataset):
    report = psi_report(reference_profile(dataset), dataset)
    assert (report["psi"] < 0.01).all()
    assert (report["status"] == "stable").all()


def test_shifted_feature_is_flagged(dataset):
    shifted = dataset.copy()
    shifted["monthly_income"] = shifted["monthly_income"] * 3
    shifted["business_sector"] = "INFORMAL"
    report = psi_report(reference_profile(dataset), shifted).set_index("feature")
    assert report.loc["monthly_income", "status"] == "significant"
    assert report.loc["business_sector", "status"] == "significant"
    assert report.loc["age", "status"] == "stable"
