from device_risk.train import choose_champion, selection_basis


def _row(precision: float, pr_auc: float) -> dict:
    return {"top_k": {"10%": {"precision_at_k": precision}}, "pr_auc": pr_auc}


def test_simpler_model_is_kept_inside_one_point_margin():
    comparison = {
        "dummy_prior": _row(0.40, 0.40),
        "device_age_rule": _row(0.80, 0.70),
        "logistic_regression": _row(0.805, 0.72),
        "catboost": _row(0.809, 0.75),
    }
    assert choose_champion(comparison) == "device_age_rule"


def test_t1_support_slice_overrides_full_evaluation_when_present():
    comparison = {
        "dummy_prior": {**_row(0.71, 0.71), "t1_support_slice": _row(0.89, 0.89)},
        "device_age_rule": {**_row(0.80, 0.82), "t1_support_slice": _row(0.943, 0.927)},
        "logistic_regression": {**_row(0.902, 0.867), "t1_support_slice": _row(0.956, 0.930)},
        "catboost": {**_row(0.914, 0.899), "t1_support_slice": _row(0.926, 0.930)},
    }
    assert selection_basis(comparison) == "t1_support_slice"
    assert choose_champion(comparison) == "logistic_regression"


def test_full_evaluation_is_used_when_slice_is_missing_for_any_model():
    comparison = {
        "dummy_prior": _row(0.71, 0.71),
        "device_age_rule": {**_row(0.80, 0.82), "t1_support_slice": _row(0.99, 0.99)},
        "logistic_regression": _row(0.902, 0.867),
        "catboost": _row(0.914, 0.899),
    }
    assert selection_basis(comparison) == "evaluation"
    assert choose_champion(comparison) == "catboost"


def test_complex_model_wins_when_the_margin_is_larger_than_one_point():
    comparison = {
        "dummy_prior": _row(0.40, 0.40),
        "device_age_rule": _row(0.80, 0.70),
        "logistic_regression": _row(0.81, 0.72),
        "catboost": _row(0.85, 0.78),
    }
    assert choose_champion(comparison) == "catboost"
