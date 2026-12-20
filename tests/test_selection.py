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


def _with_history(support: dict, history: dict, global_queue: dict) -> dict:
    return {
        **_row(0.90, 0.90),
        "t1_support_slice": support,
        "new_device_history_slice": history,
        "t1_global_queue": global_queue,
    }


def test_history_mix_can_change_the_champion():
    comparison = {
        "dummy_prior": _with_history(_row(0.89, 0.89), _row(0.21, 0.21), _row(0.70, 0.70)),
        "device_age_rule": _with_history(_row(0.94, 0.93), _row(0.50, 0.48), _row(0.80, 0.80)),
        "logistic_regression": _with_history(_row(0.963, 0.932), _row(0.63, 0.55), _row(0.86, 0.86)),
        "catboost": _with_history(_row(0.946, 0.936), _row(0.84, 0.75), _row(0.90, 0.90)),
    }
    # Without the global queue the known-device slice alone keeps logistic regression.
    without_global = {
        name: {k: v for k, v in row.items() if k != "t1_global_queue"}
        for name, row in comparison.items()
    }
    assert choose_champion(without_global) == "logistic_regression"
    assert selection_basis(comparison, new_device_share=0.30) == "t1_global_queue"
    assert choose_champion(comparison, new_device_share=0.30) == "catboost"


def test_history_mix_needs_the_share_and_every_model():
    comparison = {
        "dummy_prior": _with_history(_row(0.89, 0.89), _row(0.21, 0.21), _row(0.70, 0.70)),
        "device_age_rule": _with_history(_row(0.94, 0.93), _row(0.50, 0.48), _row(0.80, 0.80)),
        "logistic_regression": {**_row(0.90, 0.87), "t1_support_slice": _row(0.956, 0.930)},
        "catboost": _with_history(_row(0.93, 0.93), _row(0.84, 0.75), _row(0.90, 0.90)),
    }
    assert selection_basis(comparison, new_device_share=0.30) == "t1_support_slice"


def test_complex_model_wins_when_the_margin_is_larger_than_one_point():
    comparison = {
        "dummy_prior": _row(0.40, 0.40),
        "device_age_rule": _row(0.80, 0.70),
        "logistic_regression": _row(0.81, 0.72),
        "catboost": _row(0.85, 0.78),
    }
    assert choose_champion(comparison) == "catboost"
