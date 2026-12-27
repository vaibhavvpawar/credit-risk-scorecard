from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.challenger_xgb import (
    XGBChallengerModel,
    build_comparison_table,
    prepare_xgb_features,
    run_stratified_cv_comparison,
    train_final_xgb_challenger,
    write_cv_comparison_json,
)


def _synthetic_credit_data(n: int = 300, seed: int = 852) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "age": rng.integers(21, 75, size=n),
            "monthly_income": rng.lognormal(mean=8.5, sigma=0.6, size=n),
            "revolving_util_of_unsecured_lines": rng.beta(1.5, 5.0, size=n),
            "num_90_days_late": rng.choice([0, 0, 0, 0, 1, 2, 98], size=n),
        }
    )
    df.loc[::13, "monthly_income"] = np.nan

    is_late = ((df["num_90_days_late"] > 0) & (df["num_90_days_late"] < 96)).astype(float)
    logits = (
        -2.4
        + 1.4 * is_late
        + 1.6 * df["revolving_util_of_unsecured_lines"]
        - 0.02 * (df["age"] - 40)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    target = pd.Series(rng.binomial(1, probs, size=n), name="serious_dlq_in_2yrs")
    return df, target


def test_prepare_xgb_features_masks_sentinel_codes() -> None:
    df = pd.DataFrame(
        {
            "age": [30, 45],
            "num_90_days_late": [0, 98],
            "num_30_59_days_past_due_not_worse": [96, 1],
        }
    )
    clean = prepare_xgb_features(
        df,
        ["age", "num_90_days_late", "num_30_59_days_past_due_not_worse"],
    )
    assert np.isnan(clean.loc[1, "num_90_days_late"])
    assert np.isnan(clean.loc[0, "num_30_59_days_past_due_not_worse"])
    assert clean.loc[0, "num_90_days_late"] == 0.0
    assert clean.loc[1, "num_30_59_days_past_due_not_worse"] == 1.0


def test_stratified_cv_comparison_returns_valid_metrics(tmp_path: Path) -> None:
    df, y = _synthetic_credit_data(n=300, seed=852)
    features = [
        "age",
        "monthly_income",
        "revolving_util_of_unsecured_lines",
        "num_90_days_late",
    ]

    results = run_stratified_cv_comparison(
        df,
        y,
        features,
        n_splits=3,
        n_bins=4,
        calib_size=0.25,
        n_estimators=25,
        max_depth=3,
        random_state=852,
        n_jobs=1,
    )

    assert set(results.keys()) == {"logistic_baseline", "xgb_challenger"}
    for summary in results.values():
        assert summary.n_splits == 3
        assert len(summary.fold_metrics) == 3
        assert 0.0 <= summary.roc_auc_mean <= 1.0
        assert 0.0 <= summary.ks_mean <= 1.0
        assert 0.0 <= summary.brier_mean <= 1.0

    table = build_comparison_table(results)
    assert list(table["model"]) == ["logistic_baseline", "xgb_challenger"]

    out_json = tmp_path / "cv_comparison.json"
    write_cv_comparison_json(results, out_json)
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert set(loaded.keys()) == {"logistic_baseline", "xgb_challenger"}


def test_xgb_challenger_save_load_and_row_parity(tmp_path: Path) -> None:
    df, y = _synthetic_credit_data(n=240, seed=7)
    features = [
        "age",
        "monthly_income",
        "revolving_util_of_unsecured_lines",
        "num_90_days_late",
    ]

    model, metrics = train_final_xgb_challenger(
        df,
        y,
        features,
        n_estimators=25,
        max_depth=3,
        test_size=0.2,
        calib_size=0.25,
        random_state=852,
        n_jobs=1,
    )
    assert 0.0 <= metrics["test"].roc_auc <= 1.0
    assert 0.0 <= metrics["test"].brier_score <= 1.0

    artifact = tmp_path / "xgb_challenger.pkl"
    model.save(artifact)
    reloaded = XGBChallengerModel.load(artifact)

    sample = df.iloc[:6].copy()
    batch_preds = reloaded.predict_default_risk(sample)
    row_preds = np.array(
        [reloaded.predict_default_risk(sample.iloc[[i]])[0] for i in range(len(sample))]
    )
    np.testing.assert_allclose(batch_preds, row_preds, rtol=1e-6, atol=1e-7)