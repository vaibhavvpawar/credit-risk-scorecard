from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.challenger_xgb import prepare_xgb_features, train_final_xgb_challenger
from src.explain_shap import (
    compute_global_importance,
    compute_shap_explanation,
    explain_borrowers_top_k,
    save_global_summary_plot,
    write_explanations_json,
)


def _synthetic_credit_data(n: int = 240, seed: int = 852) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "age": rng.integers(21, 75, size=n),
            "monthly_income": rng.lognormal(mean=8.5, sigma=0.6, size=n),
            "revolving_util_of_unsecured_lines": rng.beta(1.5, 5.0, size=n),
            "num_90_days_late": rng.choice([0, 0, 0, 0, 1, 2, 98], size=n),
        }
    )
    df.loc[::12, "monthly_income"] = np.nan

    is_late = ((df["num_90_days_late"] > 0) & (df["num_90_days_late"] < 96)).astype(float)
    logits = (
        -2.3
        + 1.5 * is_late
        + 1.7 * df["revolving_util_of_unsecured_lines"]
        - 0.02 * (df["age"] - 40)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    target = pd.Series(rng.binomial(1, probs, size=n), name="serious_dlq_in_2yrs")
    return df, target


def test_shap_additivity_and_top_3_drivers(tmp_path: Path) -> None:
    df, y = _synthetic_credit_data(n=240, seed=852)
    features = [
        "age",
        "monthly_income",
        "revolving_util_of_unsecured_lines",
        "num_90_days_late",
    ]
    model, _ = train_final_xgb_challenger(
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

    sample = df.iloc[:10].copy()
    explanation = compute_shap_explanation(model, sample, check_additivity=True)

    # Verify SHAP additivity against raw XGBoost margin (log-odds).
    clean_x = prepare_xgb_features(sample, features).to_numpy(dtype=float)
    raw_margins = model.raw_model.predict(clean_x, output_margin=True)
    reconstructed = np.asarray(explanation.base_values, dtype=float) + np.sum(
        np.asarray(explanation.values, dtype=float), axis=1
    )
    np.testing.assert_allclose(reconstructed, raw_margins, rtol=1e-4, atol=1e-4)

    # Verify top-3 per-borrower drivers and strict JSON serialization (no NaN literals).
    explanations = explain_borrowers_top_k(model, sample, top_k=3)
    assert len(explanations) == len(sample)
    for item in explanations:
        assert len(item.top_drivers) == 3
        assert 0.0 <= item.predicted_pd <= 1.0
        impacts = [abs(d.shap_impact) for d in item.top_drivers]
        assert impacts == sorted(impacts, reverse=True)

    out_json = tmp_path / "borrower_explanations.json"
    write_explanations_json(explanations, out_json)
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(loaded) == len(sample)
    assert set(loaded[0]["top_drivers"][0].keys()) == {
        "feature",
        "value",
        "shap_impact",
        "direction",
    }


def test_global_importance_and_beeswarm_plot_export(tmp_path: Path) -> None:
    df, y = _synthetic_credit_data(n=200, seed=11)
    features = [
        "age",
        "monthly_income",
        "revolving_util_of_unsecured_lines",
        "num_90_days_late",
    ]
    model, _ = train_final_xgb_challenger(
        df,
        y,
        features,
        n_estimators=20,
        max_depth=3,
        random_state=852,
        n_jobs=1,
    )

    sample = df.iloc[:40].copy()
    explanation = compute_shap_explanation(model, sample)

    global_df = compute_global_importance(explanation)
    assert list(global_df.columns) == ["feature", "mean_abs_shap", "mean_signed_shap"]
    assert set(global_df["feature"]) == set(features)
    assert (global_df["mean_abs_shap"] >= 0.0).all()

    plot_path = save_global_summary_plot(
        explanation,
        tmp_path / "shap_global_summary.png",
        max_display=4,
    )
    assert plot_path.exists()
    assert plot_path.stat().st_size > 1_000


def test_explain_borrowers_rejects_invalid_top_k() -> None:
    df, y = _synthetic_credit_data(n=120, seed=5)
    features = ["age", "monthly_income", "num_90_days_late"]
    model, _ = train_final_xgb_challenger(
        df,
        y,
        features,
        n_estimators=15,
        max_depth=3,
        random_state=852,
        n_jobs=1,
    )
    with pytest.raises(ValueError, match="top_k"):
        explain_borrowers_top_k(model, df.iloc[:2], top_k=0)