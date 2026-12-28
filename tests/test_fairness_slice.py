from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.fairness_slice import (
    assign_age_band,
    assign_income_band,
    evaluate_fairness_slices,
    fairness_report_to_dataframe,
    wilson_ci,
    write_fairness_report_json,
)


def _synthetic_scored_frame(n: int = 400, seed: int = 852) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ages = rng.integers(20, 75, size=n).astype(float)
    incomes = rng.lognormal(mean=8.6, sigma=0.8, size=n)
    incomes[::15] = np.nan
    incomes[::29] = 0.0

    df = pd.DataFrame({"age": ages, "monthly_income": incomes})
    logits = -1.8 + 0.03 * (35.0 - np.nan_to_num(ages, nan=40.0))
    true_probs = 1.0 / (1.0 + np.exp(-logits))
    y_true = rng.binomial(1, true_probs, size=n)
    # Add mild calibrated noise to form model probabilities.
    y_prob = np.clip(true_probs + rng.normal(0.0, 0.05, size=n), 0.001, 0.999)
    return df, y_true, y_prob


def test_band_assignments_match_sql_eda_boundaries() -> None:
    age_bands = assign_age_band(pd.Series([24, 25, 34, 35, 44, 45, 54, 55, 64, 65, np.nan]))
    assert list(age_bands) == [
        "<25",
        "25-34",
        "25-34",
        "35-44",
        "35-44",
        "45-54",
        "45-54",
        "55-64",
        "55-64",
        "65+",
        "Missing",
    ]

    inc_bands = assign_income_band(pd.Series([np.nan, 0.0, 2999.9, 3000.0, 6000.0, 10000.0, 20000.0]))
    assert list(inc_bands) == ["Missing", "0", "<3k", "3k-6k", "6k-10k", "10k-20k", "20k+"]


def test_fairness_slice_reproducibility(tmp_path: Path) -> None:
    df, y_true, y_prob = _synthetic_scored_frame(n=400, seed=852)

    report_a = evaluate_fairness_slices(
        df,
        y_true,
        y_prob,
        threshold=0.20,
        min_slice_size=30,
        n_bootstrap=200,
        random_state=852,
    )
    report_b = evaluate_fairness_slices(
        df,
        y_true,
        y_prob,
        threshold=0.20,
        min_slice_size=30,
        n_bootstrap=200,
        random_state=852,
    )

    assert report_a == report_b

    df_a = fairness_report_to_dataframe(report_a)
    df_b = fairness_report_to_dataframe(report_b)
    pd.testing.assert_frame_equal(df_a, df_b)

    out_path = tmp_path / "fairness_report.json"
    write_fairness_report_json(report_a, out_path)
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["random_state"] == 852
    assert set(loaded["reference_bands"].keys()) == {"age_band", "income_band"}


def test_small_sample_warning_and_single_class_band() -> None:
    df = pd.DataFrame(
        {
            "age": [22, 23, 24, 40, 41, 42, 43, 44, 45, 46],
            "monthly_income": [2000.0] * 10,
        }
    )
    # '<25' band has only 3 rows and zero defaults (single class -> AUC is None).
    y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 0])
    y_prob = np.array([0.60, 0.10, 0.10, 0.10, 0.20, 0.30, 0.80, 0.90, 0.70, 0.15])

    report = evaluate_fairness_slices(
        df,
        y_true,
        y_prob,
        threshold=0.50,
        min_slice_size=30,
        n_bootstrap=100,
        random_state=7,
    )

    under_25 = [s for s in report.slices if s.attribute == "age_band" and s.band == "<25"][0]
    assert under_25.low_sample_warning is True
    assert under_25.roc_auc is None
    assert under_25.auc_ci_low is None
    assert under_25.fpr == pytest.approx(1.0 / 3.0)
    assert under_25.fpr_ci_low is not None and under_25.fpr_ci_high is not None
    assert 0.0 <= under_25.fpr_ci_low <= under_25.fpr <= under_25.fpr_ci_high <= 1.0


def test_wilson_ci_bounds_and_invalid_threshold() -> None:
    low, high = wilson_ci(0, 20)
    assert low == 0.0
    assert high is not None and 0.0 < high < 0.25

    df = pd.DataFrame({"age": [30, 40], "monthly_income": [5000.0, 6000.0]})
    with pytest.raises(ValueError, match="threshold"):
        evaluate_fairness_slices(df, [0, 1], [0.2, 0.8], threshold=1.0)
