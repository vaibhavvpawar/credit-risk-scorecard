from __future__ import annotations

import numpy as np
import pandas as pd

from src.scorecard_baseline import train_calibrated_baseline


def test_train_vs_single_row_inference_parity(tmp_path) -> None:
    rng = np.random.default_rng(852)
    n = 200
    df = pd.DataFrame(
        {
            "age": rng.integers(21, 75, size=n),
            "monthly_income": rng.lognormal(mean=8.5, sigma=0.6, size=n),
            "num_90_days_late": rng.choice([0, 0, 0, 1, 2, 98], size=n),
        }
    )
    # Introduce realistic missingness in income.
    df.loc[::11, "monthly_income"] = np.nan

    logits = -2.2 + 0.8 * (df["num_90_days_late"] > 0).astype(float) - 0.015 * (df["age"] - 40)
    probs = 1.0 / (1.0 + np.exp(-logits))
    target = pd.Series(rng.binomial(1, probs, size=n))

    features = ["age", "monthly_income", "num_90_days_late"]
    model, metrics = train_calibrated_baseline(
        df,
        target,
        features,
        n_bins=4,
        test_size=0.2,
        calib_size=0.25,
        random_state=852,
    )

    assert 0.0 <= metrics["test"].roc_auc <= 1.0
    assert 0.0 <= metrics["test"].ks_statistic <= 1.0
    assert 0.0 <= metrics["test"].brier_score <= 1.0

    # Save and reload artifact, then verify batch vs. single-row parity.
    artifact_path = tmp_path / "baseline_scorecard.pkl"
    model.save(artifact_path)
    reloaded = model.load(artifact_path)

    sample = df.iloc[:5].copy()
    batch_preds = reloaded.predict_default_risk(sample)
    row_preds = np.array(
        [reloaded.predict_default_risk(sample.iloc[[i]])[0] for i in range(len(sample))]
    )

    np.testing.assert_allclose(batch_preds, row_preds, rtol=1e-6, atol=1e-7)