from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.frozen import FrozenEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from src.features_woe import WoEEncoder
from src.validation import reject_non_finite, validate_required_columns


@dataclass(frozen=True)
class ScorecardMetrics:
    roc_auc: float
    ks_statistic: float
    brier_score: float


@dataclass
class CalibratedScorecardBaseline:
    features: tuple[str, ...]
    woe_encoder: WoEEncoder
    calibrator: CalibratedClassifierCV
    random_state: int = 852

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return calibrated default probabilities (shape: [n_rows, 2])."""
        validate_required_columns(df, self.features)
        reject_non_finite(df, self.features, allow_null=True)
        woe_df = self.woe_encoder.transform(df)
        return self.calibrator.predict_proba(woe_df.to_numpy(dtype=float))

    def predict_default_risk(self, df: pd.DataFrame) -> np.ndarray:
        """Return 1D array of calibrated probability of default (class 1)."""
        return self.predict_proba(df)[:, 1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> "CalibratedScorecardBaseline":
        with path.open("rb") as handle:
            obj = pickle.load(handle)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}.")
        return obj


def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov (KS) separation between bad (1) and good (0) scores."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    bad_scores = p_arr[y_arr == 1]
    good_scores = p_arr[y_arr == 0]
    if bad_scores.size == 0 or good_scores.size == 0:
        return 0.0
    result = ks_2samp(bad_scores, good_scores)
    return float(getattr(result, "statistic"))


def evaluate_predictions(y_true: Sequence[int], y_prob: Sequence[float]) -> ScorecardMetrics:
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    return ScorecardMetrics(
        roc_auc=float(roc_auc_score(y_arr, p_arr)),
        ks_statistic=compute_ks_statistic(y_arr, p_arr),
        brier_score=float(brier_score_loss(y_arr, p_arr)),
    )


def train_calibrated_baseline(
    df: pd.DataFrame,
    target: pd.Series,
    features: Sequence[str],
    *,
    n_bins: int = 10,
    calibration_method: Literal["sigmoid", "isotonic"] = "sigmoid",
    test_size: float = 0.2,
    calib_size: float = 0.2,
    random_state: int = 852,
) -> tuple[CalibratedScorecardBaseline, dict[str, ScorecardMetrics]]:
    """Train WoE + Logistic Regression + held-out probability calibrator without leakage."""
    validate_required_columns(df, features)
    y = pd.to_numeric(target, errors="raise").astype(int)

    # Step 1: Hold out test set first (stratified to preserve default rate).
    x_train_full, x_test, y_train_full, y_test = train_test_split(
        df[list(features)].copy(),
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Step 2: Carve out a calibration split from training data so calibrator never sees fit rows.
    x_fit, x_cal, y_fit, y_cal = train_test_split(
        x_train_full,
        y_train_full,
        test_size=calib_size,
        stratify=y_train_full,
        random_state=random_state,
    )

    # Step 3: Fit WoE encoder and Logistic Regression strictly on x_fit.
    woe_encoder = WoEEncoder(features=features, n_bins=n_bins)
    woe_encoder.fit(x_fit, y_fit)
    x_fit_woe = woe_encoder.transform(x_fit).to_numpy(dtype=float)

    base_lr = LogisticRegression(
        alpha=1.0,
        max_iter=1000,
        solver="lbfgs",
        random_state=random_state,
    )
    base_lr.fit(x_fit_woe, y_fit.to_numpy(dtype=int))

    # Step 4: Calibrate probabilities on the held-out calibration split using prefit estimator.
    x_cal_woe = woe_encoder.transform(x_cal).to_numpy(dtype=float)
    calibrator = CalibratedClassifierCV(estimator=FrozenEstimator(base_lr), method=calibration_method)
    calibrator.fit(x_cal_woe, y_cal.to_numpy(dtype=int))

    model = CalibratedScorecardBaseline(
        features=tuple(features),
        woe_encoder=woe_encoder,
        calibrator=calibrator,
        random_state=random_state,
    )

    metrics = {
        "calibration": evaluate_predictions(y_cal, model.predict_default_risk(x_cal).tolist()),
        "test": evaluate_predictions(y_test, model.predict_default_risk(x_test).tolist()),
    }
    return model, metrics


def write_metrics_json(metrics: dict[str, ScorecardMetrics], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        split: {
            "roc_auc": m.roc_auc,
            "ks_statistic": m.ks_statistic,
            "brier_score": m.brier_score,
        }
        for split, m in metrics.items()
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")