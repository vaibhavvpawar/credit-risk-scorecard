from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from src.features_woe import WoEEncoder
from src.scorecard_baseline import ScorecardMetrics, evaluate_predictions
from src.validation import (
    DELINQUENCY_CODES,
    reject_non_finite,
    validate_required_columns,
)

DELINQUENCY_COLUMNS: frozenset[str] = frozenset(
    {
        "num_30_59_days_past_due_not_worse",
        "num_60_89_days_past_due_not_worse",
        "num_90_days_late",
    }
)


@dataclass(frozen=True)
class CVSummary:
    model_name: str
    n_splits: int
    roc_auc_mean: float
    roc_auc_std: float
    ks_mean: float
    ks_std: float
    brier_mean: float
    brier_std: float
    fold_metrics: tuple[ScorecardMetrics, ...]


def prepare_xgb_features(df: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Validate features and convert sentinel delinquency codes (96, 98) to NaN."""
    validate_required_columns(df, features)
    reject_non_finite(df, features, allow_null=True)

    clean = pd.DataFrame(index=df.index)
    for col in features:
        series = pd.to_numeric(df[col], errors="raise").astype(float)
        if col in DELINQUENCY_COLUMNS:
            series = series.mask(series.isin(DELINQUENCY_CODES), np.nan)
        clean[col] = series
    return clean


def _build_xgb_classifier(
    *,
    n_estimators: int = 200,
    max_depth: int = 4,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_lambda: float = 1.0,
    random_state: int = 852,
    n_jobs: int = -1,
) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=random_state,
        n_jobs=n_jobs,
    )


@dataclass
class XGBChallengerModel:
    features: tuple[str, ...]
    raw_model: XGBClassifier
    calibrator: CalibratedClassifierCV
    random_state: int = 852

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return calibrated default probabilities (shape: [n_rows, 2])."""
        x_clean = prepare_xgb_features(df, self.features).to_numpy(dtype=float)
        return self.calibrator.predict_proba(x_clean)

    def predict_default_risk(self, df: pd.DataFrame) -> np.ndarray:
        """Return 1D array of calibrated probability of default (class 1)."""
        return self.predict_proba(df)[:, 1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> "XGBChallengerModel":
        with path.open("rb") as handle:
            obj = pickle.load(handle)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}.")
        return obj


def _summarize_folds(model_name: str, folds: list[ScorecardMetrics]) -> CVSummary:
    aucs = np.array([m.roc_auc for m in folds], dtype=float)
    ks_vals = np.array([m.ks_statistic for m in folds], dtype=float)
    briers = np.array([m.brier_score for m in folds], dtype=float)
    return CVSummary(
        model_name=model_name,
        n_splits=len(folds),
        roc_auc_mean=float(np.mean(aucs)),
        roc_auc_std=float(np.std(aucs, ddof=0)),
        ks_mean=float(np.mean(ks_vals)),
        ks_std=float(np.std(ks_vals, ddof=0)),
        brier_mean=float(np.mean(briers)),
        brier_std=float(np.std(briers, ddof=0)),
        fold_metrics=tuple(folds),
    )


def run_stratified_cv_comparison(
    df: pd.DataFrame,
    target: pd.Series,
    features: Sequence[str],
    *,
    n_splits: int = 5,
    n_bins: int = 10,
    calib_size: float = 0.2,
    calibration_method: Literal["sigmoid", "isotonic"] = "sigmoid",
    n_estimators: int = 200,
    max_depth: int = 4,
    learning_rate: float = 0.05,
    random_state: int = 852,
    n_jobs: int = -1,
) -> dict[str, CVSummary]:
    """Compare calibrated Logistic Regression vs. calibrated XGBoost on identical CV folds."""
    validate_required_columns(df, features)
    reject_non_finite(df, features, allow_null=True)

    x_all = df[list(features)].reset_index(drop=True)
    y_all = pd.to_numeric(target, errors="raise").astype(int).reset_index(drop=True)

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    lr_folds: list[ScorecardMetrics] = []
    xgb_folds: list[ScorecardMetrics] = []

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(x_all, y_all)):
        fold_seed = random_state + fold_idx
        x_tr_full = x_all.iloc[train_idx]
        y_tr_full = y_all.iloc[train_idx]
        x_val = x_all.iloc[val_idx]
        y_val = y_all.iloc[val_idx]

        # Carve out a fold-internal calibration split so neither model leaks validation labels.
        x_fit, x_cal, y_fit, y_cal = train_test_split(
            x_tr_full,
            y_tr_full,
            test_size=calib_size,
            stratify=y_tr_full,
            random_state=fold_seed,
        )

        # 1. Calibrated Logistic Regression baseline on WoE features.
        woe = WoEEncoder(features=features, n_bins=n_bins).fit(x_fit, y_fit)
        lr = LogisticRegression(alpha=1.0, max_iter=1000, solver="lbfgs", random_state=fold_seed)
        lr.fit(woe.transform(x_fit).to_numpy(dtype=float), y_fit.to_numpy(dtype=int))

        lr_cal = CalibratedClassifierCV(
            estimator=FrozenEstimator(lr),
            method=calibration_method,
        )
        lr_cal.fit(woe.transform(x_cal).to_numpy(dtype=float), y_cal.to_numpy(dtype=int))
        lr_val_prob = lr_cal.predict_proba(woe.transform(x_val).to_numpy(dtype=float))[:, 1]
        lr_folds.append(evaluate_predictions(y_val.to_numpy(dtype=int), lr_val_prob))

        # 2. Calibrated XGBoost challenger on sentinel-cleaned numeric features.
        x_fit_xgb = prepare_xgb_features(x_fit, features).to_numpy(dtype=float)
        x_cal_xgb = prepare_xgb_features(x_cal, features).to_numpy(dtype=float)
        x_val_xgb = prepare_xgb_features(x_val, features).to_numpy(dtype=float)

        xgb = _build_xgb_classifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=fold_seed,
            n_jobs=n_jobs,
        )
        xgb.fit(x_fit_xgb, y_fit.to_numpy(dtype=int))

        xgb_cal = CalibratedClassifierCV(
            estimator=FrozenEstimator(xgb),
            method=calibration_method,
        )
        xgb_cal.fit(x_cal_xgb, y_cal.to_numpy(dtype=int))
        xgb_val_prob = xgb_cal.predict_proba(x_val_xgb)[:, 1]
        xgb_folds.append(evaluate_predictions(y_val.to_numpy(dtype=int), xgb_val_prob))

    return {
        "logistic_baseline": _summarize_folds("logistic_baseline", lr_folds),
        "xgb_challenger": _summarize_folds("xgb_challenger", xgb_folds),
    }


def train_final_xgb_challenger(
    df: pd.DataFrame,
    target: pd.Series,
    features: Sequence[str],
    *,
    calibration_method: Literal["sigmoid", "isotonic"] = "sigmoid",
    test_size: float = 0.2,
    calib_size: float = 0.2,
    n_estimators: int = 200,
    max_depth: int = 4,
    learning_rate: float = 0.05,
    random_state: int = 852,
    n_jobs: int = -1,
) -> tuple[XGBChallengerModel, dict[str, ScorecardMetrics]]:
    """Train final held-out-calibrated XGBoost challenger for SHAP and fairness slicing."""
    validate_required_columns(df, features)
    y = pd.to_numeric(target, errors="raise").astype(int)

    x_train_full, x_test, y_train_full, y_test = train_test_split(
        df[list(features)].copy(),
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    x_fit, x_cal, y_fit, y_cal = train_test_split(
        x_train_full,
        y_train_full,
        test_size=calib_size,
        stratify=y_train_full,
        random_state=random_state,
    )

    x_fit_arr = prepare_xgb_features(x_fit, features).to_numpy(dtype=float)
    x_cal_arr = prepare_xgb_features(x_cal, features).to_numpy(dtype=float)

    raw_xgb = _build_xgb_classifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    raw_xgb.fit(x_fit_arr, y_fit.to_numpy(dtype=int))

    calibrator = CalibratedClassifierCV(
        estimator=FrozenEstimator(raw_xgb),
        method=calibration_method,
    )
    calibrator.fit(x_cal_arr, y_cal.to_numpy(dtype=int))

    model = XGBChallengerModel(
        features=tuple(features),
        raw_model=raw_xgb,
        calibrator=calibrator,
        random_state=random_state,
    )

    metrics = {
        "calibration": evaluate_predictions(y_cal.to_numpy(dtype=int), model.predict_default_risk(x_cal)),
        "test": evaluate_predictions(y_test.to_numpy(dtype=int), model.predict_default_risk(x_test)),
    }
    return model, metrics


def build_comparison_table(cv_results: dict[str, CVSummary]) -> pd.DataFrame:
    """Format CV results into a flat comparison table for reporting and Daily Log."""
    rows = []
    for summary in cv_results.values():
        rows.append(
            {
                "model": summary.model_name,
                "n_splits": summary.n_splits,
                "roc_auc_mean": round(summary.roc_auc_mean, 4),
                "roc_auc_std": round(summary.roc_auc_std, 4),
                "ks_mean": round(summary.ks_mean, 4),
                "ks_std": round(summary.ks_std, 4),
                "brier_mean": round(summary.brier_mean, 4),
                "brier_std": round(summary.brier_std, 4),
            }
        )
    return pd.DataFrame(rows)


def write_cv_comparison_json(cv_results: dict[str, CVSummary], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        name: {
            "n_splits": s.n_splits,
            "roc_auc_mean": s.roc_auc_mean,
            "roc_auc_std": s.roc_auc_std,
            "ks_mean": s.ks_mean,
            "ks_std": s.ks_std,
            "brier_mean": s.brier_mean,
            "brier_std": s.brier_std,
        }
        for name, s in cv_results.items()
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")