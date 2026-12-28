from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.challenger_xgb import XGBChallengerModel, prepare_xgb_features


@dataclass(frozen=True)
class RiskDriver:
    feature: str
    value: float | None
    shap_impact: float
    direction: Literal["increases_risk", "decreases_risk"]


@dataclass(frozen=True)
class BorrowerExplanation:
    row_index: int
    predicted_pd: float
    base_value_log_odds: float
    top_drivers: tuple[RiskDriver, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "row_index": self.row_index,
            "predicted_pd": self.predicted_pd,
            "base_value_log_odds": self.base_value_log_odds,
            "top_drivers": [asdict(driver) for driver in self.top_drivers],
        }


def _extract_scalar_expected_value(explainer: shap.TreeExplainer) -> float:
    """Normalize TreeExplainer.expected_value (scalar or 1-element array) to float."""
    raw = np.asarray(explainer.expected_value, dtype=float).ravel()
    if raw.size == 0:
        raise ValueError("TreeExplainer returned an empty expected_value.")
    return float(raw[-1])


def _normalize_shap_matrix(raw_shap: np.ndarray, n_samples: int, n_features: int) -> np.ndarray:
    """Ensure SHAP values are a 2D float matrix of shape (n_samples, n_features)."""
    arr = np.asarray(raw_shap, dtype=float)
    if arr.ndim == 3:
        # Handle (n_samples, n_features, 2) if a multi-output wrapper is ever used.
        arr = arr[:, :, -1]
    if arr.shape != (n_samples, n_features):
        raise ValueError(
            f"Unexpected SHAP matrix shape {arr.shape}; expected {(n_samples, n_features)}."
        )
    return arr


def build_tree_explainer(model: XGBChallengerModel) -> shap.TreeExplainer:
    """Build a deterministic path-dependent TreeExplainer for the raw XGBoost booster."""
    return shap.TreeExplainer(
        model.raw_model,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )


def compute_shap_explanation(
    model: XGBChallengerModel,
    df: pd.DataFrame,
    *,
    check_additivity: bool = True,
) -> shap.Explanation:
    """Compute SHAP values and return a structured shap.Explanation object."""
    clean_df = prepare_xgb_features(df, model.features)
    x_arr = clean_df.to_numpy(dtype=float)

    explainer = build_tree_explainer(model)
    raw_shap = explainer.shap_values(x_arr, check_additivity=check_additivity)
    shap_matrix = _normalize_shap_matrix(raw_shap, len(clean_df), len(model.features))
    base_val = _extract_scalar_expected_value(explainer)

    return shap.Explanation(
        values=shap_matrix,
        base_values=np.full(len(clean_df), base_val, dtype=float),
        data=x_arr,
        feature_names=list(model.features),
    )


def explain_borrowers_top_k(
    model: XGBChallengerModel,
    df: pd.DataFrame,
    *,
    top_k: int = 3,
    check_additivity: bool = True,
) -> list[BorrowerExplanation]:
    """Extract top-K per-borrower risk drivers ranked by absolute SHAP impact."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    clean_df = prepare_xgb_features(df, model.features)
    explanation = compute_shap_explanation(model, df, check_additivity=check_additivity)
    calibrated_pds = model.predict_default_risk(df)

    shap_values = np.asarray(explanation.values, dtype=float)
    base_values = np.asarray(explanation.base_values, dtype=float)
    feature_names = list(model.features)
    k = min(top_k, len(feature_names))

    results: list[BorrowerExplanation] = []
    for i in range(len(clean_df)):
        row_shap = shap_values[i]
        row_data = clean_df.iloc[i]

        # Stable descending sort by |shap_impact|, tie-breaking alphabetically by feature name.
        ranked_indices = sorted(
            range(len(feature_names)),
            key=lambda idx: (-abs(float(row_shap[idx])), feature_names[idx]),
        )[:k]

        drivers: list[RiskDriver] = []
        for idx in ranked_indices:
            feat = feature_names[idx]
            raw_val = float(row_data.iloc[idx])
            clean_val = None if math.isnan(raw_val) else raw_val
            impact = float(row_shap[idx])
            direction: Literal["increases_risk", "decreases_risk"] = (
                "increases_risk" if impact >= 0.0 else "decreases_risk"
            )
            drivers.append(
                RiskDriver(
                    feature=feat,
                    value=clean_val,
                    shap_impact=impact,
                    direction=direction,
                )
            )

        results.append(
            BorrowerExplanation(
                row_index=int(i),
                predicted_pd=float(calibrated_pds[i]),
                base_value_log_odds=float(base_values[i]),
                top_drivers=tuple(drivers),
            )
        )

    return results


def compute_global_importance(explanation: shap.Explanation) -> pd.DataFrame:
    """Compute portfolio-level feature importance using mean(|SHAP|) across rows."""
    shap_matrix = np.asarray(explanation.values, dtype=float)
    feature_names = list(explanation.feature_names) if explanation.feature_names is not None else []
    if len(feature_names) != shap_matrix.shape[1]:
        raise ValueError("Feature names length does not match SHAP matrix width.")

    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    mean_signed = np.mean(shap_matrix, axis=0)

    summary = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs.astype(float),
            "mean_signed_shap": mean_signed.astype(float),
        }
    )
    return summary.sort_values(
        by=["mean_abs_shap", "feature"],
        ascending=[False, True],
    ).reset_index(drop=True)


def save_global_summary_plot(
    explanation: shap.Explanation,
    output_path: Path,
    *,
    max_display: int = 10,
    dpi: int = 150,
) -> Path:
    """Render and save a headless SHAP beeswarm plot for portfolio-level explainability."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.close("all")
    ax = shap.plots.beeswarm(
        explanation,
        max_display=max_display,
        show=False,
    )
    fig = ax.get_figure() if ax is not None else plt.gcf()
    if fig is None:
        raise RuntimeError("Failed to retrieve matplotlib Figure for SHAP beeswarm plot.")
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_explanations_json(
    explanations: list[BorrowerExplanation],
    output_path: Path,
) -> None:
    """Persist local borrower explanations as strict JSON (no NaN literals)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [item.to_dict() for item in explanations]
    output_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False),
        encoding="utf-8",
    )
