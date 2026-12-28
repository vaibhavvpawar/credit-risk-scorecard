from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.validation import reject_non_finite, validate_required_columns

AGE_BAND_ORDER: tuple[str, ...] = (
    "<25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
    "Missing",
)

INCOME_BAND_ORDER: tuple[str, ...] = (
    "Missing",
    "0",
    "<3k",
    "3k-6k",
    "6k-10k",
    "10k-20k",
    "20k+",
)


@dataclass(frozen=True)
class SliceMetric:
    attribute: str
    band: str
    n_total: int
    n_goods: int
    n_bads: int
    low_sample_warning: bool
    approval_rate: float
    approval_ci_low: float | None
    approval_ci_high: float | None
    fpr: float | None
    fpr_ci_low: float | None
    fpr_ci_high: float | None
    roc_auc: float | None
    auc_ci_low: float | None
    auc_ci_high: float | None
    fpr_diff_vs_ref: float | None
    approval_ratio_vs_ref: float | None


@dataclass(frozen=True)
class FairnessReport:
    threshold: float
    min_slice_size: int
    confidence_level: float
    random_state: int
    overall_auc: float | None
    overall_fpr: float | None
    overall_approval_rate: float
    reference_bands: dict[str, str | None]
    max_fpr_gap_by_attribute: dict[str, float | None]
    min_approval_ratio_by_attribute: dict[str, float | None]
    slices: tuple[SliceMetric, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "threshold": self.threshold,
            "min_slice_size": self.min_slice_size,
            "confidence_level": self.confidence_level,
            "random_state": self.random_state,
            "overall_auc": self.overall_auc,
            "overall_fpr": self.overall_fpr,
            "overall_approval_rate": self.overall_approval_rate,
            "reference_bands": self.reference_bands,
            "max_fpr_gap_by_attribute": self.max_fpr_gap_by_attribute,
            "min_approval_ratio_by_attribute": self.min_approval_ratio_by_attribute,
            "slices": [asdict(item) for item in self.slices],
        }


def assign_age_band(series: pd.Series) -> pd.Series:
    """Bucket borrower age to match sql/01_eda_profile.sql definitions."""
    numeric = pd.to_numeric(series, errors="raise").to_numpy(dtype=float)
    labels: list[str] = []
    for val in numeric:
        if math.isnan(val):
            labels.append("Missing")
        elif val < 25.0:
            labels.append("<25")
        elif val <= 34.0:
            labels.append("25-34")
        elif val <= 44.0:
            labels.append("35-44")
        elif val <= 54.0:
            labels.append("45-54")
        elif val <= 64.0:
            labels.append("55-64")
        else:
            labels.append("65+")
    return pd.Series(labels, index=series.index)


def assign_income_band(series: pd.Series) -> pd.Series:
    """Bucket monthly income to match sql/01_eda_profile.sql definitions."""
    numeric = pd.to_numeric(series, errors="raise").to_numpy(dtype=float)
    labels: list[str] = []
    for val in numeric:
        if math.isnan(val):
            labels.append("Missing")
        elif val == 0.0:
            labels.append("0")
        elif val < 3000.0:
            labels.append("<3k")
        elif val < 6000.0:
            labels.append("3k-6k")
        elif val < 10000.0:
            labels.append("6k-10k")
        elif val < 20000.0:
            labels.append("10k-20k")
        else:
            labels.append("20k+")
    return pd.Series(labels, index=series.index)


def wilson_ci(
    successes: int,
    total: int,
    *,
    confidence_level: float = 0.95,
) -> tuple[float | None, float | None]:
    """Compute analytical Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return None, None
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie strictly between 0 and 1.")

    z = NormalDist().inv_cdf(0.5 + confidence_level / 2.0)
    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half_width = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)
    low = max(0.0, center - half_width)
    high = min(1.0, center + half_width)
    return float(low), float(high)


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bootstrap: int = 300,
    confidence_level: float = 0.95,
    random_state: int = 852,
) -> tuple[float | None, float | None]:
    """Compute deterministic bootstrap percentile confidence interval for ROC-AUC."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    if y_arr.size < 2 or np.unique(y_arr).size < 2 or n_bootstrap < 1:
        return None, None

    rng = np.random.default_rng(random_state)
    n = y_arr.size
    samples: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_boot = y_arr[idx]
        if np.unique(y_boot).size < 2:
            continue
        samples.append(float(roc_auc_score(y_boot, p_arr[idx])))

    if not samples:
        return None, None

    alpha = 1.0 - confidence_level
    low, high = np.quantile(np.asarray(samples, dtype=float), [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def _compute_slice_group(
    attribute: str,
    band_series: pd.Series,
    band_order: Sequence[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float,
    min_slice_size: int,
    n_bootstrap: int,
    confidence_level: float,
    random_state: int,
) -> tuple[list[SliceMetric], str | None, float | None, float | None]:
    present_bands = [b for b in band_order if (band_series == b).any()]
    y_reject = (y_prob >= threshold).astype(int)

    raw_stats: list[dict[str, object]] = []
    for band_idx, band in enumerate(present_bands):
        mask = (band_series == band).to_numpy(dtype=bool)
        y_sub = y_true[mask]
        p_sub = y_prob[mask]
        rej_sub = y_reject[mask]

        n_total = int(y_sub.size)
        n_bads = int(np.sum(y_sub == 1))
        n_goods = int(np.sum(y_sub == 0))
        low_sample = n_total < min_slice_size or n_goods < 10 or n_bads < 5

        n_approved = int(np.sum(rej_sub == 0))
        approval_rate = float(n_approved / n_total)
        app_low, app_high = wilson_ci(n_approved, n_total, confidence_level=confidence_level)

        if n_goods > 0:
            false_positives = int(np.sum((rej_sub == 1) & (y_sub == 0)))
            fpr: float | None = float(false_positives / n_goods)
            fpr_low, fpr_high = wilson_ci(
                false_positives,
                n_goods,
                confidence_level=confidence_level,
            )
        else:
            fpr = None
            fpr_low, fpr_high = None, None

        if n_goods > 0 and n_bads > 0:
            auc: float | None = float(roc_auc_score(y_sub, p_sub))
            auc_low, auc_high = bootstrap_auc_ci(
                y_sub,
                p_sub,
                n_bootstrap=n_bootstrap,
                confidence_level=confidence_level,
                random_state=random_state + band_idx * 97,
            )
        else:
            auc = None
            auc_low, auc_high = None, None

        raw_stats.append(
            {
                "band": band,
                "n_total": n_total,
                "n_goods": n_goods,
                "n_bads": n_bads,
                "low_sample_warning": low_sample,
                "approval_rate": approval_rate,
                "approval_ci_low": app_low,
                "approval_ci_high": app_high,
                "fpr": fpr,
                "fpr_ci_low": fpr_low,
                "fpr_ci_high": fpr_high,
                "roc_auc": auc,
                "auc_ci_low": auc_low,
                "auc_ci_high": auc_high,
            }
        )

    # Select reference band: largest-volume band with valid FPR and non-zero approval rate.
    eligible_refs = [
        item
        for item in raw_stats
        if item["fpr"] is not None and float(item["approval_rate"]) > 0.0
    ]
    ref_item = max(eligible_refs, key=lambda x: int(x["n_total"])) if eligible_refs else None
    ref_band = str(ref_item["band"]) if ref_item is not None else None
    ref_fpr = float(ref_item["fpr"]) if (ref_item is not None and ref_item["fpr"] is not None) else None
    ref_approval = float(ref_item["approval_rate"]) if ref_item is not None else None

    slices: list[SliceMetric] = []
    for item in raw_stats:
        item_fpr = item["fpr"]
        fpr_diff = (
            float(item_fpr) - ref_fpr
            if (item_fpr is not None and ref_fpr is not None)
            else None
        )
        approval_ratio = (
            float(item["approval_rate"]) / ref_approval
            if (ref_approval is not None and ref_approval > 0.0)
            else None
        )
        slices.append(
            SliceMetric(
                attribute=attribute,
                band=str(item["band"]),
                n_total=int(item["n_total"]),
                n_goods=int(item["n_goods"]),
                n_bads=int(item["n_bads"]),
                low_sample_warning=bool(item["low_sample_warning"]),
                approval_rate=float(item["approval_rate"]),
                approval_ci_low=item["approval_ci_low"],  # type: ignore[arg-type]
                approval_ci_high=item["approval_ci_high"],  # type: ignore[arg-type]
                fpr=item_fpr,  # type: ignore[arg-type]
                fpr_ci_low=item["fpr_ci_low"],  # type: ignore[arg-type]
                fpr_ci_high=item["fpr_ci_high"],  # type: ignore[arg-type]
                roc_auc=item["roc_auc"],  # type: ignore[arg-type]
                auc_ci_low=item["auc_ci_low"],  # type: ignore[arg-type]
                auc_ci_high=item["auc_ci_high"],  # type: ignore[arg-type]
                fpr_diff_vs_ref=fpr_diff,
                approval_ratio_vs_ref=approval_ratio,
            )
        )

    # Compute summary parity metrics across non-low-sample bands (fall back to all valid if none).
    stable = [s for s in slices if not s.low_sample_warning]
    pool = stable if stable else slices

    fpr_vals = [s.fpr for s in pool if s.fpr is not None]
    max_fpr_gap = float(max(fpr_vals) - min(fpr_vals)) if len(fpr_vals) >= 2 else None

    ratio_vals = [s.approval_ratio_vs_ref for s in pool if s.approval_ratio_vs_ref is not None]
    min_approval_ratio = float(min(ratio_vals)) if ratio_vals else None

    return slices, ref_band, max_fpr_gap, min_approval_ratio


def evaluate_fairness_slices(
    df: pd.DataFrame,
    y_true: Sequence[int] | pd.Series | np.ndarray,
    y_prob: Sequence[float] | pd.Series | np.ndarray,
    *,
    threshold: float = 0.5,
    min_slice_size: int = 30,
    n_bootstrap: int = 300,
    confidence_level: float = 0.95,
    random_state: int = 852,
) -> FairnessReport:
    """Compute subgroup AUC, FPR, and approval-rate parity across age and income bands."""
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must lie strictly between 0 and 1.")

    validate_required_columns(df, ["age", "monthly_income"])
    reject_non_finite(df, ["age", "monthly_income"], allow_null=True)

    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    if len(df) != y_arr.size or len(df) != p_arr.size:
        raise ValueError("df, y_true, and y_prob must have identical lengths.")
    if not np.isfinite(p_arr).all():
        raise ValueError("y_prob must contain only finite probabilities.")

    y_reject = (p_arr >= threshold).astype(int)
    overall_approval = float(np.mean(y_reject == 0))
    overall_goods = int(np.sum(y_arr == 0))
    overall_fpr = (
        float(np.sum((y_reject == 1) & (y_arr == 0)) / overall_goods)
        if overall_goods > 0
        else None
    )
    overall_auc = (
        float(roc_auc_score(y_arr, p_arr))
        if np.unique(y_arr).size == 2
        else None
    )

    age_slices, age_ref, age_fpr_gap, age_min_ratio = _compute_slice_group(
        "age_band",
        assign_age_band(df["age"]),
        AGE_BAND_ORDER,
        y_arr,
        p_arr,
        threshold=threshold,
        min_slice_size=min_slice_size,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        random_state=random_state,
    )

    inc_slices, inc_ref, inc_fpr_gap, inc_min_ratio = _compute_slice_group(
        "income_band",
        assign_income_band(df["monthly_income"]),
        INCOME_BAND_ORDER,
        y_arr,
        p_arr,
        threshold=threshold,
        min_slice_size=min_slice_size,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        random_state=random_state + 10_000,
    )

    return FairnessReport(
        threshold=threshold,
        min_slice_size=min_slice_size,
        confidence_level=confidence_level,
        random_state=random_state,
        overall_auc=overall_auc,
        overall_fpr=overall_fpr,
        overall_approval_rate=overall_approval,
        reference_bands={"age_band": age_ref, "income_band": inc_ref},
        max_fpr_gap_by_attribute={"age_band": age_fpr_gap, "income_band": inc_fpr_gap},
        min_approval_ratio_by_attribute={
            "age_band": age_min_ratio,
            "income_band": inc_min_ratio,
        },
        slices=tuple(age_slices + inc_slices),
    )


def fairness_report_to_dataframe(report: FairnessReport) -> pd.DataFrame:
    """Flatten FairnessReport slices into a tabular DataFrame for logging and inspection."""
    return pd.DataFrame([asdict(item) for item in report.slices])


def write_fairness_report_json(report: FairnessReport, output_path: Path) -> None:
    """Persist fairness slice metrics as strict JSON (no NaN literals)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.to_dict(), indent=2, allow_nan=False),
        encoding="utf-8",
    )
