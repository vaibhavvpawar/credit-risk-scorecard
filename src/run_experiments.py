from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from src.challenger_xgb import (
    DELINQUENCY_COLUMNS,
    build_comparison_table,
    run_stratified_cv_comparison,
    train_final_xgb_challenger,
    write_cv_comparison_json,
)
from src.explain_shap import (
    BorrowerExplanation,
    compute_global_importance,
    compute_shap_explanation,
    explain_borrowers_top_k,
    save_global_summary_plot,
    write_explanations_json,
)
from src.fairness_slice import (
    FairnessReport,
    evaluate_fairness_slices,
    fairness_report_to_dataframe,
    write_fairness_report_json,
)
from src.ingest_mysql import CSV_TO_DB_COLUMNS
from src.scorecard_baseline import (
    ScorecardMetrics,
    train_calibrated_baseline,
    write_metrics_json,
)
from src.validation import (
    DEFAULT_BOUNDS,
    DELINQUENCY_CODES,
    validate_required_columns,
)

TARGET_COL = "serious_dlq_in_2yrs"
MODEL_FEATURES: tuple[str, ...] = tuple(
    col for col in CSV_TO_DB_COLUMNS.values() if col != TARGET_COL
)


def _format_cell(val: object) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if math.isnan(fval) or math.isinf(fval):
            return "N/A"
        return f"{fval:.4f}"
    return str(val)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a Markdown table without requiring tabulate."""
    if df.empty:
        return "_No rows._"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    separator = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, separator]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(_format_cell(cell) for cell in row) + " |")
    return "\n".join(lines)


def _load_and_audit_csv(
    csv_path: Path,
    *,
    filter_valid_age: bool = False,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    raw_df = pd.read_csv(csv_path, low_memory=False)
    if raw_df.empty:
        raise ValueError(f"Dataset is empty: {csv_path}")

    rename_map = {raw_df.columns[0]: "source_row_id", **CSV_TO_DB_COLUMNS}
    df = raw_df.rename(columns=rename_map).copy()
    validate_required_columns(df, ("source_row_id", TARGET_COL, *MODEL_FEATURES))

    # Verify non-null binary target.
    target = pd.to_numeric(df[TARGET_COL], errors="raise")
    if target.isna().any() or not set(np.unique(target)).issubset({0, 1}):
        raise ValueError(f"Target '{TARGET_COL}' must contain only non-null 0/1 values.")
    df[TARGET_COL] = target.astype(int)

    # Convert model features to numeric and fail fast on non-finite (+/- inf) values.
    null_counts: dict[str, int] = {}
    bound_violations: dict[str, int] = {}
    sentinel_counts: dict[str, int] = {}

    for col in MODEL_FEATURES:
        series = pd.to_numeric(df[col], errors="raise").astype(float)
        arr = series.to_numpy(dtype=float)
        if np.isinf(arr).any():
            raise ValueError(f"Infinite values detected in column '{col}'.")
        df[col] = series
        null_counts[col] = int(np.isnan(arr).sum())

        if col in DELINQUENCY_COLUMNS:
            sentinel_counts[col] = int(np.isin(arr, list(DELINQUENCY_CODES)).sum())

        bound = DEFAULT_BOUNDS.get(col)
        if bound is not None:
            valid = ~np.isnan(arr)
            if col in DELINQUENCY_COLUMNS:
                valid = valid & ~np.isin(arr, list(DELINQUENCY_CODES))
            vals = arr[valid]
            low_bad = int((vals < bound.min_val).sum()) if bound.min_val is not None else 0
            high_bad = int((vals > bound.max_val).sum()) if bound.max_val is not None else 0
            bound_violations[col] = low_bad + high_bad

    rows_raw = len(df)
    dropped_age_rows = 0
    if filter_valid_age:
        age_ok = df["age"].between(18.0, 115.0, inclusive="both")
        dropped_age_rows = int((~age_ok).sum())
        df = df.loc[age_ok].reset_index(drop=True)

    audit: dict[str, object] = {
        "csv_path": str(csv_path),
        "rows_raw": rows_raw,
        "rows_used": len(df),
        "filter_valid_age": filter_valid_age,
        "dropped_age_rows": dropped_age_rows,
        "default_rate": float(df[TARGET_COL].mean()),
        "bad_count": int(df[TARGET_COL].sum()),
        "good_count": int((df[TARGET_COL] == 0).sum()),
        "null_counts": null_counts,
        "sentinel_96_98_counts": sentinel_counts,
        "bound_violations_excluding_sentinels": bound_violations,
    }
    return df, audit


def _compute_ks_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute KS-optimal cutoff strictly on the calibration split."""
    if np.unique(y_true).size < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    finite_mask = np.isfinite(thresholds)
    if not finite_mask.any():
        return 0.5
    best_idx = int(np.argmax(tpr[finite_mask] - fpr[finite_mask]))
    best_thr = float(thresholds[finite_mask][best_idx])
    return float(np.clip(best_thr, 1e-4, 1.0 - 1e-4))


def _select_sample_borrowers(
    x_test: pd.DataFrame,
    test_probs: np.ndarray,
    *,
    n_samples: int = 5,
) -> pd.DataFrame:
    """Select deterministic, diverse test borrowers for top-3 local SHAP inspection."""
    n = len(x_test)
    if n == 0:
        return x_test.copy()
    target_count = min(max(1, n_samples), n)

    order = np.argsort(test_probs)
    picked_positions: list[int] = []

    def _add(pos: int) -> None:
        if 0 <= pos < n and pos not in picked_positions and len(picked_positions) < target_count:
            picked_positions.append(int(pos))

    # High-risk, median-risk, and low-risk anchors.
    _add(int(order[-1]))
    _add(int(order[n // 2]))
    _add(int(order[0]))

    # Missing-income example (tests null JSON serialization and imputation visibility).
    missing_inc_pos = np.flatnonzero(x_test["monthly_income"].isna().to_numpy(dtype=bool))
    if missing_inc_pos.size > 0:
        _add(int(missing_inc_pos[0]))

    # Sentinel-code example (tests 96/98 masking in SHAP).
    sentinel_mask = np.zeros(n, dtype=bool)
    for col in DELINQUENCY_COLUMNS:
        if col in x_test.columns:
            vals = x_test[col].to_numpy(dtype=float)
            sentinel_mask |= np.isin(vals, list(DELINQUENCY_CODES))
    sentinel_pos = np.flatnonzero(sentinel_mask)
    if sentinel_pos.size > 0:
        _add(int(sentinel_pos[0]))

    # Fill any remaining slots across evenly spaced probability ranks.
    if len(picked_positions) < target_count:
        for rank in np.linspace(0, n - 1, num=target_count + 2, dtype=int):
            _add(int(order[rank]))

    return x_test.iloc[picked_positions].copy()


def _format_holdout_table(
    lr_metrics: dict[str, ScorecardMetrics],
    xgb_metrics: dict[str, ScorecardMetrics],
) -> pd.DataFrame:
    rows = []
    for model_name, metrics_map in (
        ("logistic_baseline", lr_metrics),
        ("xgb_challenger", xgb_metrics),
    ):
        for split in ("calibration", "test"):
            m = metrics_map[split]
            rows.append(
                {
                    "model": model_name,
                    "split": split,
                    "roc_auc": m.roc_auc,
                    "ks_statistic": m.ks_statistic,
                    "brier_score": m.brier_score,
                }
            )
    return pd.DataFrame(rows)


def _format_drivers_table(
    explanations: Sequence[BorrowerExplanation],
    source_row_ids: Sequence[int],
) -> pd.DataFrame:
    rows = []
    for exp, row_id in zip(explanations, source_row_ids):
        for rank, driver in enumerate(exp.top_drivers, start=1):
            rows.append(
                {
                    "source_row_id": int(row_id),
                    "predicted_pd": exp.predicted_pd,
                    "rank": rank,
                    "feature": driver.feature,
                    "value": driver.value,
                    "shap_impact": driver.shap_impact,
                    "direction": driver.direction,
                }
            )
    return pd.DataFrame(rows)


def _build_markdown_summary(
    *,
    audit: dict[str, object],
    cv_table: pd.DataFrame,
    holdout_table: pd.DataFrame,
    global_shap_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    fairness_report: FairnessReport,
    fairness_df: pd.DataFrame,
    threshold_source: str,
    shap_sample_size: int,
    output_dir: Path,
) -> str:
    sections = [
        "# Experiment Summary (`credit-risk-scorecard`)",
        "",
        "## Dataset Audit",
        f"- **Rows used:** {audit['rows_used']} (raw: {audit['rows_raw']}, dropped age rows: {audit['dropped_age_rows']})",
        f"- **Default rate:** {float(audit['default_rate']) * 100:.2f}% ({audit['bad_count']} bad / {audit['good_count']} good)",  # type: ignore[arg-type]
        f"- **Sentinel 96/98 counts:** `{json.dumps(audit['sentinel_96_98_counts'])}`",
        f"- **Bound violations (excl. sentinels):** `{json.dumps(audit['bound_violations_excluding_sentinels'])}`",
        "",
        "## 1. Stratified k-Fold CV Comparison (Logistic Baseline vs. XGBoost)",
        _df_to_markdown(cv_table),
        "",
        "## 2. Holdout Split Metrics (Calibration & Test)",
        _df_to_markdown(holdout_table),
        "",
        f"## 3. Global SHAP Feature Importance (n={shap_sample_size} test sample)",
        _df_to_markdown(global_shap_df),
        "",
        "## 4. Top-3 Local SHAP Risk Drivers (Sample Test Borrowers)",
        _df_to_markdown(drivers_df),
        "",
        "## 5. Subgroup Fairness Slice Report",
        f"- **Decision threshold:** {fairness_report.threshold:.4f} ({threshold_source})",
        f"- **Overall AUC / FPR / Approval:** {_format_cell(fairness_report.overall_auc)} / {_format_cell(fairness_report.overall_fpr)} / {_format_cell(fairness_report.overall_approval_rate)}",
        f"- **Reference bands:** `{json.dumps(fairness_report.reference_bands)}`",
        f"- **Max FPR gap:** `{json.dumps({k: (round(v, 4) if v is not None else None) for k, v in fairness_report.max_fpr_gap_by_attribute.items()})}`",
        f"- **Min approval ratio:** `{json.dumps({k: (round(v, 4) if v is not None else None) for k, v in fairness_report.min_approval_ratio_by_attribute.items()})}`",
        "",
        _df_to_markdown(
            fairness_df[
                [
                    "attribute",
                    "band",
                    "n_total",
                    "n_bads",
                    "low_sample_warning",
                    "approval_rate",
                    "fpr",
                    "fpr_ci_low",
                    "fpr_ci_high",
                    "roc_auc",
                    "fpr_diff_vs_ref",
                    "approval_ratio_vs_ref",
                ]
            ]
        ),
        "",
        f"Artifacts written to `{output_dir}`.",
    ]
    return "\n".join(sections) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Tasks on cs-training.csv and emit experiment reports."
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("data/raw/cs-training.csv"),
        help="Path to Kaggle cs-training.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/score"),
        help="Directory for models, plots, JSON/CSV reports, and Markdown summary",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="Stratified k-fold CV splits")
    parser.add_argument("--n-bins", type=int, default=10, help="WoE quantile bins")
    parser.add_argument(
        "--calibration-method",
        choices=["sigmoid", "isotonic"],
        default="sigmoid",
        help="Probability calibration method on held-out calibration split",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout test fraction")
    parser.add_argument("--calib-size", type=float, default=0.2, help="Calibration fraction of train")
    parser.add_argument("--n-estimators", type=int, default=200, help="XGBoost boosting rounds")
    parser.add_argument("--max-depth", type=int, default=4, help="XGBoost tree max depth")
    parser.add_argument("--learning-rate", type=float, default=0.05, help="XGBoost learning rate")
    parser.add_argument(
        "--shap-sample-size",
        type=int,
        default=2000,
        help="Number of test rows for global SHAP summary & beeswarm plot (0 = all test rows)",
    )
    parser.add_argument("--shap-top-k", type=int, default=3, help="Local SHAP drivers per borrower")
    parser.add_argument(
        "--n-sample-borrowers",
        type=int,
        default=5,
        help="Number of diverse test borrowers to inspect for local SHAP drivers",
    )
    parser.add_argument(
        "--fairness-threshold",
        type=float,
        default=None,
        help="Explicit reject threshold for fairness slicing (default: KS-optimal on calibration split)",
    )
    parser.add_argument("--min-slice-size", type=int, default=30, help="Low-sample flag threshold")
    parser.add_argument("--n-bootstrap", type=int, default=300, help="Bootstrap resamples for AUC CI")
    parser.add_argument("--random-state", type=int, default=852, help="Seed for reproducibility")
    parser.add_argument("--n-jobs", type=int, default=-1, help="XGBoost parallel threads")
    parser.add_argument(
        "--filter-valid-age",
        action="store_true",
        help="Optionally drop rows with age outside [18, 115] before splitting",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calibration_method: Literal["sigmoid", "isotonic"] = (
        "isotonic" if args.calibration_method == "isotonic" else "sigmoid"
    )
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading and auditing {args.csv_path} ...")
    df, audit = _load_and_audit_csv(args.csv_path, filter_valid_age=args.filter_valid_age)
    (out_dir / "data_audit.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    features = list(MODEL_FEATURES)
    target = df[TARGET_COL]

    # Reconstruct the identical stratified splits used inside Tasks 1 & 2 final trainers.
    x_train_full, x_test, y_train_full, y_test = train_test_split(
        df[features].copy(),
        target,
        test_size=args.test_size,
        stratify=target,
        random_state=args.random_state,
    )
    _, x_cal, _, y_cal = train_test_split(
        x_train_full,
        y_train_full,
        test_size=args.calib_size,
        stratify=y_train_full,
        random_state=args.random_state,
    )

    print("[2/6] Task 1: Training calibrated Logistic Regression baseline ...")
    lr_model, lr_metrics = train_calibrated_baseline(
        df,
        target,
        features,
        n_bins=args.n_bins,
        calibration_method=calibration_method,
        test_size=args.test_size,
        calib_size=args.calib_size,
        random_state=args.random_state,
    )
    lr_model.save(out_dir / "baseline_scorecard.pkl")
    write_metrics_json(lr_metrics, out_dir / "baseline_holdout_metrics.json")

    print(f"[3/6] Task 2: Running {args.n_splits}-fold stratified CV (Logistic vs. XGBoost) ...")
    cv_results = run_stratified_cv_comparison(
        df,
        target,
        features,
        n_splits=args.n_splits,
        n_bins=args.n_bins,
        calib_size=args.calib_size,
        calibration_method=calibration_method,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )
    cv_table = build_comparison_table(cv_results)
    write_cv_comparison_json(cv_results, out_dir / "cv_comparison.json")

    xgb_model, xgb_metrics = train_final_xgb_challenger(
        df,
        target,
        features,
        calibration_method=calibration_method,
        test_size=args.test_size,
        calib_size=args.calib_size,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )
    xgb_model.save(out_dir / "xgb_challenger.pkl")
    write_metrics_json(xgb_metrics, out_dir / "xgb_holdout_metrics.json")

    holdout_table = _format_holdout_table(lr_metrics, xgb_metrics)

    print("[4/6] Task 3: Computing SHAP global importance and top-3 sample drivers ...")
    if args.shap_sample_size > 0 and args.shap_sample_size < len(x_test):
        shap_df = x_test.sample(n=args.shap_sample_size, random_state=args.random_state)
    else:
        shap_df = x_test.copy()

    explanation = compute_shap_explanation(xgb_model, shap_df, check_additivity=True)
    global_shap_df = compute_global_importance(explanation)
    global_shap_df.to_csv(out_dir / "shap_global_importance.csv", index=False)
    save_global_summary_plot(
        explanation,
        out_dir / "shap_global_summary.png",
        max_display=len(features),
    )

    test_probs = xgb_model.predict_default_risk(x_test)
    sample_df = _select_sample_borrowers(x_test, test_probs, n_samples=args.n_sample_borrowers)
    sample_row_ids = [int(v) for v in df.loc[sample_df.index, "source_row_id"].to_numpy()]
    sample_explanations = explain_borrowers_top_k(
        xgb_model,
        sample_df,
        top_k=args.shap_top_k,
        check_additivity=True,
    )
    write_explanations_json(sample_explanations, out_dir / "shap_top3_sample_drivers.json")
    drivers_df = _format_drivers_table(sample_explanations, sample_row_ids)

    print("[5/6] Task 4: Running subgroup fairness slice across age and income bands ...")
    if args.fairness_threshold is not None:
        fairness_threshold = args.fairness_threshold
        threshold_source = "user-specified"
    else:
        cal_probs = xgb_model.predict_default_risk(x_cal)
        fairness_threshold = _compute_ks_threshold(y_cal.to_numpy(dtype=int), cal_probs)
        threshold_source = "KS-optimal on calibration split"

    fairness_report = evaluate_fairness_slices(
        x_test,
        y_test.to_numpy(dtype=int),
        test_probs,
        threshold=fairness_threshold,
        min_slice_size=args.min_slice_size,
        n_bootstrap=args.n_bootstrap,
        confidence_level=0.95,
        random_state=args.random_state,
    )
    fairness_df = fairness_report_to_dataframe(fairness_report)
    fairness_df.to_csv(out_dir / "fairness_slice_table.csv", index=False)
    write_fairness_report_json(fairness_report, out_dir / "fairness_slice_report.json")

    print("[6/6] Writing consolidated Markdown summary ...")
    summary_md = _build_markdown_summary(
        audit=audit,
        cv_table=cv_table,
        holdout_table=holdout_table,
        global_shap_df=global_shap_df,
        drivers_df=drivers_df,
        fairness_report=fairness_report,
        fairness_df=fairness_df,
        threshold_source=threshold_source,
        shap_sample_size=len(shap_df),
        output_dir=out_dir,
    )
    summary_path = out_dir / "cs_summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")

    print("\n" + summary_md)


if __name__ == "__main__":
    main()
