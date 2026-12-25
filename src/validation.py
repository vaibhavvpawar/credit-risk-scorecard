from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

REQUIRED_STAGING_COLUMNS: tuple[str, ...] = (
    "id",
    "serious_dlq_in_2yrs",
    "revolving_util_of_unsecured_lines",
    "age",
    "num_30_59_days_past_due_not_worse",
    "debt_ratio",
    "monthly_income",
    "num_open_credit_lines_and_loans",
    "num_90_days_late",
    "num_real_estate_loans_or_lines",
    "num_60_89_days_past_due_not_worse",
    "num_dependents",
)

DELINQUENCY_CODES: frozenset[int] = frozenset({96, 98})

_FORBIDDEN_SQL_PATTERN = re.compile(
    r";|\b(DROP|TRUNCATE|ALTER|CREATE|INSERT|UPDATE|DELETE|GRANT|REVOKE|INTO\s+OUTFILE|LOAD_FILE)\b|--|/\*",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ColumnBound:
    min_val: float | None = None
    max_val: float | None = None
    integer_only: bool = False


DEFAULT_BOUNDS: dict[str, ColumnBound] = {
    "serious_dlq_in_2yrs": ColumnBound(min_val=0, max_val=1, integer_only=True),
    "age": ColumnBound(min_val=18, max_val=115, integer_only=True),
    "revolving_util_of_unsecured_lines": ColumnBound(min_val=0.0, max_val=50.0),
    "debt_ratio": ColumnBound(min_val=0.0, max_val=1_000_000.0),
    "monthly_income": ColumnBound(min_val=0.0, max_val=10_000_000.0),
    "num_open_credit_lines_and_loans": ColumnBound(min_val=0, max_val=200, integer_only=True),
    "num_real_estate_loans_or_lines": ColumnBound(min_val=0, max_val=100, integer_only=True),
    "num_30_59_days_past_due_not_worse": ColumnBound(min_val=0, max_val=200, integer_only=True),
    "num_60_89_days_past_due_not_worse": ColumnBound(min_val=0, max_val=200, integer_only=True),
    "num_90_days_late": ColumnBound(min_val=0, max_val=200, integer_only=True),
    "num_dependents": ColumnBound(min_val=0, max_val=50, integer_only=True),
}


class SchemaValidationError(ValueError):
    """Raised when dataframe schema, finiteness, or domain bounds fail."""


class SqlSafetyError(ValueError):
    """Raised when a SQL query or parameter binding violates safety rules."""


def validate_required_columns(df: pd.DataFrame, required: Sequence[str]) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise SchemaValidationError(f"Missing required columns: {missing}")


def reject_non_finite(
    df: pd.DataFrame,
    columns: Iterable[str],
    *,
    allow_null: bool = False,
) -> None:
    for col in columns:
        if col not in df.columns:
            raise SchemaValidationError(f"Column '{col}' missing during finiteness check.")
        series = df[col]
        numeric = pd.to_numeric(series, errors="coerce")
        arr = numeric.to_numpy(dtype=float)

        if np.isinf(arr).any():
            raise SchemaValidationError(f"Non-finite (Inf/-Inf) values detected in '{col}'.")

        null_mask = series.isna().to_numpy() | np.isnan(arr)
        if null_mask.any() and not allow_null:
            raise SchemaValidationError(f"Null/NaN values detected in '{col}' where disallowed.")


def validate_bounds(
    df: pd.DataFrame,
    bounds: dict[str, ColumnBound] | None = None,
    *,
    allow_null: bool = True,
    ignore_sentinel_delinquency: bool = False,
) -> None:
    active_bounds = DEFAULT_BOUNDS if bounds is None else bounds
    delinquency_cols = {
        "num_30_59_days_past_due_not_worse",
        "num_60_89_days_past_due_not_worse",
        "num_90_days_late",
    }

    for col, bound in active_bounds.items():
        if col not in df.columns:
            continue
        series = df[col]
        numeric = pd.to_numeric(series, errors="coerce")
        arr = numeric.to_numpy(dtype=float)

        if np.isinf(arr).any():
            raise SchemaValidationError(f"Infinite value in '{col}' violates bounds.")

        present_mask = ~np.isnan(arr)
        if not allow_null and (~present_mask).any():
            raise SchemaValidationError(f"Missing values in '{col}' not allowed.")

        if ignore_sentinel_delinquency and col in delinquency_cols:
            sentinel_mask = np.isin(arr, list(DELINQUENCY_CODES))
            present_mask = present_mask & ~sentinel_mask

        vals = arr[present_mask]
        if vals.size == 0:
            continue

        if bound.min_val is not None and (vals < bound.min_val).any():
            raise SchemaValidationError(
                f"Column '{col}' has values below min bound {bound.min_val}."
            )
        if bound.max_val is not None and (vals > bound.max_val).any():
            raise SchemaValidationError(
                f"Column '{col}' has values above max bound {bound.max_val}."
            )
        if bound.integer_only and (~np.isclose(vals, np.round(vals))).any():
            raise SchemaValidationError(f"Column '{col}' must contain integer values.")


def assert_safe_parameterized_query(sql: str, params: Sequence[object] | None = None) -> None:
    """Guard read/query builders against stacked statements, DDL/DML, and literal interpolation."""
    if not isinstance(sql, str) or not sql.strip():
        raise SqlSafetyError("SQL query must be a non-empty string.")

    if _FORBIDDEN_SQL_PATTERN.search(sql):
        raise SqlSafetyError("SQL query contains forbidden tokens, comments, or multiple statements.")

    normalized = sql.lstrip().upper()
    if not (normalized.startswith("SELECT ") or normalized.startswith("WITH ")):
        raise SqlSafetyError("Only SELECT or WITH read queries are permitted by this guard.")

    placeholder_count = sql.count("%s")
    bound_count = 0 if params is None else len(params)
    if placeholder_count != bound_count:
        raise SqlSafetyError(
            f"Placeholder/parameter mismatch: {placeholder_count} '%s' vs {bound_count} params."
        )
