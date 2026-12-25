from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features_woe import WoEEncoder
from src.validation import (
    SchemaValidationError,
    SqlSafetyError,
    assert_safe_parameterized_query,
    reject_non_finite,
    validate_bounds,
    validate_required_columns,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "serious_dlq_in_2yrs": [0, 0, 1, 0, 1, 0],
            "age": [24, 35, 42, 55, 63, 29],
            "monthly_income": [2500.0, 4800.0, np.nan, 9200.0, 3100.0, 12000.0],
            "num_90_days_late": [0, 0, 2, 0, 98, 0],
        }
    )


def test_required_columns_and_bounds_pass() -> None:
    df = _sample_df()
    validate_required_columns(df, ["age", "monthly_income", "num_90_days_late"])
    reject_non_finite(df, ["age", "monthly_income"], allow_null=True)
    validate_bounds(df, allow_null=True, ignore_sentinel_delinquency=True)


def test_reject_nan_when_disallowed() -> None:
    df = _sample_df()
    with pytest.raises(SchemaValidationError, match="Null/NaN"):
        reject_non_finite(df, ["monthly_income"], allow_null=False)


def test_reject_inf_in_finiteness_and_bounds() -> None:
    df = _sample_df()
    df.loc[0, "monthly_income"] = np.inf
    with pytest.raises(SchemaValidationError, match="Inf"):
        reject_non_finite(df, ["monthly_income"], allow_null=True)
    with pytest.raises(SchemaValidationError, match="bounds"):
        validate_bounds(df, allow_null=True)


def test_bounds_reject_out_of_range_age() -> None:
    df = _sample_df()
    df.loc[1, "age"] = 15
    with pytest.raises(SchemaValidationError, match="min bound"):
        validate_bounds(df, allow_null=True)


def test_woe_encoder_fit_transform_and_iv() -> None:
    df = pd.DataFrame(
        {
            "age": [22, 24, 26, 28, 52, 55, 58, 62, 65, 70],
            "monthly_income": [2000, 2200, 2500, 2800, 9000, 10000, 11000, 12000, np.nan, 15000],
        }
    )
    target = pd.Series([1, 1, 1, 0, 0, 0, 0, 0, 1, 0])

    encoder = WoEEncoder(features=["age", "monthly_income"], n_bins=3)
    encoder.fit(df, target)
    transformed = encoder.transform(df)

    assert list(transformed.columns) == ["age_woe", "monthly_income_woe"]
    assert np.isfinite(transformed.to_numpy()).all()

    summary = encoder.iv_summary()
    assert set(summary["feature"]) == {"age", "monthly_income"}
    assert (summary["iv"] >= 0.0).all()


def test_sql_safety_guard_allows_parameterized_select() -> None:
    assert_safe_parameterized_query(
        "SELECT COUNT(*) FROM stg_cs_training WHERE age >= %s AND serious_dlq_in_2yrs = %s",
        (25, 1),
    )


@pytest.mark.parametrize(
    ("sql", "params"),
    [
        ("SELECT * FROM stg_cs_training; DROP TABLE stg_cs_training", (1,)),
        ("DELETE FROM stg_cs_training WHERE id = %s", (1,)),
        ("SELECT * FROM stg_cs_training WHERE age = %s -- comment", (30,)),
        ("SELECT * FROM stg_cs_training WHERE age = %s", (30, 40)),
    ],
)
def test_sql_safety_guard_blocks_unsafe_queries(sql: str, params: tuple[object, ...]) -> None:
    with pytest.raises(SqlSafetyError):
        assert_safe_parameterized_query(sql, params)