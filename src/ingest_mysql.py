from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Any

import mysql.connector
from mysql.connector.abstracts import MySQLConnectionAbstract
from mysql.connector.pooling import PooledMySQLConnection

import pandas as pd
from dotenv import load_dotenv

CSV_TO_DB_COLUMNS = {
    "SeriousDlqin2yrs": "serious_dlq_in_2yrs",
    "RevolvingUtilizationOfUnsecuredLines": "revolving_util_of_unsecured_lines",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "num_30_59_days_past_due_not_worse",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "num_open_credit_lines_and_loans",
    "NumberOfTimes90DaysLate": "num_90_days_late",
    "NumberRealEstateLoansOrLines": "num_real_estate_loans_or_lines",
    "NumberOfTime60-89DaysPastDueNotWorse": "num_60_89_days_past_due_not_worse",
    "NumberOfDependents": "num_dependents",
}

DB_INSERT_COLUMNS = (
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

INSERT_SQL = (
    "INSERT INTO stg_cs_training ("
    + ", ".join(DB_INSERT_COLUMNS)
    + ") VALUES ("
    + ", ".join(["%s"] * len(DB_INSERT_COLUMNS))
    + ")"
)


def _clean_number(value: Any, *, as_int: bool = False) -> int | float | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "" or stripped.lower() in {"na", "nan", "null", "none"}:
            return None
        num = float(stripped)
    else:
        num = float(value)
    if not math.isfinite(num):
        return None
    return int(round(num)) if as_int else num


def _normalize_chunk(df: pd.DataFrame) -> list[tuple[Any, ...]]:
    index_col = df.columns[0]
    rename_map = {index_col: "id", **CSV_TO_DB_COLUMNS}
    renamed = df.rename(columns=rename_map)

    missing = [col for col in DB_INSERT_COLUMNS if col not in renamed.columns]
    if missing:
        raise ValueError(f"Missing expected CSV columns: {missing}")

    int_cols = {
        "id",
        "serious_dlq_in_2yrs",
        "age",
        "num_30_59_days_past_due_not_worse",
        "num_open_credit_lines_and_loans",
        "num_90_days_late",
        "num_real_estate_loans_or_lines",
        "num_60_89_days_past_due_not_worse",
        "num_dependents",
    }

    rows: list[tuple[Any, ...]] = []
    records = renamed[list(DB_INSERT_COLUMNS)].to_dict(orient="records")
    for rec in records:
        row = tuple(
            _clean_number(rec[col], as_int=(col in int_cols))
            for col in DB_INSERT_COLUMNS
        )
        rows.append(row)
    return rows


def get_connection() -> PooledMySQLConnection | MySQLConnectionAbstract:
    load_dotenv()
    return mysql.connector.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        database=os.getenv("MYSQL_DB", "credit_risk"),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        autocommit=False,
    )


def ingest_csv(
    csv_path: Path,
    *,
    chunk_size: int = 10_000,
    truncate: bool = False,
) -> int:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    total_rows = 0
    conn = get_connection()
    try:
        cursor = conn.cursor()
        if truncate:
            cursor.execute("TRUNCATE TABLE stg_cs_training")
            conn.commit()

        reader = pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False)
        for chunk_idx, chunk in enumerate(reader, start=1):
            params = _normalize_chunk(chunk)
            cursor.executemany(INSERT_SQL, params)
            conn.commit()
            total_rows += len(params)
            print(f"Chunk {chunk_idx}: inserted {len(params)} rows (total={total_rows})")

        cursor.close()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return total_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Load cs-training.csv into MySQL 8 staging table.")
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("data/raw/cs-training.csv"),
        help="Path to cs-training.csv",
    )
    parser.add_argument("--chunk-size", type=int, default=10_000, help="Rows per batch commit")
    parser.add_argument("--truncate", action="store_true", help="Truncate stg_cs_training first")
    args = parser.parse_args()

    loaded = ingest_csv(args.csv_path, chunk_size=args.chunk_size, truncate=args.truncate)
    print(f"Done. Total rows loaded: {loaded}")


if __name__ == "__main__":
    main()