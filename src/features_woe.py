from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from src.validation import DELINQUENCY_CODES, reject_non_finite


@dataclass(frozen=True)
class BinStats:
    bin_label: str
    count: int
    goods: int
    bads: int
    dist_good: float
    dist_bad: float
    woe: float
    iv_contribution: float


class WoEEncoder:
    """Deterministic Weight of Evidence (WoE) and Information Value (IV) encoder.

    Fit exclusively on training data (`fit`) before transforming validation/test folds
    (`transform`) to prevent target leakage.
    """

    def __init__(
        self,
        features: Sequence[str],
        *,
        n_bins: int = 10,
        smoothing: float = 0.5,
        sentinel_codes: frozenset[int] = DELINQUENCY_CODES,
    ) -> None:
        if n_bins < 2:
            raise ValueError("n_bins must be >= 2.")
        if smoothing <= 0:
            raise ValueError("smoothing must be > 0.")
        self.features = tuple(features)
        self.n_bins = n_bins
        self.smoothing = smoothing
        self.sentinel_codes = sentinel_codes
        self.edges_: dict[str, np.ndarray] = {}
        self.woe_maps_: dict[str, dict[str, float]] = {}
        self.iv_scores_: dict[str, float] = {}
        self.tables_: dict[str, pd.DataFrame] = {}

    def _assign_bins(self, col: str, series: pd.Series) -> pd.Series:
        edges = self.edges_[col]
        labels = [f"bin_{i}" for i in range(len(edges) - 1)]

        result = pd.Series(index=series.index, dtype="object")
        is_null = series.isna()
        is_sentinel = series.isin(list(self.sentinel_codes))

        result[is_null] = "MISSING"
        result[~is_null & is_sentinel] = "SENTINEL_96_98"

        numeric_mask = ~(is_null | is_sentinel)
        if numeric_mask.any():
            binned = pd.cut(
                pd.to_numeric(series[numeric_mask], errors="raise"),
                bins=list(edges),
                labels=labels,
                include_lowest=True,
                duplicates="drop",
            )
            result[numeric_mask] = binned.astype(str)

        return result

    def fit(self, df: pd.DataFrame, target: pd.Series) -> "WoEEncoder":
        reject_non_finite(df, self.features, allow_null=True)
        y = pd.to_numeric(target, errors="raise")
        if y.isna().any() or not set(np.unique(y)).issubset({0, 1}):
            raise ValueError("target must be non-null binary (0/1).")
        y_int = y.astype(int)

        self.edges_.clear()
        self.woe_maps_.clear()
        self.iv_scores_.clear()
        self.tables_.clear()

        for col in self.features:
            s = pd.to_numeric(df[col], errors="raise")
            valid_numeric = s[~s.isna() & ~s.isin(list(self.sentinel_codes))]

            if valid_numeric.nunique() <= 1:
                low = float(valid_numeric.min()) if not valid_numeric.empty else 0.0
                edges = np.array([low - 1.0, low + 1.0], dtype=float)
            else:
                quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
                edges = np.unique(np.quantile(valid_numeric.to_numpy(dtype=float), quantiles))
                if edges.size < 2:
                    edges = np.array([edges[0] - 1.0, edges[0] + 1.0], dtype=float)
                edges[0] = -np.inf
                edges[-1] = np.inf

            self.edges_[col] = edges
            bins = self._assign_bins(col, s)

            grouped = pd.DataFrame({"bin": bins, "y": y_int}).groupby("bin", observed=False)
            counts = grouped["y"].count()
            bads = grouped["y"].sum()
            goods = counts - bads

            total_goods = float(goods.sum())
            total_bads = float(bads.sum())
            n_groups = float(len(counts))

            rows: list[BinStats] = []
            woe_map: dict[str, float] = {}

            for bin_label in counts.index:
                g = float(goods.loc[bin_label])
                b = float(bads.loc[bin_label])
                dist_g = (g + self.smoothing) / (total_goods + self.smoothing * n_groups)
                dist_b = (b + self.smoothing) / (total_bads + self.smoothing * n_groups)
                woe = float(np.log(dist_g / dist_b))
                iv_contrib = float((dist_g - dist_b) * woe)
                woe_map[str(bin_label)] = woe
                rows.append(
                    BinStats(
                        bin_label=str(bin_label),
                        count=int(counts.loc[bin_label]),
                        goods=int(g),
                        bads=int(b),
                        dist_good=dist_g,
                        dist_bad=dist_b,
                        woe=woe,
                        iv_contribution=iv_contrib,
                    )
                )

            table = pd.DataFrame([r.__dict__ for r in rows])
            self.tables_[col] = table
            self.woe_maps_[col] = woe_map
            self.iv_scores_[col] = float(table["iv_contribution"].sum())

        return self

    def transform(self, df: pd.DataFrame, *, suffix: str = "_woe") -> pd.DataFrame:
        if not self.woe_maps_:
            raise RuntimeError("WoEEncoder must be fitted before calling transform().")
        reject_non_finite(df, self.features, allow_null=True)

        out = pd.DataFrame(index=df.index)
        for col in self.features:
            bins = self._assign_bins(col, pd.to_numeric(df[col], errors="raise"))
            fallback_woe = self.woe_maps_[col].get("MISSING", 0.0)
            out[f"{col}{suffix}"] = bins.map(self.woe_maps_[col]).fillna(fallback_woe).astype(float)
        return out

    def iv_summary(self) -> pd.DataFrame:
        rows = [
            {"feature": col, "iv": iv}
            for col, iv in sorted(self.iv_scores_.items(), key=lambda x: x[1], reverse=True)
        ]
        return pd.DataFrame(rows)
