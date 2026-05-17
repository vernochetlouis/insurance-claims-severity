"""Feature engineering on top of the preprocessing step.

The Allstate dataset is heavily anonymised — variables are simply named
``catN`` and ``contM``. We therefore focus on *generic* but powerful
transformations that work well for tabular regression:

- continuous-feature interactions (pairwise products of top-variance pairs);
- aggregate statistics over the continuous block (sum, mean, std, max);
- light cardinality grouping for categoricals (already handled via frequency).

The resulting feature list is persisted alongside the processed dataset.
"""

from __future__ import annotations

import json
import sys
from typing import Sequence

import pandas as pd

from claims_severity.config import (
    FE_PAIRS_PATH,
    FEATURE_LIST_PATH,
    PROCESSED_TEST,
    PROCESSED_TRAIN,
    PROCESSED_VALID,
)
from claims_severity.preprocessing import load_processed


CONT_PREFIX = "cont"
PRODUCT_PREFIX = "fe_prod_"
AGG_SUM = "fe_cont_sum"
AGG_MEAN = "fe_cont_mean"
AGG_STD = "fe_cont_std"
AGG_MAX = "fe_cont_max"
AGG_MIN = "fe_cont_min"
AGG_RANGE = "fe_cont_range"


def _cont_columns(df: pd.DataFrame) -> list[str]:
    return sorted(c for c in df.columns if c.startswith(CONT_PREFIX))


def _top_variance_pairs(df: pd.DataFrame, cont_cols: Sequence[str], k: int = 6) -> list[tuple[str, str]]:
    """Pick the k continuous columns with the highest variance and return all pairs among them."""
    if len(cont_cols) < 2:
        return []
    variances = df[list(cont_cols)].var().sort_values(ascending=False)
    top = variances.head(k).index.tolist()
    pairs: list[tuple[str, str]] = []
    for i, a in enumerate(top):
        for b in top[i + 1 :]:
            pairs.append((a, b))
    return pairs


def add_aggregate_features(df: pd.DataFrame, cont_cols: Sequence[str]) -> pd.DataFrame:
    df = df.copy()
    if not cont_cols:
        return df
    block = df[list(cont_cols)]
    df[AGG_SUM] = block.sum(axis=1).astype("float32")
    df[AGG_MEAN] = block.mean(axis=1).astype("float32")
    df[AGG_STD] = block.std(axis=1).astype("float32")
    df[AGG_MAX] = block.max(axis=1).astype("float32")
    df[AGG_MIN] = block.min(axis=1).astype("float32")
    df[AGG_RANGE] = (df[AGG_MAX] - df[AGG_MIN]).astype("float32")
    return df


def add_pairwise_products(df: pd.DataFrame, pairs: Sequence[tuple[str, str]]) -> pd.DataFrame:
    df = df.copy()
    for a, b in pairs:
        df[f"{PRODUCT_PREFIX}{a}_{b}"] = (df[a] * df[b]).astype("float32")
    return df


def engineer(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pair_budget: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[tuple[str, str]]]:
    cont_cols = _cont_columns(train_df)
    pairs = _top_variance_pairs(train_df, cont_cols, k=pair_budget)

    train_out = add_aggregate_features(train_df, cont_cols)
    valid_out = add_aggregate_features(valid_df, cont_cols)
    test_out = add_aggregate_features(test_df, cont_cols)

    train_out = add_pairwise_products(train_out, pairs)
    valid_out = add_pairwise_products(valid_out, pairs)
    test_out = add_pairwise_products(test_out, pairs)

    encoded_cols = [c for c in train_out.columns if c.endswith("_freq") or c.endswith("_ord")]
    aggregate_cols = [c for c in train_out.columns if c.startswith("fe_")]
    feature_columns = sorted(set(cont_cols + encoded_cols + aggregate_cols))
    return train_out, valid_out, test_out, feature_columns, pairs


def apply_engineering(df: pd.DataFrame, pairs: Sequence[tuple[str, str]]) -> pd.DataFrame:
    """Re-apply aggregate features + pairwise products on a single dataframe.

    Used at inference time when a raw claim arrives and must be passed
    through the same feature pipeline as training.
    """
    cont_cols = _cont_columns(df)
    out = add_aggregate_features(df, cont_cols)
    return add_pairwise_products(out, pairs)


def run_feature_engineering() -> dict[str, int]:
    train_df, valid_df, test_df, _ = load_processed()
    train_fe, valid_fe, test_fe, features, pairs = engineer(train_df, valid_df, test_df)
    train_fe.to_parquet(PROCESSED_TRAIN, index=False)
    valid_fe.to_parquet(PROCESSED_VALID, index=False)
    test_fe.to_parquet(PROCESSED_TEST, index=False)
    FEATURE_LIST_PATH.write_text(json.dumps(features, indent=2), encoding="utf-8")
    FE_PAIRS_PATH.write_text(
        json.dumps([list(pair) for pair in pairs], indent=2), encoding="utf-8"
    )
    return {
        "train_rows": len(train_fe),
        "valid_rows": len(valid_fe),
        "test_rows": len(test_fe),
        "n_features": len(features),
    }


def load_fe_pairs() -> list[tuple[str, str]]:
    """Load the pairwise feature pairs persisted alongside the encoders."""
    if not FE_PAIRS_PATH.exists():
        return []
    raw = json.loads(FE_PAIRS_PATH.read_text(encoding="utf-8"))
    return [tuple(pair) for pair in raw]


def main() -> int:
    summary = run_feature_engineering()
    for key, value in summary.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
