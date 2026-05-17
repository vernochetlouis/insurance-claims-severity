"""Tests for the feature engineering layer."""

from __future__ import annotations

import pandas as pd

from claims_severity.feature_engineering import (
    AGG_MAX,
    AGG_MEAN,
    AGG_MIN,
    AGG_RANGE,
    AGG_STD,
    AGG_SUM,
    PRODUCT_PREFIX,
    add_aggregate_features,
    add_pairwise_products,
    engineer,
)
from claims_severity.preprocessing import build_processed_datasets


def test_add_aggregate_features_creates_columns(synthetic_train_df: pd.DataFrame) -> None:
    out = add_aggregate_features(synthetic_train_df, ["cont1", "cont2", "cont3"])
    for col in [AGG_SUM, AGG_MEAN, AGG_STD, AGG_MAX, AGG_MIN, AGG_RANGE]:
        assert col in out.columns
    assert (out[AGG_RANGE] >= 0).all()


def test_add_pairwise_products(synthetic_train_df: pd.DataFrame) -> None:
    pairs = [("cont1", "cont2")]
    out = add_pairwise_products(synthetic_train_df, pairs)
    col = f"{PRODUCT_PREFIX}cont1_cont2"
    assert col in out.columns
    pd.testing.assert_series_equal(
        out[col].astype(float),
        (synthetic_train_df["cont1"] * synthetic_train_df["cont2"]).astype(float),
        check_names=False,
    )


def test_engineer_end_to_end(
    synthetic_train_df: pd.DataFrame, synthetic_test_df: pd.DataFrame
) -> None:
    train_proc, valid_proc, test_proc, _, _ = build_processed_datasets(
        synthetic_train_df, synthetic_test_df
    )
    train_fe, valid_fe, test_fe, features, pairs = engineer(
        train_proc, valid_proc, test_proc, pair_budget=3
    )
    assert AGG_SUM in features
    assert any(f.startswith(PRODUCT_PREFIX) for f in features)
    assert all(f in train_fe.columns for f in features)
    assert all(f in valid_fe.columns for f in features)
    assert all(f in test_fe.columns for f in features)
    assert isinstance(pairs, list)
    if pairs:
        assert isinstance(pairs[0], tuple) and len(pairs[0]) == 2
