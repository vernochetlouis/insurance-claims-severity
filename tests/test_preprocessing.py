"""Tests for preprocessing utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from claims_severity.preprocessing import (
    CategoricalEncoders,
    add_log_target,
    build_processed_datasets,
    detect_columns,
    feature_list,
    fit_categorical_encoders,
    split_train_valid,
    validate_schema,
)


def test_detect_columns(synthetic_train_df: pd.DataFrame) -> None:
    cat_cols, cont_cols = detect_columns(synthetic_train_df)
    assert cat_cols == ["cat1", "cat2"]
    assert cont_cols == ["cont1", "cont2", "cont3"]


def test_validate_schema_train(synthetic_train_df: pd.DataFrame) -> None:
    validate_schema(synthetic_train_df, target_required=True)


def test_validate_schema_test_missing_target(synthetic_test_df: pd.DataFrame) -> None:
    validate_schema(synthetic_test_df, target_required=False)
    with pytest.raises(ValueError, match="loss"):
        validate_schema(synthetic_test_df, target_required=True)


def test_validate_schema_missing_id(synthetic_train_df: pd.DataFrame) -> None:
    df = synthetic_train_df.drop(columns=["id"])
    with pytest.raises(ValueError, match="ID column"):
        validate_schema(df, target_required=True)


def test_add_log_target(synthetic_train_df: pd.DataFrame) -> None:
    out = add_log_target(synthetic_train_df)
    assert "log_loss" in out.columns
    np.testing.assert_allclose(out["log_loss"], np.log1p(out["loss"]))


def test_split_train_valid(synthetic_train_df: pd.DataFrame) -> None:
    train, valid = split_train_valid(synthetic_train_df, test_size=0.25, random_state=1)
    assert len(train) + len(valid) == len(synthetic_train_df)
    assert len(valid) == int(round(0.25 * len(synthetic_train_df)))


def test_fit_categorical_encoders_known_levels(synthetic_train_df: pd.DataFrame) -> None:
    cat_cols, _ = detect_columns(synthetic_train_df)
    encoders = fit_categorical_encoders(synthetic_train_df, cat_cols)
    assert isinstance(encoders, CategoricalEncoders)
    for col in cat_cols:
        unique_levels = set(synthetic_train_df[col].astype(str).unique())
        assert set(encoders.ordinal[col].keys()) == unique_levels
        assert pytest.approx(sum(encoders.frequency[col].values()), rel=1e-6) == 1.0


def test_encoder_handles_unknown_categories(synthetic_train_df: pd.DataFrame) -> None:
    cat_cols, _ = detect_columns(synthetic_train_df)
    encoders = fit_categorical_encoders(synthetic_train_df, cat_cols)
    df = synthetic_train_df.copy()
    df.loc[df.index[0], "cat1"] = "Z_UNSEEN"  # value not in training set
    encoded = encoders.transform(df, cat_cols)
    assert encoded.loc[0, "cat1_freq"] == 0.0
    assert encoded.loc[0, "cat1_ord"] == -1


def test_build_processed_pipeline(
    synthetic_train_df: pd.DataFrame, synthetic_test_df: pd.DataFrame
) -> None:
    train_proc, valid_proc, test_proc, encoders, cat_cols = build_processed_datasets(
        synthetic_train_df, synthetic_test_df
    )
    # No leakage: encoders fitted only on train slice
    for col in cat_cols:
        assert set(encoders.ordinal[col]).issubset(set(synthetic_train_df[col].astype(str).unique()))
    features = feature_list(train_proc)
    assert "loss" not in features
    assert "log_loss" not in features
    assert all(f in train_proc.columns for f in features)
    assert all(f in valid_proc.columns for f in features)
    assert all(f in test_proc.columns for f in features)
