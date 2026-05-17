"""Tests for evaluation metrics, scoring helpers and portfolio segmentation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from claims_severity.evaluate import (
    GlobalMetrics,
    compute_global_metrics,
    per_decile_errors,
    segment_errors,
)
from claims_severity.feature_engineering import apply_engineering
from claims_severity.preprocessing import build_processed_datasets, detect_columns
from claims_severity.scoring import segment_portfolio


def test_compute_global_metrics_perfect_prediction() -> None:
    y_true = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    metrics = compute_global_metrics(y_true, y_true.copy())
    assert isinstance(metrics, GlobalMetrics)
    assert metrics.mae == 0.0
    assert metrics.rmse == 0.0
    assert metrics.rmsle == 0.0
    assert metrics.mape == 0.0


def test_compute_global_metrics_consistent_with_definitions() -> None:
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 18.0, 33.0, 38.0])
    metrics = compute_global_metrics(y_true, y_pred)
    expected_mae = np.mean(np.abs(y_true - y_pred))
    expected_rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    assert metrics.mae == expected_mae
    assert metrics.rmse == expected_rmse


def test_per_decile_errors_returns_table() -> None:
    rng = np.random.default_rng(0)
    y_true = rng.uniform(10, 10_000, size=500)
    y_pred = y_true + rng.normal(0, 200, size=500)
    df = per_decile_errors(y_true, y_pred, n_bins=10)
    assert {"decile", "n", "mean_true", "mean_pred", "mae", "rmse", "bias"}.issubset(df.columns)
    assert df["n"].sum() == 500


def test_segment_errors_returns_three_segments() -> None:
    y_true = np.array([100, 500, 1500, 3000, 4000, 6000, 8000])
    y_pred = y_true.copy()
    df = segment_errors(y_true, y_pred)
    assert set(df["segment"].astype(str)) <= {"small", "medium", "large"}
    assert (df["mae"] == 0).all()


def test_segment_portfolio_shares_sum_to_one() -> None:
    predictions = np.linspace(100, 10_000, num=1_000)
    segmentation = segment_portfolio(predictions, observed=predictions * 1.1, n_segments=5)
    assert np.isclose(segmentation["exposure_share"].sum(), 1.0)
    assert np.isclose(segmentation["cost_share"].sum(), 1.0)
    assert np.isclose(segmentation["observed_share"].sum(), 1.0)


def test_apply_engineering_matches_training_features(
    synthetic_train_df: pd.DataFrame, synthetic_test_df: pd.DataFrame
) -> None:
    """The raw-scoring engineering pass must produce the same columns as training."""
    from claims_severity.feature_engineering import engineer

    train_proc, valid_proc, test_proc, _, _ = build_processed_datasets(
        synthetic_train_df, synthetic_test_df
    )
    train_fe, _, _, _features, pairs = engineer(train_proc, valid_proc, test_proc, pair_budget=3)

    # Pretend we receive a new raw claim and re-run encoder + FE on it.
    cat_cols, _ = detect_columns(synthetic_test_df)
    # Re-fetch the fitted encoders by re-running build_processed_datasets on the same data.
    _, _, _, encoders, _ = build_processed_datasets(synthetic_train_df, synthetic_test_df)
    raw_claim = synthetic_test_df.head(3).copy()
    encoded = encoders.transform(raw_claim, cat_cols)
    engineered = apply_engineering(encoded, pairs)

    # All feature columns must be present.
    missing = [c for c in train_fe.columns if c.startswith("fe_") and c not in engineered.columns]
    assert not missing, f"Missing engineered cols in inference path: {missing}"
