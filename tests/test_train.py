"""Tests for the training layer and the raw-scoring helper."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from claims_severity.feature_engineering import engineer
from claims_severity.preprocessing import build_processed_datasets
from claims_severity.train import ModelSpec, _build_baseline_median, _build_linear_log, persist_bundle, train_single_model


@pytest.fixture
def fitted_artifacts(
    synthetic_train_df: pd.DataFrame, synthetic_test_df: pd.DataFrame, tmp_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], Path]:
    train_proc, valid_proc, test_proc, _, _ = build_processed_datasets(
        synthetic_train_df, synthetic_test_df
    )
    train_fe, valid_fe, test_fe, features, pairs = engineer(
        train_proc, valid_proc, test_proc, pair_budget=3
    )
    return train_fe, valid_fe, test_fe, features, tmp_path


def test_train_single_model_baseline(
    fitted_artifacts: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], Path],
) -> None:
    train_fe, _, _, features, _ = fitted_artifacts
    spec = ModelSpec("baseline_median", _build_baseline_median, target_space="raw")
    bundle = train_single_model(spec, train_fe, features)
    assert set(bundle.keys()) >= {"model", "target_space", "features", "trained_at", "spec_name"}
    assert bundle["target_space"] == "raw"
    assert bundle["features"] == features
    preds = bundle["model"].predict(train_fe[features].values)
    expected_median = float(np.median(train_fe["loss"]))
    np.testing.assert_allclose(preds[0], expected_median)


def test_train_single_model_linear_log(
    fitted_artifacts: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], Path],
) -> None:
    train_fe, _, _, features, _ = fitted_artifacts
    spec = ModelSpec("linear_log", _build_linear_log, target_space="log")
    bundle = train_single_model(spec, train_fe, features)
    raw_pred_log = bundle["model"].predict(train_fe[features].values[:5])
    # Targets are log1p(loss) — predictions are in the same space.
    assert raw_pred_log.shape == (5,)


def test_persist_bundle_roundtrip(
    fitted_artifacts: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], Path],
) -> None:
    train_fe, _, _, features, tmp_path = fitted_artifacts
    spec = ModelSpec("baseline_median", _build_baseline_median, target_space="raw")
    bundle = train_single_model(spec, train_fe, features)
    path = persist_bundle("baseline_median", bundle, out_dir=tmp_path)
    assert path.exists()
    reloaded = joblib.load(path)
    assert reloaded["spec_name"] == "baseline_median"
    assert reloaded["features"] == features
