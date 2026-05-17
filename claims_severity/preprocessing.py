"""Preprocessing pipeline for the Allstate Claims Severity dataset.

Responsibilities:
- Validate the raw schema (id + cat* + cont* + loss).
- Build a clean train/validation/test split.
- Fit categorical encoders (frequency + ordinal) on the train fold only.
- Apply the encoders to validation and test folds.
- Persist processed datasets and the fitted encoders.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from claims_severity.config import (
    CONFIG,
    ENCODER_PATH,
    FEATURE_LIST_PATH,
    ID_COLUMN,
    LOG_TARGET_COLUMN,
    PROCESSED_TEST,
    PROCESSED_TRAIN,
    PROCESSED_VALID,
    TARGET_COLUMN,
    ensure_directories,
)
from claims_severity.data_loading import ensure_dataset_available, load_raw


CAT_PREFIX: str = "cat"
CONT_PREFIX: str = "cont"


@dataclass
class CategoricalEncoders:
    """Stores fitted encoders for categorical features.

    Two encodings are produced for every categorical column:
        - frequency encoding (numeric, robust for high cardinality)
        - ordinal encoding (integer codes, useful for tree models)
    Unknown categories at scoring time map to 0 (frequency) or -1 (ordinal).
    """

    frequency: dict[str, dict[str, float]]
    ordinal: dict[str, dict[str, int]]

    def transform(self, df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        out = df.copy()
        for col in columns:
            freq_map = self.frequency.get(col, {})
            ord_map = self.ordinal.get(col, {})
            out[f"{col}_freq"] = out[col].map(freq_map).fillna(0.0).astype("float32")
            out[f"{col}_ord"] = out[col].map(ord_map).fillna(-1).astype("int32")
        return out


def detect_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat_cols = sorted(c for c in df.columns if c.startswith(CAT_PREFIX))
    cont_cols = sorted(c for c in df.columns if c.startswith(CONT_PREFIX))
    return cat_cols, cont_cols


def validate_schema(df: pd.DataFrame, target_required: bool) -> None:
    if ID_COLUMN not in df.columns:
        raise ValueError(f"Missing required ID column '{ID_COLUMN}'.")
    cat_cols, cont_cols = detect_columns(df)
    if not cat_cols:
        raise ValueError("No categorical columns detected (expected names starting with 'cat').")
    if not cont_cols:
        raise ValueError("No continuous columns detected (expected names starting with 'cont').")
    if target_required and TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column '{TARGET_COLUMN}' in training data.")


def fit_categorical_encoders(df: pd.DataFrame, columns: list[str]) -> CategoricalEncoders:
    frequency: dict[str, dict[str, float]] = {}
    ordinal: dict[str, dict[str, int]] = {}
    for col in columns:
        counts = df[col].astype(str).value_counts(normalize=True)
        frequency[col] = counts.to_dict()
        unique_values = sorted(df[col].astype(str).unique().tolist())
        ordinal[col] = {value: i for i, value in enumerate(unique_values)}
    return CategoricalEncoders(frequency=frequency, ordinal=ordinal)


def add_log_target(df: pd.DataFrame) -> pd.DataFrame:
    if TARGET_COLUMN in df.columns:
        df = df.copy()
        df[LOG_TARGET_COLUMN] = np.log1p(df[TARGET_COLUMN])
    return df


def split_train_valid(
    df: pd.DataFrame, test_size: float | None = None, random_state: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_size = test_size if test_size is not None else CONFIG.split.valid_size
    random_state = random_state if random_state is not None else CONFIG.split.random_state
    train_df, valid_df = train_test_split(
        df, test_size=test_size, random_state=random_state, shuffle=True
    )
    return train_df.reset_index(drop=True), valid_df.reset_index(drop=True)


def build_processed_datasets(
    train_raw: pd.DataFrame, test_raw: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, CategoricalEncoders, list[str]]:
    validate_schema(train_raw, target_required=True)
    validate_schema(test_raw, target_required=False)

    train_raw = add_log_target(train_raw)

    train_split, valid_split = split_train_valid(train_raw)

    cat_cols, _ = detect_columns(train_raw)
    encoders = fit_categorical_encoders(train_split, cat_cols)

    train_proc = encoders.transform(train_split, cat_cols)
    valid_proc = encoders.transform(valid_split, cat_cols)
    test_proc = encoders.transform(test_raw, cat_cols)

    return train_proc, valid_proc, test_proc, encoders, cat_cols


def feature_list(df: pd.DataFrame) -> list[str]:
    """All numeric features used for modelling.

    Includes the encoded categoricals (``*_freq`` and ``*_ord``) and the
    original ``cont*`` continuous variables.
    """
    cont_cols = [c for c in df.columns if c.startswith(CONT_PREFIX)]
    encoded_cat_cols = [c for c in df.columns if c.endswith("_freq") or c.endswith("_ord")]
    return sorted(set(cont_cols + encoded_cat_cols))


def save_artifacts(
    train_proc: pd.DataFrame,
    valid_proc: pd.DataFrame,
    test_proc: pd.DataFrame,
    encoders: CategoricalEncoders,
    features: list[str],
) -> None:
    ensure_directories()
    train_proc.to_parquet(PROCESSED_TRAIN, index=False)
    valid_proc.to_parquet(PROCESSED_VALID, index=False)
    test_proc.to_parquet(PROCESSED_TEST, index=False)
    joblib.dump(encoders, ENCODER_PATH)
    FEATURE_LIST_PATH.write_text(json.dumps(features, indent=2), encoding="utf-8")


def load_processed() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    if not PROCESSED_TRAIN.exists():
        raise FileNotFoundError(
            "Processed train file not found. Run `python -m claims_severity.preprocessing` first."
        )
    train_df = pd.read_parquet(PROCESSED_TRAIN)
    valid_df = pd.read_parquet(PROCESSED_VALID)
    test_df = pd.read_parquet(PROCESSED_TEST)
    features = json.loads(FEATURE_LIST_PATH.read_text(encoding="utf-8"))
    return train_df, valid_df, test_df, features


def run_preprocessing() -> dict[str, int]:
    ensure_directories()
    ensure_dataset_available(allow_synthetic=True)
    train_raw, test_raw = load_raw()
    train_proc, valid_proc, test_proc, encoders, _ = build_processed_datasets(train_raw, test_raw)
    features = feature_list(train_proc)
    save_artifacts(train_proc, valid_proc, test_proc, encoders, features)
    return {
        "train_rows": len(train_proc),
        "valid_rows": len(valid_proc),
        "test_rows": len(test_proc),
        "n_features": len(features),
    }


def main() -> int:
    summary = run_preprocessing()
    for key, value in summary.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
