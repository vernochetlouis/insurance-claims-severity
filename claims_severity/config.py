"""Paths, hyperparameters and pipeline settings for the severity model."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
INTERIM_DIR: Path = DATA_DIR / "interim"
PROCESSED_DIR: Path = DATA_DIR / "processed"

MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

TRAIN_FILE: Path = RAW_DIR / "train.csv"
TEST_FILE: Path = RAW_DIR / "test.csv"
SAMPLE_SUBMISSION_FILE: Path = RAW_DIR / "sample_submission.csv"

PROCESSED_TRAIN: Path = PROCESSED_DIR / "train_processed.parquet"
PROCESSED_VALID: Path = PROCESSED_DIR / "valid_processed.parquet"
PROCESSED_TEST: Path = PROCESSED_DIR / "test_processed.parquet"
ENCODER_PATH: Path = PROCESSED_DIR / "encoders.joblib"
FE_PAIRS_PATH: Path = PROCESSED_DIR / "fe_pairs.json"
FEATURE_LIST_PATH: Path = PROCESSED_DIR / "feature_list.json"

TARGET_COLUMN: str = "loss"
ID_COLUMN: str = "id"
LOG_TARGET_COLUMN: str = "log_loss"

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
VALID_SIZE: float = 0.20


@dataclass(frozen=True)
class SplitConfig:
    """Train/validation/test split configuration."""

    test_size: float = TEST_SIZE
    valid_size: float = VALID_SIZE
    random_state: int = RANDOM_STATE


@dataclass(frozen=True)
class ModelHyperparameters:
    """Default model hyperparameters tuned for moderate-size training."""

    rf_n_estimators: int = 200
    rf_max_depth: int = 16
    rf_min_samples_leaf: int = 5
    rf_n_jobs: int = -1

    xgb_n_estimators: int = 600
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.05
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8
    xgb_min_child_weight: int = 5
    xgb_n_jobs: int = -1

    lgbm_n_estimators: int = 800
    lgbm_max_depth: int = -1
    lgbm_num_leaves: int = 63
    lgbm_learning_rate: float = 0.05
    lgbm_subsample: float = 0.8
    lgbm_colsample_bytree: float = 0.8
    lgbm_n_jobs: int = -1

    catboost_iterations: int = 800
    catboost_depth: int = 6
    catboost_learning_rate: float = 0.05

    tweedie_power: float = 1.5
    tweedie_alpha: float = 1e-3
    tweedie_max_iter: int = 1000

    glm_gamma_alpha: float = 1e-3
    glm_gamma_max_iter: int = 500

    ridge_alpha: float = 1.0


@dataclass(frozen=True)
class PipelineConfig:
    """Overall pipeline configuration combining all sub-configs."""

    split: SplitConfig = field(default_factory=SplitConfig)
    model_params: ModelHyperparameters = field(default_factory=ModelHyperparameters)
    use_sampling_for_dev: bool = False
    sampling_fraction: float = 0.20
    figure_dpi: int = 110


CONFIG = PipelineConfig()


def ensure_directories() -> None:
    """Create the directory tree if any folder is missing."""
    for path in [
        RAW_DIR,
        INTERIM_DIR,
        PROCESSED_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


__all__ = [
    "CONFIG",
    "DATA_DIR",
    "ENCODER_PATH",
    "FE_PAIRS_PATH",
    "FEATURE_LIST_PATH",
    "FIGURES_DIR",
    "ID_COLUMN",
    "INTERIM_DIR",
    "LOG_TARGET_COLUMN",
    "MODELS_DIR",
    "ModelHyperparameters",
    "PROCESSED_DIR",
    "PROCESSED_TEST",
    "PROCESSED_TRAIN",
    "PROCESSED_VALID",
    "PROJECT_ROOT",
    "PipelineConfig",
    "RANDOM_STATE",
    "RAW_DIR",
    "REPORTS_DIR",
    "SAMPLE_SUBMISSION_FILE",
    "SplitConfig",
    "TARGET_COLUMN",
    "TEST_FILE",
    "TRAIN_FILE",
    "ensure_directories",
]
