"""Train the family of severity models defined in the project spec.

Models trained:
    - baseline: median predictor
    - linear_log: Ridge regression on log1p(loss)
    - tweedie: TweedieRegressor (power=1.5)
    - gamma_glm: Gamma GLM via TweedieRegressor (power=2.0)
    - random_forest: RandomForestRegressor on log1p(loss)
    - xgboost: XGBRegressor on log1p(loss)
    - lightgbm: LGBMRegressor on log1p(loss)
    - catboost: CatBoostRegressor on log1p(loss) (optional)

Each model is persisted under ``models/<name>_bundle.joblib`` as a dict
containing the fitted estimator and metadata (target space, feature list,
training timestamp).
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, TweedieRegressor

from claims_severity.config import (
    CONFIG,
    LOG_TARGET_COLUMN,
    MODELS_DIR,
    TARGET_COLUMN,
    ensure_directories,
)
from claims_severity.preprocessing import load_processed
from claims_severity.utils import get_logger, seed_everything, timer


LOG = get_logger("train")


@dataclass
class ModelSpec:
    name: str
    builder: Callable[[], Any]
    target_space: str  # 'raw' or 'log'

    def build(self) -> Any:
        return self.builder()


def _build_baseline_median() -> DummyRegressor:
    return DummyRegressor(strategy="median")


def _build_linear_log() -> Ridge:
    return Ridge(alpha=CONFIG.model_params.ridge_alpha, random_state=CONFIG.split.random_state)


def _build_tweedie() -> TweedieRegressor:
    params = CONFIG.model_params
    return TweedieRegressor(
        power=params.tweedie_power,
        alpha=params.tweedie_alpha,
        max_iter=params.tweedie_max_iter,
        link="log",
    )


def _build_gamma_glm() -> TweedieRegressor:
    """Gamma GLM is TweedieRegressor with power=2."""
    params = CONFIG.model_params
    return TweedieRegressor(
        power=2.0,
        alpha=params.glm_gamma_alpha,
        max_iter=params.glm_gamma_max_iter,
        link="log",
    )


def _build_random_forest() -> Any:
    from sklearn.ensemble import RandomForestRegressor

    params = CONFIG.model_params
    return RandomForestRegressor(
        n_estimators=params.rf_n_estimators,
        max_depth=params.rf_max_depth,
        min_samples_leaf=params.rf_min_samples_leaf,
        n_jobs=params.rf_n_jobs,
        random_state=CONFIG.split.random_state,
    )


def _build_xgboost() -> Any:
    from xgboost import XGBRegressor

    params = CONFIG.model_params
    return XGBRegressor(
        n_estimators=params.xgb_n_estimators,
        max_depth=params.xgb_max_depth,
        learning_rate=params.xgb_learning_rate,
        subsample=params.xgb_subsample,
        colsample_bytree=params.xgb_colsample_bytree,
        min_child_weight=params.xgb_min_child_weight,
        n_jobs=params.xgb_n_jobs,
        random_state=CONFIG.split.random_state,
        tree_method="hist",
        objective="reg:squarederror",
        verbosity=0,
    )


def _build_lightgbm() -> Any:
    from lightgbm import LGBMRegressor

    params = CONFIG.model_params
    return LGBMRegressor(
        n_estimators=params.lgbm_n_estimators,
        max_depth=params.lgbm_max_depth,
        num_leaves=params.lgbm_num_leaves,
        learning_rate=params.lgbm_learning_rate,
        subsample=params.lgbm_subsample,
        colsample_bytree=params.lgbm_colsample_bytree,
        n_jobs=params.lgbm_n_jobs,
        random_state=CONFIG.split.random_state,
        verbosity=-1,
    )


def _build_catboost() -> Any:
    from catboost import CatBoostRegressor

    params = CONFIG.model_params
    return CatBoostRegressor(
        iterations=params.catboost_iterations,
        depth=params.catboost_depth,
        learning_rate=params.catboost_learning_rate,
        random_state=CONFIG.split.random_state,
        verbose=False,
        allow_writing_files=False,
    )


def get_model_specs(include_catboost: bool = True) -> list[ModelSpec]:
    specs = [
        ModelSpec("baseline_median", _build_baseline_median, target_space="raw"),
        ModelSpec("linear_log", _build_linear_log, target_space="log"),
        ModelSpec("tweedie", _build_tweedie, target_space="raw"),
        ModelSpec("gamma_glm", _build_gamma_glm, target_space="raw"),
        ModelSpec("random_forest", _build_random_forest, target_space="log"),
        ModelSpec("xgboost", _build_xgboost, target_space="log"),
        ModelSpec("lightgbm", _build_lightgbm, target_space="log"),
    ]
    if include_catboost:
        specs.append(ModelSpec("catboost", _build_catboost, target_space="log"))
    return specs


def _select_target(df: pd.DataFrame, target_space: str) -> np.ndarray:
    if target_space == "log":
        return df[LOG_TARGET_COLUMN].to_numpy()
    return df[TARGET_COLUMN].to_numpy()


def train_single_model(
    spec: ModelSpec, train_df: pd.DataFrame, features: list[str]
) -> dict:
    seed_everything(CONFIG.split.random_state)
    estimator = spec.build()
    X = train_df[features].values
    y = _select_target(train_df, spec.target_space)

    # Tweedie / Gamma GLMs require strictly positive targets in raw space.
    if spec.name in {"tweedie", "gamma_glm"}:
        positive = y > 0
        X = X[positive]
        y = y[positive]

    with timer(f"fit:{spec.name}", LOG):
        estimator.fit(X, y)

    return {
        "model": estimator,
        "target_space": spec.target_space,
        "features": features,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "spec_name": spec.name,
    }


def persist_bundle(name: str, bundle: dict, out_dir: Path = MODELS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}_bundle.joblib"
    joblib.dump(bundle, path)
    return path


CRITICAL_MODELS = {
    "linear_log",
    "tweedie",
    "gamma_glm",
    "random_forest",
    "xgboost",
    "lightgbm",
}


def train_all(
    include_catboost: bool = True, models_subset: list[str] | None = None
) -> tuple[dict[str, Path], dict[str, str]]:
    """Train every model. Return (artefacts, failures)."""
    ensure_directories()
    train_df, _, _, features = load_processed()
    if not features:
        raise RuntimeError("Feature list is empty — run preprocessing/feature_engineering first.")

    specs = get_model_specs(include_catboost=include_catboost)
    if models_subset is not None:
        wanted = set(models_subset)
        specs = [s for s in specs if s.name in wanted]

    artefacts: dict[str, Path] = {}
    failures: dict[str, str] = {}
    for spec in specs:
        try:
            bundle = train_single_model(spec, train_df, features)
            path = persist_bundle(spec.name, bundle)
            artefacts[spec.name] = path
            LOG.info("Trained %s → %s", spec.name, path)
        except Exception as exc:  # noqa: BLE001 - we want to report individual failures
            LOG.error("Failed to train %s: %s", spec.name, exc)
            failures[spec.name] = repr(exc)
    return artefacts, failures


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Train severity models")
    parser.add_argument(
        "--no-catboost", action="store_true", help="Skip CatBoost (faster training)"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Only train the listed models (by name).",
    )
    args = parser.parse_args()

    artefacts, failures = train_all(
        include_catboost=not args.no_catboost, models_subset=args.models
    )
    print("Trained models:")
    for name, path in artefacts.items():
        print(f"  {name}: {path}")
    if failures:
        print("Failures:")
        for name, message in failures.items():
            print(f"  {name}: {message}")
        critical_failed = sorted(set(failures).intersection(CRITICAL_MODELS))
        if critical_failed:
            LOG.error("Critical models failed: %s", critical_failed)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
