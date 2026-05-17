"""Scoring and portfolio segmentation utilities.

Scoring API:
    - ``score_dataframe`` applies a saved model bundle to any compatible
      dataframe and returns predicted losses on the raw cost scale.

Segmentation API:
    - ``segment_portfolio`` produces a portfolio-level breakdown of the
      predicted severity by quintile, computing exposure, average cost and
      cumulative concentration — the core deliverable for actuarial /
      indemnification teams.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from claims_severity.config import (
    CONFIG,
    ENCODER_PATH,
    FIGURES_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    TARGET_COLUMN,
    ensure_directories,
)
from claims_severity.evaluate import predict_with_bundle
from claims_severity.feature_engineering import apply_engineering, load_fe_pairs
from claims_severity.preprocessing import CategoricalEncoders, detect_columns, load_processed
from claims_severity.utils import get_logger


LOG = get_logger("scoring")

SEGMENTATION_CSV = REPORTS_DIR / "portfolio_segmentation.csv"
SEGMENTATION_FIG = FIGURES_DIR / "portfolio_segmentation.png"


def load_bundle(model_name: str) -> dict:
    path = MODELS_DIR / f"{model_name}_bundle.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model bundle not found: {path}")
    return joblib.load(path)


def score_dataframe(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    """Score a dataframe that already contains the engineered features."""
    features: list[str] = bundle["features"]
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(
            f"Missing features in input dataframe: {missing[:5]}{'...' if len(missing) > 5 else ''}"
        )
    return predict_with_bundle(bundle, df[features].values)


def load_inference_artifacts() -> tuple[CategoricalEncoders, list[tuple[str, str]]]:
    """Load encoders + pairwise feature pairs needed for raw-feature scoring."""
    if not ENCODER_PATH.exists():
        raise FileNotFoundError(
            "Encoder artefact missing — run `python -m claims_severity.preprocessing` first."
        )
    encoders = joblib.load(ENCODER_PATH)
    pairs = load_fe_pairs()
    return encoders, pairs


def score_raw_dataframe(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    """Score a dataframe of *raw* claims (only ``cat*`` / ``cont*`` columns).

    Applies the persisted encoders + feature engineering before calling
    the model. This is the helper used by the Streamlit app and by any
    downstream system that has not yet pre-computed features.
    """
    encoders, pairs = load_inference_artifacts()
    cat_cols, _ = detect_columns(df)
    encoded = encoders.transform(df, cat_cols)
    engineered = apply_engineering(encoded, pairs)
    return score_dataframe(engineered, bundle)


def segment_portfolio(
    predictions: np.ndarray,
    observed: Optional[np.ndarray] = None,
    n_segments: int = 5,
) -> pd.DataFrame:
    """Bucket predictions into quintiles and summarise each bucket."""
    df = pd.DataFrame({"prediction": predictions})
    if observed is not None:
        df["observed"] = observed
    df["segment"] = pd.qcut(
        df["prediction"], q=n_segments, labels=[f"Q{i+1}" for i in range(n_segments)], duplicates="drop"
    )

    agg_kwargs = {
        "exposure": ("prediction", "size"),
        "mean_pred": ("prediction", "mean"),
        "median_pred": ("prediction", "median"),
        "min_pred": ("prediction", "min"),
        "max_pred": ("prediction", "max"),
        "total_pred": ("prediction", "sum"),
    }
    if observed is not None:
        agg_kwargs.update(
            {
                "mean_observed": ("observed", "mean"),
                "total_observed": ("observed", "sum"),
            }
        )

    grouped = df.groupby("segment", observed=True).agg(**agg_kwargs)
    total_exposure = grouped["exposure"].sum()
    total_pred_cost = grouped["total_pred"].sum()
    grouped["exposure_share"] = grouped["exposure"] / total_exposure
    grouped["cost_share"] = grouped["total_pred"] / total_pred_cost

    if observed is not None:
        total_obs_cost = grouped["total_observed"].sum()
        grouped["observed_share"] = grouped["total_observed"] / total_obs_cost
        grouped["lift_observed_over_avg"] = grouped["mean_observed"] / (total_obs_cost / total_exposure)

    return grouped.reset_index()


def plot_segmentation(segmentation: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    ensure_directories()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(segmentation["segment"].astype(str), segmentation["mean_pred"], color="#316bc4")
    axes[0].set_title("Mean predicted cost by quintile")
    axes[0].set_ylabel("Predicted cost")
    axes[0].set_xlabel("Risk segment")

    axes[1].bar(segmentation["segment"].astype(str), segmentation["cost_share"], color="#d97a3c")
    axes[1].set_title("Share of total predicted cost")
    axes[1].set_ylabel("Cost share")
    axes[1].set_xlabel("Risk segment")
    axes[1].set_ylim(0, max(segmentation["cost_share"].max() * 1.2, 0.6))

    fig.tight_layout()
    fig.savefig(output_path, dpi=CONFIG.figure_dpi)
    plt.close(fig)


def run_segmentation(model_name: str | None = None) -> Path:
    ensure_directories()
    if model_name is None:
        champion_file = REPORTS_DIR / "champion.json"
        if not champion_file.exists():
            raise SystemExit(
                "Champion not selected yet — run `python -m claims_severity.evaluate` and `python -m claims_severity.explain` first."
            )
        model_name = json.loads(champion_file.read_text(encoding="utf-8"))["champion"]

    bundle = load_bundle(model_name)
    _, valid_df, _, _ = load_processed()
    if TARGET_COLUMN not in valid_df.columns:
        raise RuntimeError("Validation dataset is missing observed loss; cannot segment with reality check.")

    predictions = score_dataframe(valid_df, bundle)
    segmentation = segment_portfolio(predictions, observed=valid_df[TARGET_COLUMN].to_numpy())
    segmentation.to_csv(SEGMENTATION_CSV, index=False)
    plot_segmentation(segmentation, SEGMENTATION_FIG)
    LOG.info("Segmentation written to %s", SEGMENTATION_CSV)
    return SEGMENTATION_CSV


def main() -> int:
    parser = argparse.ArgumentParser(description="Score and segment portfolio")
    parser.add_argument("--model", default=None, help="Model name (default: champion)")
    parser.add_argument("--segment", action="store_true", help="Compute and persist segmentation")
    args = parser.parse_args()

    if args.segment:
        out = run_segmentation(args.model)
        print(out)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
