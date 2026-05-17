"""Model explainability via SHAP.

Produces three outputs for the champion model:
    - SHAP summary plot (global view of feature importance)
    - SHAP waterfall plots for one small, one medium, one large claim
    - feature importance bar chart based on |mean(shap_value)|

Note on units
-------------
SHAP values are expressed in the **model output space**. For tree-based
models trained on ``log1p(loss)`` (random_forest, xgboost, lightgbm,
catboost), this means SHAP contributions are additive in **log-loss
space**, not in raw loss currency. The relative ranking of features is
still meaningful and is what the global summary plot conveys; the
waterfall plots show *log-loss* additive impacts on the model output.

The champion model is automatically selected from the validation metrics
table (lowest RMSE). The user may override it via CLI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from claims_severity.config import (
    CONFIG,
    FIGURES_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    TARGET_COLUMN,
    ensure_directories,
)


def _relative(path: Path) -> str:
    """Return path as POSIX string relative to the project root when possible."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()
from claims_severity.preprocessing import load_processed
from claims_severity.utils import get_logger


LOG = get_logger("explain")

CHAMPION_FILE = REPORTS_DIR / "champion.json"
SUMMARY_PLOT = FIGURES_DIR / "shap_summary.png"
IMPORTANCE_PLOT = FIGURES_DIR / "shap_feature_importance.png"
WATERFALL_DIR = FIGURES_DIR


def pick_champion_from_metrics(metrics_csv: Path) -> str | None:
    if not metrics_csv.exists():
        return None
    df = pd.read_csv(metrics_csv).sort_values("rmse")
    if df.empty:
        return None
    return str(df.iloc[0]["model"])


def _shap_explainer(model: Any, background: np.ndarray):
    import shap

    if hasattr(model, "get_booster") or model.__class__.__name__.lower().startswith(
        ("xgb", "lgbm", "lightgbm", "catboost", "randomforest")
    ):
        try:
            return shap.TreeExplainer(model)
        except Exception:  # noqa: BLE001 - fallback to model-agnostic
            pass
    return shap.Explainer(model.predict, background)


def _pick_representative_indices(y_true: np.ndarray, n_pick: int = 1) -> dict[str, int]:
    df = pd.DataFrame({"y": y_true})
    df["decile"] = pd.qcut(df["y"], q=10, labels=False, duplicates="drop") + 1

    picks: dict[str, int] = {}
    for label, decile in [("small_claim", 1), ("medium_claim", 5), ("large_claim", 10)]:
        candidates = df[df["decile"] == decile]
        if candidates.empty:
            continue
        idx = candidates.sample(n=min(n_pick, len(candidates)), random_state=0).index[0]
        picks[label] = int(idx)
    return picks


def generate_shap_artifacts(model_name: str, sample_size: int = 2000) -> dict[str, str]:
    import shap

    ensure_directories()
    bundle_path = MODELS_DIR / f"{model_name}_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Champion model bundle missing: {bundle_path}")
    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    features: list[str] = bundle["features"]

    _, valid_df, _, _ = load_processed()
    if TARGET_COLUMN not in valid_df.columns:
        raise RuntimeError("Validation dataset is missing the loss column required for picks.")

    sample_size = min(sample_size, len(valid_df))
    sample = valid_df.sample(n=sample_size, random_state=CONFIG.split.random_state).reset_index(drop=True)
    X = sample[features].values
    y_true = sample[TARGET_COLUMN].to_numpy()

    explainer = _shap_explainer(model, X)
    shap_values = explainer(X)

    # Summary plot
    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(shap_values, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(SUMMARY_PLOT, dpi=CONFIG.figure_dpi)
    plt.close()

    # Feature importance bar (|mean|)
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    fi_df = (
        pd.DataFrame({"feature": features, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .head(20)
    )
    plt.figure(figsize=(8, 6))
    plt.barh(fi_df["feature"][::-1], fi_df["mean_abs_shap"][::-1])
    plt.xlabel("Mean |SHAP value|")
    plt.title(f"Top features — {model_name}")
    plt.tight_layout()
    plt.savefig(IMPORTANCE_PLOT, dpi=CONFIG.figure_dpi)
    plt.close()
    fi_df.to_csv(REPORTS_DIR / "shap_feature_importance.csv", index=False)

    waterfall_paths: dict[str, str] = {}
    picks = _pick_representative_indices(y_true)
    for label, idx in picks.items():
        plt.figure(figsize=(9, 6))
        shap.plots.waterfall(shap_values[idx], show=False, max_display=15)
        plt.tight_layout()
        out_path = WATERFALL_DIR / f"shap_waterfall_{label}.png"
        plt.savefig(out_path, dpi=CONFIG.figure_dpi)
        plt.close()
        waterfall_paths[label] = out_path.as_posix()

    summary = {
        "champion": model_name,
        "summary_plot": _relative(SUMMARY_PLOT),
        "importance_plot": _relative(IMPORTANCE_PLOT),
        "waterfalls": {label: _relative(Path(p)) for label, p in waterfall_paths.items()},
        "top_features": fi_df["feature"].tolist(),
    }
    CHAMPION_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate SHAP explanations")
    parser.add_argument(
        "--model",
        default=None,
        help="Model name to explain. Defaults to the lowest-RMSE model in metrics_summary.csv.",
    )
    parser.add_argument("--sample-size", type=int, default=2000)
    args = parser.parse_args()

    model_name = args.model or pick_champion_from_metrics(REPORTS_DIR / "metrics_summary.csv")
    if model_name is None:
        raise SystemExit("No champion model can be selected. Run `python -m claims_severity.evaluate` first.")

    LOG.info("Generating SHAP outputs for champion: %s", model_name)
    summary = generate_shap_artifacts(model_name, sample_size=args.sample_size)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
