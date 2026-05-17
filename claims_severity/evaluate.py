"""Evaluation metrics and reporting for severity models.

Beyond MAE/RMSE the business needs a clear view of:
    - error magnitude on log-scaled vs. raw target (RMSLE),
    - error stratified by loss decile,
    - error on the top-5% (extreme) claims.

These insights are produced once per trained model and stored as JSON
files alongside the model artefacts plus aggregated CSV/markdown summaries.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from claims_severity.config import (
    MODELS_DIR,
    REPORTS_DIR,
    TARGET_COLUMN,
    ensure_directories,
)
from claims_severity.preprocessing import load_processed
from claims_severity.utils import get_logger


LOG = get_logger("evaluate")


@dataclass
class GlobalMetrics:
    mae: float
    rmse: float
    rmsle: float
    mape: float
    median_ae: float
    error_top5_pct_mae: float
    error_top5_pct_rmse: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1.0) -> float:
    """Mean Absolute Percentage Error with floor to avoid division by zero."""
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)


def _rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true_clipped = np.clip(y_true, a_min=0.0, a_max=None)
    y_pred_clipped = np.clip(y_pred, a_min=0.0, a_max=None)
    diff = np.log1p(y_true_clipped) - np.log1p(y_pred_clipped)
    return float(np.sqrt(np.mean(diff**2)))


def compute_global_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> GlobalMetrics:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    median_ae = float(np.median(np.abs(y_true - y_pred)))
    mape = _safe_mape(y_true, y_pred)
    rmsle = _rmsle(y_true, y_pred)

    cutoff = np.quantile(y_true, 0.95)
    mask_top = y_true >= cutoff
    if mask_top.any():
        top_mae = float(mean_absolute_error(y_true[mask_top], y_pred[mask_top]))
        top_rmse = float(np.sqrt(mean_squared_error(y_true[mask_top], y_pred[mask_top])))
    else:
        top_mae = float("nan")
        top_rmse = float("nan")

    return GlobalMetrics(
        mae=mae,
        rmse=rmse,
        rmsle=rmsle,
        mape=mape,
        median_ae=median_ae,
        error_top5_pct_mae=top_mae,
        error_top5_pct_rmse=top_rmse,
    )


def per_decile_errors(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Error decomposition by deciles of the observed loss."""
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    df["abs_error"] = np.abs(df["y_true"] - df["y_pred"])
    df["squared_error"] = (df["y_true"] - df["y_pred"]) ** 2
    df["decile"] = pd.qcut(df["y_true"], q=n_bins, labels=False, duplicates="drop") + 1
    grouped = df.groupby("decile").agg(
        n=("y_true", "size"),
        mean_true=("y_true", "mean"),
        mean_pred=("y_pred", "mean"),
        mae=("abs_error", "mean"),
        rmse=("squared_error", lambda s: float(np.sqrt(s.mean()))),
    )
    grouped["bias"] = grouped["mean_pred"] - grouped["mean_true"]
    return grouped.reset_index()


def segment_errors(
    y_true: np.ndarray, y_pred: np.ndarray, thresholds: tuple[float, float] = (2000.0, 5000.0)
) -> pd.DataFrame:
    """Compare error on small / medium / large claims."""
    bins = pd.cut(
        y_true,
        bins=[-np.inf, thresholds[0], thresholds[1], np.inf],
        labels=["small", "medium", "large"],
    )
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "segment": bins})
    df["abs_error"] = np.abs(df["y_true"] - df["y_pred"])
    df["squared_error"] = (df["y_true"] - df["y_pred"]) ** 2
    grouped = df.groupby("segment", observed=True).agg(
        n=("y_true", "size"),
        mean_true=("y_true", "mean"),
        mean_pred=("y_pred", "mean"),
        mae=("abs_error", "mean"),
        rmse=("squared_error", lambda s: float(np.sqrt(s.mean()))),
    )
    return grouped.reset_index()


def predict_with_bundle(bundle: dict, X: np.ndarray) -> np.ndarray:
    """Generate raw-scale predictions from a model bundle, handling target inversion."""
    model = bundle["model"]
    target_space = bundle.get("target_space", "raw")
    raw_pred = model.predict(X)
    if target_space == "log":
        pred = np.expm1(raw_pred)
    else:
        pred = raw_pred
    return np.clip(pred, a_min=0.0, a_max=None)


def evaluate_models(
    valid_df: pd.DataFrame,
    features: list[str],
    target: np.ndarray,
    model_files: dict[str, Path],
) -> tuple[pd.DataFrame, dict[str, dict]]:
    rows: list[dict] = []
    per_model_detail: dict[str, dict] = {}
    X = valid_df[features].values

    for name, path in model_files.items():
        if not path.exists():
            LOG.warning("Missing model artefact: %s", path)
            continue
        bundle = joblib.load(path)
        pred = predict_with_bundle(bundle, X)

        metrics = compute_global_metrics(target, pred)
        row = {"model": name, "target_space": bundle.get("target_space", "raw"), **metrics.to_dict()}
        rows.append(row)

        per_model_detail[name] = {
            "per_decile": per_decile_errors(target, pred).to_dict(orient="records"),
            "per_segment": segment_errors(target, pred).to_dict(orient="records"),
            "global": metrics.to_dict(),
        }

    return pd.DataFrame(rows).sort_values("rmse"), per_model_detail


def write_evaluation_artifacts(
    summary: pd.DataFrame,
    details: dict[str, dict],
    summary_csv: Path,
    details_json: Path,
    markdown_path: Path,
) -> None:
    ensure_directories()
    summary.to_csv(summary_csv, index=False)
    details_json.write_text(json.dumps(details, indent=2, default=float), encoding="utf-8")

    lines = ["# Model Evaluation Summary", "", "## Global metrics (validation fold)", ""]
    lines.append(summary.round(2).to_markdown(index=False))
    lines.append("")
    for model_name, detail in details.items():
        lines.append(f"## {model_name}")
        lines.append("")
        lines.append("### Per-decile error")
        decile_df = pd.DataFrame(detail["per_decile"]).round(2)
        lines.append(decile_df.to_markdown(index=False))
        lines.append("")
        lines.append("### Per-segment error")
        segment_df = pd.DataFrame(detail["per_segment"]).round(2)
        lines.append(segment_df.to_markdown(index=False))
        lines.append("")
    markdown_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ensure_directories()
    _, valid_df, _, features = load_processed()
    if TARGET_COLUMN not in valid_df.columns:
        raise RuntimeError("Validation dataset is missing the loss column.")
    target = valid_df[TARGET_COLUMN].to_numpy()

    model_files = {p.stem.replace("_bundle", ""): p for p in MODELS_DIR.glob("*_bundle.joblib")}
    if not model_files:
        raise RuntimeError("No trained models found. Run `python -m claims_severity.train` first.")

    summary, details = evaluate_models(valid_df, features, target, model_files)

    write_evaluation_artifacts(
        summary=summary,
        details=details,
        summary_csv=REPORTS_DIR / "metrics_summary.csv",
        details_json=REPORTS_DIR / "metrics_details.json",
        markdown_path=REPORTS_DIR / "metrics_summary.md",
    )
    LOG.info("Evaluation complete. Best model by RMSE: %s", summary.iloc[0]["model"])
    print(summary.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
