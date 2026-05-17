"""Streamlit demo app for the Insurance Claims Severity model.

Run locally:
    streamlit run app/streamlit_app.py

The app supports two scoring modes:
    1. Single claim — manual form entry of continuous variables and
       categorical encodings.
    2. Bulk scoring — upload a CSV with the schema expected by the
       champion model bundle.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from claims_severity.config import MODELS_DIR, REPORTS_DIR  # noqa: E402
from claims_severity.evaluate import predict_with_bundle  # noqa: E402
from claims_severity.scoring import score_raw_dataframe  # noqa: E402


@st.cache_data(show_spinner=False)
def list_models() -> list[Path]:
    return sorted(MODELS_DIR.glob("*_bundle.joblib"))


@st.cache_resource(show_spinner=False)
def load_bundle(path: Path) -> dict:
    return joblib.load(path)


def _read_segmentation() -> pd.DataFrame | None:
    csv_path = REPORTS_DIR / "portfolio_segmentation.csv"
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path)


def _read_metrics() -> pd.DataFrame | None:
    csv_path = REPORTS_DIR / "metrics_summary.csv"
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path)


def main() -> None:
    st.set_page_config(page_title="Claims Severity Predictor", layout="wide")
    st.title("Insurance Claims Severity Predictor")
    st.write(
        "Local demo of the trained models on the Allstate Claims Severity dataset. "
        "Select a model bundle and either score a single claim manually or upload a batch."
    )

    bundles = list_models()
    if not bundles:
        st.error(
            "No model bundle found in `models/`. Run `python -m claims_severity.train` first."
        )
        st.stop()

    bundle_path = st.sidebar.selectbox(
        "Model bundle", bundles, format_func=lambda p: p.stem.replace("_bundle", "")
    )
    bundle = load_bundle(bundle_path)
    features: list[str] = bundle["features"]
    st.sidebar.caption(f"Target space: {bundle.get('target_space', 'raw')}")
    st.sidebar.caption(f"Trained at: {bundle.get('trained_at', 'unknown')}")
    st.sidebar.caption(f"Number of features: {len(features)}")

    metrics_df = _read_metrics()
    if metrics_df is not None:
        with st.sidebar.expander("Validation metrics"):
            st.dataframe(metrics_df.round(2), hide_index=True)

    tab_single, tab_batch, tab_segment = st.tabs(
        ["Single claim", "Batch scoring (CSV)", "Portfolio segmentation"]
    )

    with tab_single:
        st.subheader("Manual feature entry")
        st.caption("Only numeric encoded features are exposed; defaults are 0.")
        cols_per_row = 3
        values: dict[str, float] = {}
        for i in range(0, len(features), cols_per_row):
            cols = st.columns(cols_per_row)
            for col_widget, feat in zip(cols, features[i : i + cols_per_row]):
                values[feat] = col_widget.number_input(feat, value=0.0, format="%.4f")
        if st.button("Predict", type="primary"):
            X = np.array([[values[f] for f in features]], dtype=float)
            prediction = predict_with_bundle(bundle, X)[0]
            st.success(f"Predicted loss: {prediction:,.2f}")

    with tab_batch:
        st.subheader("Upload a CSV")
        mode = st.radio(
            "Input format",
            options=["Raw claims (cat*/cont* columns)", "Pre-engineered features"],
            horizontal=True,
        )
        st.caption(
            "Raw mode applies the persisted encoders + feature engineering before scoring. "
            "Pre-engineered mode assumes the columns are already produced by "
            "`claims_severity.preprocessing` + `claims_severity.feature_engineering`."
        )
        uploaded = st.file_uploader("CSV / Parquet file", type=["csv", "parquet"])
        if uploaded is not None:
            if uploaded.name.endswith(".parquet"):
                df = pd.read_parquet(io.BytesIO(uploaded.getvalue()))
            else:
                df = pd.read_csv(uploaded)
            try:
                if mode.startswith("Raw"):
                    predictions = score_raw_dataframe(df, bundle)
                else:
                    missing = [f for f in features if f not in df.columns]
                    if missing:
                        st.error(
                            f"Missing required features: {missing[:5]}{'...' if len(missing) > 5 else ''}"
                        )
                        st.stop()
                    predictions = predict_with_bundle(bundle, df[features].values)
            except Exception as exc:  # noqa: BLE001 - user-facing error surface
                st.error(f"Scoring failed: {exc}")
            else:
                out = df.copy()
                out["prediction"] = predictions
                st.dataframe(out.head(50))
                csv = out.to_csv(index=False).encode("utf-8")
                st.download_button("Download predictions", csv, file_name="predictions.csv")

    with tab_segment:
        st.subheader("Portfolio segmentation (validation fold)")
        segmentation = _read_segmentation()
        if segmentation is None:
            st.info(
                "No segmentation available yet. Run `python -m claims_severity.scoring --segment` to generate it."
            )
        else:
            st.dataframe(segmentation.round(2), hide_index=True)


if __name__ == "__main__":
    main()
