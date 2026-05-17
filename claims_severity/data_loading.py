"""Data loading and acquisition utilities.

The project targets the Kaggle 'Allstate Claims Severity' competition.
This module handles three scenarios:

1. Files already present in ``data/raw`` — load them.
2. ``kaggle`` CLI configured locally — attempt to download.
3. Neither available — emit clear manual instructions and optionally
   generate a synthetic schema-compatible dataset for pipeline smoke tests.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from claims_severity.config import (
    CONFIG,
    RAW_DIR,
    SAMPLE_SUBMISSION_FILE,
    TARGET_COLUMN,
    TEST_FILE,
    TRAIN_FILE,
    ensure_directories,
)


KAGGLE_COMPETITION: str = "allstate-claims-severity"
KAGGLE_DATA_URL: str = "https://www.kaggle.com/competitions/allstate-claims-severity/data"


MANUAL_DOWNLOAD_INSTRUCTIONS = f"""
================================================================================
Automatic download was not possible. Please download the dataset manually:

  1. Go to: {KAGGLE_DATA_URL}
  2. Accept the competition rules (free Kaggle account required).
  3. Download these files:
        - train.csv
        - test.csv
        - sample_submission.csv
  4. Place them in:
        {RAW_DIR}
  5. Re-run:
        python -m claims_severity.data_loading --check

Optional (Kaggle CLI):
  pip install kaggle
  # Put your kaggle.json in %USERPROFILE%\\.kaggle\\
  kaggle competitions download -c {KAGGLE_COMPETITION} -p "{RAW_DIR}"
  # Then unzip the downloaded archive into data/raw/.
================================================================================
"""


def _kaggle_cli_available() -> bool:
    return shutil.which("kaggle") is not None


def try_download_with_kaggle_cli() -> bool:
    """Best-effort download using the Kaggle CLI. Returns True on success."""
    if not _kaggle_cli_available():
        return False
    ensure_directories()
    try:
        subprocess.run(
            [
                "kaggle",
                "competitions",
                "download",
                "-c",
                KAGGLE_COMPETITION,
                "-p",
                str(RAW_DIR),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False

    for archive in RAW_DIR.glob("*.zip"):
        try:
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(RAW_DIR)
            archive.unlink()
        except zipfile.BadZipFile:
            continue
    return raw_files_present()


def raw_files_present() -> bool:
    return TRAIN_FILE.exists() and TEST_FILE.exists()


def load_raw_train() -> pd.DataFrame:
    """Load the raw training CSV."""
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Raw training file not found: {TRAIN_FILE}\n{MANUAL_DOWNLOAD_INSTRUCTIONS}"
        )
    return pd.read_csv(TRAIN_FILE)


def load_raw_test() -> pd.DataFrame:
    """Load the raw test CSV."""
    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Raw test file not found: {TEST_FILE}\n{MANUAL_DOWNLOAD_INSTRUCTIONS}"
        )
    return pd.read_csv(TEST_FILE)


def load_raw(sample: bool | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load (train, test) raw dataframes. Optional development sampling."""
    train = load_raw_train()
    test = load_raw_test()
    use_sampling = CONFIG.use_sampling_for_dev if sample is None else sample
    if use_sampling:
        train = train.sample(
            frac=CONFIG.sampling_fraction, random_state=CONFIG.split.random_state
        ).reset_index(drop=True)
    return train, test


SYNTHETIC_MARKER: Path = RAW_DIR / "SYNTHETIC_DATA.txt"


def generate_synthetic_dataset(
    n_train: int = 8_000,
    n_test: int = 2_000,
    n_cat: int = 16,
    n_num: int = 14,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a synthetic dataset that mimics the Allstate schema.

    Useful only for smoke-testing the pipeline locally when the real
    dataset cannot be obtained. Categorical columns are named ``cat1``..``catN``
    and continuous columns ``cont1``..``contM`` to match Allstate's schema.

    Cardinalities mix small (2-6 levels) and higher (10-20 levels) blocks
    so the encoders are exercised on both regimes.
    """
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test

    def _alphabet(size: int) -> np.ndarray:
        # Up to ~50 distinct labels (A..Z, AA..AX).
        base = [chr(ord("A") + i) for i in range(26)]
        extended = base + [b1 + b2 for b1 in base for b2 in base][: max(0, size - 26)]
        return np.array(extended[:size])

    cat_data: dict[str, np.ndarray] = {}
    for j in range(1, n_cat + 1):
        # First two-thirds of columns are low cardinality, last third higher.
        if j <= 2 * n_cat // 3:
            n_levels = int(rng.integers(2, 7))
        else:
            n_levels = int(rng.integers(10, 21))
        levels = _alphabet(n_levels)
        cat_data[f"cat{j}"] = rng.choice(levels, size=n_total)

    cont_data: dict[str, np.ndarray] = {}
    for j in range(1, n_num + 1):
        cont_data[f"cont{j}"] = rng.uniform(0, 1, size=n_total)

    df = pd.DataFrame({**cat_data, **cont_data})

    # Build a loss signal driven by a mix of cont + cat dummies
    signal = (
        2.0 * df["cont1"]
        + 1.5 * df["cont2"]
        - 0.7 * df["cont3"]
        + 0.5 * df["cont4"]
        + 0.4 * df["cont5"] * df["cont1"]
        + (df["cat1"] == "A").astype(float) * 0.8
        - (df["cat2"] == "B").astype(float) * 0.6
        + rng.normal(0, 0.3, size=n_total)
    )
    loss = np.exp(7.0 + signal)
    df.insert(0, "id", np.arange(1, n_total + 1))

    train_df = df.iloc[:n_train].copy()
    train_df[TARGET_COLUMN] = loss[:n_train]
    test_df = df.iloc[n_train:].copy().reset_index(drop=True)
    return train_df.reset_index(drop=True), test_df


def is_synthetic_dataset() -> bool:
    """Return True if the current raw files were produced by the synthetic fallback."""
    return SYNTHETIC_MARKER.exists()


SYNTHETIC_NOTICE = (
    "This folder contains SYNTHETIC data generated by claims_severity.data_loading.\n"
    "Delete this file and the train/test CSVs and rerun the pipeline\n"
    "after placing the real Allstate Kaggle files in data/raw/.\n"
)


def _write_synthetic_files() -> None:
    train_df, test_df = generate_synthetic_dataset()
    train_df.to_csv(TRAIN_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)
    pd.DataFrame(
        {"id": test_df["id"], "loss": np.full(len(test_df), train_df[TARGET_COLUMN].median())}
    ).to_csv(SAMPLE_SUBMISSION_FILE, index=False)
    SYNTHETIC_MARKER.write_text(SYNTHETIC_NOTICE, encoding="utf-8")


def ensure_dataset_available(allow_synthetic: bool = True) -> str:
    """Ensure raw files exist. Returns the path strategy used.

    Strategy order:
        1. Real files already present (no synthetic marker) → ``existing``.
        2. Real files present + synthetic marker → ``synthetic`` (kept).
        3. Kaggle CLI download → ``kaggle_cli``.
        4. Synthetic fallback (only if ``allow_synthetic`` is True) → ``synthetic``.
    """
    ensure_directories()
    if raw_files_present():
        return "synthetic" if is_synthetic_dataset() else "existing"
    if try_download_with_kaggle_cli():
        # Real download: drop any stale marker.
        if SYNTHETIC_MARKER.exists():
            SYNTHETIC_MARKER.unlink()
        return "kaggle_cli"
    if allow_synthetic:
        _write_synthetic_files()
        return "synthetic"
    raise RuntimeError(MANUAL_DOWNLOAD_INSTRUCTIONS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Insurance Claims data acquisition helper")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that raw data is available; print manual instructions otherwise.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force generation of a synthetic dataset (pipeline smoke test).",
    )
    parser.add_argument(
        "--no-synthetic-fallback",
        action="store_true",
        help="Disable the synthetic fallback; fail loudly if the real data is missing.",
    )
    args = parser.parse_args(argv)

    if args.synthetic:
        ensure_directories()
        _write_synthetic_files()
        print(f"Generated synthetic dataset in {RAW_DIR}")
        return 0

    if args.check:
        if raw_files_present():
            print(f"Raw files present in {RAW_DIR}.")
            return 0
        print(MANUAL_DOWNLOAD_INSTRUCTIONS)
        return 1

    strategy = ensure_dataset_available(allow_synthetic=not args.no_synthetic_fallback)
    print(f"Data acquisition strategy used: {strategy}")
    if strategy == "synthetic":
        print(
            "WARNING: synthetic dataset in use. "
            "Please replace it with the real Allstate files before publishing results."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
