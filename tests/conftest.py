"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def synthetic_train_df() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    n = 200
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "cat1": rng.choice(["A", "B", "C"], size=n),
            "cat2": rng.choice(["X", "Y"], size=n),
            "cont1": rng.uniform(0, 1, size=n),
            "cont2": rng.uniform(0, 1, size=n),
            "cont3": rng.uniform(0, 1, size=n),
            "loss": np.exp(7 + rng.normal(0, 0.5, size=n)),
        }
    )


@pytest.fixture
def synthetic_test_df(synthetic_train_df: pd.DataFrame) -> pd.DataFrame:
    df = synthetic_train_df.drop(columns=["loss"]).copy()
    df["id"] = df["id"] + 1000
    return df
