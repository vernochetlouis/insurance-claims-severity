# Project 02 — Insurance Claims Severity · Run instructions

## 1. Prerequisites

- Python 3.11
- Unified portfolio env `ds_finance_portfolio_env` (see
  `docs/environment_setup.md`).

## 2. Get the dataset

Place the following files in `data/raw/`:

- `train.csv`
- `test.csv`
- `sample_submission.csv`

The real dataset is the
[Allstate Claims Severity](https://www.kaggle.com/c/allstate-claims-severity)
Kaggle competition. If the CSVs are not present, the pipeline falls
back to a synthetic generator (`claims_severity.data_loading`) so the
end-to-end run still works — see `data/raw/SYNTHETIC_DATA.txt`.

## 3. Run the master notebook

```bash
cd projects/02_insurance_claims
jupyter lab notebook.ipynb
```

`notebook.ipynb` is the entry point. Run top to bottom.

## 4. Regenerate all artefacts (optional)

```bash
# from projects/02_insurance_claims/
python -m claims_severity.feature_engineering
python -m claims_severity.train
python -m claims_severity.evaluate
python -m claims_severity.explain
```

## 5. Folder map

| Path | Content |
|---|---|
| `data/raw/` | Source CSVs (not versioned) |
| `data/processed/` | parquet splits + encoders (not versioned) |
| `claims_severity/` | importable Python pipeline |
| `notebooks/` | detailed step-by-step notebooks |
| `models/` | trained `*.joblib` bundles (not versioned) |
| `reports/` | metrics, champion spec, segmentation, SHAP figures |
| `outputs/` | additional exports (not versioned by default) |
| `app/` | optional Streamlit prototype |

## 6. Troubleshooting

- **CatBoost too slow on first run** — initial JIT compile is expected;
  subsequent runs are fast.
- **Missing `train.csv`** — see step 2.
- **Kernel not found** — register the env:
  `python -m ipykernel install --user --name ds_finance_portfolio_env`.

## 7. What NOT to do

- Do **not** use `QPE_QC_env`.
- Do **not** commit anything from `data/raw/`, `data/processed/` or
  `models/`.
- Do **not** hardcode absolute paths.
