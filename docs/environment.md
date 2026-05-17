# Environment

This project runs on the unified portfolio environment
`ds_finance_portfolio_env` (Python 3.11). See
`docs/environment_setup.md` at the workspace root for the full setup
(conda or pip+venv).

Quick check:

```bash
python -V                       # should print 3.11.x
python -c "import catboost, xgboost, lightgbm, statsmodels"
```

## Notes

- `QPE_QC_env` is reserved for unrelated work and is not used here.
- `xgboost`, `lightgbm`, `catboost` are all included; CatBoost is the
  champion in the default configuration. Training time is a couple of
  minutes on the synthetic dataset and ~20 minutes on the full
  Allstate dataset on a recent laptop CPU.
- `tabulate` is required by `pandas.DataFrame.to_markdown`, used in
  `claims_severity/evaluate.py`.
- `pyarrow` is required by pandas for the Parquet I/O in
  `data/processed/`.
