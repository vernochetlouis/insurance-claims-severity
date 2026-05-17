# Limitations

## Data
* The Allstate dataset is anonymised. We cannot translate `catN` and
  `contM` into business semantics, which limits the depth of the
  business narrative that can be attached to the SHAP outputs.
* If the real Kaggle files are not present in `data/raw/`, the
  pipeline falls back to a **synthetic** schema-compatible dataset.
  All metrics reported in that mode are for plumbing-validation only.
* The validation strategy is a single random 80/20 split. K-fold CV
  would give a tighter confidence interval on the model ranking.

## Modelling
* No tail-specific loss function is used. A Huber or quantile objective
  could further sharpen large-claim prediction at the cost of bias on
  the bulk of the distribution.
* GLM baselines do not include a scaling step. Their convergence
  warnings are kept visible because silencing them would hide a real
  modelling caveat.
* Hyperparameters are deliberately not aggressively tuned; the
  comparison focuses on GLM vs. boosting rather than on incremental
  boosting-vs-boosting gains.

## Engineering
* The synthetic dataset is not stratified by `cat*` columns; it merely
  preserves schema.
* The Streamlit app exposes encoded numeric features directly. A
  production version would offer the raw form and run the encoders
  in-app — out of scope for a portfolio project.
* Training is single-process. On the full Allstate dataset and a
  CPU-only laptop, CatBoost training takes ~20 minutes; switching to
  GPU is straightforward but not configured by default.

## Reporting
* Markdown reports are static snapshots of the latest run. Re-running
  the pipeline overwrites them. This is intentional: there is no
  versioning layer.
