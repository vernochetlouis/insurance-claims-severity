# Modelling Choices

## Target transformation
`loss` is heavily right-skewed. Most models therefore optimise on
`log1p(loss)` and the prediction is mapped back with `expm1` before
metrics are computed. Tweedie / Gamma GLMs already model the
distribution directly on raw `loss` and do not need that transform.

## Feature encoding
* **Categoricals** are encoded twice:
  * frequency encoding (numeric, robust for moderate-to-high
    cardinality);
  * ordinal encoding (integer codes for gradient-boosting models).
  Unknown categories at scoring time map to `0` (frequency) and `-1`
  (ordinal).
* **Continuous features** are kept on their original scale because
  tree-based models are scale-invariant. A standard scaler is *not*
  applied at GLM level for simplicity; convergence warnings on the
  GLMs are left visible rather than silenced.

## Feature engineering
* Aggregate statistics over the continuous block (sum, mean, std, max,
  min, range): capture the global "magnitude" of the row.
* Pairwise products between the six highest-variance continuous
  columns: capture interaction effects useful when the underlying
  function has weak additive signal.

These choices are deliberately generic — variable-level domain
knowledge is unavailable because the dataset is anonymised.

## Model family
| Model            | Reason for inclusion |
|------------------|----------------------|
| baseline_median  | Mandatory floor — every model must beat it. |
| linear_log (Ridge) | Smooth linear baseline on `log1p(loss)`. |
| tweedie (1.5)    | Classical actuarial baseline for compound severity. |
| gamma_glm (2.0)  | Classical actuarial baseline — Gamma GLM. |
| random_forest    | Non-linear tree ensemble, no boosting. |
| xgboost          | Reference GBDT on tabular data. |
| lightgbm         | Faster, often competitive boosting. |
| catboost         | Strong default on tabular data, especially with categoricals. |

## Validation strategy
* Single random 80 / 20 split (seed 42) for training vs. validation.
* `test.csv` from the competition has no observed `loss`; it is used
  only to exercise the inference path, not for evaluation.
* K-fold cross-validation is a next step.

## Champion selection
* Lowest validation **RMSE** is the primary criterion because the
  business cost is dominated by large-claim residuals.
* Top-5% RMSE and per-decile error tables are inspected to make sure
  the champion is not flattering one segment at the expense of
  another.
