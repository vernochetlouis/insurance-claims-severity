# Data Dictionary

The Allstate Claims Severity dataset is intentionally anonymised: only
column names follow a structure and no business semantics are released.

## Identifiers
| Column | Type | Description |
|--------|------|-------------|
| `id`   | int  | Unique claim identifier. Not used as a feature. |

## Target
| Column | Type  | Description |
|--------|-------|-------------|
| `loss` | float | Observed monetary cost of the claim. Present only in `train.csv`. |

## Categorical block
| Column        | Type | Description |
|---------------|------|-------------|
| `cat1`–`catN` | str  | Anonymised categorical attributes of the claim or the insured. Cardinality varies from 2 to ~300 in the real Allstate dataset. |

## Continuous block
| Column          | Type   | Description |
|-----------------|--------|-------------|
| `cont1`–`contM` | float  | Anonymised continuous variables, typically already scaled into [0, 1]. |

## Derived columns (added by `claims_severity/preprocessing.py` / `claims_severity/feature_engineering.py`)

| Column                    | Type    | Description |
|---------------------------|---------|-------------|
| `log_loss`                | float   | `log1p(loss)` — used as the optimisation target by most models. |
| `<cat>_freq`              | float32 | Frequency encoding of a categorical column, fitted on the training fold. |
| `<cat>_ord`               | int32   | Ordinal encoding (integer code) of a categorical column. `-1` is reserved for unseen levels. |
| `fe_cont_sum`             | float32 | Row-wise sum of all continuous variables. |
| `fe_cont_mean`            | float32 | Row-wise mean of all continuous variables. |
| `fe_cont_std`             | float32 | Row-wise standard deviation. |
| `fe_cont_max` / `_min`    | float32 | Row-wise max / min. |
| `fe_cont_range`           | float32 | `max - min` over the continuous block. |
| `fe_prod_<a>_<b>`         | float32 | Pairwise product between two top-variance continuous columns. |
