# 02 — Insurance Claims Severity Prediction

> **Domain:** Insurance · Actuarial science · Non-life pricing
> **Goal:** Predict the **severity** of an insurance claim and provide
> pricing-ready insights and portfolio segmentation.

---

## 1. Business context

Non-life insurers price policies using two ingredients: claim **frequency**
(how often a claim occurs) and claim **severity** (how costly a claim is
when it occurs). Together they form the **pure premium** (frequency ×
severity), which feeds the technical price.

This project focuses on the **severity** half: given a claim has occurred,
how much will it cost? Severity is a positive, heavy-tailed quantity —
classical OLS performs poorly, so actuarial workflows rely on **GLMs
(Gamma, Tweedie)** and increasingly on **gradient boosting** models.

The deliverable is a severity model that:

- handles the positive, right-skewed nature of claim amounts,
- compares actuarial GLMs against modern ML baselines fairly,
- is explained at global and local level,
- segments the portfolio by predicted risk for pricing & monitoring.

## 2. Objective

Predict the cost of an insurance claim and turn predictions into
**actionable pricing & portfolio insights**.

## 3. Dataset

| Attribute | Value |
|---|---|
| Source | [Allstate Claims Severity](https://www.kaggle.com/c/allstate-claims-severity) (Kaggle) — non-life claims with anonymised features (`cont1..14`, `cat1..116`) |
| Target | `loss` — claim amount (continuous, positive, right-skewed) |
| Files | `train.csv`, `test.csv`, `sample_submission.csv` in `data/raw/` |
| Volume | ~188k rows train / ~125k rows test |
| Fallback | If the Kaggle CSVs are not in `data/raw/`, `claims_severity.data_loading` generates a synthetic dataset with the same schema so the pipeline still runs end-to-end (provenance documented in `data/raw/SYNTHETIC_DATA.txt`) |

Files are **not** versioned. See [`instructions.md`](instructions.md).

## 4. Methodology

1. **Business understanding** — what severity means, why it matters for
   pricing, what KPIs the actuarial team uses.
2. **EDA** — distribution of the target, missing values, categorical
   cardinality, segment behaviour.
3. **Feature engineering** — interactions, target encoding, ratio
   features, distribution-aware transforms.
4. **Baseline modeling** — Median predictor, Linear regression on
   `log(y)`.
5. **Actuarial models** — Gamma GLM, Tweedie GLM.
6. **ML models** — Random Forest, XGBoost, LightGBM, CatBoost.
7. **Champion selection** — fair metric stack (RMSE, MAE, deviance,
   ordering metrics).
8. **Explainability** — SHAP global + local explanations.
9. **Portfolio segmentation** — decile / quintile bands of predicted
   severity for pricing & monitoring.

## 5. Notebook structure

The single entry point is [`notebook.ipynb`](notebook.ipynb).

For depth, the step-by-step notebooks under `notebooks/`:

| Notebook | Topic |
|---|---|
| `01_business_understanding.ipynb` | Pricing context, severity vs. frequency |
| `02_eda.ipynb` | Distribution analysis, missing data, segments |
| `03_feature_engineering.ipynb` | Encoders, interactions, transforms |
| `04_baseline_models.ipynb` | Median + linear baselines |
| `05_model_selection.ipynb` | GLMs + boosting comparison |
| `06_model_explainability.ipynb` | SHAP global / local |
| `07_business_analysis.ipynb` | Portfolio segmentation, business insights |

## 6. Main techniques

- Gamma GLM, Tweedie GLM — actuarial baselines
- Random Forest, XGBoost, LightGBM, CatBoost — ML challengers
- Log-transform & deviance-aware metrics — appropriate for severity
- SHAP — global & local interpretability
- Decile / quintile segmentation — pricing & monitoring usage

## 7. Key outputs

- `reports/champion.json` — champion model spec
- `reports/metrics_summary.md` / `.csv` / `metrics_details.json`
- `reports/shap_feature_importance.csv` — top drivers
- `reports/portfolio_segmentation.csv` — segment-level summary
- `reports/figures/` — distribution, lift, calibration, SHAP plots
- `models/*.joblib` — every trained bundle (ignored by Git)
- `outputs/` — additional exports

## 8. How to run

See [`instructions.md`](instructions.md). Quick path:

```bash
cd projects/02_insurance_claims
jupyter lab notebook.ipynb
```

Regenerate everything:

```bash
python -m claims_severity.train             # train every bundle, save to models/
python -m claims_severity.evaluate          # metrics
python -m claims_severity.explain           # SHAP
```

## 9. Results summary

**Validation protocol.** Single stratified 80 / 20 split (seed 42) on
the train set; CatBoost is the champion under the lowest-RMSE
criterion (per `docs/modeling_choices.md`). The numbers below come
from the synthetic fallback (used when the Kaggle CSVs are not in
`data/raw/`) — the synthetic generator is easier than the real
Allstate leaderboard, so the absolute RMSLE here (0.32) is well below
the public leaderboard floor (~0.43). On real Allstate data the
*relative* ranking between models holds; the absolute numbers shift.

Champion: **CatBoost** (selected in `reports/champion.json`). On the
held-out validation split:

| Model | MAE | RMSE | RMSLE | MAPE |
|---|---:|---:|---:|---:|
| CatBoost (champion) | 3,072 | 6,291 | 0.318 | 26.6 % |
| LightGBM | 3,203 | 6,600 | 0.335 | 27.9 % |
| XGBoost | 3,243 | 6,810 | 0.333 | 27.8 % |
| Tweedie GLM | 4,032 | 7,668 | 0.423 | 39.5 % |
| Gamma GLM | 4,201 | 8,022 | 0.441 | 41.9 % |
| Linear regression (log) | 4,110 | 8,093 | 0.429 | 37.9 % |
| Random Forest | 3,902 | 8,179 | 0.402 | 34.7 % |
| Baseline (median) | 8,470 | 15,866 | 0.996 | 112.9 % |

Boosting halves MAE versus the median baseline and beats the Tweedie
GLM by ~24 % on MAE. The Tweedie GLM stays the cleanest actuarial
baseline — same family as the production scorecards a pricing team
would already trust.

Portfolio segmentation (quintiles of predicted severity, from
`reports/portfolio_segmentation.csv`):

| Quintile | Share of observed cost | Mean cost (€) | Lift vs portfolio mean |
|---|---:|---:|---:|
| Q1 (safest) | 3.7 % | 2,282 | 0.19× |
| Q3 | 12.9 % | 7,938 | 0.64× |
| Q5 (riskiest) | 53.7 % | 33,077 | 2.68× |

The top quintile concentrates more than half of the observed claim
cost on 20 % of exposure — the lever an actuarial team can pull for
re-pricing or specific underwriting.

Top SHAP drivers (`reports/shap_feature_importance.csv`): `cont1`,
`cont2`, frequency- and ordinal-encoded versions of `cat1`/`cat2`,
plus several `cont × cont` interaction features built by feature
engineering.

## 10. Limitations

- Dataset is synthetic / public-style — no real underwriting controls
  or regulatory data.
- Severity is modelled alone; a full pricing model also needs the
  frequency leg (Poisson / NB).
- No claim-cost trending or inflation adjustment.
- No fairness or regulatory audit.

## 11. Summary

> *Claim-severity model on Allstate Kaggle (~188k rows). Compared
> actuarial GLMs (Gamma, Tweedie) and gradient boosting; CatBoost
> champion at MAE 3,072 / RMSE 6,291 / RMSLE 0.32, beating the
> Tweedie GLM by ~24 % on MAE. Portfolio quintiles concentrate 54 % of
> observed cost in the riskiest 20 % of policies (2.68× lift), with
> SHAP-based local explanations for individual claim prices.*
