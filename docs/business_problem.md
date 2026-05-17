# Business Problem

## Context
A property & casualty insurer must estimate the cost of every newly
declared claim. The estimate feeds the actuarial reserving process and
the indemnification triage workflow: a small-cost claim is routed
through fast-track handling, while a potentially large claim is
escalated for enhanced review.

## Problem statement
Given the variables available at declaration time, predict the loss
amount and segment the open claims by expected severity. The output is
both a per-claim score and a portfolio-level segmentation table.

## Stakeholders
* **Actuarial team** — uses the cost distribution for reserve sizing.
* **Indemnification desk** — uses per-claim scores for triage.
* **Risk function** — monitors portfolio concentration by severity.
* **Pricing team** — consumes severity as one component of the
  pure premium (frequency × severity); pricing itself is out of scope.

## Hypotheses
1. `loss` is observed and reliable for training claims.
2. Variables are known at declaration time, mitigating leakage.
3. The loss distribution is right-skewed; log transform helps the
   linear baselines and stabilises tree training.
4. Large-claim errors are more costly business-wise than small-claim
   errors of the same absolute magnitude.
5. Adoption requires explainability. GLM baselines are kept partly to
   anchor expectations and partly as a sanity check.

## Success criteria
* Stronger validation RMSE on the boosting champion than on every GLM /
  linear baseline.
* Stable error decomposition by loss decile (no decile dominates).
* Top-5% claims handled with materially better accuracy than the median
  baseline.
* End-to-end pipeline runnable from the notebook.
