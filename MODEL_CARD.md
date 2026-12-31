# Model card · Attrition Lab

## Purpose and provenance

This is a fresh implementation of Sailesh Pedapudi’s MCA project at Andhra University. The original experiment used a random forest and SMOTE. This version keeps the natural prevalence, tests a simpler alternative and makes the decision threshold explicit. The two experiments have different protocols. Their scores should not be treated as a measured improvement over time.

The [IBM source](https://github.com/IBM/employee-attrition-aif360/tree/13287d5f717dc978eda249aef4665e04c7cec8b0/data) contains a fictional cross-section of 1,470 records. [Dataset background](https://modeldata.tidymodels.org/reference/attrition.html). There are 237 positive labels. The target is Attrition equal to Yes. There are no observation dates, exit dates or prediction windows. This is retrospective classification.

## Inputs and boundaries

[The allowlist](attrition/data.py) uses 19 numeric fields and 5 categorical fields. It excludes the identifier, three constants, age, gender, marital status and daily, hourly and monthly rate fields. Monthly income remains. Treating ordinal survey responses as equally spaced is a simplifying assumption. Tenure, role and income can proxy for excluded characteristics. No fairness claim follows from removing demographic fields.

The split assumes independent records. It does not test generalization across employers or time. Feature availability before departure is unknown. The project accepts no external employee records and exports no individual scores.

## Selection and evaluation

Seed 42 controls the stratified split, shuffled folds, forest and bootstrap. The training set contains 190 positives and 986 negatives. The test set contains 47 positives and 247 negatives. All preprocessing is fitted in each training fold. Unseen categories map to an all-zero block.

| Candidate | Fixed settings | Out-of-fold AP | Selected cutoff | Out-of-fold F1 |
|---|---|---:|---:|---:|
| Logistic regression | L2, C = 0.3 | 0.639 | 38% | 0.605 |
| Random forest | 300 trees, minimum 3 rows per leaf | 0.561 | 20% | 0.523 |

Average precision (AP) weights precision by the increase in recall at each distinct score. The constant-score AP equals the fraction of positive labels. AP reflects ranking, while F1 describes one operating point. The cutoff maximizes training-fold F1 over 0–100% in one-point steps, choosing the highest cutoff on a tie. The training-fold F1 informed selection and can be optimistic. The test results below use the frozen cutoffs.

| Test results | True positives | False positives | False negatives | True negatives | ROC AUC | Brier score |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 21 | 14 | 26 | 233 | 0.805 | 0.097 |
| Random forest | 34 | 43 | 13 | 204 | 0.797 | 0.109 |

## Uncertainty

| Model | Test AP | 95% percentile interval |
|---|---:|---:|
| Logistic regression | 0.594 | 0.468–0.718 |
| Random forest | 0.458 | 0.346–0.603 |

Each of 1,000 bootstrap resamples draws the same number of cases within each class with replacement and recomputes AP on fixed predictions. This conditions on both the fitted model and test prevalence. It does not capture training variability, distribution shift or uncertainty about future prevalence. The intervals are marginal, so do not use them as a paired test of model differences.

## Failure cases and next experiment

A high threshold can achieve perfect precision on very few cases. A zero threshold flags everyone. When no cases are flagged, precision is undefined and the API returns null. F1 gives no explicit cost to a false alarm relative to a missed departure. The scores have no external calibration guarantee.

For a future study, define an observation date and forecast horizon, verify feature timestamps, split by time and employer, and agree on error costs before evaluation. Assess subgroup errors and calibration with appropriate governance. Any proposed intervention would need separate evidence of benefit and harm.
