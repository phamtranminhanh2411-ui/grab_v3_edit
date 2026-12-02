# Diagnostic Summary — Multicollinearity & Separation Check (Grab_v3, N = 11,308)

## 1. Zero-Cell / Quasi-Complete Separation
- 5/9 sources (`YouTube_Comments`, `CHPlay`, `Grab_Official`, `Web_Online`, `Government`) contain **0 app-off-positive records**, representing **9,531 / 11,308 observations (84.29%)**.
- 139 / 144 positives (96.53%) are concentrated in `YouTube_Videos` (95/315, 30.16%) and `Facebook_Posts` (44/48, 91.67%).
- Including fixed source dummies under weak L2 regularisation (C = 10) induces quasi-complete separation and inflated cluster-bootstrap confidence intervals.

## 2. Pairwise Collinearity & Suppression Effect
- Although all 11 predictors show VIF < 5 (max VIF = 3.128 for `Economic pressure`, 2.995 for `ESG-S issue`), two near-collinear pairs drive sign reversals in the adjusted model:
  1. `Economic pressure` <-> `ESG-S issue` (r = 0.795), plus `Economic pressure` <-> `Perceived unfairness` (r = 0.613) and `Fee/commission` (r = 0.486) -> explains the paradoxical OR = 0.129 for `Economic pressure`.
  2. `Algorithmic opacity` <-> `Rule verifiability gap` (r = 0.765) -> explains the paradoxical OR = 0.292 for `Algorithmic opacity`.

## 3. Recommended Statistical Remediation (Req 9)
- Report Unadjusted / Source-adjusted models alongside fully adjusted models to expose suppression effects.
- Replace standard weakly-regularised logistic regression with **Firth's Penalised Likelihood Logistic Regression** and **Active-Source Subsample** sensitivity checks (and/or hierarchical random intercepts for source and event group).
- Separate overlapping conceptual blocks (e.g., estimate primary grievances and S–G severity indices in distinct model specifications).