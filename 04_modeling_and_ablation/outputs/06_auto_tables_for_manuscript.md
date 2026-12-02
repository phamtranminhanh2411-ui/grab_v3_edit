# Auto-Generated Benchmark & Transfer Tables (Req 10 ? Single Source of Truth)

## Table A. 5-Fold StratifiedGroupKFold Comparison (Source-Blind)

| Model | ROC_AUC | PR_AUC | PR_AUC_95CI | F1 | Precision | Recall | Brier | ECE | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.992 | 0.723 | 0.644–0.792 | 0.638 | 0.571 | 0.722 | 0.0148 | 0.0209 | 104 | 78 | 40 | 11086 |
| Random Forest | 0.991 | 0.619 | 0.536–0.700 | 0.559 | 0.497 | 0.639 | 0.007 | 0.0052 | 92 | 93 | 52 | 11071 |
| ExtraTrees | 0.994 | 0.73 | 0.662–0.800 | 0.637 | 0.551 | 0.757 | 0.0063 | 0.0031 | 109 | 89 | 35 | 11075 |
| DeepMTL (Original) | 0.967 | 0.7 | 0.623–0.771 | 0.662 | 0.679 | 0.646 | 0.0105 | 0.0148 | 93 | 44 | 51 | 11120 |
| Full SE-MTL (Tuned) | 0.969 | 0.698 | 0.620–0.771 | 0.669 | 0.671 | 0.667 | 0.0096 | 0.0308 | 96 | 47 | 48 | 11117 |

## Table B. Purged Leave-One-Source-Out Transfer (Held-Out: YouTube_Videos)

| Model | Purged_Train_N | Test_YouTube_N | LOSO_ROC_AUC | LOSO_PR_AUC | LOSO_Brier |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 10993 | 315 | 0.727 | 0.518 | 0.2397 |
| ExtraTrees | 10993 | 315 | 0.664 | 0.451 | 0.212 |
| DeepMTL (Original) | 10993 | 315 | 0.647 | 0.471 | 0.297 |
| Full SE-MTL (Tuned GRL) | 10993 | 315 | 0.634 | 0.48 | 0.2459 |
