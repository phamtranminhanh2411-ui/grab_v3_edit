# Model Hyperparameter Configuration Template (Grab_v3)

| Model | Library / Version | Key Hyperparameters (cần điền đủ) | Random Seed | CV Scheme |
| :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | scikit-learn | `C=1.0` (classification) / `C=10` (regression), `penalty='l2'` | 2026 | StratifiedGroupKFold |
| Random Forest | scikit-learn | `n_estimators=...`, `max_depth=...`, `class_weight=...` | 2026 | StratifiedGroupKFold |
| ExtraTrees | scikit-learn | `n_estimators=...`, `max_depth=...`, `class_weight=...` | 2026 | StratifiedGroupKFold |
| XGBoost | xgboost | `n_estimators=160`, `learning_rate=...`, `max_depth=...`, `subsample=...` | 2026 | StratifiedGroupKFold |
| LightGBM | lightgbm | `n_estimators=160`, `learning_rate=...`, `num_leaves=...`, `reg_lambda=...` | 2026 | StratifiedGroupKFold |
| CatBoost | catboost | `iterations=160`, `learning_rate=...`, `depth=...`, `l2_leaf_reg=...` | 2026 | StratifiedGroupKFold |
| DeepMLP / DeepMTL | PyTorch | `layers=192-128-res(128)-64`, `lr=...`, `dropout=...`, `epochs=...`, `batch_size=...` | 2026 | StratifiedGroupKFold |
| **SE-MTL (Proposed)** | PyTorch | *(Sẽ cập nhật ở Req 10)* | 2026 | StratifiedGroupKFold |
