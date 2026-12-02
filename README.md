# Reproducibility Package: Grab Driver Grievances & App-off Discourse (Vietnam)

## 1. Repository Structure
- `01_data_protocol/`: Data collection logs (Apify), query keywords, and filtering audit.
- `02_codebook/`: Multi-tier annotation codebook (Tiers 0–4) and 0–2 S–G rubrics.
- `03_preprocessing/`: Deduplication, date auditing, and event-level grouping scripts.
- `04_modeling_and_ablation/`: 8 baseline models, SE-MTL architecture, and ablation studies.
- `05_statistical_analysis/`: Multicollinearity (VIF), separation checks, and Firth/Mixed-Effects regressions.

## 2. Environment Setup
```bash
pip install -r requirements.txt