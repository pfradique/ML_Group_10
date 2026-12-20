# ML Group 10 — 90-Day Repeat Purchase Prediction

End-to-end supervised machine learning project for *Everything & Then Some, Ltd.* (`repeat_purchase_90d`), evaluated under a **5-fold expanding temporal validation framework** (91–94 day gaps) and a chronological **1,298-row hold-out partition** under **Scenario C** (four customer quasi-identifiers excluded).

## Project Structure
- **`Main_Project_Report.ipynb`** — Consolidated final report (Abstract, Sections I–V, hold-out evaluation with full `SBS -> MI -> RF`, threshold & error analyses, and Kaggle submission `ML_Group_10_Version07.csv`).
- **`Notebooks/`** — Supporting notebooks (`1_overview.ipynb` through `10_hyperparameter_optimization.ipynb`, including `9a_qualidade_das_features.ipynb`).
- **`src/`** — Reusable pipeline modules (`project_validation.py`, `project_preprocessing.py`, `project_feature_selection.py`, etc.).
- **`Data/`** — Raw datasets, cleaned/engineered intermediates (`Data/interim/`), cached temporal folds (`Data/cache/benchmark_folds.joblib`), and final submission (`Data/output/ML_Group_10_Version07.csv`).
- **`Logs/`** — Deterministic cleaning logs, preprocessing/feature-selection recipes, and runtime logs.
- **`Results/`** — Benchmark tables, controlled ablations (`Results/Ablation/`), hyperparameter optimization summaries and `voting_members.json` (`Results/Optimization/`), and hold-out comparison (`final_holdout_comparison.csv`).

## Execution Order
All intermediate datasets, cached folds, and optimization summaries are included so **`Main_Project_Report.ipynb` can be executed directly from top to bottom**. To reproduce the entire pipeline from raw CSVs, run the notebooks in numerical order:
1. `Notebooks/1_overview.ipynb` → `Notebooks/2_structure.ipynb` → `Notebooks/3_data_quality.ipynb` → `Notebooks/4_exploratory_data_analysis(EDA).ipynb`
2. `Notebooks/5_data_cleaning.ipynb` → `Notebooks/6_feature_engineering.ipynb` → `Notebooks/7_data_preprocessing.ipynb` → `Notebooks/8_feature_selection.ipynb`
3. `Notebooks/9_classification_benchmarking.ipynb` (generates `Data/cache/benchmark_folds.joblib`) → `Notebooks/9a_qualidade_das_features.ipynb`
4. `Notebooks/10_hyperparameter_optimization.ipynb` → `Main_Project_Report.ipynb`

## Key Results (Scenario C)
- **Temporal CV (5 folds):** Top-6 diverse families converged within `0.24 pp` (`0.7489`–`0.7513` F1 vs. `0.7105` Dummy Always-Positive).
- **Chronological Hold-Out (`1,298` rows):** Champion **Random Forest (`All Features`, Scenario C)** achieved **`0.7806` F1** (`+2.81 pp` vs. `0.7525` hold-out baseline) and **`0.8018` ROC-AUC**.
- **Kaggle Public Leaderboard:** **`0.80000`** (`Data/output/ML_Group_10_Version07.csv`, `986` predictions).

## Quick Setup
```bash
conda env create -f environment.yml
conda activate machine_learning
# or via pip:
pip install -r requirements.txt
```
