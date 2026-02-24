# Model Training Notebook README

Notebook: `notebooks/Model_training.ipynb`

## Purpose
Run baseline model training,GridSearch hyperparameter tuning,final model selection,and threshold tuning for return risk prediction.

## Input Files
- `data/Preprocessed/train_engineered_features.csv`
- `data/Preprocessed/test_engineered_features.csv`

## Pipeline Steps
1. Load engineered train and test datasets.
2. Convert engineered features to vectors with `RiskPreprocessor`.
3. Train baseline models (LogisticRegression,RandomForest,XGBoost if available).
4. Run GridSearch tuning for each model.
5. Compare baseline vs tuned performance.
6. Select final model by best test AUC.
7. Run threshold tuning on final model.
8. Save model and evaluation artifacts.
9. Run inference smoke test.

## Main Output Files
- `models/final_model.pkl`
- `models/final_tuned_model.pkl`
- `outputs/models/model_comparison.csv`
- `outputs/models/model_tuned_comparison.csv`
- `outputs/models/training_summary.json`
- `outputs/models/tuning_summary.json`
- `outputs/models/final_selection_summary.json`
- `outputs/models/threshold_tuning_curve.csv`
- `outputs/models/threshold_tuning_summary.json`
- `outputs/models/threshold_business_impact.csv`
- `outputs/models/threshold_business_scenarios.csv`
- `outputs/models/threshold_policy.json`

## Run Command
```bash
jupyter nbconvert --to notebook --execute --inplace "notebooks/Model_training.ipynb"
```

## Notes
- Final model is selected automatically between baseline and tuned stages.
- Recommended threshold is written to `final_selection_summary.json`.
- Business-aware threshold optimization can be run with `optimize_for="net_savings"`.
