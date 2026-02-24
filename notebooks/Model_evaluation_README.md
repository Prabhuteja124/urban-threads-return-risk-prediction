# Model Evaluation Notebook README

Notebook: `notebooks/Model_evaluation.ipynb`

## Purpose
Validate model performance after training,tuning,and threshold optimization using final artifacts.

## Input Files
- `models/final_model.pkl`
- `models/preprocessor.pkl`
- `data/Preprocessed/X_test_vectorized.csv`
- `data/Preprocessed/y_test_vectorized.csv`
- `data/Preprocessed/test_engineered_features.csv`
- `outputs/models/model_comparison.csv`
- `outputs/models/model_tuned_comparison.csv`
- `outputs/models/final_selection_summary.json`
- `outputs/models/threshold_tuning_summary.json`
- `outputs/models/threshold_tuning_curve.csv`
- `outputs/models/threshold_business_impact.csv`
- `outputs/models/threshold_business_scenarios.csv`
- `outputs/models/threshold_policy.json`

## Evaluation Sections
1. Load artifacts and test datasets.
2. Compare baseline and tuned model metrics.
3. Evaluate final model at threshold 0.50 and recommended threshold.
4. Generate classification reports and confusion matrices.
5. Plot ROC,PR,and threshold metric curves.
6. Validate raw-row inference through preprocessor and model.
7. Output final evaluation summary table.

## Run Command
```bash
jupyter nbconvert --to notebook --execute --inplace "notebooks/Model_evaluation.ipynb"
```

## Notes
- Notebook aligns test feature columns to `model.feature_names_in_` before scoring.
- Threshold comparison shows the impact of tuned threshold on precision,recall,and F1.
- Threshold policy file can be used to map probability bands to intervention intensity.
