# Urban Threads Return Risk Prediction

This project predicts return risk before shipping and gives actionable recommendations to reduce avoidable returns.

## Business Objective

- Build a binary classifier for `Return_Flag` (`1` for return initiated,`0` for no return).
- Use only delivered orders for modeling.
- Avoid leakage by excluding post-outcome fields (`return_reason`,`return_received`,`refund_status`,`delivery_date`,`delivery_status`).
- Convert model output into business actions (`HIGH`,`MEDIUM`,`LOW` risk) for operations.

## What We Built

- Modular preprocessing pipeline in `src/data_preprocessing/`
  - ingestion
  - cleaning
  - filtering
  - feature engineering
  - leakage-safe risk maps
  - vectorization with `ColumnTransformer`
- Modeling pipeline in `src/models/`
  - baseline training
  - grid-search tuning
  - threshold tuning
  - business impact simulation
- Inference stack in `src/app/`
  - FastAPI prediction service
  - Streamlit dashboard for single and batch scoring
  - business KPI and policy views

## Quantified Outcomes

Source files:
- `outputs/models/model_comparison.csv`
- `outputs/models/model_tuned_comparison.csv`
- `outputs/models/threshold_tuning_summary.json`
- `outputs/models/threshold_business_impact.csv`
- `outputs/eda/eda_overview.json`

Data snapshot:
- delivered orders used: `327`
- baseline return rate in delivered orders: `55.05%`

Model selection:
- selected final stage: `tuned`
- selected model: `RandomForest_Tuned`
- test AUC (selected model): `0.8370`
- selected threshold: `0.38`

Threshold performance at `0.38`:
- accuracy: `0.7727`
- precision: `0.7442`
- recall: `0.8889`
- f1: `0.8101`
- confusion counts: `tn=19,fp=11,fn=4,tp=32`

Business simulation at selected threshold:
- estimated flagged orders: `213.05`
- estimated returns prevented: `110.98`
- estimated net savings: `27511.92`
- estimated ROI: `258.27%`

Projected return-rate effect (simulation-based):
- current delivered return rate: `55.05%`
- modeled prevented returns are about `61.7%` of current returns
- projected effective return rate under assumptions: about `21.1%`

Note:
- Business impact values depend on intervention assumptions (`prevention_rate`,`lost_sale_rate`,`intervention_cost`,`cost_per_return`,`avg_order_value`).

## Project Structure

```text
src/
  app/
  data_preprocessing/
  models/
  visualization/
  automation/
  monitoring/
notebooks/
tests/
requirements.txt
```

## How To Run

### 1. Environment setup

```bash
pip install -r requirements.txt
```

### 2. Place input data

Keep raw file at:

```text
data/raw/urbanthreads_q4.csv
```

### 3. Run full training pipeline

```bash
python -m src.app.run_pipeline
```

This generates:
- engineered train/test files
- vectorized train/test files
- trained models
- tuning and threshold artifacts

### 4. Run notebooks (optional)

```bash
jupyter nbconvert --to notebook --execute --inplace "notebooks/Data_preprocessing.ipynb"
jupyter nbconvert --to notebook --execute --inplace "notebooks/Feature Engineering.ipynb"
jupyter nbconvert --to notebook --execute --inplace "notebooks/Exploratory_data_analysis.ipynb"
jupyter nbconvert --to notebook --execute --inplace "notebooks/Model_training.ipynb"
jupyter nbconvert --to notebook --execute --inplace "notebooks/Model_evaluation.ipynb"
```

### 5. Start API

```bash
python -m uvicorn src.app.fastapi_api:app --host 0.0.0.0 --port 8000 --reload
```

API quick checks:

```text
http://127.0.0.1:8000/health
http://127.0.0.1:8000/model_info
```

### 6. Start dashboard

```bash
streamlit run src/app/streamlit_app.py
```

Default UI:

```text
http://localhost:8501
```

## Core Artifacts

- `models/final_model.pkl`
- `models/preprocessor.pkl`
- `models/preprocessor_metadata.json`
- `outputs/models/final_selection_summary.json`
- `outputs/models/threshold_tuning_summary.json`
- `outputs/models/threshold_policy.json`

## Tests

```bash
pytest -q
```

## Notes For Git

- Raw data, legacy `return_prediction/`, model binaries, logs, and generated outputs are excluded by `.gitignore`.
- Keep only source code, notebooks, tests, workflow files, and requirements in version control.
