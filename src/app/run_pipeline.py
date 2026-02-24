from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from src.data_preprocessing.pipeline import prepare_data
from src.data_preprocessing.feature_engineering import create_features,fit_risk_maps,apply_risk_maps
from src.data_preprocessing.preprocessor import RiskPreprocessor
from src.models.train_models import RiskModelTrainer
from src.utils.logger_config import GetLogger

logger=GetLogger(__file__,file_path="app_pipeline").get_logger()

# Runs preprocessing,feature engineering,vectorization,and model training end-to-end
def run_end_to_end(
    raw_path:str="data/raw/urbanthreads_q4.csv",
    processed_dir:str="data/Preprocessed",
    model_dir:str="models",
    output_dir:str="outputs/models",
    test_size:float=0.2,
    random_state:int=42
):
    root=Path(__file__).resolve().parents[2]
    processed_path=root/processed_dir
    processed_path.mkdir(parents=True,exist_ok=True)

    logger.info("Step1:loading and cleaning raw data")
    clean_df=prepare_data(raw_path,strict_q4=True,delivered_only=True)

    logger.info("Step2:feature engineering")
    feat_df=create_features(clean_df)
    if "target" not in feat_df.columns:
        raise KeyError("target not found after create_features")

    train_df,test_df=train_test_split(
        feat_df,
        test_size=test_size,
        random_state=random_state,
        stratify=feat_df["target"]
    )
    train_df=train_df.reset_index(drop=True)
    test_df=test_df.reset_index(drop=True)

    logger.info("Step3:fit/apply leakage-safe risk maps")
    risk_maps=fit_risk_maps(train_df,smoothing=10)
    train_df=apply_risk_maps(train_df,risk_maps)
    test_df=apply_risk_maps(test_df,risk_maps)

    train_path=processed_path/"train_engineered_features.csv"
    test_path=processed_path/"test_engineered_features.csv"
    train_df.to_csv(train_path,index=False)
    test_df.to_csv(test_path,index=False)

    risk_map_path=processed_path/"risk_maps.json"
    risk_map_path.write_text(json.dumps(risk_maps,indent=2),encoding="utf-8")

    logger.info("Step4:vectorization with preprocessor")
    prep=RiskPreprocessor(target_col="target",models_dir=model_dir)
    prep_result=prep.run(
        train_path=str(train_path),
        test_path=str(test_path),
        save_model_artifacts=True,
        save_vector_files=True,
        vector_output_dir=str(processed_path)
    )

    logger.info("Step5:model training + tuning + threshold optimization")
    trainer=RiskModelTrainer(model_dir=model_dir,output_dir=output_dir,random_state=random_state,drop_leakage_prone_features=True)
    train_result=trainer.run_full_pipeline(
        x_train_path=str(processed_path/"X_train_vectorized.csv"),
        x_test_path=str(processed_path/"X_test_vectorized.csv"),
        y_train_path=str(processed_path/"y_train_vectorized.csv"),
        y_test_path=str(processed_path/"y_test_vectorized.csv"),
        cv_folds=5,
        n_jobs=-1,
        optimize_for="f1",
        min_recall=0.55,
        min_precision=0.50
    )

    summary={
    "clean_rows":int(len(clean_df)),
    "train_rows":int(len(train_df)),
    "test_rows":int(len(test_df)),
    "train_path":str(train_path),
    "test_path":str(test_path),
    "risk_maps_path":str(risk_map_path),
    "preprocessor_artifacts":prep_result.get("artifact_paths"),
    "vector_paths":prep_result.get("vector_paths"),
    "final_summary_path":str(train_result["final_summary_path"])
    }
    run_summary_path=processed_path/"run_pipeline_summary.json"
    run_summary_path.write_text(json.dumps(summary,indent=2,default=str),encoding="utf-8")
    logger.info(f"End-to-end run completed summary:{run_summary_path}")
    return summary

if __name__=="__main__":
    out=run_end_to_end()
    logger.info(f"run_pipeline_summary:{out}")
