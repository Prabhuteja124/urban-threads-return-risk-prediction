from pathlib import Path
from src.utils.logger_config import GetLogger
from src.data_preprocessing.data_ingestion import load_and_preview_data
from src.data_preprocessing.data_cleaning import apply_cleaning_rules
from src.data_preprocessing.data_filtering import filter_delivered_orders

logger=GetLogger(__file__,file_path="data_pipeline").get_logger()

# Orchestrates ingestion,cleaning,and filtering into one pipeline
def prepare_data(file_path,strict_q4=True,delivered_only=True):
    try:
        logger.info(f"Starting data pipeline:file_path={file_path},strict_q4={strict_q4},delivered_only={delivered_only}")
        raw_df=load_and_preview_data(file_path)
        clean_df=apply_cleaning_rules(raw_df,strict_q4=strict_q4)
        if delivered_only:
            out_df=filter_delivered_orders(clean_df)
            logger.info(f"Data pipeline completed with delivered filter:rows={len(out_df)},cols={out_df.shape[1]}")
            return out_df
        logger.info(f"Data pipeline completed without delivered filter:rows={len(clean_df)},cols={clean_df.shape[1]}")
        return clean_df
    except Exception as e:
        logger.exception(f"Pipeline execution failed:{e}")
        raise

# Loads default raw dataset and runs the full preprocessing pipeline
def load_default_data():
    try:
        root=Path(__file__).resolve().parents[2]
        default_path=root/"data"/"raw"/"urbanthreads_q4.csv"
        logger.info(f"Loading default dataset from {default_path}")
        return prepare_data(default_path)
    except Exception as e:
        logger.exception(f"Default data loading failed:{e}")
        raise
