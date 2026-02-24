from datetime import datetime
from pathlib import Path
import json
from src.app.run_pipeline import run_end_to_end
from src.utils.logger_config import GetLogger

logger=GetLogger(__file__,file_path="automation_pipeline").get_logger()

# Executes full retraining pipeline and stores run metadata
def run_retraining(
    raw_path:str="data/raw/urbanthreads_q4.csv",
    processed_dir:str="data/Preprocessed",
    model_dir:str="models",
    output_dir:str="outputs/models"
):
    summary=run_end_to_end(
        raw_path=raw_path,
        processed_dir=processed_dir,
        model_dir=model_dir,
        output_dir=output_dir
    )
    out={
    "status":"success",
    "timestamp":datetime.now().isoformat(),
    "summary":summary
    }
    retrain_log_path=Path(processed_dir)/"retraining_run_summary.json"
    retrain_log_path.parent.mkdir(parents=True,exist_ok=True)
    retrain_log_path.write_text(json.dumps(out,indent=2,default=str),encoding="utf-8")
    logger.info(f"Retraining completed:{retrain_log_path}")
    return out

