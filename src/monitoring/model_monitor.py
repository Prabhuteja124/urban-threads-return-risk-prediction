import numpy as np
import pandas as pd
from src.utils.logger_config import GetLogger

logger=GetLogger(__file__,file_path="monitoring_pipeline").get_logger()

# Calculates PSI score between reference and current distributions
def calculate_psi(reference,current,bins=10,eps=1e-6):
    ref=np.asarray(reference,dtype=float)
    cur=np.asarray(current,dtype=float)
    ref=ref[np.isfinite(ref)]
    cur=cur[np.isfinite(cur)]
    if len(ref)==0 or len(cur)==0:
        raise ValueError("reference/current arrays must be non-empty")

    quantiles=np.linspace(0,1,bins+1)
    cuts=np.quantile(ref,quantiles)
    cuts=np.unique(cuts)
    if len(cuts)<=2:
        return 0.0

    ref_counts,_=np.histogram(ref,bins=cuts)
    cur_counts,_=np.histogram(cur,bins=cuts)
    ref_pct=np.clip(ref_counts/max(ref_counts.sum(),1),eps,None)
    cur_pct=np.clip(cur_counts/max(cur_counts.sum(),1),eps,None)
    psi=np.sum((cur_pct-ref_pct)*np.log(cur_pct/ref_pct))
    return float(psi)

# Monitors probability shift and returns drift verdict
def monitor_probability_drift(reference_proba,current_proba,warning_threshold=0.1,critical_threshold=0.2):
    psi=calculate_psi(reference_proba,current_proba,bins=10)
    if psi>=critical_threshold:
        level="critical"
    elif psi>=warning_threshold:
        level="warning"
    else:
        level="stable"
    out={"psi":float(psi),"level":level}
    logger.info(f"Probability drift check:psi={out['psi']:.4f},level={level}")
    return out

# Summarizes probability and label mix for monitoring dashboard
def build_monitoring_snapshot(pred_df,prob_col="return_probability",label_col="predicted_label"):
    if not isinstance(pred_df,pd.DataFrame):
        raise TypeError("pred_df must be a pandas DataFrame")
    if prob_col not in pred_df.columns:
        raise KeyError(f"Missing probability column:{prob_col}")
    if label_col not in pred_df.columns:
        raise KeyError(f"Missing label column:{label_col}")
    probs=pd.to_numeric(pred_df[prob_col],errors="coerce")
    labels=pd.to_numeric(pred_df[label_col],errors="coerce")
    out={
    "rows":int(len(pred_df)),
    "probability_mean":float(probs.mean()),
    "probability_std":float(probs.std(ddof=0)),
    "positive_rate":float((labels==1).mean())
    }
    return out

