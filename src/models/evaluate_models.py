import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix
from sklearn.model_selection import StratifiedKFold,cross_val_score
from src.utils.logger_config import GetLogger
from src.models.business_fixes import build_business_impact_table_fixed

logger=GetLogger(__file__,file_path="modeling_pipeline").get_logger()

# Calculates core binary-classification metrics
def calculate_metrics(y_true,y_pred,y_prob=None,prefix="test"):
    out={
    f"{prefix}_accuracy":accuracy_score(y_true,y_pred),
    f"{prefix}_precision":precision_score(y_true,y_pred,zero_division=0),
    f"{prefix}_recall":recall_score(y_true,y_pred,zero_division=0),
    f"{prefix}_f1":f1_score(y_true,y_pred,zero_division=0)
    }
    if y_prob is not None:
        out[f"{prefix}_auc"]=roc_auc_score(y_true,y_prob)
    else:
        out[f"{prefix}_auc"]=np.nan
    return out

# Evaluates model on train and test splits
def evaluate_model(model_name,model,X_train,y_train,X_test,y_test):
    try:
        y_train_pred=model.predict(X_train)
        y_test_pred=model.predict(X_test)

        if hasattr(model,"predict_proba"):
            y_train_prob=model.predict_proba(X_train)[:,1]
            y_test_prob=model.predict_proba(X_test)[:,1]
        else:
            y_train_prob=None
            y_test_prob=None

        train_metrics=calculate_metrics(y_train,y_train_pred,y_train_prob,prefix="train")
        test_metrics=calculate_metrics(y_test,y_test_pred,y_test_prob,prefix="test")
        cm=confusion_matrix(y_test,y_test_pred).tolist()

        out={"model_name":model_name}|train_metrics|test_metrics|{"confusion_matrix":cm}
        logger.info(f"Evaluated model:{model_name},test_auc={out['test_auc']:.4f},test_f1={out['test_f1']:.4f}")
        return out,y_test_pred,y_test_prob
    except Exception as e:
        logger.exception(f"Failed during evaluate_model for {model_name}:{e}")
        raise

# Runs stratified CV and returns AUC mean and std
def cross_validate_auc(model,X,y,cv_folds=5,random_state=42):
    try:
        cv=StratifiedKFold(n_splits=cv_folds,shuffle=True,random_state=random_state)
        scores=cross_val_score(model,X,y,cv=cv,scoring="roc_auc",n_jobs=-1)
        return float(np.mean(scores)),float(np.std(scores))
    except Exception as e:
        logger.exception(f"Failed during cross_validate_auc:{e}")
        raise

# Builds model comparison dataframe from metric dicts
def build_comparison_table(results):
    cols=[
    "model_name",
    "train_accuracy","train_precision","train_recall","train_f1","train_auc",
    "test_accuracy","test_precision","test_recall","test_f1","test_auc",
    "cv_auc_mean","cv_auc_std","training_time_sec","model_path","best_params"
    ]
    rows=[]
    for r in results:
        rows.append({k:r.get(k,np.nan) for k in cols})
    return pd.DataFrame(rows).sort_values("test_auc",ascending=False).reset_index(drop=True)

# Evaluates classification metrics across probability thresholds
def evaluate_thresholds(y_true,y_prob,thresholds=None):
    if thresholds is None:
        thresholds=np.round(np.arange(0.10,0.91,0.01),2)
    rows=[]
    y_true=np.asarray(y_true)
    y_prob=np.asarray(y_prob)
    for thr in thresholds:
        y_pred=(y_prob>=thr).astype(int)
        tn,fp,fn,tp=confusion_matrix(y_true,y_pred,labels=[0,1]).ravel()
        rows.append({
        "threshold":float(thr),
        "accuracy":accuracy_score(y_true,y_pred),
        "precision":precision_score(y_true,y_pred,zero_division=0),
        "recall":recall_score(y_true,y_pred,zero_division=0),
        "f1":f1_score(y_true,y_pred,zero_division=0),
        "tn":int(tn),
        "fp":int(fp),
        "fn":int(fn),
        "tp":int(tp)
        })
    return pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)

# Selects best threshold by metric with optional precision or recall constraints
def select_best_threshold(threshold_df,optimize_for="f1",min_precision=None,min_recall=None):
    if optimize_for not in ["f1","recall","precision","accuracy"]:
        raise ValueError("optimize_for must be one of:f1,recall,precision,accuracy")
    df=threshold_df.copy()
    if min_precision is not None:
        df=df[df["precision"]>=float(min_precision)]
    if min_recall is not None:
        df=df[df["recall"]>=float(min_recall)]
    if len(df)==0:
        df=threshold_df.copy()
    best=df.sort_values([optimize_for,"threshold"],ascending=[False,True]).iloc[0]
    return {
    "threshold":float(best["threshold"]),
    "accuracy":float(best["accuracy"]),
    "precision":float(best["precision"]),
    "recall":float(best["recall"]),
    "f1":float(best["f1"]),
    "tn":int(best["tn"]),
    "fp":int(best["fp"]),
    "fn":int(best["fn"]),
    "tp":int(best["tp"]),
    "optimize_for":optimize_for,
    "min_precision":None if min_precision is None else float(min_precision),
    "min_recall":None if min_recall is None else float(min_recall)
    }

# Builds business impact table for each threshold
def build_business_impact_table(
    threshold_df,
    total_orders=None,
    prevention_rate=0.7,
    lost_sale_rate=0.05,
    cost_per_return=400.0,
    intervention_cost=30.0,
    avg_order_value=1200.0
):
    return build_business_impact_table_fixed(
        threshold_df=threshold_df,
        total_orders=total_orders,
        prevention_rate=prevention_rate,
        lost_sale_rate=lost_sale_rate,
        cost_per_return=cost_per_return,
        intervention_cost=intervention_cost,
        avg_order_value=avg_order_value
    )

# Selects threshold by maximum business net savings
def select_best_business_threshold(business_df,min_precision=None,min_recall=None):
    df=business_df.copy()
    if min_precision is not None:
        df=df[df["precision"]>=float(min_precision)]
    if min_recall is not None:
        df=df[df["recall"]>=float(min_recall)]
    if len(df)==0:
        df=business_df.copy()
    best=df.sort_values(["net_savings","roi","threshold"],ascending=[False,False,True]).iloc[0]
    return {
    "threshold":float(best["threshold"]),
    "accuracy":float(best["accuracy"]),
    "precision":float(best["precision"]),
    "recall":float(best["recall"]),
    "f1":float(best["f1"]),
    "net_savings":float(best["net_savings"]),
    "roi":float(best["roi"]),
    "returns_prevented":float(best["returns_prevented"]),
    "logistics_saved":float(best["logistics_saved"]),
    "intervention_cost":float(best["intervention_cost"]),
    "lost_sales":float(best["lost_sales"]),
    "optimize_for":"net_savings",
    "min_precision":None if min_precision is None else float(min_precision),
    "min_recall":None if min_recall is None else float(min_recall)
    }

# Runs multi-scenario business simulations by prevention and lost-sale assumptions
def run_business_scenarios(
    threshold_df,
    prevention_rates=(0.5,0.6,0.7,0.8),
    lost_sale_rates=(0.03,0.05,0.1,0.15),
    total_orders=None,
    cost_per_return=400.0,
    intervention_cost=30.0,
    avg_order_value=1200.0
):
    rows=[]
    for pr in prevention_rates:
        for lr in lost_sale_rates:
            bdf=build_business_impact_table(
                threshold_df=threshold_df,
                total_orders=total_orders,
                prevention_rate=pr,
                lost_sale_rate=lr,
                cost_per_return=cost_per_return,
                intervention_cost=intervention_cost,
                avg_order_value=avg_order_value
            )
            best=bdf.sort_values(["net_savings","roi","threshold"],ascending=[False,False,True]).iloc[0]
            rows.append({
            "prevention_rate":float(pr),
            "lost_sale_rate":float(lr),
            "best_threshold":float(best["threshold"]),
            "returns_prevented":float(best["returns_prevented"]),
            "logistics_saved":float(best["logistics_saved"]),
            "intervention_cost":float(best["intervention_cost"]),
            "lost_sales":float(best["lost_sales"]),
            "net_savings":float(best["net_savings"]),
            "roi":float(best["roi"])
            })
    return pd.DataFrame(rows).sort_values(["prevention_rate","lost_sale_rate"]).reset_index(drop=True)
