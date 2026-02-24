from datetime import datetime
from typing import List,Optional
import math
import os
from pathlib import Path
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
import pandas as pd
from src.models.predict_models import RiskPredictor
from src.app.inference_builder import InferenceFeatureBuilder
from src.app.run_pipeline import run_end_to_end
from src.utils.logger_config import GetLogger

logger=GetLogger(__file__,file_path="app_pipeline").get_logger()

app=FastAPI(title="Urban Threads Risk API",version="1.0.0")
predictor:Optional[RiskPredictor]=None
feature_builder:Optional[InferenceFeatureBuilder]=None
model_info_cache={}
feature_importance_cache=[]

def _safe_float(value,default_value=0.0):
    if value is None:
        return float(default_value)
    try:
        return float(value)
    except Exception:
        return float(default_value)

# Loads prediction artifacts and auto-rebuilds if incompatible
def _load_or_rebuild_artifacts():
    global predictor,feature_builder,model_info_cache,feature_importance_cache
    try:
        predictor=RiskPredictor(
            model_path="models/final_model.pkl",
            preprocessor_path="models/preprocessor.pkl",
            policy_path="outputs/models/threshold_policy.json"
        )
        predictor.load_artifacts()
        feature_builder=InferenceFeatureBuilder(
            reference_data_path="data/Preprocessed/train_engineered_features.csv",
            preprocessor_meta_path="models/preprocessor_metadata.json"
        )
        model_info_cache,feature_importance_cache=_load_model_info_cache()
        logger.info("Artifacts loaded successfully")
    except Exception as e:
        allow_rebuild=os.getenv("AUTO_REBUILD_ARTIFACTS","false").strip().lower() in ["1","true","yes"]
        if not allow_rebuild:
            logger.error(f"Artifact load failed and auto-rebuild disabled:{e}")
            raise RuntimeError("Prediction artifacts missing or incompatible.Set AUTO_REBUILD_ARTIFACTS=true to allow automatic rebuild.")
        logger.warning(f"Artifact load failed,trying auto-rebuild:{e}")
        run_end_to_end(
            raw_path="data/raw/urbanthreads_q4.csv",
            processed_dir="data/Preprocessed",
            model_dir="models",
            output_dir="outputs/models"
        )
        predictor=RiskPredictor(
            model_path="models/final_model.pkl",
            preprocessor_path="models/preprocessor.pkl",
            policy_path="outputs/models/threshold_policy.json"
        )
        predictor.load_artifacts()
        feature_builder=InferenceFeatureBuilder(
            reference_data_path="data/Preprocessed/train_engineered_features.csv",
            preprocessor_meta_path="models/preprocessor_metadata.json"
        )
        model_info_cache,feature_importance_cache=_load_model_info_cache()
        logger.info("Artifacts rebuilt and loaded successfully")
class OrderInput(BaseModel):
    order_id:Optional[str]=None
    order_date:Optional[str]=None
    customer_type:str=Field(default="New")
    product_category:str=Field(default="Tops")
    unit_price:Optional[float]=Field(default=None)
    quantity:Optional[float]=Field(default=None)
    discount_percent:Optional[float]=Field(default=None)
    payment_method:str=Field(default="UPI")
    order_source:str=Field(default="Website")
    shipping_city:str=Field(default="Mumbai")
    shipping_state:str=Field(default="Maharashtra")
    warehouse_origin:str=Field(default="Mumbai")
    discount_code:Optional[str]=Field(default="NONE")
    order_total:Optional[float]=None
    customer_order_count:Optional[float]=None
    customer_total_spent:Optional[float]=None
    customer_id_risk_rate:Optional[float]=None

class PredictResponse(BaseModel):
    order_id:Optional[str]
    return_probability:float
    predicted_label:int
    risk_level:str
    action_code:str
    recommended_action:str
    priority:str
    estimated_savings:float
    expected_loss:float
    policy_threshold:float
    explanations:List[str]
    model_info:dict
    timestamp:str

class BatchInput(BaseModel):
    orders:List[OrderInput]

def _safe_text(value,default_value):
    if value is None:
        return str(default_value)
    text=str(value).strip()
    if text=="":
        return str(default_value)
    return text

# Sanitizes one input payload to avoid validation/runtime breaks in single and batch scoring
def _sanitize_order_payload(payload:dict):
    clean=dict(payload)
    clean["customer_type"]=_safe_text(clean.get("customer_type"),"New")
    clean["product_category"]=_safe_text(clean.get("product_category"),"Tops")
    clean["payment_method"]=_safe_text(clean.get("payment_method"),"UPI")
    clean["order_source"]=_safe_text(clean.get("order_source"),"Website")
    clean["shipping_city"]=_safe_text(clean.get("shipping_city"),"Mumbai")
    clean["shipping_state"]=_safe_text(clean.get("shipping_state"),"Maharashtra")
    clean["warehouse_origin"]=_safe_text(clean.get("warehouse_origin"),"Mumbai")
    clean["discount_code"]=_safe_text(clean.get("discount_code"),"NONE")

    unit_price=_safe_float(clean.get("unit_price"),1200.0)
    quantity=_safe_float(clean.get("quantity"),1.0)
    discount_percent=_safe_float(clean.get("discount_percent"),0.0)
    if not math.isfinite(unit_price) or unit_price<=0:
        unit_price=1200.0
    if not math.isfinite(quantity) or quantity<=0:
        quantity=1.0
    if not math.isfinite(discount_percent):
        discount_percent=0.0
    discount_percent=max(0.0,min(100.0,discount_percent))

    order_total=_safe_float(clean.get("order_total"),unit_price*quantity)
    if not math.isfinite(order_total) or order_total<=0:
        order_total=unit_price*quantity

    clean["unit_price"]=float(unit_price)
    clean["quantity"]=float(quantity)
    clean["discount_percent"]=float(discount_percent)
    clean["order_total"]=float(order_total)
    return clean

# Builds model-info payload from artifacts for inference responses
def _load_model_info_cache():
    root=Path(__file__).resolve().parents[2]
    final_summary_path=root/"outputs/models/final_selection_summary.json"
    threshold_summary_path=root/"outputs/models/threshold_tuning_summary.json"
    fi_paths=[
    root/"outputs/models/randomforest_tuned_feature_importance.csv",
    root/"outputs/models/randomforest_feature_importance.csv",
    root/"outputs/models/xgboost_tuned_feature_importance.csv",
    root/"outputs/models/logisticregression_tuned_feature_importance.csv"
    ]
    out={
    "model_type":"Unknown",
    "test_auc":None,
    "recommended_threshold":None
    }
    if final_summary_path.exists():
        try:
            fs=pd.read_json(final_summary_path,typ="series")
            out["model_type"]=str(fs.get("final_model_name","Unknown"))
            out["test_auc"]=float(fs.get("baseline_best_test_auc")) if fs.get("selected_stage")=="baseline" else float(fs.get("tuned_best_test_auc"))
            out["recommended_threshold"]=float(fs.get("recommended_threshold"))
        except Exception:
            pass
    if threshold_summary_path.exists():
        try:
            ts=pd.read_json(threshold_summary_path,typ="series")
            out["threshold_precision"]=float(ts.get("precision")) if ts.get("precision") is not None else None
            out["threshold_recall"]=float(ts.get("recall")) if ts.get("recall") is not None else None
            out["threshold_f1"]=float(ts.get("f1")) if ts.get("f1") is not None else None
            out["net_savings"]=float(ts.get("net_savings")) if ts.get("net_savings") is not None else None
            out["roi"]=float(ts.get("roi")) if ts.get("roi") is not None else None
        except Exception:
            pass

    top_features=[]
    for p in fi_paths:
        if p.exists():
            try:
                fi=pd.read_csv(p)
                if len(fi)>0:
                    top_features=fi.head(10).to_dict("records")
                    break
            except Exception:
                continue
    return out,top_features

def _dynamic_recommended_action(base_action,risk_level,probability,order_payload):
    category=str(order_payload.get("product_category",""))
    payment=str(order_payload.get("payment_method",""))
    discount=_safe_float(order_payload.get("discount_percent"),0.0)
    order_total=_safe_float(order_payload.get("order_total"),0.0)
    if risk_level=="HIGH":
        tips=[
        "Run size+fit confirmation before dispatch",
        "Add manual QC photo/video check",
        "Push proactive support message with exchange option"
        ]
        if category in ["Dresses","Outerwear"]:
            tips.insert(0,"Send category-specific sizing guidance")
        if payment=="COD":
            tips.insert(0,"Trigger COD confirmation call/OTP")
        if discount>=25:
            tips.append("Add return-policy reminder in checkout confirmation")
        return f"{base_action}. Priority playbook: "+"; ".join(tips[:3])
    if risk_level=="MEDIUM":
        tips=[
        "Show fit recommendation card in shipment notification",
        "Add lightweight QC check before packing",
        "Nudge customer with size/help chat option"
        ]
        if order_total>=3000:
            tips.insert(0,"Route to careful packaging and final review")
        return f"{base_action}. Suggested steps: "+"; ".join(tips[:3])
    return f"{base_action}. Proceed with standard workflow and monitor post-delivery feedback."

def _build_explanations(order_payload,pred_payload=None):
    notes=[]
    customer_type=str(order_payload.get("customer_type",""))
    product_category=str(order_payload.get("product_category",""))
    payment_method=str(order_payload.get("payment_method",""))
    order_source=str(order_payload.get("order_source",""))
    discount_percent=_safe_float(order_payload.get("discount_percent"),0.0)
    unit_price=_safe_float(order_payload.get("unit_price"),0.0)
    quantity=_safe_float(order_payload.get("quantity"),1.0)
    order_total=_safe_float(order_payload.get("order_total"),unit_price*quantity)

    if pred_payload is not None:
        p=_safe_float(pred_payload.get("risk_probability"),0.0)
        t=_safe_float(pred_payload.get("policy_threshold"),0.5)
        level=str(pred_payload.get("risk_level","LOW"))
        gap=(p-t)*100
        if gap>=0:
            notes.append(f"Score is above threshold by {gap:.1f} points ({p*100:.1f}% vs {t*100:.1f}%)")
        else:
            notes.append(f"Score is below threshold by {abs(gap):.1f} points ({p*100:.1f}% vs {t*100:.1f}%)")
        notes.append(f"Current policy classifies this order as {level} risk")

    if customer_type=="New":
        notes.append("New customer profile has limited historical behavior stability")
    if product_category in ["Dresses","Outerwear"]:
        notes.append(f"{product_category} category tends to face fit/expectation mismatch")
    if payment_method=="COD":
        notes.append("COD orders show higher refusal/return tendency")
    if order_source=="Instagram Shop":
        notes.append("Social-channel order can indicate impulse purchase behavior")
    if discount_percent>=30:
        notes.append("Very high discount can increase trial-driven returns")
    elif discount_percent>=20:
        notes.append("Higher discount bracket detected")
    if quantity>=3:
        notes.append("Multi-item basket can increase partial/full return chance")
    if order_total>=3000:
        notes.append("High-value basket can trigger post-purchase reconsideration")
    if len(notes)==0:
        notes.append("Input pattern looks stable with no strong return-risk trigger")
    return notes

@app.on_event("startup")
def _startup():
    _load_or_rebuild_artifacts()
    logger.info("FastAPI startup completed")

@app.get("/health")
def health():
    auto_rebuild_enabled=os.getenv("AUTO_REBUILD_ARTIFACTS","false").strip().lower() in ["1","true","yes"]
    return {
    "status":"ok",
    "model_loaded":predictor is not None and predictor.model is not None,
    "policy_threshold":None if predictor is None else predictor.threshold,
    "auto_rebuild_enabled":auto_rebuild_enabled,
    "timestamp":datetime.now().isoformat()
    }

@app.get("/model_info")
def model_info():
    if predictor is None or predictor.model is None:
        raise HTTPException(status_code=500,detail="Model is not loaded")
    return {
    "model_metadata":model_info_cache,
    "feature_importance":feature_importance_cache,
    "top_features":[x.get("feature") for x in feature_importance_cache[:5]],
    "policy":{
        "recommended_threshold":predictor.threshold,
        "recommendation_bands":predictor.policy.get("recommendation_bands",{}) if predictor.policy is not None else {}
    },
    "timestamp":datetime.now().isoformat()
    }

@app.post("/predict",response_model=PredictResponse)
def predict_one(order:OrderInput):
    if predictor is None or feature_builder is None:
        raise HTTPException(status_code=500,detail="Service not ready")
    try:
        payload=_sanitize_order_payload(order.model_dump())
        feature_df=feature_builder.build_single(payload)
        pred_df=predictor.predict(feature_df,return_proba=True,include_policy_labels=True)
        row=pred_df.iloc[0]
        order_total=float(payload["order_total"]) if payload.get("order_total") is not None else float(payload["unit_price"]*payload["quantity"])
        expected_loss=float(row["risk_probability"])*order_total
        row_payload=row.to_dict()
        explanations=_build_explanations(payload,row_payload)
        recommended_action=_dynamic_recommended_action(str(row["recommended_action"]),str(row["risk_level"]),float(row["risk_probability"]),payload)
        return PredictResponse(
            order_id=payload.get("order_id"),
            return_probability=float(row["risk_probability"]),
            predicted_label=int(row["predicted_label"]),
            risk_level=str(row["risk_level"]),
            action_code=str(row["action_code"]),
            recommended_action=str(recommended_action),
            priority=str(row["priority"]),
            estimated_savings=float(row["estimated_savings"]),
            expected_loss=float(expected_loss),
            policy_threshold=float(row["policy_threshold"]),
            explanations=explanations,
            model_info=model_info_cache,
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        logger.exception(f"Prediction failed:{e}")
        raise HTTPException(status_code=500,detail=f"Prediction failed:{e}")

@app.post("/batch_predict")
def predict_batch(req:BatchInput):
    if predictor is None or feature_builder is None:
        raise HTTPException(status_code=500,detail="Service not ready")
    try:
        payload_rows=[_sanitize_order_payload(x.model_dump()) for x in req.orders]
        feature_df=feature_builder.build_batch(payload_rows)
        pred_df=predictor.predict(feature_df,return_proba=True,include_policy_labels=True)
        out=[]
        for idx,row in pred_df.iterrows():
            inp=payload_rows[idx]
            order_total=float(inp["order_total"]) if inp.get("order_total") is not None else float(inp["unit_price"]*inp["quantity"])
            row_payload=row.to_dict()
            explanations=_build_explanations(inp,row_payload)
            recommended_action=_dynamic_recommended_action(str(row["recommended_action"]),str(row["risk_level"]),float(row["risk_probability"]),inp)
            out.append({
            "order_id":inp.get("order_id",f"order_{idx+1}"),
            "return_probability":float(row["risk_probability"]),
            "predicted_label":int(row["predicted_label"]),
            "risk_level":str(row["risk_level"]),
            "action_code":str(row["action_code"]),
            "recommended_action":str(recommended_action),
            "priority":str(row["priority"]),
            "estimated_savings":float(row["estimated_savings"]),
            "expected_loss":float(float(row["risk_probability"])*order_total),
            "policy_threshold":float(row["policy_threshold"]),
            "explanations":explanations
            })
        return {
        "results":out,
        "total_orders":len(out),
        "high_risk_orders":len([x for x in out if x["risk_level"]=="HIGH"]),
        "medium_risk_orders":len([x for x in out if x["risk_level"]=="MEDIUM"]),
        "low_risk_orders":len([x for x in out if x["risk_level"]=="LOW"]),
        "timestamp":datetime.now().isoformat()
        }
    except Exception as e:
        logger.exception(f"Batch prediction failed:{e}")
        raise HTTPException(status_code=500,detail=f"Batch prediction failed:{e}")
