import json
from pathlib import Path
import numpy as np
import pandas as pd

ACTION_MAP={
"strong_intervention_pre_shipping":{
"risk_level":"HIGH",
"recommended_action":"Add size guide popup + manual QC check before shipping",
"estimated_savings":400,
"priority":"P1"
},
"light_intervention_pre_shipping":{
"risk_level":"MEDIUM",
"recommended_action":"Show fit recommendations + include sizing card",
"estimated_savings":200,
"priority":"P2"
},
"standard_fulfillment":{
"risk_level":"LOW",
"recommended_action":"Standard processing - ship normally",
"estimated_savings":0,
"priority":"P3"
}
}

RISK_ORDER={"HIGH":3,"MEDIUM":2,"LOW":1}

# Returns fallback threshold policy when file is not available
def default_policy():
    return {
    "recommended_threshold":0.55,
    "optimize_for":"net_savings",
    "inputs":{
    "prevention_rate":0.7,
    "lost_sale_rate":0.05,
    "cost_per_return":400.0,
    "intervention_cost":30.0,
    "avg_order_value":1200.0
    },
    "recommendation_bands":{
    "high_risk":{"probability_min":0.75,"action":"strong_intervention_pre_shipping"},
    "medium_risk":{"probability_min":0.55,"action":"light_intervention_pre_shipping"},
    "low_risk":{"probability_min":0.0,"action":"standard_fulfillment"}
    }
    }

# Loads threshold policy from path or common defaults
def load_business_policy(policy_path=None):
    if policy_path is not None:
        path=Path(policy_path)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return default_policy()
    candidate_paths=[
    Path("outputs/models/threshold_policy.json"),
    Path("models/threshold_policy.json")
    ]
    for path in candidate_paths:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return default_policy()

# Builds sorted policy bands by probability_min descending
def _band_rows(policy):
    bands=policy.get("recommendation_bands",{})
    rows=[]
    for band_name,band in bands.items():
        rows.append({
        "band_name":band_name,
        "probability_min":float(band.get("probability_min",0.0)),
        "action_code":str(band.get("action","standard_fulfillment"))
        })
    if len(rows)==0:
        return _band_rows(default_policy())
    return sorted(rows,key=lambda x:x["probability_min"],reverse=True)

# Maps one probability score into risk and action labels
def get_action_from_probability(probability,policy=None):
    score=float(np.clip(float(probability),0.0,1.0))
    if policy is None:
        policy=load_business_policy()
    bands=_band_rows(policy)
    selected=bands[-1]
    for row in bands:
        if score>=row["probability_min"]:
            selected=row
            break
    action_meta=ACTION_MAP.get(selected["action_code"],ACTION_MAP["standard_fulfillment"])
    return {
    "risk_level":action_meta["risk_level"],
    "risk_score":RISK_ORDER[action_meta["risk_level"]],
    "action_code":selected["action_code"],
    "recommended_action":action_meta["recommended_action"],
    "estimated_savings":action_meta["estimated_savings"],
    "priority":action_meta["priority"],
    "policy_threshold":float(policy.get("recommended_threshold",0.55))
    }

# Maps batch probabilities to a policy dataframe
def apply_policy_to_probabilities(probabilities,index=None,policy=None):
    probs=np.asarray(probabilities,dtype=float)
    if policy is None:
        policy=load_business_policy()
    rows=[]
    for p in probs:
        rows.append(get_action_from_probability(p,policy=policy))
    out=pd.DataFrame(rows)
    if index is not None:
        out.index=index
    return out
