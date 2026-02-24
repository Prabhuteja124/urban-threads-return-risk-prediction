import numpy as np
import pandas as pd

# Builds business impact table with lost-sales applied only to false positives
def build_business_impact_table_fixed(
    threshold_df,
    total_orders=None,
    prevention_rate=0.7,
    lost_sale_rate=0.05,
    cost_per_return=400.0,
    intervention_cost=30.0,
    avg_order_value=1200.0
):
    df=threshold_df.copy()
    tp=df["tp"].astype(float)
    fp=df["fp"].astype(float)
    fn=df["fn"].astype(float)
    tn=df["tn"].astype(float)
    base_n=(tp+fp+fn+tn)
    if total_orders is None:
        scale=1.0
    else:
        scale=float(total_orders)/base_n

    tp_scaled=tp*scale
    fp_scaled=fp*scale
    df["flagged_orders"]=(tp_scaled+fp_scaled)
    df["returns_prevented"]=tp_scaled*float(prevention_rate)
    df["logistics_saved"]=df["returns_prevented"]*float(cost_per_return)
    df["intervention_cost"]=df["flagged_orders"]*float(intervention_cost)
    df["lost_sales"]=fp_scaled*float(lost_sale_rate)*float(avg_order_value)
    df["net_savings"]=df["logistics_saved"]-df["intervention_cost"]-df["lost_sales"]
    df["roi"]=np.where(df["intervention_cost"]>0,(df["net_savings"]/df["intervention_cost"])*100,0.0)
    return df

# Estimates fp/tp ratio from threshold curve at nearest threshold
def estimate_fp_tp_ratio(threshold_df=None,threshold=None,default_ratio=0.3):
    if threshold_df is None or len(threshold_df)==0:
        return float(default_ratio)
    df=threshold_df.copy()
    if threshold is None:
        row=df.sort_values("f1",ascending=False).iloc[0]
    else:
        row=df.loc[(df["threshold"].astype(float)-float(threshold)).abs().idxmin()]
    tp=float(row["tp"])
    fp=float(row["fp"])
    if tp<=0:
        return float(default_ratio)
    return float(fp/tp)

# Calculates break-even lost-sale rate using fp/tp ratio
def calculate_break_even_lost_sale_rate(
    prevention_rate=0.7,
    cost_per_return=400.0,
    intervention_cost=30.0,
    avg_order_value=1200.0,
    fp_tp_ratio=0.3
):
    r=float(fp_tp_ratio)
    if r<=0:
        return 0.2
    num=(float(prevention_rate)*float(cost_per_return))-((1.0+r)*float(intervention_cost))
    den=r*float(avg_order_value)
    if den<=0:
        return 0.0
    rate=max(0.0,num/den)
    return float(min(rate,0.2))

# Returns business params tuned to stay under break-even lost-sale level
def get_optimized_business_params(
    threshold_df=None,
    threshold=None,
    prevention_rate=0.7,
    cost_per_return=400.0,
    intervention_cost=30.0,
    avg_order_value=1200.0
):
    ratio=estimate_fp_tp_ratio(threshold_df=threshold_df,threshold=threshold,default_ratio=0.3)
    break_even=calculate_break_even_lost_sale_rate(
        prevention_rate=prevention_rate,
        cost_per_return=cost_per_return,
        intervention_cost=intervention_cost,
        avg_order_value=avg_order_value,
        fp_tp_ratio=ratio
    )
    suggested=min(0.05,max(0.01,break_even*0.8))
    return {
    "prevention_rate":float(prevention_rate),
    "lost_sale_rate":float(suggested),
    "cost_per_return":float(cost_per_return),
    "intervention_cost":float(intervention_cost),
    "avg_order_value":float(avg_order_value),
    "break_even_lost_sale_rate":float(break_even),
    "fp_tp_ratio":float(ratio)
    }

# Evaluates roi sensitivity over lost-sale rate and intervention cost grid
def analyze_roi_sensitivity(
    threshold_df,
    threshold=None,
    total_orders=None,
    prevention_rate=0.7,
    cost_per_return=400.0,
    avg_order_value=1200.0,
    lost_sale_rates=(0.02,0.03,0.05,0.07,0.1),
    intervention_costs=(20.0,30.0,40.0,50.0)
):
    if threshold_df is None or len(threshold_df)==0:
        return pd.DataFrame()
    if threshold is None:
        sel=threshold_df.sort_values("f1",ascending=False).iloc[0]
        threshold=float(sel["threshold"])
    else:
        threshold=float(threshold)
    base_row=threshold_df.loc[(threshold_df["threshold"].astype(float)-threshold).abs().idxmin()]
    mini_df=pd.DataFrame([base_row.to_dict()])
    rows=[]
    for lsr in lost_sale_rates:
        for ic in intervention_costs:
            bdf=build_business_impact_table_fixed(
                threshold_df=mini_df,
                total_orders=total_orders,
                prevention_rate=prevention_rate,
                lost_sale_rate=float(lsr),
                cost_per_return=cost_per_return,
                intervention_cost=float(ic),
                avg_order_value=avg_order_value
            )
            row=bdf.iloc[0]
            rows.append({
            "threshold":threshold,
            "lost_sale_rate":float(lsr),
            "intervention_cost":float(ic),
            "net_savings":float(row["net_savings"]),
            "roi":float(row["roi"]),
            "profitable":bool(float(row["net_savings"])>0)
            })
    return pd.DataFrame(rows).sort_values(["lost_sale_rate","intervention_cost"]).reset_index(drop=True)
