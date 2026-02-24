from pathlib import Path
import sys
import json
import re
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from src.models.business_fixes import get_optimized_business_params,build_business_impact_table_fixed

DEFAULT_API_URL="http://127.0.0.1:8000"

st.set_page_config(page_title="Urban Threads Return Risk",layout="wide",initial_sidebar_state="expanded")

st.markdown(
"""
<style>
.main-title{font-size:2.2rem;font-weight:700;color:#ffffff;margin-bottom:0.1rem;}
.sub-title{font-size:1rem;color:#dbe7ff;margin-bottom:1rem;}
.risk-high{background:#fff1f1;border-left:6px solid #d7263d;padding:12px;border-radius:8px;}
.risk-medium{background:#fff8e7;border-left:6px solid #e8a317;padding:12px;border-radius:8px;}
.risk-low{background:#f0fff4;border-left:6px solid #2f9e44;padding:12px;border-radius:8px;}
</style>
""",
unsafe_allow_html=True
)

def _norm_col(name):
    return re.sub(r"[^a-z0-9]+","",str(name).strip().lower())

def _safe_read_csv(path:Path):
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None

def _safe_read_json(path:Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

@st.cache_data(show_spinner=False)
def load_artifacts():
    out={}
    out["model_comparison"]=_safe_read_csv(ROOT/"outputs/models/model_comparison.csv")
    out["model_tuned_comparison"]=_safe_read_csv(ROOT/"outputs/models/model_tuned_comparison.csv")
    out["threshold_curve"]=_safe_read_csv(ROOT/"outputs/models/threshold_tuning_curve.csv")
    out["threshold_summary"]=_safe_read_json(ROOT/"outputs/models/threshold_tuning_summary.json")
    out["policy"]=_safe_read_json(ROOT/"outputs/models/threshold_policy.json")
    out["final_summary"]=_safe_read_json(ROOT/"outputs/models/final_selection_summary.json")
    fi_paths=[
    ROOT/"outputs/models/randomforest_tuned_feature_importance.csv",
    ROOT/"outputs/models/randomforest_feature_importance.csv",
    ROOT/"outputs/models/xgboost_tuned_feature_importance.csv",
    ROOT/"outputs/models/logisticregression_tuned_feature_importance.csv"
    ]
    out["feature_importance"]=None
    for p in fi_paths:
        fi=_safe_read_csv(p)
        if fi is not None and len(fi)>0:
            out["feature_importance"]=fi
            break
    return out

@st.cache_data(show_spinner=False)
def load_reference_data():
    train_path=ROOT/"data/Preprocessed/train_engineered_features.csv"
    raw_path=ROOT/"data/raw/urbanthreads_q4.csv"
    if train_path.exists():
        return pd.read_csv(train_path)
    if raw_path.exists():
        return pd.read_csv(raw_path)
    return pd.DataFrame()

def api_get(url):
    try:
        r=requests.get(url,timeout=20)
        if r.status_code>=400:
            return None,f"{r.status_code}: {r.text}"
        return r.json(),None
    except Exception as e:
        return None,str(e)

def api_post(url,payload):
    try:
        r=requests.post(url,json=payload,timeout=60)
        if r.status_code>=400:
            return None,f"{r.status_code}: {r.text}"
        return r.json(),None
    except Exception as e:
        return None,str(e)

def _to_json_safe_records(df):
    data=df.copy()
    data=data.replace([np.inf,-np.inf],np.nan)
    records=data.to_dict(orient="records")
    out=[]
    fixed_count=0
    for rec in records:
        clean={}
        for k,v in rec.items():
            val=v
            if isinstance(val,pd.Timestamp):
                val=val.isoformat()
            if hasattr(val,"item"):
                try:
                    val=val.item()
                except Exception:
                    pass
            try:
                if pd.isna(val):
                    fixed_count+=1
                    continue
            except Exception:
                pass
            if val is None:
                fixed_count+=1
                continue
            if isinstance(val,float) and (pd.isna(val) or np.isinf(val)):
                fixed_count+=1
                continue
            if isinstance(val,str) and val.strip()=="":
                fixed_count+=1
                continue
            clean[k]=val
        out.append(clean)
    return out,fixed_count

def _build_gauge(probability,threshold,high_band):
    fig=go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability*100,
        number={"suffix":"%"},
        title={"text":"Return Probability"},
        gauge={
            "axis":{"range":[0,100]},
            "bar":{"color":"#1f77b4"},
            "steps":[
                {"range":[0,max(0,threshold*100)],"color":"#d9f5e3"},
                {"range":[threshold*100,min(100,high_band*100)],"color":"#fff2cc"},
                {"range":[min(100,high_band*100),100],"color":"#ffe0e0"}
            ],
            "threshold":{"line":{"color":"#d7263d","width":4},"value":threshold*100}
        }
    ))
    fig.update_layout(height=320,margin=dict(l=20,r=20,t=55,b=20))
    return fig

def _build_confusion_matrix_plot(curve_df,recommended_threshold):
    if curve_df is None or len(curve_df)==0:
        return None
    cols=[c.lower() for c in curve_df.columns]
    required=["threshold","tn","fp","fn","tp"]
    if not all(x in cols for x in required):
        return None
    row=curve_df.loc[(curve_df["threshold"]-float(recommended_threshold)).abs().idxmin()]
    tn=float(row["tn"])
    fp=float(row["fp"])
    fn=float(row["fn"])
    tp=float(row["tp"])
    z=np.array([[tn,fp],[fn,tp]],dtype=float)
    txt=np.array([[f"{int(round(tn))}",f"{int(round(fp))}"],[f"{int(round(fn))}",f"{int(round(tp))}"]],dtype=object)
    fig=go.Figure(data=go.Heatmap(
        z=z,
        x=["Predicted Keep","Predicted Return"],
        y=["Actual Keep","Actual Return"],
        text=txt,
        texttemplate="%{text}",
        textfont={"size":20,"color":"#ffffff"},
        colorscale="Blues",
        hovertemplate="Count=%{z}<extra></extra>"
    ))
    fig.update_layout(
        title=f"Confusion Matrix at Threshold {float(row['threshold']):.2f}",
        xaxis_title="Prediction",
        yaxis_title="Actual",
        height=620,
        margin=dict(l=40,r=30,t=70,b=50)
    )
    return fig

def _init_history_state():
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"]=pd.DataFrame(columns=[
        "order_id","return_probability","risk_level","action_code","estimated_savings","expected_loss","source"
        ])

def _append_history(rows_df):
    _init_history_state()
    hist=st.session_state["prediction_history"]
    st.session_state["prediction_history"]=pd.concat([hist,rows_df],ignore_index=True)

def _build_business_table(curve_df,total_orders,prevention_rate,lost_sale_rate,cost_per_return,intervention_cost,avg_order_value):
    return build_business_impact_table_fixed(
        threshold_df=curve_df,
        total_orders=total_orders,
        prevention_rate=prevention_rate,
        lost_sale_rate=lost_sale_rate,
        cost_per_return=cost_per_return,
        intervention_cost=intervention_cost,
        avg_order_value=avg_order_value
    )

def _pick_threshold_row(bdf,threshold):
    if bdf is None or len(bdf)==0:
        return None
    row=bdf.loc[(bdf["threshold"]-float(threshold)).abs().idxmin()]
    return row

def _pick_best_operating_row(bdf):
    if bdf is None or len(bdf)==0:
        return None
    active=bdf[bdf["flagged_orders"]>0].copy()
    if len(active)==0:
        active=bdf.copy()
    return active.sort_values(["net_savings","roi","threshold"],ascending=[False,False,True]).iloc[0]

def _build_live_impact(hist_df,threshold,prevention_rate,lost_sale_rate,cost_per_return,intervention_cost,avg_order_value):
    if hist_df is None or len(hist_df)==0:
        return None
    h=hist_df.copy()
    h["return_probability"]=pd.to_numeric(h["return_probability"],errors="coerce").fillna(0.0).clip(0.0,1.0)
    flagged=h[h["return_probability"]>=float(threshold)].copy()
    total_orders=float(len(h))
    flagged_orders=float(len(flagged))
    expected_returns_flagged=float(flagged["return_probability"].sum()) if len(flagged)>0 else 0.0
    expected_false_positives=max(0.0,flagged_orders-expected_returns_flagged)
    returns_prevented=expected_returns_flagged*float(prevention_rate)
    logistics_saved=returns_prevented*float(cost_per_return)
    intervention_total=flagged_orders*float(intervention_cost)
    lost_sales=expected_false_positives*float(lost_sale_rate)*float(avg_order_value)
    net_savings=logistics_saved-intervention_total-lost_sales
    roi=(net_savings/intervention_total)*100 if intervention_total>0 else 0.0
    return {
    "total_orders":total_orders,
    "flagged_orders":flagged_orders,
    "expected_returns_flagged":expected_returns_flagged,
    "expected_false_positives":expected_false_positives,
    "returns_prevented":returns_prevented,
    "logistics_saved":logistics_saved,
    "intervention_cost":intervention_total,
    "lost_sales":lost_sales,
    "net_savings":net_savings,
    "roi":roi
    }

def _derive_reference_values(ref_df,policy):
    total_orders=float(len(ref_df)) if ref_df is not None and len(ref_df)>0 else 327.0
    avg_order_value=1200.0
    if ref_df is not None and len(ref_df)>0:
        cols={_norm_col(c):c for c in ref_df.columns}
        for key in ["ordertotal","total"]:
            if key in cols:
                avg_order_value=float(ref_df[cols[key]].dropna().astype(float).mean())
                break
    if policy and "inputs" in policy and policy["inputs"].get("avg_order_value") is not None:
        avg_order_value=float(policy["inputs"]["avg_order_value"])
    return total_orders,avg_order_value

def _standardize_batch_input(df):
    alias={
    "orderid":"order_id","type":"customer_type","customertype":"customer_type",
    "category":"product_category","productcategory":"product_category",
    "unitprice":"unit_price","qty":"quantity","quantity":"quantity",
    "disc":"discount_percent","discountpercent":"discount_percent",
    "payment":"payment_method","paymentmethod":"payment_method",
    "source":"order_source","ordersource":"order_source",
    "city":"shipping_city","shippingcity":"shipping_city",
    "state":"shipping_state","shippingstate":"shipping_state",
    "warehouse":"warehouse_origin","warehouseorigin":"warehouse_origin",
    "total":"order_total","ordertotal":"order_total",
    "discountcode":"discount_code","orderdate":"order_date"
    }
    renamed={}
    for c in df.columns:
        n=_norm_col(c)
        if n in alias:
            renamed[c]=alias[n]
    out=df.rename(columns=renamed).copy()
    if out.columns.duplicated().any():
        out=out.loc[:,~out.columns.duplicated(keep="first")]
    required=[
    "customer_type","product_category","unit_price","quantity","discount_percent",
    "payment_method","order_source","shipping_city","shipping_state","warehouse_origin"
    ]
    for c in required:
        if c not in out.columns:
            out[c]=None
    if "order_total" not in out.columns:
        out["order_total"]=None
    return out,renamed,required

def _sanitize_batch_values(df):
    out=df.copy()
    corrections={}

    for col in ["unit_price","quantity","discount_percent","order_total"]:
        if col in out.columns:
            out[col]=pd.to_numeric(out[col],errors="coerce")

    if "quantity" in out.columns:
        mask=out["quantity"].isna() | (out["quantity"]<=0)
        corrections["quantity_fixed"]=int(mask.sum())
        out.loc[mask,"quantity"]=1.0

    if "unit_price" in out.columns:
        valid_prices=out.loc[out["unit_price"]>0,"unit_price"]
        fallback=float(valid_prices.median()) if len(valid_prices)>0 else 1.0
        mask=out["unit_price"].isna() | (out["unit_price"]<=0)
        corrections["unit_price_fixed"]=int(mask.sum())
        out.loc[mask,"unit_price"]=fallback

    if "discount_percent" in out.columns:
        before=out["discount_percent"].copy()
        out["discount_percent"]=out["discount_percent"].fillna(0.0).clip(lower=0.0,upper=100.0)
        corrections["discount_percent_fixed"]=int((before!=out["discount_percent"]).fillna(False).sum())

    if "order_total" in out.columns and "unit_price" in out.columns and "quantity" in out.columns:
        calc_total=out["unit_price"]*out["quantity"]
        mask=out["order_total"].isna() | (out["order_total"]<=0)
        corrections["order_total_fixed"]=int(mask.sum())
        out.loc[mask,"order_total"]=calc_total.loc[mask]

    text_defaults={
    "customer_type":"New",
    "product_category":"Tops",
    "payment_method":"UPI",
    "order_source":"Website",
    "shipping_city":"Mumbai",
    "shipping_state":"Maharashtra",
    "warehouse_origin":"Mumbai"
    }
    for col,default in text_defaults.items():
        if col in out.columns:
            mask=out[col].isna() | (out[col].astype(str).str.strip()=="")
            corrections[f"{col}_fixed"]=int(mask.sum())
            out.loc[mask,col]=default
    return out,corrections

def render_predict_tab(api_url,policy,ref_df):
    st.subheader("Predict Return Risk")
    if ref_df is None or len(ref_df)==0:
        state_opts=["Maharashtra","Gujarat","Karnataka","Delhi"]
        city_opts=["Mumbai","Pune","Ahmedabad","Bengaluru","Delhi"]
        wh_opts=["Mumbai","Delhi","Bengaluru"]
    else:
        cols={_norm_col(c):c for c in ref_df.columns}
        state_col=cols.get("shippingstate") or cols.get("state")
        city_col=cols.get("shippingcity") or cols.get("city")
        wh_col=cols.get("warehouseorigin") or cols.get("warehouse")
        state_opts=sorted(ref_df[state_col].dropna().astype(str).unique().tolist()) if state_col else ["Maharashtra"]
        wh_opts=sorted(ref_df[wh_col].dropna().astype(str).unique().tolist()) if wh_col else ["Mumbai"]
        city_opts=sorted(ref_df[city_col].dropna().astype(str).unique().tolist()) if city_col else ["Mumbai"]

    left,right=st.columns(2)
    with left:
        order_id=st.text_input("order_id","demo_001")
        customer_type=st.selectbox("customer_type",["New","Returning"])
        product_category=st.selectbox("product_category",["Tops","Dresses","Bottoms","Outerwear","Accessories"])
        payment_method=st.selectbox("payment_method",["UPI","Credit Card","COD","Debit Card","Wallet"])
        order_source=st.selectbox("order_source",["Website","Mobile App","Instagram Shop"])
    with right:
        shipping_state=st.selectbox("shipping_state",state_opts,index=0)
        if ref_df is not None and len(ref_df)>0:
            cols={_norm_col(c):c for c in ref_df.columns}
            state_col=cols.get("shippingstate") or cols.get("state")
            city_col=cols.get("shippingcity") or cols.get("city")
            wh_col=cols.get("warehouseorigin") or cols.get("warehouse")
            if state_col and city_col:
                city_filtered=sorted(ref_df[ref_df[state_col].astype(str)==shipping_state][city_col].dropna().astype(str).unique().tolist())
                if len(city_filtered)>0:
                    city_opts=city_filtered
            if state_col and wh_col:
                wh_filtered=sorted(ref_df[ref_df[state_col].astype(str)==shipping_state][wh_col].dropna().astype(str).unique().tolist())
                if len(wh_filtered)>0:
                    wh_opts=wh_filtered
        shipping_city=st.selectbox("shipping_city",city_opts,index=0)
        warehouse_origin=st.selectbox("warehouse_origin",wh_opts,index=0)
        st.caption(f"Suggestions loaded for state: {shipping_state}")
        unit_price=st.number_input("unit_price",min_value=1.0,value=1499.0,step=50.0)
        quantity=st.number_input("quantity",min_value=1.0,value=1.0,step=1.0)
        discount_percent=st.number_input("discount_percent",min_value=0.0,max_value=100.0,value=0.0,step=5.0)

    order_total=unit_price*quantity
    st.info(f"order_total={order_total:.2f}")

    if st.button("Predict",type="primary",use_container_width=True):
        payload={
        "order_id":order_id,
        "customer_type":customer_type,
        "product_category":product_category,
        "unit_price":unit_price,
        "quantity":quantity,
        "discount_percent":discount_percent,
        "payment_method":payment_method,
        "order_source":order_source,
        "shipping_city":shipping_city,
        "shipping_state":shipping_state,
        "warehouse_origin":warehouse_origin
        }
        result,err=api_post(f"{api_url}/predict",payload)
        if err:
            st.error(err)
            return

        threshold=float(result.get("policy_threshold",policy.get("recommended_threshold",0.55) if policy else 0.55))
        high_band=threshold+0.2
        if policy and "recommendation_bands" in policy and "high_risk" in policy["recommendation_bands"]:
            high_band=float(policy["recommendation_bands"]["high_risk"].get("probability_min",high_band))

        c1,c2=st.columns([1.2,1])
        with c1:
            st.plotly_chart(_build_gauge(result["return_probability"],threshold,high_band),use_container_width=True)
        with c2:
            risk=result["risk_level"]
            css="risk-low"
            if risk=="HIGH":
                css="risk-high"
            elif risk=="MEDIUM":
                css="risk-medium"
            st.markdown(f"<div class='{css}'><h3>Risk Level: {risk}</h3><p><b>Action:</b> {result['recommended_action']}</p></div>",unsafe_allow_html=True)
            m1,m2=st.columns(2)
            m1.metric("Expected Loss",f"{result['expected_loss']:.2f}")
            m2.metric("Estimated Savings",f"{result['estimated_savings']:.0f}")
            m3,m4=st.columns(2)
            m3.metric("Policy Threshold",f"{threshold:.2f}")
            m4.metric("Priority",str(result.get("priority","P3")))
        st.markdown("### Why this looks risky")
        for x in result.get("explanations",[]):
            st.write(f"- {x}")

        hist_df=pd.DataFrame([{
        "order_id":result.get("order_id","single"),
        "return_probability":float(result["return_probability"]),
        "risk_level":str(result["risk_level"]),
        "action_code":str(result.get("action_code","")),
        "estimated_savings":float(result.get("estimated_savings",0.0)),
        "expected_loss":float(result.get("expected_loss",0.0)),
        "source":"single"
        }])
        _append_history(hist_df)

def render_analytics_tab(api_model_info,artifacts,policy,ref_df):
    st.subheader("Model Analytics")
    model_meta=api_model_info.get("model_metadata",{}) if api_model_info else {}
    fi=api_model_info.get("feature_importance",[]) if api_model_info else []
    fi_df=pd.DataFrame(fi) if len(fi)>0 else artifacts.get("feature_importance")
    comp=artifacts.get("model_tuned_comparison")
    if comp is None or len(comp)==0:
        comp=artifacts.get("model_comparison")
    threshold_summary=artifacts.get("threshold_summary") or {}
    roi_val=model_meta.get("roi",None)
    if roi_val is None and isinstance(threshold_summary,dict):
        roi_val=threshold_summary.get("roi",None)
    recommended_threshold=float(model_meta.get("recommended_threshold",threshold_summary.get("threshold",policy.get("recommended_threshold",0.5) if policy else 0.5)))

    curve=artifacts.get("threshold_curve")
    total_orders,avg_order=_derive_reference_values(ref_df,policy)
    policy_inputs=(policy or {}).get("inputs",{})
    prevention_rate=float(policy_inputs.get("prevention_rate",0.7))
    lost_sale_rate=float(policy_inputs.get("lost_sale_rate",0.05))
    cost_per_return=float(policy_inputs.get("cost_per_return",400.0))
    intervention_cost=float(policy_inputs.get("intervention_cost",30.0))
    avg_order_value=float(policy_inputs.get("avg_order_value",avg_order))
    if roi_val is None and curve is not None and len(curve)>0:
        bdf=_build_business_table(curve,total_orders,prevention_rate,lost_sale_rate,cost_per_return,intervention_cost,avg_order_value)
        rec_row=_pick_threshold_row(bdf,recommended_threshold)
        if rec_row is not None:
            roi_val=float(rec_row["roi"])

    c1,c2,c3,c4=st.columns(4)
    c1.metric("Model",str(model_meta.get("model_type","NA")))
    c2.metric("AUC",f"{float(model_meta.get('test_auc',0.0)):.3f}" if model_meta.get("test_auc") is not None else "NA")
    c3.metric("Threshold",f"{float(model_meta.get('recommended_threshold',0.0)):.2f}" if model_meta.get("recommended_threshold") is not None else "NA")
    c4.metric("ROI",f"{float(roi_val):.2f}%" if roi_val is not None else "NA")

    if comp is not None and len(comp)>0:
        st.markdown("### Model Comparison")
        st.dataframe(comp,use_container_width=True)
        fig=px.bar(comp,x="model_name",y="test_auc",color="model_name",title="Test AUC by Model")
        st.plotly_chart(fig,use_container_width=True)
        if "train_auc" in comp.columns and "test_auc" in comp.columns:
            melt=comp[["model_name","train_auc","test_auc"]].melt(id_vars="model_name",var_name="metric",value_name="auc")
            fig2=px.bar(melt,x="model_name",y="auc",color="metric",barmode="group",title="Train vs Test AUC")
            st.plotly_chart(fig2,use_container_width=True)

    if curve is not None and len(curve)>0:
        fig3=go.Figure()
        fig3.add_trace(go.Scatter(x=curve["threshold"],y=curve["precision"],mode="lines",name="precision"))
        fig3.add_trace(go.Scatter(x=curve["threshold"],y=curve["recall"],mode="lines",name="recall"))
        fig3.add_trace(go.Scatter(x=curve["threshold"],y=curve["f1"],mode="lines",name="f1"))
        if model_meta.get("recommended_threshold") is not None:
            t=float(model_meta["recommended_threshold"])
            fig3.add_vline(x=t,line_width=2,line_dash="dash",line_color="red")
        fig3.update_layout(title="Precision / Recall / F1 by Threshold",xaxis_title="threshold",yaxis_title="score",height=420)
        st.plotly_chart(fig3,use_container_width=True)
        cm_fig=_build_confusion_matrix_plot(curve,recommended_threshold)
        if cm_fig is not None:
            st.markdown("### Confusion Matrix")
            st.plotly_chart(cm_fig,use_container_width=True)

    if fi_df is not None and len(fi_df)>0 and "feature" in fi_df.columns and "importance" in fi_df.columns:
        st.markdown("### Top Feature Importance")
        top=fi_df.head(15).copy()
        fig4=px.bar(top.sort_values("importance",ascending=True),x="importance",y="feature",orientation="h",title="Top Features")
        st.plotly_chart(fig4,use_container_width=True)

def render_business_tab(artifacts,policy,ref_df):
    st.subheader("Business Dashboard")
    curve=artifacts.get("threshold_curve")
    total_orders,avg_order=_derive_reference_values(ref_df,policy)
    default_inputs=(policy or {}).get("inputs",{})

    col1,col2,col3,col4,col5=st.columns(5)
    prevention_rate=col1.slider("prevention_rate",0.3,0.9,float(default_inputs.get("prevention_rate",0.7)),0.05)
    lost_sale_rate=col2.slider("lost_sale_rate",0.01,0.3,float(default_inputs.get("lost_sale_rate",0.05)),0.01)
    cost_per_return=col3.number_input("cost_per_return",min_value=0.0,value=float(default_inputs.get("cost_per_return",400.0)),step=10.0)
    intervention_cost=col4.number_input("intervention_cost",min_value=0.0,value=float(default_inputs.get("intervention_cost",30.0)),step=5.0)
    avg_order_value=col5.number_input("avg_order_value",min_value=1.0,value=float(default_inputs.get("avg_order_value",avg_order)),step=25.0)

    if curve is not None and len(curve)>0:
        bdf=_build_business_table(
            curve_df=curve,
            total_orders=total_orders,
            prevention_rate=prevention_rate,
            lost_sale_rate=lost_sale_rate,
            cost_per_return=cost_per_return,
            intervention_cost=intervention_cost,
            avg_order_value=avg_order_value
        )
        ts=artifacts.get("threshold_summary") or {}
        recommended_threshold=float(policy.get("recommended_threshold",ts.get("threshold",0.5)) if policy else ts.get("threshold",0.5))
        opt_hint=get_optimized_business_params(
            threshold_df=curve,
            threshold=recommended_threshold,
            prevention_rate=prevention_rate,
            cost_per_return=cost_per_return,
            intervention_cost=intervention_cost,
            avg_order_value=avg_order_value
        )
        st.caption(f"Break-even lost_sale_rate for current threshold is ~{opt_hint['break_even_lost_sale_rate']:.3f}.Suggested <= {opt_hint['lost_sale_rate']:.3f}")
        best=_pick_best_operating_row(bdf)
        rec_row=_pick_threshold_row(bdf,recommended_threshold)

        _init_history_state()
        hist=st.session_state["prediction_history"]
        live_row=_build_live_impact(
            hist_df=hist,
            threshold=recommended_threshold,
            prevention_rate=prevention_rate,
            lost_sale_rate=lost_sale_rate,
            cost_per_return=cost_per_return,
            intervention_cost=intervention_cost,
            avg_order_value=avg_order_value
        )

        if live_row is not None:
            st.markdown("### Live Impact From Current Scored Orders")
            lc1,lc2,lc3,lc4,lc5=st.columns(5)
            lc1.metric("Scored Orders",f"{int(live_row['total_orders'])}")
            lc2.metric("Flagged Orders",f"{int(live_row['flagged_orders'])}")
            lc3.metric("Expected Returns Prevented",f"{live_row['returns_prevented']:.1f}")
            lc4.metric("Net Savings",f"{live_row['net_savings']:.2f}")
            lc5.metric("ROI",f"{live_row['roi']:.2f}%")
            st.caption(f"Expected false positives among flagged:{live_row['expected_false_positives']:.1f}")
            if live_row["flagged_orders"]==0:
                st.info("No orders crossed current threshold in history. Lower threshold if you want broader intervention coverage.")
        else:
            st.info("Run single/batch predictions first. Then this section will show live business impact from those scored orders.")

        st.markdown("### Threshold Simulation On Validation Data")
        rc1,rc2,rc3,rc4=st.columns(4)
        rc1.metric("Recommended Threshold",f"{recommended_threshold:.2f}")
        rc2.metric("Recommended Net Savings",f"{float(rec_row['net_savings']) if rec_row is not None else 0.0:.2f}")
        rc3.metric("Recommended ROI",f"{float(rec_row['roi']) if rec_row is not None else 0.0:.2f}%")
        rc4.metric("Recommended Returns Prevented",f"{float(rec_row['returns_prevented']) if rec_row is not None else 0.0:.1f}")

        bc1,bc2,bc3,bc4=st.columns(4)
        bc1.metric("Best Operating Threshold",f"{best['threshold']:.2f}")
        bc2.metric("Best Operating Net Savings",f"{best['net_savings']:.2f}")
        bc3.metric("Best Operating ROI",f"{best['roi']:.2f}%")
        bc4.metric("Best Operating Returns Prevented",f"{best['returns_prevented']:.1f}")
        if float(best["net_savings"])<=0:
            st.warning("Current business inputs lead to non-positive net savings across thresholds. Reduce lost_sale_rate/intervention_cost or improve prevention_rate.")

        line=go.Figure()
        line.add_trace(go.Scatter(x=bdf["threshold"],y=bdf["net_savings"],mode="lines",name="net_savings"))
        line.add_trace(go.Scatter(x=bdf["threshold"],y=bdf["logistics_saved"],mode="lines",name="logistics_saved"))
        line.add_trace(go.Scatter(x=bdf["threshold"],y=bdf["lost_sales"],mode="lines",name="lost_sales"))
        line.add_vline(x=recommended_threshold,line_width=2,line_dash="dash",line_color="#d7263d")
        line.update_layout(title="Business Value by Threshold",xaxis_title="threshold",yaxis_title="amount",height=430)
        st.plotly_chart(line,use_container_width=True)

        rows=[]
        for pr in [0.5,0.6,0.7,0.8]:
            for lr in [0.03,0.05,0.1,0.15]:
                sbdf=_build_business_table(curve,total_orders,pr,lr,cost_per_return,intervention_cost,avg_order_value)
                s_best=sbdf.sort_values(["net_savings","roi","threshold"],ascending=[False,False,True]).iloc[0]
                rows.append({"prevention_rate":pr,"lost_sale_rate":lr,"net_savings":float(s_best["net_savings"])})
        scen=pd.DataFrame(rows)
        pivot=scen.pivot(index="prevention_rate",columns="lost_sale_rate",values="net_savings")
        heat=px.imshow(
            pivot,
            text_auto=".0f",
            aspect="auto",
            labels=dict(x="lost_sale_rate",y="prevention_rate",color="net_savings"),
            title="Scenario Heatmap (Net Savings)",
            color_continuous_scale="Blues"
        )
        heat.update_xaxes(side="bottom")
        heat.update_layout(height=760,margin=dict(l=10,r=10,t=70,b=30))
        st.plotly_chart(heat,use_container_width=True)

    _init_history_state()
    hist=st.session_state["prediction_history"]
    st.markdown("### Live Prediction Impact")
    if len(hist)==0:
        st.info("No predictions yet. Run single or batch prediction to populate live business impact.")
    else:
        h1,h2,h3,h4=st.columns(4)
        h1.metric("Scored Orders",int(len(hist)))
        h2.metric("High Risk Orders",int((hist["risk_level"]=="HIGH").sum()))
        h3.metric("Total Expected Loss",f"{hist['expected_loss'].sum():.2f}")
        h4.metric("Total Estimated Savings",f"{hist['estimated_savings'].sum():.2f}")
        seg=px.histogram(hist,x="risk_level",color="risk_level",title="Live Risk Distribution")
        st.plotly_chart(seg,use_container_width=True)
        st.dataframe(hist.tail(50),use_container_width=True)

    st.markdown("### Active Policy")
    if policy is None:
        st.warning("Policy file not found.")
    else:
        high=(policy.get("recommendation_bands",{}).get("high_risk",{}) or {})
        med=(policy.get("recommendation_bands",{}).get("medium_risk",{}) or {})
        low=(policy.get("recommendation_bands",{}).get("low_risk",{}) or {})
        st.write(f"- optimize_for: {policy.get('optimize_for')}")
        st.write(f"- recommended_threshold: {policy.get('recommended_threshold')}")
        st.write(f"- high_risk if probability >= {high.get('probability_min')} => {high.get('action')}")
        st.write(f"- medium_risk if probability >= {med.get('probability_min')} => {med.get('action')}")
        st.write(f"- low_risk if probability >= {low.get('probability_min')} => {low.get('action')}")

    ts=artifacts.get("threshold_summary")
    st.markdown("### Threshold Tuning Summary")
    if ts is None:
        st.info("No threshold summary found.")
    else:
        st.write(f"- threshold: {ts.get('threshold')}")
        st.write(f"- precision: {ts.get('precision')}")
        st.write(f"- recall: {ts.get('recall')}")
        st.write(f"- f1: {ts.get('f1')}")
        st.write(f"- optimize_for: {ts.get('optimize_for')}")

def render_batch_tab(api_url):
    st.subheader("Batch Prediction")
    st.caption("Upload raw or preprocessed csv. App auto-maps columns for prediction.")
    up=st.file_uploader("upload_csv",type=["csv"])
    if up is None:
        return
    raw_df=pd.read_csv(up)
    std_df,mapping,required=_standardize_batch_input(raw_df)
    std_df,corrections=_sanitize_batch_values(std_df)
    st.write("Preview (mapped input)")
    st.dataframe(std_df.head(10),use_container_width=True)

    if len(mapping)>0:
        st.success(f"Auto-mapped columns: {mapping}")
    corr_msgs=[f"{k}:{v}" for k,v in corrections.items() if v>0]
    if len(corr_msgs)>0:
        st.info("Auto-corrections applied -> " + ", ".join(corr_msgs))
    missing_after=[c for c in required if c not in std_df.columns]
    if len(missing_after)>0:
        st.warning(f"Missing columns after mapping: {missing_after}")

    if st.button("Run Batch Prediction",use_container_width=True):
        payload_cols=[
        "order_id","order_date","customer_type","product_category","unit_price","quantity","discount_percent",
        "payment_method","order_source","shipping_city","shipping_state","warehouse_origin","discount_code",
        "order_total","customer_order_count","customer_total_spent","customer_id_risk_rate"
        ]
        send_df=std_df[[c for c in payload_cols if c in std_df.columns]].copy()
        orders,fixed_count=_to_json_safe_records(send_df)
        if fixed_count>0:
            st.info(f"Auto fixed {fixed_count} non-JSON values (NaN/inf/empty).")
        result,err=api_post(f"{api_url}/batch_predict",{"orders":orders})
        if err:
            st.error(err)
            return
        out=pd.DataFrame(result["results"])
        k1,k2,k3,k4=st.columns(4)
        k1.metric("Total Orders",result["total_orders"])
        k2.metric("High Risk",result["high_risk_orders"])
        k3.metric("Medium Risk",result["medium_risk_orders"])
        k4.metric("Low Risk",result["low_risk_orders"])
        if len(out)>0:
            chart=px.histogram(out,x="risk_level",color="risk_level",title="Batch Risk Distribution")
            st.plotly_chart(chart,use_container_width=True)
            hist_cols=[c for c in ["order_id","return_probability","risk_level","action_code","estimated_savings","expected_loss"] if c in out.columns]
            _append_history(out[hist_cols].assign(source="batch"))
        st.dataframe(out,use_container_width=True)
        st.download_button("Download Results",out.to_csv(index=False).encode("utf-8"),file_name="batch_predictions.csv",mime="text/csv")

def render_about_tab(api_model_info):
    st.subheader("About")
    model_meta=api_model_info.get("model_metadata",{}) if api_model_info else {}
    st.markdown(
    """
This dashboard predicts return risk before shipping and recommends an action plan.
It is connected to FastAPI inference and uses the latest threshold policy from model tuning.
"""
    )
    st.markdown("### Model Snapshot")
    st.write(f"- model_type: {model_meta.get('model_type','NA')}")
    st.write(f"- test_auc: {model_meta.get('test_auc','NA')}")
    st.write(f"- recommended_threshold: {model_meta.get('recommended_threshold','NA')}")
    st.write(f"- threshold_precision: {model_meta.get('threshold_precision','NA')}")
    st.write(f"- threshold_recall: {model_meta.get('threshold_recall','NA')}")
    st.write(f"- threshold_f1: {model_meta.get('threshold_f1','NA')}")
    st.write(f"- net_savings: {model_meta.get('net_savings','NA')}")
    st.write(f"- roi: {model_meta.get('roi','NA')}")
    with st.expander("How to use this app",expanded=False):
        st.write("1. Use Predict tab for single-order decisions.")
        st.write("2. Use Batch tab to score uploaded files.")
        st.write("3. Review Business Dashboard for operational impact.")
        st.write("4. Review Analytics tab for model quality and feature behavior.")

def main():
    artifacts=load_artifacts()
    policy=artifacts.get("policy")
    ref_df=load_reference_data()
    _init_history_state()

    st.markdown("<div class='main-title'>Urban Threads Return Risk Dashboard</div>",unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Prediction + Business Impact + Model Insights</div>",unsafe_allow_html=True)

    api_url=st.sidebar.text_input("API URL",DEFAULT_API_URL)
    health,err=api_get(f"{api_url}/health")
    api_model_info=None
    if err:
        st.sidebar.error(f"API not ready: {err}")
    else:
        st.sidebar.success("API connected")
        st.sidebar.write(f"status={health.get('status')}")
        st.sidebar.write(f"policy_threshold={health.get('policy_threshold')}")
        api_model_info,_=api_get(f"{api_url}/model_info")
        if api_model_info is not None:
            md=api_model_info.get("model_metadata",{})
            st.sidebar.markdown("---")
            st.sidebar.markdown("### Model")
            st.sidebar.metric("Type",str(md.get("model_type","NA")))
            st.sidebar.metric("AUC",f"{float(md.get('test_auc',0.0)):.3f}" if md.get("test_auc") is not None else "NA")
            st.sidebar.metric("Threshold",f"{float(md.get('recommended_threshold',0.0)):.2f}" if md.get("recommended_threshold") is not None else "NA")

    tab1,tab2,tab3,tab4,tab5=st.tabs(["Predict","Batch","Analytics","Business Dashboard","About"])
    with tab1:
        render_predict_tab(api_url,policy,ref_df)
    with tab2:
        render_batch_tab(api_url)
    with tab3:
        render_analytics_tab(api_model_info,artifacts,policy,ref_df)
    with tab4:
        render_business_tab(artifacts,policy,ref_df)
    with tab5:
        render_about_tab(api_model_info)

if __name__=="__main__":
    main()
