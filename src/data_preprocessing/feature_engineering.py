import pandas as pd
import numpy as np
from src.utils.logger_config import GetLogger

logger=GetLogger(__file__,file_path="data_pipeline").get_logger()

RISK_MAP_COLUMNS=[
"customer_id",
"product_category",
"payment_method",
"order_source",
"shipping_state",
"warehouse_origin"
]

LEAKAGE_COLUMNS=[
"return_initiated",
"return_reason",
"return_received",
"refund_status",
"delivery_date",
"delivery_status"
]

# Creates leakage-safe engineered features from preprocessed data
def create_features(df):
    try:
        if df is None:
            raise ValueError("Input dataframe is None")
        if not isinstance(df,pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")
        data=df.copy()
        logger.info("Creating engineered features")

        if "order_date" in data.columns:
            data["order_date_parsed"]=pd.to_datetime(data["order_date"],errors="coerce")
            data["day_of_week"]=data["order_date_parsed"].dt.dayofweek
            data["week_number"]=data["order_date_parsed"].dt.isocalendar().week.astype("int64")
            data["month"]=data["order_date_parsed"].dt.month
            data["is_weekend"]=(data["day_of_week"]>=5).astype(int)

        if all(col in data.columns for col in ["order_total","quantity","discount_percent"]):
            qty=data["quantity"].replace(0,np.nan)
            data["order_value"]=data["order_total"]
            data["value_per_item"]=data["order_total"]/qty
            data["discount_amount"]=data["order_total"]*(data["discount_percent"]/100)
            high_value_threshold=data["order_total"].quantile(0.75)
            data["is_high_value_order"]=(data["order_total"]>high_value_threshold).astype(int)
            data["is_heavy_discount"]=(data["discount_percent"]>20).astype(int)

        if "customer_id" in data.columns and "order_id" in data.columns:
            data["customer_order_count"]=data.groupby("customer_id")["order_id"].transform("count")
            data["is_new_customer"]=(data["customer_order_count"]==1).astype(int)

        if "customer_id" in data.columns and "order_total" in data.columns:
            data["customer_total_spent"]=data.groupby("customer_id")["order_total"].transform("sum")
            data["customer_avg_order_value"]=data.groupby("customer_id")["order_total"].transform("mean")

        if "product_category" in data.columns and "unit_price" in data.columns:
            data["category_avg_price"]=data.groupby("product_category")["unit_price"].transform("mean")
            data["category_order_count"]=data.groupby("product_category")["order_id"].transform("count")

        if "payment_method" in data.columns and "order_id" in data.columns:
            data["payment_order_count"]=data.groupby("payment_method")["order_id"].transform("count")

        if "order_source" in data.columns and "order_id" in data.columns:
            data["source_order_count"]=data.groupby("order_source")["order_id"].transform("count")

        if "payment_method" in data.columns:
            data["is_cod_payment"]=(data["payment_method"].astype(str).str.lower()=="cod").astype(int)

        if "order_source" in data.columns:
            data["is_instagram_source"]=(data["order_source"].astype(str).str.lower()=="instagram shop").astype(int)

        if "return_initiated" in data.columns:
            data["target"]=data["return_initiated"].astype(str).str.lower().eq("yes").astype(int)

        numeric_cols=data.select_dtypes(include=[np.number]).columns
        data.replace([np.inf,-np.inf],np.nan,inplace=True)
        for col in numeric_cols:
            if data[col].isnull().sum()>0:
                data[col]=data[col].fillna(data[col].median())

        object_cols=data.select_dtypes(include=["object"]).columns
        for col in object_cols:
            if data[col].isnull().sum()>0:
                mode_vals=data[col].mode()
                fill_val=mode_vals.iloc[0] if len(mode_vals)>0 else "unknown"
                data[col]=data[col].fillna(fill_val)

        logger.info(f"Feature engineering completed:rows={len(data)},cols={data.shape[1]}")
        return data
    except (ValueError,TypeError,KeyError) as e:
        logger.exception(f"Failed during create_features:{e}")
        raise
    except Exception as e:
        logger.exception(f"Unexpected error in create_features:{e}")
        raise

# Fits train-only risk maps for selected categorical columns
def fit_risk_maps(train_df,smoothing=10):
    try:
        if train_df is None:
            raise ValueError("Input dataframe is None")
        if "target" not in train_df.columns:
            raise KeyError("Required column missing:target")
        data=train_df.copy()
        global_rate=float(data["target"].mean())
        maps={}
        for col in RISK_MAP_COLUMNS:
            if col in data.columns:
                stats=data.groupby(col)["target"].agg(["sum","count"])
                smooth_rate=(stats["sum"]+(global_rate*smoothing))/(stats["count"]+smoothing)
                maps[col]=smooth_rate.to_dict()
        logger.info(f"Risk maps fitted for columns:{list(maps.keys())}")
        return {
        "global_rate":global_rate,
        "maps":maps,
        "fitted_rows":int(len(data)),
        "fitted_columns":list(maps.keys())
        }
    except (ValueError,KeyError) as e:
        logger.exception(f"Failed during fit_risk_maps:{e}")
        raise
    except Exception as e:
        logger.exception(f"Unexpected error in fit_risk_maps:{e}")
        raise

# Applies fitted risk maps to create leakage-safe risk rate features
def apply_risk_maps(df,risk_maps):
    try:
        if df is None:
            raise ValueError("Input dataframe is None")
        if not isinstance(risk_maps,dict):
            raise TypeError("risk_maps must be a dictionary")
        if "global_rate" not in risk_maps or "maps" not in risk_maps:
            raise KeyError("risk_maps must contain:global_rate,maps")
        global_rate=float(risk_maps.get("global_rate",0.0))
        maps=risk_maps.get("maps",{})
        data=df.copy()
        fitted_rows=int(risk_maps.get("fitted_rows",-1))
        if "target" in data.columns and fitted_rows>0 and len(data)==fitted_rows:
            logger.warning("Risk maps are being applied on a dataframe with target and matching fitted row count.Verify train-only fitting to avoid leakage")
        for col,mapping in maps.items():
            out_col=f"{col}_risk_rate"
            if col not in data.columns:
                logger.warning(f"Risk map key column missing in apply dataframe:{col}.Using global_rate fallback")
                data[out_col]=global_rate
                continue
            data[out_col]=data[col].map(mapping).fillna(global_rate)
        logger.info(f"Risk map application completed:rows={len(data)},cols={data.shape[1]}")
        return data
    except (ValueError,TypeError,KeyError) as e:
        logger.exception(f"Failed during apply_risk_maps:{e}")
        raise
    except Exception as e:
        logger.exception(f"Unexpected error in apply_risk_maps:{e}")
        raise

# Builds model-ready X,y by dropping leakage and identifier columns
def build_model_matrix(df,extra_drop_cols=None):
    try:
        if df is None:
            raise ValueError("Input dataframe is None")
        data=df.copy()
        if "target" in data.columns:
            y=data["target"].copy()
        elif "return_initiated" in data.columns:
            y=data["return_initiated"].astype(str).str.lower().eq("yes").astype(int)
            data["target"]=y
        else:
            raise KeyError("Required target source missing:target or return_initiated")

        drop_cols=[
        "target",
        "order_id",
        "customer_id",
        "product_sku",
        "product_name",
        "order_date",
        "order_date_parsed"
        ]+LEAKAGE_COLUMNS

        if extra_drop_cols:
            drop_cols=drop_cols+list(extra_drop_cols)

        X=data.drop(columns=drop_cols,errors="ignore")
        logger.info(f"Model matrix built:X_rows={len(X)},X_cols={X.shape[1]}")
        return X,y,data
    except (ValueError,TypeError,KeyError) as e:
        logger.exception(f"Failed during build_model_matrix:{e}")
        raise
    except Exception as e:
        logger.exception(f"Unexpected error in build_model_matrix:{e}")
        raise
