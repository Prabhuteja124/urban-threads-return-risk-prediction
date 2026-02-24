from pathlib import Path
from datetime import datetime
import json
import numpy as np
import pandas as pd
from src.utils.logger_config import GetLogger

logger=GetLogger(__file__,file_path="app_pipeline").get_logger()

class InferenceFeatureBuilder():
    # Builds one inference row aligned to the preprocessor input schema
    def __init__(self,reference_data_path:str="data/Preprocessed/train_engineered_features.csv",preprocessor_meta_path:str="models/preprocessor_metadata.json"):
        self.project_root=Path(__file__).resolve().parents[2]
        self.reference_data_path=self.project_root/reference_data_path
        self.preprocessor_meta_path=self.project_root/preprocessor_meta_path
        self.reference_df=None
        self.required_numeric_log=[]
        self.required_numeric_scale=[]
        self.required_categorical=[]
        self.required_bool=[]
        self.numeric_defaults={}
        self.categorical_defaults={}
        self.category_price_map={}
        self.category_count_map={}
        self.payment_count_map={}
        self.risk_maps={}
        self.customer_defaults={}
        self.order_total_median=0.0
        self._load_assets()

    # Loads reference dataset and preprocessor metadata
    def _load_assets(self):
        if not self.reference_data_path.exists():
            raise FileNotFoundError(f"Reference dataset not found:{self.reference_data_path}")
        if not self.preprocessor_meta_path.exists():
            raise FileNotFoundError(f"Preprocessor metadata not found:{self.preprocessor_meta_path}")

        self.reference_df=pd.read_csv(self.reference_data_path)
        meta=json.loads(self.preprocessor_meta_path.read_text(encoding="utf-8"))
        self.required_numeric_log=meta.get("numeric_log_columns",[])
        self.required_numeric_scale=meta.get("numeric_scale_columns",[])
        self.required_categorical=meta.get("categorical_columns",[])
        self.required_bool=meta.get("bool_columns",[])

        numeric_cols=self.required_numeric_log+self.required_numeric_scale
        for col in numeric_cols:
            if col in self.reference_df.columns:
                self.numeric_defaults[col]=float(self.reference_df[col].median())
            else:
                self.numeric_defaults[col]=0.0

        for col in self.required_categorical:
            if col in self.reference_df.columns and self.reference_df[col].notna().any():
                self.categorical_defaults[col]=str(self.reference_df[col].mode(dropna=True).iloc[0])
            else:
                self.categorical_defaults[col]="Unknown"

        if "product_category" in self.reference_df.columns and "category_avg_price" in self.reference_df.columns:
            tmp=self.reference_df.groupby("product_category",dropna=False)["category_avg_price"].median()
            self.category_price_map={str(k):float(v) for k,v in tmp.items()}
        if "product_category" in self.reference_df.columns and "category_order_count" in self.reference_df.columns:
            tmp=self.reference_df.groupby("product_category",dropna=False)["category_order_count"].median()
            self.category_count_map={str(k):float(v) for k,v in tmp.items()}
        if "payment_method" in self.reference_df.columns and "payment_order_count" in self.reference_df.columns:
            tmp=self.reference_df.groupby("payment_method",dropna=False)["payment_order_count"].median()
            self.payment_count_map={str(k):float(v) for k,v in tmp.items()}

        for risk_col,key_col in [
            ("product_category_risk_rate","product_category"),
            ("payment_method_risk_rate","payment_method"),
            ("order_source_risk_rate","order_source"),
            ("shipping_state_risk_rate","shipping_state"),
            ("warehouse_origin_risk_rate","warehouse_origin")
        ]:
            if risk_col in self.reference_df.columns and key_col in self.reference_df.columns:
                tmp=self.reference_df.groupby(key_col,dropna=False)[risk_col].median()
                self.risk_maps[risk_col]={str(k):float(v) for k,v in tmp.items()}
            else:
                self.risk_maps[risk_col]={}

        if "customer_type" in self.reference_df.columns:
            for ctype in ["New","Returning"]:
                mask=self.reference_df["customer_type"].astype(str).str.lower()==ctype.lower()
                part=self.reference_df[mask]
                if len(part)>0:
                    self.customer_defaults[ctype]={
                    "customer_order_count":float(part["customer_order_count"].median()) if "customer_order_count" in part.columns else 1.0,
                    "customer_total_spent":float(part["customer_total_spent"].median()) if "customer_total_spent" in part.columns else self.numeric_defaults.get("customer_total_spent",0.0),
                    "customer_id_risk_rate":float(part["customer_id_risk_rate"].median()) if "customer_id_risk_rate" in part.columns else self.numeric_defaults.get("customer_id_risk_rate",0.5)
                    }
        self.order_total_median=float(self.reference_df["order_total"].median()) if "order_total" in self.reference_df.columns else 0.0
        logger.info("InferenceFeatureBuilder assets loaded")

    # Gets mapped value with fallback default
    def _mapped_or_default(self,mapping,key,default_value):
        key_str=str(key)
        if key_str in mapping:
            return float(mapping[key_str])
        return float(default_value)

    # Converts optional numeric payload values safely with fallback
    def _as_float(self,value,default_value):
        if value is None:
            return float(default_value)
        if isinstance(value,str) and value.strip()=="":
            return float(default_value)
        try:
            return float(value)
        except Exception:
            return float(default_value)

    # Converts optional text payload values safely with fallback
    def _as_text(self,value,default_value):
        if value is None:
            return str(default_value)
        if isinstance(value,str) and value.strip()=="":
            return str(default_value)
        return str(value)

    # Builds a single-row dataframe ready for RiskPredictor
    def build_single(self,order_data:dict):
        row={}
        for col,val in self.numeric_defaults.items():
            row[col]=float(val)
        for col,val in self.categorical_defaults.items():
            row[col]=str(val)
        for col in self.required_bool:
            row[col]=False

        customer_type=self._as_text(order_data.get("customer_type"),row.get("customer_type","New"))
        product_category=self._as_text(order_data.get("product_category"),row.get("product_category","Tops"))
        payment_method=self._as_text(order_data.get("payment_method"),row.get("payment_method","UPI"))
        order_source=self._as_text(order_data.get("order_source"),row.get("order_source","Website"))
        shipping_state=self._as_text(order_data.get("shipping_state"),row.get("shipping_state","Maharashtra"))
        shipping_city=self._as_text(order_data.get("shipping_city"),row.get("shipping_city","Mumbai"))
        warehouse_origin=self._as_text(order_data.get("warehouse_origin"),row.get("warehouse_origin","Mumbai"))
        discount_code=self._as_text(order_data.get("discount_code"),row.get("discount_code","NONE"))
        unit_price=self._as_float(order_data.get("unit_price"),row.get("unit_price",1200.0))
        quantity=self._as_float(order_data.get("quantity"),row.get("quantity",1.0))
        discount_percent=self._as_float(order_data.get("discount_percent"),row.get("discount_percent",0.0))

        order_total=self._as_float(order_data.get("order_total"),unit_price*quantity)
        discount_amount=float(order_total*max(discount_percent,0.0)/100.0)

        order_date_raw=order_data.get("order_date")
        if order_date_raw:
            order_dt=pd.to_datetime(order_date_raw,errors="coerce")
            if pd.isna(order_dt):
                order_dt=pd.Timestamp(datetime.now().date())
        else:
            order_dt=pd.Timestamp(datetime.now().date())

        day_of_week=float(order_dt.dayofweek)
        week_number=float(order_dt.isocalendar().week)
        month=float(order_dt.month)
        is_weekend=float(1 if day_of_week>=5 else 0)
        is_heavy_discount=float(1 if discount_percent>=20 else 0)
        is_high_value=float(1 if order_total>=self.order_total_median else 0)
        is_cod_payment=float(1 if payment_method=="COD" else 0)
        is_instagram_source=float(1 if order_source=="Instagram Shop" else 0)

        customer_defaults=self.customer_defaults.get(customer_type,self.customer_defaults.get("New",{}))
        customer_order_count=self._as_float(order_data.get("customer_order_count"),customer_defaults.get("customer_order_count",1.0))
        customer_total_spent=self._as_float(order_data.get("customer_total_spent"),customer_defaults.get("customer_total_spent",order_total))
        customer_id_risk_rate=self._as_float(order_data.get("customer_id_risk_rate"),customer_defaults.get("customer_id_risk_rate",self.numeric_defaults.get("customer_id_risk_rate",0.5)))

        row.update({
        "customer_type":customer_type,
        "product_category":product_category,
        "discount_code":discount_code,
        "payment_method":payment_method,
        "order_source":order_source,
        "shipping_city":shipping_city,
        "shipping_state":shipping_state,
        "warehouse_origin":warehouse_origin,
        "unit_price":unit_price,
        "quantity":quantity,
        "order_total":order_total,
        "discount_percent":discount_percent,
        "discount_amount":discount_amount,
        "day_of_week":day_of_week,
        "week_number":week_number,
        "month":month,
        "is_weekend":is_weekend,
        "is_high_value_order":is_high_value,
        "is_heavy_discount":is_heavy_discount,
        "is_cod_payment":is_cod_payment,
        "is_instagram_source":is_instagram_source,
        "customer_order_count":customer_order_count,
        "customer_total_spent":customer_total_spent,
        "category_avg_price":self._mapped_or_default(self.category_price_map,product_category,self.numeric_defaults.get("category_avg_price",unit_price)),
        "category_order_count":self._mapped_or_default(self.category_count_map,product_category,self.numeric_defaults.get("category_order_count",1.0)),
        "payment_order_count":self._mapped_or_default(self.payment_count_map,payment_method,self.numeric_defaults.get("payment_order_count",1.0)),
        "customer_id_risk_rate":customer_id_risk_rate,
        "product_category_risk_rate":self._mapped_or_default(self.risk_maps.get("product_category_risk_rate",{}),product_category,self.numeric_defaults.get("product_category_risk_rate",0.5)),
        "payment_method_risk_rate":self._mapped_or_default(self.risk_maps.get("payment_method_risk_rate",{}),payment_method,self.numeric_defaults.get("payment_method_risk_rate",0.5)),
        "order_source_risk_rate":self._mapped_or_default(self.risk_maps.get("order_source_risk_rate",{}),order_source,self.numeric_defaults.get("order_source_risk_rate",0.5)),
        "shipping_state_risk_rate":self._mapped_or_default(self.risk_maps.get("shipping_state_risk_rate",{}),shipping_state,self.numeric_defaults.get("shipping_state_risk_rate",0.5)),
        "warehouse_origin_risk_rate":self._mapped_or_default(self.risk_maps.get("warehouse_origin_risk_rate",{}),warehouse_origin,self.numeric_defaults.get("warehouse_origin_risk_rate",0.5)),
        "order_total_mismatch_flag":bool(abs(order_total-(unit_price*quantity))>1.0)
        })

        for col in self.required_numeric_log+self.required_numeric_scale:
            row[col]=float(row.get(col,self.numeric_defaults.get(col,0.0)))
        for col in self.required_categorical:
            row[col]=str(row.get(col,self.categorical_defaults.get(col,"Unknown")))
        for col in self.required_bool:
            row[col]=bool(row.get(col,False))
        return pd.DataFrame([row])

    # Builds inference dataframe for a list of orders
    def build_batch(self,orders:list):
        rows=[]
        for obj in orders:
            rows.append(self.build_single(obj).iloc[0].to_dict())
        return pd.DataFrame(rows)
