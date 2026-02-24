import pandas as pd
from src.utils.logger_config import GetLogger

logger=GetLogger(__file__,file_path="data_pipeline").get_logger()

# Cleans records,standardizes fields,and applies governance rules
def apply_cleaning_rules(df,strict_q4=True):
    try:
        if df is None:
            raise ValueError("Input dataframe is None")
        if not isinstance(df,pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")
        logger.info("Applying data governance rules")
        data=df.copy()
        date_columns=["order_date","delivery_date","return_received"]
        for col in date_columns:
            if col in data.columns:
                data[col]=pd.to_datetime(data[col],errors="coerce")
        if "customer_type" in data.columns:
            data["customer_type"]=data["customer_type"].astype(str).str.strip().str.capitalize()
        if "delivery_status" in data.columns:
            data["delivery_status"]=(data["delivery_status"].astype(str).str.strip().str.capitalize().replace({"Delievered":"Delivered"}))
        if "return_initiated" in data.columns:
            data["return_initiated"]=data["return_initiated"].astype(str).str.strip().str.capitalize()
        if "quantity" in data.columns:
            invalid_qty_count=(data["quantity"]<0).sum()
            if invalid_qty_count>0:
                data.loc[data["quantity"]<0,"quantity"]=1
                logger.info(f"Corrected invalid quantity values: {invalid_qty_count}")
        if strict_q4 and "order_date" in data.columns:
            q4_start=pd.Timestamp("2024-10-01")
            q4_end=pd.Timestamp("2024-12-31")
            initial_count=len(data)
            data=data[(data["order_date"]>=q4_start)&(data["order_date"]<=q4_end)].copy()
            removed_count=initial_count-len(data)
            logger.info(f"Q4 enforcement applied: removed={removed_count},retained={len(data)}")
        if "order_id" in data.columns:
            duplicate_count=data.duplicated("order_id").sum()
            logger.info(f"Duplicate order IDs detected: {duplicate_count}")
        if all(col in data.columns for col in ["unit_price","quantity","discount_percent","order_total"]):
            calculated_total=data["unit_price"]*data["quantity"]*(1-data["discount_percent"]/100)
            tolerance=1
            mismatch_mask=(calculated_total-data["order_total"]).abs()>tolerance
            data["order_total_mismatch_flag"]=mismatch_mask
            logger.info(f"Order total mismatches flagged: {mismatch_mask.sum()}")
        if all(col in data.columns for col in ["order_date","delivery_date"]):
            invalid_dates=(data["delivery_date"]<data["order_date"]).sum()
            logger.info(f"Delivery before order cases: {invalid_dates}")
        if all(col in data.columns for col in ["return_initiated","return_reason"]):
            missing_reason=((data["return_initiated"].str.lower()=="yes")&(data["return_reason"].isna())).sum()
            logger.info(f"Return without reason cases: {missing_reason}")
        logger.info("Data governance completed")
        return data
    except (ValueError,TypeError,KeyError) as e:
        logger.exception(f"Failed during apply_cleaning_rules:{e}")
        raise
    except Exception as e:
        logger.exception(f"Unexpected error in apply_cleaning_rules:{e}")
        raise
