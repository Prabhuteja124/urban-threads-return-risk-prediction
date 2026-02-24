from pathlib import Path
import re
import pandas as pd
from pandas.errors import EmptyDataError,ParserError
from src.utils.logger_config import GetLogger
from src.data_preprocessing.schema import STANDARDIZED_COLUMNS

logger=GetLogger(__file__,file_path="data_pipeline").get_logger()

ALIAS_TO_STANDARD={
"orderid":"order_id",
"orderdate":"order_date",
"customerid":"customer_id",
"type":"customer_type",
"sku":"product_sku",
"category":"product_category",
"productname":"product_name",
"unitprice":"unit_price",
"qty":"quantity",
"quantity":"quantity",
"total":"order_total",
"discountcode":"discount_code",
"disc":"discount_percent",
"discpercent":"discount_percent",
"discountpercent":"discount_percent",
"payment":"payment_method",
"paymentmethod":"payment_method",
"source":"order_source",
"city":"shipping_city",
"state":"shipping_state",
"warehouse":"warehouse_origin",
"deldate":"delivery_date",
"deliverydate":"delivery_date",
"status":"delivery_status",
"return":"return_initiated",
"returninitiated":"return_initiated",
"reason":"return_reason",
"retrec":"return_received",
"returnreceived":"return_received",
"refund":"refund_status",
"refundstatus":"refund_status"
}

def _norm_col(name):
    return re.sub(r"[^a-z0-9]+","",str(name).strip().lower())

# Standardizes input column names to required schema using normalized-name matching
def _standardize_input_columns(df):
    data=df.copy()
    normalized=data.columns.to_series().map(_norm_col)
    if normalized.duplicated().any():
        dupes=normalized[normalized.duplicated()].unique().tolist()
        raise ValueError(f"Duplicate normalized column names detected:{dupes}")

    expected_norm={_norm_col(c):c for c in STANDARDIZED_COLUMNS}
    rename_map={}
    mapped_targets=[]
    for src_col in data.columns:
        key=_norm_col(src_col)
        if key in ALIAS_TO_STANDARD:
            target=ALIAS_TO_STANDARD[key]
            rename_map[src_col]=target
            mapped_targets.append(target)
            continue
        if key in expected_norm:
            target=expected_norm[key]
            rename_map[src_col]=target
            mapped_targets.append(target)

    if len(mapped_targets)!=len(set(mapped_targets)):
        raise ValueError("Multiple source columns map to same standardized column")

    missing=[c for c in STANDARDIZED_COLUMNS if c not in mapped_targets]
    if len(missing)>0:
        raise ValueError(f"Missing required columns:{missing}")

    data=data.rename(columns=rename_map)
    extra_cols=[c for c in data.columns if c not in STANDARDIZED_COLUMNS]
    if len(extra_cols)>0:
        logger.warning(f"Extra columns found and retained:{extra_cols}")
    return data

# Reads raw dataset,validates schema,and logs profiling details
def load_and_preview_data(file_path):
    try:
        file_path=Path(file_path)
        logger.info(f"Loading dataset from {file_path}")
        if not file_path.exists():
            raise FileNotFoundError(f"File not found:{file_path}")
        data=pd.read_csv(file_path)
        data=_standardize_input_columns(data)
        logger.info("Columns standardized to expected schema")
        rows,columns=data.shape
        logger.info(f"Dataset shape: rows={rows},columns={columns}")
        if "order_date" in data.columns:
            logger.info(f"Order date range: {data['order_date'].min()} to {data['order_date'].max()}")
        logger.debug(f"Column dtypes:\n{data.dtypes}")
        logger.debug(f"Sample rows:\n{data.head()}")
        return data
    except (FileNotFoundError,EmptyDataError,ParserError,PermissionError) as e:
        logger.exception(f"Failed to load dataset:{e}")
        raise
    except Exception as e:
        logger.exception(f"Unexpected error in load_and_preview_data:{e}")
        raise
