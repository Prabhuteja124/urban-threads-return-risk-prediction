import pandas as pd
import pytest
from src.data_preprocessing.data_ingestion import load_and_preview_data
from src.data_preprocessing.schema import STANDARDIZED_COLUMNS


def test_load_and_preview_data_standardizes_alias_columns(tmp_path):
    df=pd.DataFrame([{
    "Order ID":"UT-1",
    "Order Date":"2024-10-10",
    "Customer ID":"C1",
    "Type":"New",
    "SKU":"SKU-1",
    "Category":"Tops",
    "Product Name":"Top A",
    "Unit Price":1000,
    "Qty":1,
    "Total":1000,
    "Discount Code":"NONE",
    "Disc %":0,
    "Payment":"UPI",
    "Source":"Website",
    "City":"Mumbai",
    "State":"Maharashtra",
    "Warehouse":"Mumbai",
    "Del Date":"2024-10-15",
    "Status":"Delivered",
    "Return?":"No",
    "Reason":"",
    "Ret Rec":"",
    "Refund":"Not Applicable"
    }])
    csv_path=tmp_path/"sample.csv"
    df.to_csv(csv_path,index=False)
    out=load_and_preview_data(csv_path)
    assert all(col in out.columns for col in STANDARDIZED_COLUMNS)
    assert out.loc[0,"customer_type"]=="New"
    assert out.loc[0,"quantity"]==1
    assert out.loc[0,"discount_percent"]==0


def test_load_and_preview_data_raises_on_missing_required_columns(tmp_path):
    bad_df=pd.DataFrame([{
    "Order ID":"UT-1",
    "Order Date":"2024-10-10"
    }])
    csv_path=tmp_path/"bad.csv"
    bad_df.to_csv(csv_path,index=False)
    with pytest.raises(ValueError):
        load_and_preview_data(csv_path)

