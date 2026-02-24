from src.utils.logger_config import GetLogger

logger=GetLogger(__file__,file_path="data_pipeline").get_logger()

# Filters dataset to delivered orders and logs return diagnostics
def filter_delivered_orders(df):
    try:
        if df is None:
            raise ValueError("Input dataframe is None")
        if "delivery_status" not in df.columns:
            raise KeyError("Required column missing:delivery_status")
        if "return_initiated" not in df.columns:
            raise KeyError("Required column missing:return_initiated")
        logger.info("Running delivery status analysis")
        total_records=len(df)
        status_counts=df["delivery_status"].value_counts(dropna=False)
        for status,count in status_counts.items():
            percentage=(count/total_records)*100 if total_records>0 else 0
            logger.info(f"Delivery status={status},count={count},percentage={percentage:.2f}")
        logger.info("Running return-rate analysis by delivery status")
        for status in df["delivery_status"].dropna().unique():
            status_df=df[df["delivery_status"]==status]
            if len(status_df)>0:
                return_rate=status_df["return_initiated"].astype(str).str.lower().eq("yes").mean()*100
                logger.info(f"Status={status},return_rate={return_rate:.2f},orders={len(status_df)}")
        delivered_df=df[df["delivery_status"].astype(str).str.lower()=="delivered"].copy()
        predictable_orders=len(delivered_df)
        predictable_percentage=(predictable_orders/total_records)*100 if total_records>0 else 0
        delivered_return_rate=delivered_df["return_initiated"].astype(str).str.lower().eq("yes").mean()*100 if predictable_orders>0 else 0
        logger.info(f"Prediction-ready dataset: delivered_orders={predictable_orders},percentage={predictable_percentage:.2f},return_rate={delivered_return_rate:.2f}")
        return delivered_df
    except (ValueError,KeyError) as e:
        logger.exception(f"Failed during filter_delivered_orders:{e}")
        raise
    except Exception as e:
        logger.exception(f"Unexpected error in filter_delivered_orders:{e}")
        raise
