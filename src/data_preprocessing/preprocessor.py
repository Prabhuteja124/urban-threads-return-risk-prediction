from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler,FunctionTransformer
from sklearn.impute import SimpleImputer
from src.utils.logger_config import GetLogger

logger=GetLogger(__file__,file_path="data_pipeline").get_logger()

LEAKAGE_COLUMNS=[
"return_initiated",
"return_reason",
"return_received",
"refund_status",
"delivery_date",
"delivery_status"
]

IDENTIFIER_COLUMNS=[
"order_id",
"customer_id",
"product_sku",
"product_name",
"order_date",
"order_date_parsed"
]

DEFAULT_MULTICOLLINEAR_DROP=[
"order_value",
"value_per_item",
"is_new_customer",
"customer_avg_order_value",
"source_order_count"
]

DEFAULT_LOG_COLUMNS=[
"order_total",
"unit_price",
"quantity",
"discount_amount",
"customer_total_spent",
"category_order_count",
"payment_order_count"
]

# Applies safe log1p transformation after clipping negative values
def safe_log1p_transform(x):
    arr=np.asarray(x,dtype=float)
    arr=np.clip(arr,a_min=0,a_max=None)
    return np.log1p(arr)

# Converts boolean-like inputs into integer 0/1 values
def bool_to_int_transform(x):
    if isinstance(x,pd.DataFrame):
        out=x.copy()
        for col in out.columns:
            out[col]=out[col].astype(int)
        return out
    arr=np.asarray(x)
    return arr.astype(int)

class RiskPreprocessor():
    # Initializes preprocessing config for vector transformation
    def __init__(self,target_col:str="target",models_dir:str="models",drop_multicollinear:bool=True,multicollinear_drop_cols=None,log_columns=None):
        self.target_col=target_col
        self.models_dir=Path(models_dir)
        self.drop_multicollinear=drop_multicollinear
        self.multicollinear_drop_cols=multicollinear_drop_cols if multicollinear_drop_cols is not None else DEFAULT_MULTICOLLINEAR_DROP
        self.log_columns=log_columns if log_columns is not None else DEFAULT_LOG_COLUMNS
        self.pipeline=None
        self.feature_names_=None
        self.numeric_log_cols_=[]
        self.numeric_scale_cols_=[]
        self.categorical_cols_=[]
        self.bool_cols_=[]
        self.drop_cols_=[]

    # Loads train and test engineered datasets from paths
    def load_train_test(self,train_path,test_path):
        try:
            train_path=Path(train_path)
            test_path=Path(test_path)
            train_df=pd.read_csv(train_path)
            test_df=pd.read_csv(test_path)
            logger.info(f"Loaded train dataset:rows={len(train_df)},cols={train_df.shape[1]}")
            logger.info(f"Loaded test dataset:rows={len(test_df)},cols={test_df.shape[1]}")
            return train_df,test_df
        except Exception as e:
            logger.exception(f"Failed during load_train_test:{e}")
            raise

    # Determines columns for drop and transformer groups
    def _resolve_columns(self,df):
        x_df=df.drop(columns=[self.target_col],errors="ignore").copy()
        drop_cols=LEAKAGE_COLUMNS+IDENTIFIER_COLUMNS
        if self.drop_multicollinear:
            drop_cols=drop_cols+self.multicollinear_drop_cols
        drop_cols=[c for c in drop_cols if c in x_df.columns]
        x_df=x_df.drop(columns=drop_cols,errors="ignore")

        bool_cols=x_df.select_dtypes(include=["bool"]).columns.tolist()
        cat_cols=x_df.select_dtypes(include=["object","category"]).columns.tolist()
        num_cols=x_df.select_dtypes(include=["number"]).columns.tolist()

        log_cols=[c for c in self.log_columns if c in num_cols]
        scale_cols=[c for c in num_cols if c not in log_cols]

        self.drop_cols_=drop_cols
        self.numeric_log_cols_=log_cols
        self.numeric_scale_cols_=scale_cols
        self.categorical_cols_=cat_cols
        self.bool_cols_=bool_cols
        logger.info(f"Column groups resolved:log={len(log_cols)},scale={len(scale_cols)},categorical={len(cat_cols)},bool={len(bool_cols)},drop={len(drop_cols)}")
        return x_df

    # Builds column transformer pipeline with function transformers
    def _build_pipeline(self):
        log_pipe=Pipeline(steps=[
        ("imputer",SimpleImputer(strategy="median")),
        ("log",FunctionTransformer(safe_log1p_transform,validate=False,feature_names_out="one-to-one")),
        ("scaler",StandardScaler())
        ])

        scale_pipe=Pipeline(steps=[
        ("imputer",SimpleImputer(strategy="median")),
        ("scaler",StandardScaler())
        ])

        cat_pipe=Pipeline(steps=[
        ("imputer",SimpleImputer(strategy="most_frequent")),
        ("ohe",OneHotEncoder(handle_unknown="ignore",sparse_output=False))
        ])

        bool_pipe=Pipeline(steps=[
        ("to_int",FunctionTransformer(bool_to_int_transform,validate=False,feature_names_out="one-to-one")),
        ("imputer",SimpleImputer(strategy="most_frequent"))
        ])

        transformers=[]
        if len(self.numeric_log_cols_)>0:
            transformers.append(("log_numeric",log_pipe,self.numeric_log_cols_))
        if len(self.numeric_scale_cols_)>0:
            transformers.append(("scale_numeric",scale_pipe,self.numeric_scale_cols_))
        if len(self.categorical_cols_)>0:
            transformers.append(("cat_ohe",cat_pipe,self.categorical_cols_))
        if len(self.bool_cols_)>0:
            transformers.append(("bool_to_int",bool_pipe,self.bool_cols_))

        self.pipeline=ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=True
        )
        logger.info("ColumnTransformer pipeline built")

    # Fits pipeline on train data and transforms both train and test
    def fit_transform_train_test(self,train_df,test_df):
        try:
            if self.target_col not in train_df.columns or self.target_col not in test_df.columns:
                raise KeyError(f"Target column missing:{self.target_col}")

            x_train=self._resolve_columns(train_df)
            x_test=test_df.drop(columns=[self.target_col],errors="ignore").copy()
            x_test=x_test.drop(columns=self.drop_cols_,errors="ignore")

            y_train=train_df[self.target_col].copy()
            y_test=test_df[self.target_col].copy()

            self._build_pipeline()

            x_train_vec=self.pipeline.fit_transform(x_train)
            x_test_vec=self.pipeline.transform(x_test)
            self.feature_names_=self.pipeline.get_feature_names_out().tolist()

            x_train_df=pd.DataFrame(x_train_vec,columns=self.feature_names_,index=train_df.index)
            x_test_df=pd.DataFrame(x_test_vec,columns=self.feature_names_,index=test_df.index)

            logger.info(f"Vector transform completed:X_train={x_train_df.shape},X_test={x_test_df.shape}")
            return x_train_df,x_test_df,y_train,y_test
        except Exception as e:
            logger.exception(f"Failed during fit_transform_train_test:{e}")
            raise

    # Saves fitted preprocessor and metadata
    def save_artifacts(self,artifact_name:str="preprocessor.pkl",meta_name:str="preprocessor_metadata.json"):
        try:
            if self.pipeline is None:
                raise ValueError("Pipeline is not fitted")
            self.models_dir.mkdir(parents=True,exist_ok=True)
            pipeline_path=self.models_dir/artifact_name
            meta_path=self.models_dir/meta_name
            joblib.dump(self.pipeline,pipeline_path)
            metadata={
            "target_col":self.target_col,
            "drop_columns":self.drop_cols_,
            "numeric_log_columns":self.numeric_log_cols_,
            "numeric_scale_columns":self.numeric_scale_cols_,
            "categorical_columns":self.categorical_cols_,
            "bool_columns":self.bool_cols_,
            "feature_count":len(self.feature_names_) if self.feature_names_ is not None else 0
            }
            meta_path.write_text(json.dumps(metadata,indent=2),encoding="utf-8")
            logger.info(f"Preprocessor artifacts saved:{pipeline_path}")
            return pipeline_path,meta_path
        except Exception as e:
            logger.exception(f"Failed during save_artifacts:{e}")
            raise

    # Saves transformed vectors and target arrays
    def save_vectors(self,x_train,x_test,y_train,y_test,output_dir:str="data/Preprocessed"):
        try:
            output_dir=Path(output_dir)
            output_dir.mkdir(parents=True,exist_ok=True)
            x_train_path=output_dir/"X_train_vectorized.csv"
            x_test_path=output_dir/"X_test_vectorized.csv"
            y_train_path=output_dir/"y_train_vectorized.csv"
            y_test_path=output_dir/"y_test_vectorized.csv"
            x_train.to_csv(x_train_path,index=False)
            x_test.to_csv(x_test_path,index=False)
            y_train.to_frame(name=self.target_col).to_csv(y_train_path,index=False)
            y_test.to_frame(name=self.target_col).to_csv(y_test_path,index=False)
            logger.info("Vector files saved")
            return x_train_path,x_test_path,y_train_path,y_test_path
        except Exception as e:
            logger.exception(f"Failed during save_vectors:{e}")
            raise

    # Runs full preprocessing from train-test files to vector outputs
    def run(self,train_path,test_path,save_model_artifacts:bool=True,save_vector_files:bool=True,vector_output_dir:str="data/Preprocessed"):
        train_df,test_df=self.load_train_test(train_path,test_path)
        x_train,x_test,y_train,y_test=self.fit_transform_train_test(train_df,test_df)
        artifact_paths=None
        vector_paths=None
        if save_model_artifacts:
            artifact_paths=self.save_artifacts()
        if save_vector_files:
            vector_paths=self.save_vectors(x_train,x_test,y_train,y_test,output_dir=vector_output_dir)
        return {
        "X_train":x_train,
        "X_test":x_test,
        "y_train":y_train,
        "y_test":y_test,
        "artifact_paths":artifact_paths,
        "vector_paths":vector_paths
        }
