from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from src.utils.logger_config import GetLogger
from src.models.business_policy import load_business_policy,apply_policy_to_probabilities

logger=GetLogger(__file__,file_path="modeling_pipeline").get_logger()

class RiskPredictor():
    # Initializes predictor with model and optional preprocessor artifacts
    def __init__(self,model_path:str="models/final_model.pkl",preprocessor_path:str="models/preprocessor.pkl",threshold:float=0.5,policy_path:str="outputs/models/threshold_policy.json"):
        self.model_path=Path(model_path)
        self.preprocessor_path=Path(preprocessor_path) if preprocessor_path is not None else None
        self.threshold=threshold
        self.policy_path=policy_path
        self.model=None
        self.preprocessor=None
        self.policy=None

    # Loads serialized model and preprocessor artifacts
    def load_artifacts(self):
        try:
            if not self.model_path.exists():
                raise FileNotFoundError(f"Model file not found:{self.model_path}")
            self.model=joblib.load(self.model_path)
            if self.preprocessor_path is not None and self.preprocessor_path.exists():
                self.preprocessor=joblib.load(self.preprocessor_path)
            self.policy=load_business_policy(self.policy_path)
            if self.policy is not None and self.policy.get("recommended_threshold") is not None:
                self.threshold=float(self.policy.get("recommended_threshold"))
            logger.info("Prediction artifacts loaded")
        except Exception as e:
            logger.exception(f"Failed during load_artifacts:{e}")
            raise

    # Converts inference input to dataframe format
    def _to_dataframe(self,input_data):
        if isinstance(input_data,pd.DataFrame):
            return input_data.copy()
        if isinstance(input_data,dict):
            return pd.DataFrame([input_data])
        raise TypeError("input_data must be pandas DataFrame or dict")

    # Applies preprocessor if available else assumes vectorized features
    def _prepare_features(self,df):
        x_df=df.copy()
        x_df=x_df.drop(columns=["target"],errors="ignore")
        if self.preprocessor is not None:
            x_vec=self.preprocessor.transform(x_df)
            try:
                feature_names=self.preprocessor.get_feature_names_out()
                x_ready=pd.DataFrame(x_vec,columns=feature_names,index=x_df.index)
            except Exception:
                x_ready=pd.DataFrame(x_vec,index=x_df.index)
        else:
            x_ready=x_df

        if hasattr(self.model,"feature_names_in_"):
            model_cols=list(self.model.feature_names_in_)
            for col in model_cols:
                if col not in x_ready.columns:
                    x_ready[col]=0.0
            x_ready=x_ready.reindex(columns=model_cols)
        return x_ready

    # Predicts risk labels and probabilities
    def predict(self,input_data,return_proba:bool=True,include_policy_labels:bool=True):
        try:
            if self.model is None:
                self.load_artifacts()
            df=self._to_dataframe(input_data)
            x_ready=self._prepare_features(df)

            if hasattr(self.model,"predict_proba"):
                proba=self.model.predict_proba(x_ready)[:,1]
            else:
                if hasattr(self.model,"decision_function"):
                    score=self.model.decision_function(x_ready)
                    proba=1/(1+np.exp(-score))
                else:
                    pred=self.model.predict(x_ready)
                    proba=np.asarray(pred,dtype=float)

            pred_label=(proba>=self.threshold).astype(int)
            out=pd.DataFrame({
            "risk_probability":proba,
            "predicted_label":pred_label
            },index=df.index)
            if include_policy_labels:
                policy_labels=apply_policy_to_probabilities(proba,index=df.index,policy=self.policy)
                out=pd.concat([out,policy_labels],axis=1)
            if return_proba:
                return out
            return out["predicted_label"]
        except Exception as e:
            logger.exception(f"Failed during predict:{e}")
            raise
