from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV,StratifiedKFold
from src.models.evaluate_models import (
    evaluate_model,
    cross_validate_auc,
    build_comparison_table,
    evaluate_thresholds,
    select_best_threshold,
    build_business_impact_table,
    select_best_business_threshold,
    run_business_scenarios
)
from src.utils.logger_config import GetLogger

logger=GetLogger(__file__,file_path="modeling_pipeline").get_logger()

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE=True
except ImportError as e:
    XGB_AVAILABLE=False
    logger.warning(f"XGBoost import skipped:{e}.Install with: pip install xgboost")

class RiskModelTrainer():
    # Initializes modeling directories and random seed
    def __init__(self,model_dir:str="models",output_dir:str="outputs/models",random_state:int=42,drop_leakage_prone_features:bool=True):
        self.model_dir=Path(model_dir)
        self.output_dir=Path(output_dir)
        self.random_state=random_state
        self.drop_leakage_prone_features=drop_leakage_prone_features
        self.model_dir.mkdir(parents=True,exist_ok=True)
        self.output_dir.mkdir(parents=True,exist_ok=True)
        self.models={}
        self.trained_models={}
        self.tuned_models={}
        self.dropped_columns_=[]

    # Loads target vector safely from csv with column-name and value validation
    def _load_target_vector(self,y_path):
        y_df=pd.read_csv(y_path)
        if y_df.shape[1]==0:
            raise ValueError(f"No columns found in target file:{y_path}")
        if y_df.shape[1]==1:
            y=y_df.iloc[:,0]
        else:
            col_map={str(c).strip().lower():c for c in y_df.columns}
            target_col=None
            for name in ["target","return_flag","returnflag","label","y"]:
                if name in col_map:
                    target_col=col_map[name]
                    break
            if target_col is None:
                target_col=y_df.columns[0]
                logger.warning(f"Multiple columns found in target file:{y_path}.Using first column:{target_col}")
            y=y_df[target_col]

        if y.isna().any():
            raise ValueError(f"Target contains missing values:{y_path}")

        if y.dtype=="object":
            y_txt=y.astype(str).str.strip().str.lower()
            yes_no_mask=y_txt.isin(["yes","no"])
            true_false_mask=y_txt.isin(["true","false"])
            if yes_no_mask.all():
                y=y_txt.eq("yes").astype(int)
            elif true_false_mask.all():
                y=y_txt.eq("true").astype(int)
            else:
                y_num=pd.to_numeric(y,errors="raise")
                y=y_num.astype(int)
        else:
            y=pd.to_numeric(y,errors="raise").astype(int)

        uniq=sorted(pd.Series(y).dropna().unique().tolist())
        if len(uniq)>2:
            logger.warning(f"Target has more than two classes:{uniq}")
        return y.reset_index(drop=True)

    # Loads vectorized train-test datasets
    def load_vector_data(self,x_train_path,x_test_path,y_train_path,y_test_path):
        try:
            X_train=pd.read_csv(x_train_path)
            X_test=pd.read_csv(x_test_path)
            y_train=self._load_target_vector(y_train_path)
            y_test=self._load_target_vector(y_test_path)
            logger.info(f"Loaded vectors:X_train={X_train.shape},X_test={X_test.shape}")
            return X_train,X_test,y_train,y_test
        except Exception as e:
            logger.exception(f"Failed during load_vector_data:{e}")
            raise

    # Defines baseline model registry
    def _build_model_registry(self,y_train):
        pos_count=float((y_train==1).sum())
        neg_count=float((y_train==0).sum())
        scale_pos_weight=(neg_count/pos_count) if (pos_count>0 and neg_count>0) else 1.0
        if pos_count==0 or neg_count==0:
            logger.warning(f"Single-class target detected while building registry:pos={int(pos_count)},neg={int(neg_count)}.Using scale_pos_weight=1.0")
        registry={
        "LogisticRegression":LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            C=0.2,
            penalty="l2",
            random_state=self.random_state
        ),
        "RandomForest":RandomForestClassifier(
            n_estimators=250,
            max_depth=6,
            min_samples_split=20,
            min_samples_leaf=8,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=self.random_state
        )
        }
        if XGB_AVAILABLE:
            registry["XGBoost"]=XGBClassifier(
                n_estimators=250,
                learning_rate=0.03,
                max_depth=3,
                min_child_weight=5,
                subsample=0.7,
                colsample_bytree=0.7,
                reg_lambda=5.0,
                reg_alpha=1.0,
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=scale_pos_weight,
                random_state=self.random_state,
                n_jobs=-1
            )
        self.models=registry
        logger.info(f"Model registry built:{list(self.models.keys())}")

    # Drops leakage-prone or high-cardinality columns before training
    def _sanitize_features(self,X_train,X_test):
        if not self.drop_leakage_prone_features:
            return X_train,X_test
        patterns=[
        "customer_id_risk_rate",
        "product_category_risk_rate",
        "payment_method_risk_rate",
        "order_source_risk_rate",
        "shipping_state_risk_rate",
        "warehouse_origin_risk_rate",
        "cat_ohe__shipping_city_"
        ]
        drop_cols=[]
        for col in X_train.columns:
            if any(p in col for p in patterns):
                drop_cols.append(col)
        self.dropped_columns_=sorted(set(drop_cols))
        if len(self.dropped_columns_)>0:
            logger.info(f"Dropping leakage-prone features:{len(self.dropped_columns_)} columns")
            X_train=X_train.drop(columns=self.dropped_columns_,errors="ignore")
            X_test=X_test.drop(columns=self.dropped_columns_,errors="ignore")
        return X_train,X_test

    # Extracts and saves feature-importance table for supported models
    def _save_feature_importance(self,model_name,model,feature_names,file_suffix:str=""):
        try:
            if hasattr(model,"feature_importances_"):
                imp=pd.DataFrame({"feature":feature_names,"importance":model.feature_importances_}).sort_values("importance",ascending=False)
                imp_path=self.output_dir/f"{model_name.lower()}{file_suffix}_feature_importance.csv"
                imp.to_csv(imp_path,index=False)
                return imp
            if hasattr(model,"coef_"):
                vals=np.abs(model.coef_[0])
                imp=pd.DataFrame({"feature":feature_names,"importance":vals}).sort_values("importance",ascending=False)
                imp_path=self.output_dir/f"{model_name.lower()}{file_suffix}_feature_importance.csv"
                imp.to_csv(imp_path,index=False)
                return imp
            return None
        except Exception as e:
            logger.warning(f"Feature importance save skipped for {model_name}:{e}")
            return None

    # Defines grid-search parameter grids for each model
    def _get_param_grids(self):
        grids={
        "LogisticRegression":{
        "C":[0.05,0.1,0.2,0.5,1.0],
        "penalty":["l1","l2"],
        "solver":["liblinear"]
        },
        "RandomForest":{
        "n_estimators":[200,300,400],
        "max_depth":[4,6,8],
        "min_samples_split":[10,20],
        "min_samples_leaf":[4,8],
        "max_features":["sqrt"]
        }
        }
        if XGB_AVAILABLE:
            grids["XGBoost"]={
            "n_estimators":[200,300],
            "learning_rate":[0.03,0.05],
            "max_depth":[2,3],
            "min_child_weight":[3,5],
            "subsample":[0.7],
            "colsample_bytree":[0.7],
            "reg_lambda":[3.0,5.0]
            }
        return grids

    # Gets probability scores from model for threshold tuning
    def _predict_probabilities(self,model,X):
        if hasattr(model,"predict_proba"):
            return model.predict_proba(X)[:,1]
        if hasattr(model,"decision_function"):
            score=model.decision_function(X)
            return 1/(1+np.exp(-score))
        pred=model.predict(X)
        return np.asarray(pred,dtype=float)

    # Trains all registered models and returns comparison outputs
    def train_all(self,X_train,y_train,X_test,y_test,cv_folds=5):
        try:
            X_train,X_test=self._sanitize_features(X_train,X_test)
            self._build_model_registry(y_train)
            results=[]
            feature_importance={}

            for model_name,model in self.models.items():
                logger.info(f"Training model:{model_name}")
                t0=time.time()
                model.fit(X_train,y_train)
                elapsed=time.time()-t0

                metrics,y_pred,y_prob=evaluate_model(model_name,model,X_train,y_train,X_test,y_test)
                cv_mean,cv_std=cross_validate_auc(model,X_train,y_train,cv_folds=cv_folds,random_state=self.random_state)
                metrics["cv_auc_mean"]=cv_mean
                metrics["cv_auc_std"]=cv_std
                metrics["training_time_sec"]=elapsed

                model_path=self.model_dir/f"{model_name.lower()}_model.pkl"
                joblib.dump(model,model_path)
                metrics["model_path"]=str(model_path)
                self.trained_models[model_name]=model

                imp=self._save_feature_importance(model_name,model,X_train.columns.tolist(),file_suffix="")
                if imp is not None:
                    feature_importance[model_name]=imp

                results.append(metrics)
                logger.info(f"Completed:{model_name},test_auc={metrics['test_auc']:.4f},cv_auc={cv_mean:.4f}")

            comparison=build_comparison_table(results)
            comparison_path=self.output_dir/"model_comparison.csv"
            comparison.to_csv(comparison_path,index=False)

            best_row=comparison.iloc[0]
            best_model_name=str(best_row["model_name"])
            best_model=self.trained_models[best_model_name]
            final_path=self.model_dir/"final_model.pkl"
            joblib.dump(best_model,final_path)

            summary={
            "best_model_name":best_model_name,
            "best_test_auc":float(best_row["test_auc"]),
            "best_model_path":str(final_path),
            "models_trained":comparison["model_name"].tolist(),
            "comparison_path":str(comparison_path),
            "dropped_columns":self.dropped_columns_
            }
            summary_path=self.output_dir/"training_summary.json"
            summary_path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
            logger.info(f"Training pipeline completed:best_model={best_model_name}")

            return {
            "comparison":comparison,
            "results":results,
            "feature_importance":feature_importance,
            "best_model_name":best_model_name,
            "best_model":best_model,
            "best_model_path":final_path,
            "comparison_path":comparison_path,
            "summary_path":summary_path,
            "X_train_used":X_train,
            "X_test_used":X_test,
            "y_train_used":y_train,
            "y_test_used":y_test
            }
        except Exception as e:
            logger.exception(f"Failed during train_all:{e}")
            raise

    # Tunes models with GridSearchCV and evaluates tuned versions
    def tune_models_grid_search(self,X_train,y_train,X_test,y_test,cv_folds=5,n_jobs=-1):
        try:
            X_train,X_test=self._sanitize_features(X_train,X_test)
            self._build_model_registry(y_train)
            param_grids=self._get_param_grids()
            cv=StratifiedKFold(n_splits=cv_folds,shuffle=True,random_state=self.random_state)
            tuned_results=[]
            tuned_feature_importance={}

            for model_name,base_model in self.models.items():
                if model_name not in param_grids:
                    continue
                logger.info(f"GridSearch tuning started:{model_name}")
                t0=time.time()
                gs=GridSearchCV(
                    estimator=base_model,
                    param_grid=param_grids[model_name],
                    scoring="roc_auc",
                    cv=cv,
                    n_jobs=n_jobs,
                    verbose=0,
                    refit=True
                )
                gs.fit(X_train,y_train)
                tuned_model=gs.best_estimator_
                elapsed=time.time()-t0

                metrics,y_pred,y_prob=evaluate_model(f"{model_name}_Tuned",tuned_model,X_train,y_train,X_test,y_test)
                metrics["cv_auc_mean"]=float(gs.best_score_)
                metrics["cv_auc_std"]=float(gs.cv_results_["std_test_score"][gs.best_index_])
                metrics["training_time_sec"]=elapsed
                metrics["best_params"]=json.dumps(gs.best_params_)

                tuned_model_path=self.model_dir/f"{model_name.lower()}_tuned_model.pkl"
                joblib.dump(tuned_model,tuned_model_path)
                metrics["model_path"]=str(tuned_model_path)
                self.tuned_models[model_name]=tuned_model

                imp=self._save_feature_importance(model_name,tuned_model,X_train.columns.tolist(),file_suffix="_tuned")
                if imp is not None:
                    tuned_feature_importance[model_name]=imp

                tuned_results.append(metrics)
                logger.info(f"Tuning completed:{model_name},test_auc={metrics['test_auc']:.4f},best_cv_auc={metrics['cv_auc_mean']:.4f}")

            tuned_comparison=build_comparison_table(tuned_results)
            tuned_comparison_path=self.output_dir/"model_tuned_comparison.csv"
            tuned_comparison.to_csv(tuned_comparison_path,index=False)

            best_row=tuned_comparison.iloc[0]
            best_model_name=str(best_row["model_name"])
            original_name=best_model_name.replace("_Tuned","")
            best_model=self.tuned_models[original_name]
            tuned_final_path=self.model_dir/"final_tuned_model.pkl"
            joblib.dump(best_model,tuned_final_path)

            tuning_summary={
            "best_tuned_model_name":best_model_name,
            "best_tuned_test_auc":float(best_row["test_auc"]),
            "best_tuned_model_path":str(tuned_final_path),
            "tuned_models":tuned_comparison["model_name"].tolist(),
            "tuned_comparison_path":str(tuned_comparison_path),
            "dropped_columns":self.dropped_columns_
            }
            tuning_summary_path=self.output_dir/"tuning_summary.json"
            tuning_summary_path.write_text(json.dumps(tuning_summary,indent=2),encoding="utf-8")

            return {
            "comparison":tuned_comparison,
            "results":tuned_results,
            "feature_importance":tuned_feature_importance,
            "best_model_name":best_model_name,
            "best_model":best_model,
            "best_model_path":tuned_final_path,
            "comparison_path":tuned_comparison_path,
            "summary_path":tuning_summary_path
            }
        except Exception as e:
            logger.exception(f"Failed during tune_models_grid_search:{e}")
            raise

    # Runs baseline training and grid-search tuning then selects final best model
    def run_with_tuning(self,x_train_path="data/Preprocessed/X_train_vectorized.csv",x_test_path="data/Preprocessed/X_test_vectorized.csv",y_train_path="data/Preprocessed/y_train_vectorized.csv",y_test_path="data/Preprocessed/y_test_vectorized.csv",cv_folds=5,n_jobs=-1):
        X_train,X_test,y_train,y_test=self.load_vector_data(x_train_path,x_test_path,y_train_path,y_test_path)
        baseline=self.train_all(X_train,y_train,X_test,y_test,cv_folds=cv_folds)
        tuned=self.tune_models_grid_search(X_train,y_train,X_test,y_test,cv_folds=cv_folds,n_jobs=n_jobs)

        baseline_best=baseline["comparison"].iloc[0]
        tuned_best=tuned["comparison"].iloc[0]
        baseline_auc=float(baseline_best["test_auc"])
        tuned_auc=float(tuned_best["test_auc"])
        baseline_cv_auc=float(baseline_best["cv_auc_mean"])
        tuned_cv_auc=float(tuned_best["cv_auc_mean"])

        if tuned_cv_auc>=baseline_cv_auc:
            final_model=tuned["best_model"]
            final_model_name=str(tuned_best["model_name"])
            final_model_path=self.model_dir/"final_model.pkl"
            joblib.dump(final_model,final_model_path)
            selected_stage="tuned"
        else:
            final_model=baseline["best_model"]
            final_model_name=str(baseline_best["model_name"])
            final_model_path=self.model_dir/"final_model.pkl"
            joblib.dump(final_model,final_model_path)
            selected_stage="baseline"

        improvement_pct=((tuned_auc-baseline_auc)/baseline_auc)*100 if baseline_auc>0 else 0.0
        final_summary={
        "selection_metric":"cv_auc_mean",
        "selected_stage":selected_stage,
        "final_model_name":final_model_name,
        "final_model_path":str(final_model_path),
        "baseline_best_cv_auc":baseline_cv_auc,
        "tuned_best_cv_auc":tuned_cv_auc,
        "baseline_best_test_auc":baseline_auc,
        "tuned_best_test_auc":tuned_auc,
        "tuned_improvement_pct":improvement_pct
        }
        final_summary_path=self.output_dir/"final_selection_summary.json"
        final_summary_path.write_text(json.dumps(final_summary,indent=2),encoding="utf-8")

        return {
        "baseline":baseline,
        "tuned":tuned,
        "final_summary":final_summary,
        "final_summary_path":final_summary_path,
        "final_model_path":final_model_path
        }

    # Tunes probability threshold on test set and saves threshold artifacts
    def tune_threshold(self,model,X_test,y_test,optimize_for="f1",min_precision=None,min_recall=None):
        try:
            y_prob=self._predict_probabilities(model,X_test)
            threshold_df=evaluate_thresholds(y_test,y_prob)
            best_threshold=select_best_threshold(
                threshold_df=threshold_df,
                optimize_for=optimize_for,
                min_precision=min_precision,
                min_recall=min_recall
            )
            threshold_curve_path=self.output_dir/"threshold_tuning_curve.csv"
            threshold_df.to_csv(threshold_curve_path,index=False)

            threshold_summary_path=self.output_dir/"threshold_tuning_summary.json"
            threshold_summary_path.write_text(json.dumps(best_threshold,indent=2),encoding="utf-8")

            policy={
            "recommended_threshold":float(best_threshold["threshold"]),
            "optimize_for":str(optimize_for),
            "inputs":{
                "min_precision":None if min_precision is None else float(min_precision),
                "min_recall":None if min_recall is None else float(min_recall)
            },
            "recommendation_bands":{
                "high_risk":{"probability_min":float(min(0.95,best_threshold["threshold"]+0.20)),"action":"strong_intervention_pre_shipping"},
                "medium_risk":{"probability_min":float(best_threshold["threshold"]),"action":"light_intervention_pre_shipping"},
                "low_risk":{"probability_min":0.0,"action":"standard_fulfillment"}
            }
            }
            policy_path=self.output_dir/"threshold_policy.json"
            policy_path.write_text(json.dumps(policy,indent=2),encoding="utf-8")
            logger.info(f"Threshold tuning completed:threshold={best_threshold['threshold']:.2f},f1={best_threshold['f1']:.4f}")
            return {
            "threshold_table":threshold_df,
            "best_threshold":best_threshold,
            "curve_path":threshold_curve_path,
            "summary_path":threshold_summary_path,
            "policy_path":policy_path
            }
        except Exception as e:
            logger.exception(f"Failed during tune_threshold:{e}")
            raise

    # Tunes threshold using business objective and exports scenario analysis
    def tune_threshold_business(
        self,
        model,
        X_test,
        y_test,
        total_orders=None,
        prevention_rate=0.7,
        lost_sale_rate=0.05,
        cost_per_return=400.0,
        intervention_cost=30.0,
        avg_order_value=1200.0,
        min_precision=None,
        min_recall=None
    ):
        try:
            y_prob=self._predict_probabilities(model,X_test)
            threshold_df=evaluate_thresholds(y_test,y_prob)
            business_df=build_business_impact_table(
                threshold_df=threshold_df,
                total_orders=total_orders,
                prevention_rate=prevention_rate,
                lost_sale_rate=lost_sale_rate,
                cost_per_return=cost_per_return,
                intervention_cost=intervention_cost,
                avg_order_value=avg_order_value
            )
            best_threshold=select_best_business_threshold(
                business_df=business_df,
                min_precision=min_precision,
                min_recall=min_recall
            )

            scenario_df=run_business_scenarios(
                threshold_df=threshold_df,
                prevention_rates=(0.5,0.6,0.7,0.8),
                lost_sale_rates=(0.03,0.05,0.1,0.15),
                total_orders=total_orders,
                cost_per_return=cost_per_return,
                intervention_cost=intervention_cost,
                avg_order_value=avg_order_value
            )

            threshold_curve_path=self.output_dir/"threshold_tuning_curve.csv"
            business_curve_path=self.output_dir/"threshold_business_impact.csv"
            scenario_path=self.output_dir/"threshold_business_scenarios.csv"
            threshold_df.to_csv(threshold_curve_path,index=False)
            business_df.to_csv(business_curve_path,index=False)
            scenario_df.to_csv(scenario_path,index=False)

            policy={
            "recommended_threshold":float(best_threshold["threshold"]),
            "optimize_for":"net_savings",
            "inputs":{
                "prevention_rate":float(prevention_rate),
                "lost_sale_rate":float(lost_sale_rate),
                "cost_per_return":float(cost_per_return),
                "intervention_cost":float(intervention_cost),
                "avg_order_value":float(avg_order_value),
                "total_orders":None if total_orders is None else float(total_orders)
            },
            "recommendation_bands":{
                "high_risk":{"probability_min":float(min(0.95,best_threshold["threshold"]+0.20)),"action":"strong_intervention_pre_shipping"},
                "medium_risk":{"probability_min":float(best_threshold["threshold"]),"action":"light_intervention_pre_shipping"},
                "low_risk":{"probability_min":0.0,"action":"standard_fulfillment"}
            }
            }
            policy_path=self.output_dir/"threshold_policy.json"
            policy_path.write_text(json.dumps(policy,indent=2),encoding="utf-8")

            threshold_summary_path=self.output_dir/"threshold_tuning_summary.json"
            threshold_summary_path.write_text(json.dumps(best_threshold,indent=2),encoding="utf-8")
            logger.info(f"Business threshold tuning completed:threshold={best_threshold['threshold']:.2f},net_savings={best_threshold['net_savings']:.2f}")

            return {
            "threshold_table":threshold_df,
            "business_table":business_df,
            "scenario_table":scenario_df,
            "best_threshold":best_threshold,
            "curve_path":threshold_curve_path,
            "business_curve_path":business_curve_path,
            "scenario_path":scenario_path,
            "summary_path":threshold_summary_path,
            "policy_path":policy_path
            }
        except Exception as e:
            logger.exception(f"Failed during tune_threshold_business:{e}")
            raise

    # Runs baseline training,grid tuning,and threshold tuning for final model
    def run_full_pipeline(
        self,
        x_train_path="data/Preprocessed/X_train_vectorized.csv",
        x_test_path="data/Preprocessed/X_test_vectorized.csv",
        y_train_path="data/Preprocessed/y_train_vectorized.csv",
        y_test_path="data/Preprocessed/y_test_vectorized.csv",
        cv_folds=5,
        n_jobs=-1,
        optimize_for="f1",
        min_precision=None,
        min_recall=None,
        total_orders=None,
        prevention_rate=0.7,
        lost_sale_rate=0.05,
        cost_per_return=400.0,
        intervention_cost=30.0,
        avg_order_value=1200.0
    ):
        X_train_raw,X_test_raw,y_train,y_test=self.load_vector_data(x_train_path,x_test_path,y_train_path,y_test_path)
        tuning_result=self.run_with_tuning(
            x_train_path=x_train_path,
            x_test_path=x_test_path,
            y_train_path=y_train_path,
            y_test_path=y_test_path,
            cv_folds=cv_folds,
            n_jobs=n_jobs
        )
        final_model=joblib.load(tuning_result["final_model_path"])
        _,X_test_used=self._sanitize_features(X_train_raw,X_test_raw)
        if optimize_for=="net_savings":
            threshold_result=self.tune_threshold_business(
                model=final_model,
                X_test=X_test_used,
                y_test=y_test,
                total_orders=total_orders,
                prevention_rate=prevention_rate,
                lost_sale_rate=lost_sale_rate,
                cost_per_return=cost_per_return,
                intervention_cost=intervention_cost,
                avg_order_value=avg_order_value,
                min_precision=min_precision,
                min_recall=min_recall
            )
        else:
            threshold_result=self.tune_threshold(
                model=final_model,
                X_test=X_test_used,
                y_test=y_test,
                optimize_for=optimize_for,
                min_precision=min_precision,
                min_recall=min_recall
            )
        final_summary=tuning_result["final_summary"]|{"recommended_threshold":threshold_result["best_threshold"]["threshold"]}
        final_summary_path=self.output_dir/"final_selection_summary.json"
        final_summary_path.write_text(json.dumps(final_summary,indent=2),encoding="utf-8")

        return {
        "tuning_result":tuning_result,
        "threshold_result":threshold_result,
        "final_summary":final_summary,
        "final_summary_path":final_summary_path
        }

    # Runs full modeling pipeline from vector files
    def run(self,x_train_path="data/Preprocessed/X_train_vectorized.csv",x_test_path="data/Preprocessed/X_test_vectorized.csv",y_train_path="data/Preprocessed/y_train_vectorized.csv",y_test_path="data/Preprocessed/y_test_vectorized.csv",cv_folds=5):
        X_train,X_test,y_train,y_test=self.load_vector_data(x_train_path,x_test_path,y_train_path,y_test_path)
        return self.train_all(X_train,y_train,X_test,y_test,cv_folds=cv_folds)
