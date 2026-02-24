from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import chi2_contingency
from src.utils.logger_config import GetLogger

logger=GetLogger(__file__,file_path="eda_pipeline").get_logger()
sns.set_theme(style="whitegrid")

LEAKAGE_COLUMNS=["return_initiated","return_reason","return_received","refund_status","delivery_date","delivery_status"]
ID_COLUMNS=["order_id","customer_id","product_sku","product_name"]

# Creates output directory for EDA artifacts
def ensure_output_dir(output_dir):
    path=Path(output_dir)
    path.mkdir(parents=True,exist_ok=True)
    return path

# Loads train and optional test engineered datasets for EDA
def load_eda_dataset(train_path,test_path=None):
    try:
        train_path=Path(train_path)
        if not train_path.exists():
            raise FileNotFoundError(f"Train file not found:{train_path}")
        train_df=pd.read_csv(train_path)
        train_df["data_split"]="train"
        if test_path:
            test_path=Path(test_path)
            if not test_path.exists():
                raise FileNotFoundError(f"Test file not found:{test_path}")
            test_df=pd.read_csv(test_path)
            test_df["data_split"]="test"
            data=pd.concat([train_df,test_df],ignore_index=True)
        else:
            data=train_df.copy()
        logger.info(f"EDA dataset loaded:rows={len(data)},cols={data.shape[1]}")
        return data
    except Exception as e:
        logger.exception(f"Failed during load_eda_dataset:{e}")
        raise

# Creates basic EDA overview metrics
def get_eda_overview(df,target_col="target"):
    try:
        out={
        "rows":int(len(df)),
        "columns":int(df.shape[1]),
        "numeric_columns":int(len(df.select_dtypes(include=[np.number]).columns)),
        "categorical_columns":int(len(df.select_dtypes(include=["object","category"]).columns)),
        "missing_values":int(df.isnull().sum().sum())
        }
        if target_col in df.columns:
            out["target_rate_pct"]=round(float(df[target_col].mean()*100),2)
            out["target_0_count"]=int((df[target_col]==0).sum())
            out["target_1_count"]=int((df[target_col]==1).sum())
        return out
    except Exception as e:
        logger.exception(f"Failed during get_eda_overview:{e}")
        raise

# Runs univariate analysis for numerical features
def univariate_numeric_analysis(df,output_dir,target_col="target",max_features=12):
    try:
        output_dir=ensure_output_dir(output_dir)
        num_cols=df.select_dtypes(include=[np.number]).columns.tolist()
        exclude=[target_col]+ID_COLUMNS
        num_cols=[c for c in num_cols if c not in exclude]
        if len(num_cols)==0:
            return pd.DataFrame()
        selected=num_cols[:max_features]
        n_cols=3
        n_rows=math.ceil(len(selected)/n_cols)
        fig=plt.figure(figsize=(6*n_cols,4.5*n_rows))
        for i,col in enumerate(selected,start=1):
            ax=plt.subplot(n_rows,n_cols,i)
            sns.histplot(df[col],bins=30,kde=True,ax=ax,color="#4C72B0")
            ax.set_title(col)
        plt.tight_layout()
        fig_path=output_dir/"univariate_numeric_distributions.png"
        plt.savefig(fig_path,dpi=300,bbox_inches="tight")
        plt.close(fig)

        summary=df[selected].describe().T.reset_index().rename(columns={"index":"feature"})
        summary_path=output_dir/"univariate_numeric_summary.csv"
        summary.to_csv(summary_path,index=False)
        logger.info(f"Univariate numeric analysis completed:features={len(selected)}")
        return summary
    except Exception as e:
        logger.exception(f"Failed during univariate_numeric_analysis:{e}")
        raise

# Runs univariate analysis for categorical features
def univariate_categorical_analysis(df,output_dir,top_n=10,max_features=10):
    try:
        output_dir=ensure_output_dir(output_dir)
        cat_cols=df.select_dtypes(include=["object","category"]).columns.tolist()
        cat_cols=[c for c in cat_cols if c not in ["data_split"]+LEAKAGE_COLUMNS+ID_COLUMNS]
        selected=cat_cols[:max_features]
        if len(selected)==0:
            return pd.DataFrame()

        records=[]
        n_cols=2
        n_rows=math.ceil(len(selected)/n_cols)
        fig=plt.figure(figsize=(8*n_cols,5*n_rows))
        for i,col in enumerate(selected,start=1):
            ax=plt.subplot(n_rows,n_cols,i)
            freq=df[col].value_counts(dropna=False).head(top_n)
            sns.barplot(x=freq.values,y=freq.index,ax=ax,palette="viridis")
            ax.set_title(col)
            ax.set_xlabel("count")
            ax.set_ylabel("")
            for k,v in freq.items():
                records.append({"feature":col,"category":str(k),"count":int(v),"pct":round(float(v/len(df)*100),2)})
        plt.tight_layout()
        fig_path=output_dir/"univariate_categorical_distributions.png"
        plt.savefig(fig_path,dpi=300,bbox_inches="tight")
        plt.close(fig)

        summary=pd.DataFrame(records)
        summary_path=output_dir/"univariate_categorical_summary.csv"
        summary.to_csv(summary_path,index=False)
        logger.info(f"Univariate categorical analysis completed:features={len(selected)}")
        return summary
    except Exception as e:
        logger.exception(f"Failed during univariate_categorical_analysis:{e}")
        raise

# Runs bivariate analysis for categorical features vs target
def bivariate_categorical_target_analysis(df,output_dir,target_col="target",features=None):
    try:
        if target_col not in df.columns:
            raise KeyError(f"Target column not found:{target_col}")
        output_dir=ensure_output_dir(output_dir)
        if features is None:
            features=["product_category","payment_method","order_source","customer_type","shipping_state","is_new_customer","is_cod_payment","is_high_value_order","is_heavy_discount"]
        features=[c for c in features if c in df.columns]

        records=[]
        n_cols=2
        n_rows=math.ceil(len(features)/n_cols) if len(features)>0 else 1
        fig=plt.figure(figsize=(8*n_cols,5*n_rows))
        for i,col in enumerate(features,start=1):
            ax=plt.subplot(n_rows,n_cols,i)
            grp=df.groupby(col)[target_col].agg(["mean","count"]).reset_index().sort_values("mean",ascending=False)
            grp["return_rate_pct"]=grp["mean"]*100
            sns.barplot(data=grp,x="return_rate_pct",y=col,ax=ax,palette="magma")
            ax.axvline(df[target_col].mean()*100,color="red",linestyle="--",linewidth=1)
            ax.set_title(f"{col} vs {target_col}")
            ax.set_xlabel("return_rate_pct")
            ax.set_ylabel("")
            for _,row in grp.iterrows():
                records.append({"feature":col,"category":str(row[col]),"return_rate_pct":round(float(row["return_rate_pct"]),2),"count":int(row["count"])})
        if len(features)>0:
            plt.tight_layout()
            fig_path=output_dir/"bivariate_categorical_vs_target.png"
            plt.savefig(fig_path,dpi=300,bbox_inches="tight")
            plt.close(fig)

        summary=pd.DataFrame(records)
        summary_path=output_dir/"bivariate_categorical_vs_target.csv"
        summary.to_csv(summary_path,index=False)
        logger.info(f"Bivariate categorical analysis completed:features={len(features)}")
        return summary
    except Exception as e:
        logger.exception(f"Failed during bivariate_categorical_target_analysis:{e}")
        raise

# Runs bivariate analysis for numerical features vs target
def bivariate_numeric_target_analysis(df,output_dir,target_col="target",max_features=12):
    try:
        if target_col not in df.columns:
            raise KeyError(f"Target column not found:{target_col}")
        output_dir=ensure_output_dir(output_dir)
        num_cols=df.select_dtypes(include=[np.number]).columns.tolist()
        exclude=[target_col]+ID_COLUMNS
        num_cols=[c for c in num_cols if c not in exclude]
        selected=num_cols[:max_features]
        if len(selected)==0:
            return pd.DataFrame()

        n_cols=3
        n_rows=math.ceil(len(selected)/n_cols)
        fig=plt.figure(figsize=(6*n_cols,4.5*n_rows))
        stats_rows=[]

        for i,col in enumerate(selected,start=1):
            ax=plt.subplot(n_rows,n_cols,i)
            sns.boxplot(data=df,x=target_col,y=col,ax=ax,palette="Set2")
            ax.set_title(col)
            g0=df[df[target_col]==0][col].dropna()
            g1=df[df[target_col]==1][col].dropna()
            if len(g0)>1 and len(g1)>1:
                t_stat,p_val=stats.ttest_ind(g0,g1,equal_var=False)
            else:
                t_stat,p_val=np.nan,np.nan
            stats_rows.append({
            "feature":col,
            "mean_target_0":round(float(g0.mean()),4) if len(g0)>0 else np.nan,
            "mean_target_1":round(float(g1.mean()),4) if len(g1)>0 else np.nan,
            "t_stat":round(float(t_stat),4) if pd.notna(t_stat) else np.nan,
            "p_value":round(float(p_val),6) if pd.notna(p_val) else np.nan
            })

        plt.tight_layout()
        fig_path=output_dir/"bivariate_numeric_vs_target.png"
        plt.savefig(fig_path,dpi=300,bbox_inches="tight")
        plt.close(fig)

        summary=pd.DataFrame(stats_rows)
        summary_path=output_dir/"bivariate_numeric_vs_target.csv"
        summary.to_csv(summary_path,index=False)
        logger.info(f"Bivariate numeric analysis completed:features={len(selected)}")
        return summary
    except Exception as e:
        logger.exception(f"Failed during bivariate_numeric_target_analysis:{e}")
        raise

# Runs correlation analysis and saves heatmap
def correlation_analysis(df,output_dir,target_col="target",top_k=20):
    try:
        output_dir=ensure_output_dir(output_dir)
        num_cols=df.select_dtypes(include=[np.number]).columns.tolist()
        num_cols=[c for c in num_cols if c not in ID_COLUMNS]
        corr=df[num_cols].corr(numeric_only=True)
        if target_col not in corr.columns:
            raise KeyError(f"Target column not in numeric correlation matrix:{target_col}")
        target_corr=corr[target_col].drop(target_col).sort_values(key=np.abs,ascending=False)
        top_features=target_corr.head(top_k).index.tolist()
        heat_cols=top_features+[target_col]
        heat_df=df[heat_cols].corr(numeric_only=True)

        plt.figure(figsize=(12,10))
        sns.heatmap(heat_df,annot=True,fmt=".2f",cmap="coolwarm",center=0)
        plt.title("top_feature_correlation_heatmap")
        plt.tight_layout()
        fig_path=output_dir/"correlation_heatmap_top_features.png"
        plt.savefig(fig_path,dpi=300,bbox_inches="tight")
        plt.close()

        summary=target_corr.reset_index()
        summary.columns=["feature","correlation_with_target"]
        summary_path=output_dir/"target_correlation_summary.csv"
        summary.to_csv(summary_path,index=False)
        logger.info(f"Correlation analysis completed:features={len(summary)}")
        return summary
    except Exception as e:
        logger.exception(f"Failed during correlation_analysis:{e}")
        raise

# Runs chi-square significance test for categorical features
def categorical_significance_analysis(df,output_dir,target_col="target",max_features=12):
    try:
        output_dir=ensure_output_dir(output_dir)
        if target_col not in df.columns:
            raise KeyError(f"Target column not found:{target_col}")
        cat_cols=df.select_dtypes(include=["object","category"]).columns.tolist()
        cat_cols=[c for c in cat_cols if c not in ["data_split"]+LEAKAGE_COLUMNS+ID_COLUMNS]
        selected=cat_cols[:max_features]
        rows=[]
        for col in selected:
            tbl=pd.crosstab(df[col],df[target_col])
            if tbl.shape[0]<2 or tbl.shape[1]<2:
                continue
            chi2,pval,dof,_=chi2_contingency(tbl)
            rows.append({"feature":col,"chi2":round(float(chi2),4),"p_value":round(float(pval),6),"significant":bool(pval<0.05)})
        summary=pd.DataFrame(rows).sort_values("p_value",ascending=True)
        summary_path=output_dir/"categorical_significance.csv"
        summary.to_csv(summary_path,index=False)
        logger.info(f"Categorical significance analysis completed:features={len(summary)}")
        return summary
    except Exception as e:
        logger.exception(f"Failed during categorical_significance_analysis:{e}")
        raise

# Builds risk segment table from key engineered features
def risk_segment_analysis(df,target_col="target"):
    try:
        if target_col not in df.columns:
            raise KeyError(f"Target column not found:{target_col}")
        rec=[]
        def add_row(name,mask):
            seg=df[mask]
            if len(seg)==0:
                rec.append({"segment":name,"count":0,"return_rate_pct":0.0})
            else:
                rec.append({"segment":name,"count":int(len(seg)),"return_rate_pct":round(float(seg[target_col].mean()*100),2)})

        if "is_new_customer" in df.columns:
            add_row("new_customer",df["is_new_customer"]==1)
            add_row("returning_customer",df["is_new_customer"]==0)
        if "is_cod_payment" in df.columns:
            add_row("cod_payment",df["is_cod_payment"]==1)
            add_row("non_cod_payment",df["is_cod_payment"]==0)
        if "is_heavy_discount" in df.columns:
            add_row("heavy_discount",df["is_heavy_discount"]==1)
            add_row("non_heavy_discount",df["is_heavy_discount"]==0)
        if "is_high_value_order" in df.columns:
            add_row("high_value_order",df["is_high_value_order"]==1)
            add_row("non_high_value_order",df["is_high_value_order"]==0)

        out=pd.DataFrame(rec).sort_values("return_rate_pct",ascending=False).reset_index(drop=True)
        return out
    except Exception as e:
        logger.exception(f"Failed during risk_segment_analysis:{e}")
        raise

# Runs full EDA pipeline and saves analysis artifacts
def run_eda_pipeline(train_path,test_path=None,output_dir="outputs/eda",target_col="target"):
    try:
        output_dir=ensure_output_dir(output_dir)
        df=load_eda_dataset(train_path,test_path)

        overview=get_eda_overview(df,target_col=target_col)
        (output_dir/"eda_overview.json").write_text(json.dumps(overview,indent=2),encoding="utf-8")

        num_uni=univariate_numeric_analysis(df,output_dir,target_col=target_col)
        cat_uni=univariate_categorical_analysis(df,output_dir)
        cat_bi=bivariate_categorical_target_analysis(df,output_dir,target_col=target_col)
        num_bi=bivariate_numeric_target_analysis(df,output_dir,target_col=target_col)
        corr=correlation_analysis(df,output_dir,target_col=target_col)
        cat_sig=categorical_significance_analysis(df,output_dir,target_col=target_col)
        risk=risk_segment_analysis(df,target_col=target_col)
        risk.to_csv(output_dir/"risk_segment_summary.csv",index=False)

        summary={
        "overview":overview,
        "numeric_univariate_rows":int(len(num_uni)),
        "categorical_univariate_rows":int(len(cat_uni)),
        "categorical_bivariate_rows":int(len(cat_bi)),
        "numeric_bivariate_rows":int(len(num_bi)),
        "target_correlation_rows":int(len(corr)),
        "categorical_significance_rows":int(len(cat_sig)),
        "risk_segments":int(len(risk)),
        "output_dir":str(output_dir)
        }
        (output_dir/"eda_pipeline_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        logger.info("EDA pipeline completed")
        return summary
    except Exception as e:
        logger.exception(f"Failed during run_eda_pipeline:{e}")
        raise
