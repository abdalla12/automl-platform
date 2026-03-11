import pandas as pd
import numpy as np
from typing import Any
def profile_dataset(df: pd.DataFrame, target_column: str | None = None) -> dict[str, Any]:
    profile: dict[str, Any] = {}
    profile["n_rows"] = len(df)
    profile["n_columns"] = len(df.columns)
    profile["columns"] = list(df.columns)
    profile["dtypes"] = {col: str(dtype) for col, dtype in df.dtypes.items()}
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    profile["numeric_columns"] = numeric_cols
    profile["categorical_columns"] = categorical_cols
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    profile["missing_counts"] = missing.to_dict()
    profile["missing_pct"] = missing_pct.to_dict()
    profile["total_missing_pct"] = round(df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100, 2)
    profile["duplicated_rows"] = int(df.duplicated().sum())
    cardinality = {}
    for col in df.columns:
        cardinality[col] = int(df[col].nunique())
    profile["cardinality"] = cardinality
    if numeric_cols:
        profile["numeric_stats"] = df[numeric_cols].describe().round(4).to_dict()
        corr = df[numeric_cols].corr()
        profile["correlation_matrix"] = corr.round(4).to_dict()
        high_corr_pairs = []
        for i in range(len(corr.columns)):
            for j in range(i + 1, len(corr.columns)):
                val = corr.iloc[i, j]
                if abs(val) > 0.8:
                    high_corr_pairs.append({
                        "feature_1": corr.columns[i],
                        "feature_2": corr.columns[j],
                        "correlation": round(val, 4),
                    })
        profile["high_correlation_pairs"] = high_corr_pairs
    if categorical_cols:
        cat_stats = {}
        for col in categorical_cols:
            vc = df[col].value_counts()
            cat_stats[col] = {
                "unique": int(vc.shape[0]),
                "top": str(vc.index[0]) if len(vc) > 0 else None,
                "top_freq": int(vc.iloc[0]) if len(vc) > 0 else 0,
                "value_counts": vc.head(10).to_dict(),
            }
        profile["categorical_stats"] = cat_stats
    if target_column is None:
        target_column = _infer_target(df)
    profile["target_column"] = target_column
    if target_column and target_column in df.columns:
        target_series = df[target_column]
        if target_series.dtype in [np.float64, np.float32, np.int64, np.int32]:
            nunique = target_series.nunique()
            if nunique <= 20 or (nunique / len(df)) < 0.05:
                profile["task_type"] = "classification"
                vc = target_series.value_counts()
                profile["class_balance"] = vc.to_dict()
                majority = vc.iloc[0] / len(df) * 100
                profile["class_imbalance_ratio"] = round(majority, 2)
            else:
                profile["task_type"] = "regression"
                profile["target_stats"] = target_series.describe().round(4).to_dict()
        else:
            profile["task_type"] = "classification"
            vc = target_series.value_counts()
            profile["class_balance"] = {str(k): int(v) for k, v in vc.items()}
            majority = vc.iloc[0] / len(df) * 100
            profile["class_imbalance_ratio"] = round(majority, 2)
    else:
        profile["task_type"] = "unknown"
    profile["memory_usage_mb"] = round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2)
    return profile
def _infer_target(df: pd.DataFrame) -> str | None:
    common_names = [
        "target", "label", "class", "y", "output",
        "churn", "survived", "default", "fraud",
        "price", "salary", "revenue",
    ]
    for name in common_names:
        for col in df.columns:
            if col.lower().strip() == name:
                return col
    last_col = df.columns[-1]
    if df[last_col].nunique() <= 20:
        return last_col
    return df.columns[-1]
