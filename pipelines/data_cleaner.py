import pandas as pd
import numpy as np
from typing import Any
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import MISSING_THRESHOLD, HIGH_CARDINALITY_THRESHOLD
def clean_dataset(df: pd.DataFrame, profile: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    log: dict[str, Any] = {"steps": []}
    original_shape = df.shape
    df = df.copy()
    high_missing_cols = [
        col for col, pct in profile["missing_pct"].items()
        if pct > MISSING_THRESHOLD * 100
    ]
    if high_missing_cols:
        df.drop(columns=high_missing_cols, inplace=True)
        log["steps"].append({
            "action": "drop_high_missing_columns",
            "columns": high_missing_cols,
            "threshold_pct": MISSING_THRESHOLD * 100,
        })
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        df.drop_duplicates(inplace=True)
        log["steps"].append({
            "action": "remove_duplicates",
            "rows_removed": int(dup_count),
        })
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    target_col = profile.get("target_column")
    feature_numeric = [c for c in numeric_cols if c != target_col]
    feature_categorical = [c for c in categorical_cols if c != target_col]
    imputed_numeric = []
    for col in feature_numeric:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            imputed_numeric.append({"column": col, "strategy": "median", "value": float(median_val)})
    if imputed_numeric:
        log["steps"].append({"action": "impute_numeric", "details": imputed_numeric})
    imputed_categorical = []
    for col in feature_categorical:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()
            fill_val = mode_val.iloc[0] if len(mode_val) > 0 else "UNKNOWN"
            df[col].fillna(fill_val, inplace=True)
            imputed_categorical.append({"column": col, "strategy": "mode", "value": str(fill_val)})
    if imputed_categorical:
        log["steps"].append({"action": "impute_categorical", "details": imputed_categorical})
    clipped_cols = []
    for col in feature_numeric:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_count = int(((df[col] < lower) | (df[col] > upper)).sum())
            if outlier_count > 0:
                df[col] = df[col].clip(lower, upper)
                clipped_cols.append({"column": col, "outliers_clipped": outlier_count})
    if clipped_cols:
        log["steps"].append({"action": "clip_outliers_iqr", "details": clipped_cols})
    encoded_cols = []
    label_mappings = {}
    onehot_cols_created = []
    for col in feature_categorical:
        n_unique = df[col].nunique()
        if n_unique <= HIGH_CARDINALITY_THRESHOLD:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True, dtype=int)
            df = pd.concat([df, dummies], axis=1)
            df.drop(columns=[col], inplace=True)
            onehot_cols_created.extend(dummies.columns.tolist())
            encoded_cols.append({"column": col, "strategy": "one_hot", "new_columns": dummies.columns.tolist()})
        else:
            mapping = {v: i for i, v in enumerate(df[col].unique())}
            df[col] = df[col].map(mapping).astype(int)
            label_mappings[col] = mapping
            encoded_cols.append({"column": col, "strategy": "label_encoding", "n_classes": len(mapping)})
    if encoded_cols:
        log["steps"].append({"action": "encode_categoricals", "details": encoded_cols})
    if target_col and target_col in df.columns:
        target_series = df[target_col]
        if target_series.dtype == "object" or target_series.dtype.name == "category":
            mapping = {v: i for i, v in enumerate(sorted(target_series.unique()))}
            df[target_col] = target_series.map(mapping)
            log["steps"].append({
                "action": "encode_target",
                "column": target_col,
                "mapping": {str(k): int(v) for k, v in mapping.items()},
            })
    log["original_shape"] = list(original_shape)
    log["final_shape"] = list(df.shape)
    log["columns_removed"] = list(set(pd.Index(profile["columns"])) - set(df.columns) - set(high_missing_cols))
    log["label_mappings"] = {k: {str(kk): int(vv) for kk, vv in v.items()} for k, v in label_mappings.items()}
    return df, log
