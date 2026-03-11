import pandas as pd
import numpy as np
from typing import Any
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import RANDOM_STATE
def engineer_features(
    df: pd.DataFrame,
    profile: dict[str, Any],
    cleaning_log: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    target_col = profile.get("target_column")
    task_type = profile.get("task_type", "classification")
    log: dict[str, Any] = {"steps": [], "features_before": len(df.columns)}
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col and target_col in numeric_cols:
        numeric_cols.remove(target_col)
    new_features_created = []
    if len(numeric_cols) >= 2:
        interaction_pairs = []
        n_cols = min(len(numeric_cols), 10)
        top_numeric = numeric_cols[:n_cols]
        for i in range(len(top_numeric)):
            for j in range(i + 1, len(top_numeric)):
                col_a, col_b = top_numeric[i], top_numeric[j]
                feat_name = f"{col_a}_x_{col_b}"
                df[feat_name] = df[col_a] * df[col_b]
                interaction_pairs.append(feat_name)
                new_features_created.append(feat_name)
        if interaction_pairs:
            log["steps"].append({
                "action": "interaction_features",
                "count": len(interaction_pairs),
                "features": interaction_pairs[:20],
            })
    ratio_features = []
    if len(numeric_cols) >= 2:
        top_numeric = numeric_cols[:8]
        for i in range(len(top_numeric)):
            for j in range(i + 1, len(top_numeric)):
                col_a, col_b = top_numeric[i], top_numeric[j]
                denominator = df[col_b].replace(0, np.nan)
                feat_name = f"{col_a}_div_{col_b}"
                df[feat_name] = df[col_a] / denominator
                df[feat_name].fillna(0, inplace=True)
                df[feat_name].replace([np.inf, -np.inf], 0, inplace=True)
                ratio_features.append(feat_name)
                new_features_created.append(feat_name)
        if ratio_features:
            log["steps"].append({
                "action": "ratio_features",
                "count": len(ratio_features),
                "features": ratio_features[:20],
            })
    binned_features = []
    for col in numeric_cols[:10]:
        if df[col].nunique() > 10:
            feat_name = f"{col}_binned"
            try:
                df[feat_name] = pd.qcut(df[col], q=5, labels=False, duplicates="drop")
                binned_features.append(feat_name)
                new_features_created.append(feat_name)
            except (ValueError, TypeError):
                if feat_name in df.columns:
                    df.drop(columns=[feat_name], inplace=True)
    if binned_features:
        log["steps"].append({
            "action": "binning_features",
            "count": len(binned_features),
            "features": binned_features,
        })
    poly_features = []
    for col in numeric_cols[:6]:
        feat_sq = f"{col}_sq"
        df[feat_sq] = df[col] ** 2
        poly_features.append(feat_sq)
        new_features_created.append(feat_sq)
        feat_log = f"{col}_log1p"
        df[feat_log] = np.log1p(df[col].clip(lower=0))
        poly_features.append(feat_log)
        new_features_created.append(feat_log)
    if poly_features:
        log["steps"].append({
            "action": "polynomial_log_features",
            "count": len(poly_features),
            "features": poly_features[:20],
        })
    df.replace([np.inf, -np.inf], 0, inplace=True)
    df.fillna(0, inplace=True)
    if target_col and target_col in df.columns and len(new_features_created) > 0:
        X_all = df.drop(columns=[target_col])
        y_all = df[target_col]
        all_numeric = X_all.select_dtypes(include=[np.number]).columns.tolist()
        if len(all_numeric) > 0 and len(y_all.dropna()) > 0:
            try:
                X_mi = X_all[all_numeric].fillna(0)
                if task_type == "classification":
                    mi_scores = mutual_info_classif(
                        X_mi, y_all, random_state=RANDOM_STATE, n_neighbors=5
                    )
                else:
                    mi_scores = mutual_info_regression(
                        X_mi, y_all, random_state=RANDOM_STATE, n_neighbors=5
                    )
                mi_series = pd.Series(mi_scores, index=all_numeric).sort_values(ascending=False)
                threshold = mi_series.quantile(0.1)
                low_mi_features = mi_series[mi_series <= threshold].index.tolist()
                low_mi_new = [f for f in low_mi_features if f in new_features_created]
                if low_mi_new:
                    df.drop(columns=low_mi_new, inplace=True)
                    log["steps"].append({
                        "action": "feature_selection_mi",
                        "features_dropped": len(low_mi_new),
                        "threshold": round(float(threshold), 6),
                    })
                remaining_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
                if target_col in remaining_numeric:
                    remaining_numeric.remove(target_col)
                if len(remaining_numeric) > 1:
                    corr_matrix = df[remaining_numeric].corr().abs()
                    upper = corr_matrix.where(
                        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
                    )
                    drop_cols = [c for c in upper.columns if any(upper[c] > 0.95)]
                    drop_cols = [c for c in drop_cols if c in new_features_created]
                    if drop_cols:
                        df.drop(columns=drop_cols, inplace=True)
                        log["steps"].append({
                            "action": "drop_highly_correlated",
                            "features_dropped": len(drop_cols),
                        })
            except Exception:
                pass
    log["features_after"] = len(df.columns)
    log["new_features_net"] = log["features_after"] - log["features_before"]
    return df, log
