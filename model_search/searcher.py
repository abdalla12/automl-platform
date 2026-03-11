import numpy as np
import pandas as pd
from typing import Any
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline as SkPipeline
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import QUICK_CV_FOLDS, TOP_K_MODELS, RANDOM_STATE
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = False  
except ImportError:
    HAS_XGB = False
try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LGBM = False  
except ImportError:
    HAS_LGBM = False
def _get_candidates(task_type: str, n_rows: int, n_features: int) -> list[tuple[str, Any]]:
    candidates = []
    if task_type == "classification":
        candidates.append(("LogisticRegression", SkPipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ])))
        candidates.append(("RandomForest", RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=1,
        )))
        candidates.append(("GradientBoosting", GradientBoostingClassifier(
            n_estimators=100, random_state=RANDOM_STATE,
        )))
        if n_rows < 10000:
            candidates.append(("KNN", SkPipeline([
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=5, n_jobs=1)),
            ])))
        if n_rows < 5000:
            candidates.append(("SVM", SkPipeline([
                ("scaler", StandardScaler()),
                ("model", SVC(kernel="rbf", random_state=RANDOM_STATE, probability=True)),
            ])))
        if HAS_XGB:
            candidates.append(("XGBoost", XGBClassifier(
                n_estimators=100, random_state=RANDOM_STATE,
                use_label_encoder=False, eval_metric="logloss",
                verbosity=0, n_jobs=1,
            )))
        if HAS_LGBM:
            candidates.append(("LightGBM", LGBMClassifier(
                n_estimators=100, random_state=RANDOM_STATE, verbose=-1, n_jobs=1,
            )))
    else:
        candidates.append(("Ridge", SkPipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
        ])))
        candidates.append(("RandomForest", RandomForestRegressor(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=1,
        )))
        candidates.append(("GradientBoosting", GradientBoostingRegressor(
            n_estimators=100, random_state=RANDOM_STATE,
        )))
        if n_rows < 10000:
            candidates.append(("KNN", SkPipeline([
                ("scaler", StandardScaler()),
                ("model", KNeighborsRegressor(n_neighbors=5, n_jobs=1)),
            ])))
        if n_rows < 5000:
            candidates.append(("SVR", SkPipeline([
                ("scaler", StandardScaler()),
                ("model", SVR(kernel="rbf")),
            ])))
        if HAS_XGB:
            candidates.append(("XGBoost", XGBRegressor(
                n_estimators=100, random_state=RANDOM_STATE,
                verbosity=0, n_jobs=1,
            )))
        if HAS_LGBM:
            candidates.append(("LightGBM", LGBMRegressor(
                n_estimators=100, random_state=RANDOM_STATE, verbose=-1, n_jobs=1,
            )))
    return candidates
def search_models(
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str,
    profile: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    n_rows, n_features = X.shape
    scoring = "accuracy" if task_type == "classification" else "neg_mean_squared_error"
    candidates = _get_candidates(task_type, n_rows, n_features)
    results = []
    for name, model in candidates:
        try:
            scores = cross_val_score(
                model, X, y,
                cv=QUICK_CV_FOLDS,
                scoring=scoring,
                n_jobs=1,
                error_score="raise",
            )
            mean_score = float(np.mean(scores))
            std_score = float(np.std(scores))
            results.append({
                "name": name,
                "model": model,
                "mean_score": round(mean_score, 6),
                "std_score": round(std_score, 6),
                "cv_folds": QUICK_CV_FOLDS,
            })
        except Exception as e:
            results.append({
                "name": name,
                "model": model,
                "mean_score": float("-inf"),
                "std_score": 0.0,
                "error": str(e),
            })
    results.sort(key=lambda r: r["mean_score"], reverse=True)
    log = {
        "all_candidates": [
            {k: v for k, v in r.items() if k != "model"} for r in results
        ],
        "scoring_metric": scoring,
        "n_candidates": len(candidates),
    }
    top_k = results[:TOP_K_MODELS]
    log["selected_models"] = [r["name"] for r in top_k]
    return top_k, log
