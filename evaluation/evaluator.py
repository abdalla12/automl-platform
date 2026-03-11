import numpy as np
import pandas as pd
from typing import Any
from sklearn.model_selection import cross_val_score, learning_curve
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score,
)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import CV_FOLDS, RANDOM_STATE
def evaluate_model(
    model: Any,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    task_type: str,
    feature_names: list[str] | None = None,
) -> dict[str, Any]:
    y_pred = model.predict(X_test)
    results: dict[str, Any] = {"task_type": task_type}
    if task_type == "classification":
        results["accuracy"] = round(float(accuracy_score(y_test, y_pred)), 4)
        n_classes = len(np.unique(y_test))
        avg = "binary" if n_classes == 2 else "weighted"
        results["precision"] = round(float(precision_score(y_test, y_pred, average=avg, zero_division=0)), 4)
        results["recall"] = round(float(recall_score(y_test, y_pred, average=avg, zero_division=0)), 4)
        results["f1"] = round(float(f1_score(y_test, y_pred, average=avg, zero_division=0)), 4)
        try:
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)
                if n_classes == 2:
                    results["roc_auc"] = round(float(roc_auc_score(y_test, y_proba[:, 1])), 4)
                else:
                    results["roc_auc"] = round(float(roc_auc_score(
                        y_test, y_proba, multi_class="ovr", average="weighted"
                    )), 4)
        except Exception:
            results["roc_auc"] = None
        cm = confusion_matrix(y_test, y_pred)
        results["confusion_matrix"] = cm.tolist()
        results["classification_report"] = classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        )
    else:
        results["mae"] = round(float(mean_absolute_error(y_test, y_pred)), 4)
        results["mse"] = round(float(mean_squared_error(y_test, y_pred)), 4)
        results["rmse"] = round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4)
        results["r2"] = round(float(r2_score(y_test, y_pred)), 4)
        results["residuals"] = (y_test - y_pred).tolist()
    feature_importance = _get_feature_importance(model, X_train, feature_names)
    if feature_importance is not None:
        results["feature_importance"] = feature_importance
    try:
        train_sizes, train_scores, val_scores = learning_curve(
            model, X_train, y_train,
            cv=min(CV_FOLDS, 3),
            n_jobs=1,
            train_sizes=np.linspace(0.1, 1.0, 8),
            scoring="accuracy" if task_type == "classification" else "neg_mean_squared_error",
            random_state=RANDOM_STATE,
        )
        results["learning_curve"] = {
            "train_sizes": train_sizes.tolist(),
            "train_mean": np.mean(train_scores, axis=1).tolist(),
            "train_std": np.std(train_scores, axis=1).tolist(),
            "val_mean": np.mean(val_scores, axis=1).tolist(),
            "val_std": np.std(val_scores, axis=1).tolist(),
        }
    except Exception:
        results["learning_curve"] = None
    return results
def _get_feature_importance(model: Any, X: np.ndarray, feature_names: list[str] | None) -> list[dict] | None:
    importances = None
    inner_model = model
    if hasattr(model, "named_steps"):
        for step_name in reversed(list(model.named_steps.keys())):
            inner_model = model.named_steps[step_name]
            if hasattr(inner_model, "feature_importances_") or hasattr(inner_model, "coef_"):
                break
    if hasattr(inner_model, "feature_importances_"):
        importances = inner_model.feature_importances_
    elif hasattr(inner_model, "coef_"):
        coefs = inner_model.coef_
        if coefs.ndim > 1:
            importances = np.mean(np.abs(coefs), axis=0)
        else:
            importances = np.abs(coefs)
    if importances is not None:
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(importances))]
        pairs = sorted(
            zip(feature_names, importances.tolist()),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        return [{"feature": f, "importance": round(imp, 6)} for f, imp in pairs[:30]]
    return None
def compute_shap_importance(
    model: Any,
    X_sample: np.ndarray,
    feature_names: list[str] | None = None,
) -> list[dict] | None:
    return None
