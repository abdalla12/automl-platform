import pandas as pd
import numpy as np
from typing import Any, Callable
from sklearn.model_selection import train_test_split
import time
import json
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import RANDOM_STATE, REPORTS_DIR, RESULTS_DIR, MODELS_DIR
from pipelines.data_profiler import profile_dataset
from pipelines.data_cleaner import clean_dataset
from feature_engineering.engine import engineer_features
from model_search.searcher import search_models
from hyperparameter_optimization.optimizer import optimize_top_models
from evaluation.evaluator import evaluate_model, compute_shap_importance
from evaluation.report_generator import generate_report
class PipelineOrchestrator:
    def __init__(self, progress_callback: Callable | None = None):
        self.progress_callback = progress_callback
        self.stages = [
            "data_profiling",
            "data_cleaning",
            "feature_engineering",
            "model_search",
            "hyperparameter_optimization",
            "evaluation",
            "report_generation",
        ]
        self.current_stage_idx = 0
        self.logs: dict[str, Any] = {}
    def _emit(self, stage: str, status: str, detail: str = ""):
        if self.progress_callback:
            self.progress_callback({
                "stage": stage,
                "stage_index": self.stages.index(stage) if stage in self.stages else -1,
                "total_stages": len(self.stages),
                "status": status,
                "detail": detail,
            })
    def run(
        self,
        df: pd.DataFrame,
        dataset_name: str = "dataset",
        target_column: str | None = None,
        run_id: str = "run_001",
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "run_id": run_id,
            "dataset_name": dataset_name,
            "status": "running",
        }
        start_time = time.time()
        try:
            self._emit("data_profiling", "running", "Analyzing dataset structure and statistics")
            profile = profile_dataset(df, target_column)
            self.logs["profile"] = profile
            result["profile"] = profile
            self._emit("data_profiling", "completed", f"Found {profile['n_rows']} rows, {profile['n_columns']} columns")
            target_col = profile.get("target_column")
            task_type = profile.get("task_type", "classification")
            if not target_col:
                raise ValueError("Could not determine target column. Please specify it explicitly.")
            self._emit("data_cleaning", "running", "Cleaning and transforming data")
            cleaned_df, cleaning_log = clean_dataset(df, profile)
            self.logs["cleaning"] = cleaning_log
            result["cleaning_log"] = cleaning_log
            self._emit("data_cleaning", "completed", f"Shape: {list(cleaned_df.shape)}")
            self._emit("feature_engineering", "running", "Generating and selecting features")
            engineered_df, fe_log = engineer_features(cleaned_df, profile, cleaning_log)
            self.logs["feature_engineering"] = fe_log
            result["feature_engineering_log"] = fe_log
            self._emit("feature_engineering", "completed", f"Net new features: {fe_log.get('new_features_net', 0)}")
            if target_col not in engineered_df.columns:
                raise ValueError(f"Target column '{target_col}' lost during processing.")
            X = engineered_df.drop(columns=[target_col])
            y = engineered_df[target_col]
            X = X.select_dtypes(include=[np.number])
            X = X.fillna(0).replace([np.inf, -np.inf], 0)
            feature_names = X.columns.tolist()
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=RANDOM_STATE,
                stratify=y if task_type == "classification" else None,
            )
            self._emit("model_search", "running", "Evaluating candidate models")
            top_models, search_log = search_models(X_train, y_train, task_type, profile)
            self.logs["model_search"] = search_log
            result["model_search_log"] = search_log
            self._emit("model_search", "completed", f"Top models: {[m['name'] for m in top_models]}")
            self._emit("hyperparameter_optimization", "running", "Tuning hyperparameters with Optuna")
            optimized, opt_log = optimize_top_models(
                top_models, X_train.values, y_train.values, task_type
            )
            self.logs["optimization"] = opt_log
            result["optimization_log"] = opt_log
            best = optimized[0]
            self._emit("hyperparameter_optimization", "completed",
                       f"Best: {best['name']} (score: {best['best_score']:.4f})")
            self._emit("evaluation", "running", "Evaluating best model on test set")
            best_model = best["model"]
            eval_results = evaluate_model(
                best_model, X_train.values, X_test.values,
                y_train.values, y_test.values, task_type, feature_names,
            )
            shap_importance = compute_shap_importance(best_model, X_test.values, feature_names)
            if shap_importance:
                eval_results["shap_importance"] = shap_importance
            self.logs["evaluation"] = eval_results
            result["evaluation"] = eval_results
            self._emit("evaluation", "completed", f"Best model evaluated on test set")
            self._emit("report_generation", "running", "Generating HTML report")
            report_html = generate_report(
                dataset_name=dataset_name,
                profile=profile,
                cleaning_log=cleaning_log,
                feature_log=fe_log,
                search_log=search_log,
                optimization_log=opt_log,
                evaluation_results=eval_results,
                best_model_name=best["name"],
            )
            report_path = REPORTS_DIR / f"{run_id}_report.html"
            report_path.write_text(report_html, encoding="utf-8")
            result["report_path"] = str(report_path)
            results_path = RESULTS_DIR / f"{run_id}_results.json"
            serializable = {k: v for k, v in result.items() if k != "status"}
            results_path.write_text(
                json.dumps(serializable, indent=2, default=str), encoding="utf-8"
            )
            result["status"] = "completed"
            result["best_model_name"] = best["name"]
            result["best_params"] = best["best_params"]
            result["duration_seconds"] = round(time.time() - start_time, 2)
            self._emit("report_generation", "completed",
                       f"Pipeline finished in {result['duration_seconds']}s")
        except Exception as e:
            result["status"] = "failed"
            result["error"] = str(e)
            result["duration_seconds"] = round(time.time() - start_time, 2)
            self._emit("error", "failed", str(e))
        return result
