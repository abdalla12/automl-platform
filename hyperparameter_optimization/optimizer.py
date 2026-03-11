import numpy as np
import optuna
from sklearn.model_selection import cross_val_score
from typing import Any
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import OPTUNA_N_TRIALS, CV_FOLDS, RANDOM_STATE
from hyperparameter_optimization.search_spaces import SEARCH_SPACES
optuna.logging.set_verbosity(optuna.logging.WARNING)
def _suggest_param(trial: optuna.Trial, name: str, spec: dict) -> Any:
    ptype = spec["type"]
    if ptype == "int":
        return trial.suggest_int(name, spec["low"], spec["high"], step=spec.get("step", 1))
    elif ptype == "float":
        return trial.suggest_float(name, spec["low"], spec["high"])
    elif ptype == "log_float":
        return trial.suggest_float(name, spec["low"], spec["high"], log=True)
    elif ptype == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    return None
def optimize_model(
    name: str,
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    task_type: str,
    n_trials: int | None = None,
) -> dict[str, Any]:
    if n_trials is None:
        n_trials = OPTUNA_N_TRIALS
    scoring = "accuracy" if task_type == "classification" else "neg_mean_squared_error"
    search_space = SEARCH_SPACES.get(name, {})
    if not search_space:
        scores = cross_val_score(model, X, y, cv=CV_FOLDS, scoring=scoring, n_jobs=1)
        return {
            "name": name,
            "best_params": {},
            "best_score": float(np.mean(scores)),
            "best_std": float(np.std(scores)),
            "n_trials": 0,
            "model": model,
        }
    best_score_val = float("-inf")
    best_params_val: dict = {}
    trial_history: list[dict] = []
    def objective(trial: optuna.Trial) -> float:
        nonlocal best_score_val, best_params_val
        params = {}
        for param_name, spec in search_space.items():
            params[param_name] = _suggest_param(trial, param_name, spec)
        try:
            cloned = _clone_and_set_params(model, params)
        except Exception:
            return float("-inf")
        try:
            scores = cross_val_score(
                cloned, X, y, cv=CV_FOLDS, scoring=scoring, n_jobs=1
            )
            mean_score = float(np.mean(scores))
        except Exception:
            return float("-inf")
        trial_history.append({"params": params, "score": mean_score})
        if mean_score > best_score_val:
            best_score_val = mean_score
            best_params_val = params.copy()
        return mean_score
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_model = _clone_and_set_params(model, best_params_val)
    best_model.fit(X, y)
    return {
        "name": name,
        "best_params": best_params_val,
        "best_score": best_score_val,
        "best_std": float(np.std([t["score"] for t in trial_history])) if trial_history else 0.0,
        "n_trials": len(trial_history),
        "model": best_model,
        "trial_history": trial_history[-10:],
    }
def _clone_and_set_params(model: Any, params: dict) -> Any:
    from sklearn.base import clone
    cloned = clone(model)
    direct_params = {}
    for k, v in params.items():
        direct_params[k] = v
    cloned.set_params(**direct_params)
    return cloned
def optimize_top_models(
    top_models: list[dict],
    X: np.ndarray,
    y: np.ndarray,
    task_type: str,
    n_trials: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    results = []
    for entry in top_models:
        name = entry["name"]
        model = entry["model"]
        result = optimize_model(name, model, X, y, task_type, n_trials)
        results.append(result)
    results.sort(key=lambda r: r["best_score"], reverse=True)
    log = {
        "models_optimized": len(results),
        "results": [
            {k: v for k, v in r.items() if k not in ("model", "trial_history")}
            for r in results
        ],
    }
    return results, log
