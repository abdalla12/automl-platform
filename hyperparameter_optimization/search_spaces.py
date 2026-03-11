SEARCH_SPACES = {
    "LogisticRegression": {
        "model__C": {"type": "log_float", "low": 1e-4, "high": 100},
        "model__penalty": {"type": "categorical", "choices": ["l1", "l2"]},
        "model__solver": {"type": "categorical", "choices": ["liblinear", "saga"]},
    },
    "Ridge": {
        "model__alpha": {"type": "log_float", "low": 1e-4, "high": 100},
    },
    "RandomForest": {
        "n_estimators": {"type": "int", "low": 50, "high": 500, "step": 50},
        "max_depth": {"type": "int", "low": 3, "high": 30},
        "min_samples_split": {"type": "int", "low": 2, "high": 20},
        "min_samples_leaf": {"type": "int", "low": 1, "high": 10},
        "max_features": {"type": "categorical", "choices": ["sqrt", "log2", None]},
    },
    "GradientBoosting": {
        "n_estimators": {"type": "int", "low": 50, "high": 500, "step": 50},
        "max_depth": {"type": "int", "low": 3, "high": 15},
        "learning_rate": {"type": "log_float", "low": 0.01, "high": 0.3},
        "subsample": {"type": "float", "low": 0.6, "high": 1.0},
        "min_samples_split": {"type": "int", "low": 2, "high": 20},
    },
    "XGBoost": {
        "n_estimators": {"type": "int", "low": 50, "high": 500, "step": 50},
        "max_depth": {"type": "int", "low": 3, "high": 15},
        "learning_rate": {"type": "log_float", "low": 0.01, "high": 0.3},
        "subsample": {"type": "float", "low": 0.6, "high": 1.0},
        "colsample_bytree": {"type": "float", "low": 0.5, "high": 1.0},
        "reg_alpha": {"type": "log_float", "low": 1e-4, "high": 10},
        "reg_lambda": {"type": "log_float", "low": 1e-4, "high": 10},
    },
    "LightGBM": {
        "n_estimators": {"type": "int", "low": 50, "high": 500, "step": 50},
        "max_depth": {"type": "int", "low": 3, "high": 15},
        "learning_rate": {"type": "log_float", "low": 0.01, "high": 0.3},
        "subsample": {"type": "float", "low": 0.6, "high": 1.0},
        "colsample_bytree": {"type": "float", "low": 0.5, "high": 1.0},
        "reg_alpha": {"type": "log_float", "low": 1e-4, "high": 10},
        "reg_lambda": {"type": "log_float", "low": 1e-4, "high": 10},
        "num_leaves": {"type": "int", "low": 15, "high": 127},
    },
    "KNN": {
        "model__n_neighbors": {"type": "int", "low": 3, "high": 25},
        "model__weights": {"type": "categorical", "choices": ["uniform", "distance"]},
        "model__metric": {"type": "categorical", "choices": ["euclidean", "manhattan", "minkowski"]},
    },
    "SVM": {
        "model__C": {"type": "log_float", "low": 1e-3, "high": 100},
        "model__gamma": {"type": "categorical", "choices": ["scale", "auto"]},
        "model__kernel": {"type": "categorical", "choices": ["rbf", "poly"]},
    },
    "SVR": {
        "model__C": {"type": "log_float", "low": 1e-3, "high": 100},
        "model__gamma": {"type": "categorical", "choices": ["scale", "auto"]},
        "model__kernel": {"type": "categorical", "choices": ["rbf", "poly"]},
        "model__epsilon": {"type": "float", "low": 0.01, "high": 1.0},
    },
}
