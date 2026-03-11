import pandas as pd
import numpy as np
import sys
import os
from pipelines.data_profiler import profile_dataset
from pipelines.data_cleaner import clean_dataset
from feature_engineering.engine import engineer_features
from model_search.searcher import search_models
def test_search():
    print("Loading data...")
    df = pd.read_csv("uploads/demo_customer_churn.csv")
    print("Shape:", df.shape)
    print("Profiling data...")
    profile = profile_dataset(df, "churn")
    print("Cleaning data...")
    df, _ = clean_dataset(df, profile)
    print("Shape after clean:", df.shape)
    print("Engineering features...")
    df, _ = engineer_features(df, profile, "classification")
    print("Shape after features:", df.shape)
    print("Running model search...")
    X = df.drop(columns=["churn"])
    y = df["churn"]
    candidates = search_models(X, y, "classification", {})
    print("Model search finished. Found top models:", len(candidates))
if __name__ == "__main__":
    test_search()
