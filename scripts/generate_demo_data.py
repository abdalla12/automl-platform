import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import UPLOAD_DIR
def generate_churn_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    tenure = rng.randint(1, 72, n_samples)
    monthly_charges = rng.uniform(20, 120, n_samples).round(2)
    total_charges = (tenure * monthly_charges * rng.uniform(0.85, 1.05, n_samples)).round(2)
    contract_length = rng.choice([1, 12, 24], n_samples, p=[0.45, 0.30, 0.25])
    num_support_calls = rng.poisson(2, n_samples)
    num_referrals = rng.poisson(1, n_samples)
    streaming_hours = rng.exponential(15, n_samples).round(1)
    online_security = rng.choice(["Yes", "No"], n_samples, p=[0.4, 0.6])
    tech_support = rng.choice(["Yes", "No"], n_samples, p=[0.35, 0.65])
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n_samples,
        p=[0.35, 0.20, 0.25, 0.20],
    )
    gender = rng.choice(["Male", "Female"], n_samples)
    senior_citizen = rng.choice([0, 1], n_samples, p=[0.85, 0.15])
    partner = rng.choice(["Yes", "No"], n_samples, p=[0.48, 0.52])
    internet_service = rng.choice(["DSL", "Fiber optic", "No"], n_samples, p=[0.35, 0.45, 0.20])
    churn_prob = (
        0.05
        + 0.15 * (contract_length == 1).astype(float)
        + 0.10 * (monthly_charges > 70).astype(float)
        + 0.12 * (num_support_calls > 3).astype(float)
        - 0.08 * (tenure > 36).astype(float)
        + 0.06 * (online_security == "No").astype(float)
        + 0.05 * (payment_method == "Electronic check").astype(float)
        - 0.04 * (num_referrals > 2).astype(float)
        + 0.04 * senior_citizen
    )
    churn_prob = np.clip(churn_prob, 0.02, 0.95)
    churn = rng.binomial(1, churn_prob)
    df = pd.DataFrame({
        "gender": gender,
        "senior_citizen": senior_citizen,
        "partner": partner,
        "tenure": tenure,
        "internet_service": internet_service,
        "online_security": online_security,
        "tech_support": tech_support,
        "contract_length": contract_length,
        "payment_method": payment_method,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "num_support_calls": num_support_calls,
        "num_referrals": num_referrals,
        "streaming_hours": streaming_hours,
        "churn": churn,
    })
    mask = rng.random(df.shape) < 0.02
    for col in ["tenure", "monthly_charges", "streaming_hours"]:
        col_mask = mask[:, df.columns.get_loc(col)]
        df.loc[col_mask, col] = np.nan
    n_dups = int(n_samples * 0.01)
    dup_idx = rng.choice(n_samples, n_dups, replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)
    return df
if __name__ == "__main__":
    df = generate_churn_dataset()
    output_path = UPLOAD_DIR / "demo_customer_churn.csv"
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} rows -> {output_path}")
    print(f"Churn rate: {df['churn'].mean():.2%}")
    print(f"Columns: {list(df.columns)}")
