from __future__ import annotations
import pandas as pd

TARGET = "is_denied"
DROP_COLUMNS = ["claim_id", "split", "is_denied", "denial_reason"]
CATEGORICAL = ["payer_id", "payer_type", "visit_type", "service_month"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create compact, leakage-safe features available before adjudication."""
    x = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns]).copy()
    x["payment_to_billed_ratio"] = x["expected_payment"] / x["total_billed"].clip(lower=1)
    x["auth_gap"] = ((x["prior_auth_required"] == 1) & (x["has_prior_auth"] == 0)).astype(int)
    x["referral_gap"] = ((x["referral_required"] == 1) & (x["referral_present"] == 0)).astype(int)
    x["submission_over_30_days"] = (x["days_to_submit"] > 30).astype(int)
    dt = pd.to_datetime(x["service_month"] + "-01", errors="coerce")
    x["service_year"] = dt.dt.year.fillna(0).astype(int)
    x["service_month_num"] = dt.dt.month.fillna(0).astype(int)
    return x
