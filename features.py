import pandas as pd

FEATURE_COLS = [
    "building_age",
    "roof_age",
    "prior_claims_24m",
    "flood_risk_index",
    "maintenance_tickets_12m",
]


def prep_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in FEATURE_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out


def assign_risk_tier(score: float) -> str:
    if score >= 0.7:
        return "HIGH"
    if score >= 0.4:
        return "MEDIUM"
    return "LOW"
