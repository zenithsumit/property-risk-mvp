import pandas as pd

from src.features import assign_risk_tier, prep_features


def test_prep_features_fills_missing_and_coerces_types():
    raw = pd.DataFrame(
        {
            "building_age": ["25", None],
            "roof_age": [10, "bad"],
            "prior_claims_24m": [1, None],
            "flood_risk_index": [0.5, 0.2],
            "maintenance_tickets_12m": [2, None],
        }
    )
    cleaned = prep_features(raw)
    assert cleaned.isna().sum().sum() == 0
    assert float(cleaned.loc[1, "roof_age"]) == 0.0
    assert float(cleaned.loc[1, "prior_claims_24m"]) == 0.0


def test_assign_risk_tier_thresholds():
    assert assign_risk_tier(0.85) == "HIGH"
    assert assign_risk_tier(0.70) == "HIGH"
    assert assign_risk_tier(0.55) == "MEDIUM"
    assert assign_risk_tier(0.40) == "MEDIUM"
    assert assign_risk_tier(0.10) == "LOW"
