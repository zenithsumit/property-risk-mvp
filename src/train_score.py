import argparse
import os
import sys

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# Databricks executes this file directly, so its src directory is not necessarily
# importable as a package. Support both execution modes explicitly.
script_path = globals().get("__file__") or (sys.argv[0] if sys.argv else "src/train_score.py")
src_dir = os.path.dirname(os.path.abspath(script_path)) or os.getcwd()
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

try:
    from features import FEATURE_COLS, assign_risk_tier, prep_features
except ModuleNotFoundError:
    from src.features import FEATURE_COLS, assign_risk_tier, prep_features


def make_sample_data(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    building_age = rng.integers(1, 80, size=n)
    roof_age = np.minimum(building_age, rng.integers(0, 35, size=n))
    prior_claims_24m = rng.poisson(0.4, size=n)
    flood_risk_index = rng.uniform(0, 1, size=n)
    maintenance_tickets_12m = rng.poisson(1.5, size=n)

    logit = (
        -2.2
        + 0.02 * building_age
        + 0.04 * roof_age
        + 0.65 * prior_claims_24m
        + 1.4 * flood_risk_index
        + 0.25 * maintenance_tickets_12m
    )
    prob = 1 / (1 + np.exp(-logit))
    target_claim_flag = rng.binomial(1, prob)

    return pd.DataFrame(
        {
            "property_id": [f"PROP-{i:04d}" for i in range(n)],
            "building_age": building_age,
            "roof_age": roof_age,
            "prior_claims_24m": prior_claims_24m,
            "flood_risk_index": flood_risk_index,
            "maintenance_tickets_12m": maintenance_tickets_12m,
            "target_claim_flag": target_claim_flag,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="foundy")
    parser.add_argument("--schema", default="mlflow")
    parser.add_argument("--table", default="scored_properties_dev")
    args = parser.parse_args()
    mlflow.set_experiment("/Users/zenithsumit@gmail.com/property-risk-mvp-dev")

    df = prep_features(make_sample_data())
    X = df[FEATURE_COLS]
    y = df["target_claim_flag"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.autolog(disable=False)
    with mlflow.start_run(run_name="property_risk_lgbm_dev"):
        model = lgb.LGBMClassifier(
            n_estimators=100, learning_rate=0.05, random_state=42, verbose=-1
        )
        model.fit(X_train, y_train)
        val_probs = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, val_probs)
        mlflow.log_metric("val_roc_auc", float(auc))

    scored = df[["property_id"]].copy()
    scored["risk_score"] = model.predict_proba(X)[:, 1]
    scored["risk_tier"] = scored["risk_score"].apply(assign_risk_tier)
    scored.to_csv("scored_properties_dev.csv", index=False)

    # Persist a managed Delta table so results can be queried in Databricks SQL.
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()
    quote_identifier = lambda value: f"`{value.replace('`', '``')}`"
    table_name = ".".join(
        quote_identifier(part) for part in (args.catalog, args.schema, args.table)
    )
    spark.createDataFrame(scored).write.format("delta").mode("overwrite").saveAsTable(
        table_name
    )

    print(
        f"Done ({args.catalog}.{args.schema}.{args.table}). val_roc_auc={auc:.4f}, "
        f"rows_scored={len(scored)}; CSV=scored_properties_dev.csv"
    )


if __name__ == "__main__":
    main()
