"""Corporate-customer segmentation pipeline for the public case study."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "deposit_value",
    "loan_value",
    "transfer_value",
    "letter_of_credit_value",
    "guarantee_value",
]

PROFILE_FIELDS = ["customer_income", "customer_cost", "customer_profit"]

SEGMENT_LABELS = {
    frozenset(["deposit_value"]): "Low-profit deposit-led",
    frozenset(["deposit_value", "loan_value"]): "Mid-profit deposit & loan",
    frozenset(["deposit_value", "guarantee_value"]): "Low-profit deposit & guarantee",
    frozenset(["deposit_value", "loan_value", "transfer_value"]): "Low-profit deposit, loan & transfer",
    frozenset(["deposit_value", "loan_value", "guarantee_value"]): "Mid-profit deposit, loan & guarantee",
    frozenset(["deposit_value", "transfer_value"]): "Mid-profit deposit & transfer",
    frozenset(FEATURES): "Loss-making multi-product with trade finance",
    frozenset(["deposit_value", "loan_value", "transfer_value", "guarantee_value"]): "High-profit diversified without trade finance",
}


@dataclass
class SegmentationResult:
    customers: pd.DataFrame
    evaluation: pd.DataFrame
    profiles: pd.DataFrame
    selected_k: int
    silhouette: float


def inactive_mask(frame: pd.DataFrame) -> pd.Series:
    return (
        (frame["loan_value"] == 0)
        & (frame["deposit_value"] < 10_000_000)
        & (frame["transfer_value"] == 0)
        & (frame["letter_of_credit_value"] == 0)
        & (frame["guarantee_value"] == 0)
    )


def prepare_features(frame: pd.DataFrame) -> np.ndarray:
    logged = np.log1p(frame[FEATURES].astype(float))
    return StandardScaler().fit_transform(logged)


def evaluate_k(values: np.ndarray, k_values=range(2, 11)) -> pd.DataFrame:
    rows = []
    sample_size = min(5_000, len(values))
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(values)
        score = silhouette_score(
            values,
            labels,
            sample_size=sample_size,
            random_state=42,
        )
        rows.append({"k": k, "silhouette": score, "inertia": model.inertia_})
    return pd.DataFrame(rows)


def label_clusters(presence: pd.DataFrame) -> dict[int, str]:
    labels = {}
    for cluster_id, row in presence.iterrows():
        product_set = frozenset(row[row >= 0.50].index.tolist())
        labels[int(cluster_id)] = SEGMENT_LABELS.get(product_set, "Mixed-product relationship")
    return labels


def run_segmentation(frame: pd.DataFrame, selected_k: int | None = None) -> SegmentationResult:
    required = set(FEATURES + PROFILE_FIELDS) | {"customer_id"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame["customer_id"].duplicated().any():
        raise ValueError("customer_id must be unique")
    if (frame[FEATURES] < 0).any().any():
        raise ValueError("Monetary features must be non-negative")

    customers = frame.copy()
    is_inactive = inactive_mask(customers)
    active = customers.loc[~is_inactive].copy()
    values = prepare_features(active)
    evaluation = evaluate_k(values)
    chosen = int(selected_k or evaluation.loc[evaluation["silhouette"].idxmax(), "k"])

    model = KMeans(n_clusters=chosen, random_state=42, n_init=30)
    active_labels = model.fit_predict(values)
    customers["cluster_id"] = 0
    customers.loc[active.index, "cluster_id"] = active_labels + 1

    profiles = customers.loc[~is_inactive].groupby("cluster_id")[FEATURES].mean()
    presence = customers.loc[~is_inactive].assign(**{column: customers.loc[~is_inactive, column].gt(0) for column in FEATURES}).groupby("cluster_id")[FEATURES].mean()
    business_labels = label_clusters(presence)
    customers["segment"] = customers["cluster_id"].map({0: "Inactive", **business_labels})

    summary = customers.groupby(["cluster_id", "segment"], as_index=False).agg(
        customers=("customer_id", "count"),
        deposit_value=("deposit_value", "mean"),
        loan_value=("loan_value", "mean"),
        transfer_value=("transfer_value", "mean"),
        letter_of_credit_value=("letter_of_credit_value", "mean"),
        guarantee_value=("guarantee_value", "mean"),
        customer_income=("customer_income", "mean"),
        customer_cost=("customer_cost", "mean"),
        customer_profit=("customer_profit", "mean"),
    )
    summary["share"] = summary["customers"] / len(customers)

    score = float(evaluation.loc[evaluation["k"] == chosen, "silhouette"].iloc[0])
    return SegmentationResult(customers, evaluation, summary, chosen, score)


def save_outputs(result: SegmentationResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    result.customers.to_csv(output_dir / "segmented_customers.csv", index=False)
    result.evaluation.to_csv(output_dir / "cluster_evaluation.csv", index=False)
    result.profiles.to_csv(output_dir / "segment_profiles.csv", index=False)
