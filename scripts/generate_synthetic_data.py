"""Generate a privacy-safe synthetic corporate-customer dataset.

All customer identifiers and financial values are fictional. The distributions
are designed to reproduce common corporate-banking product-usage patterns,
not any institution's records.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "synthetic_customers.csv"
RNG = np.random.default_rng(42)

ARCHETYPES = [
    # label, share among active customers, deposits, loans, transfers, LC, guarantees
    ("Deposit-led", 0.40, [10.5, 0.8, 0.2, 0.1, 0.1]),
    ("Deposit & guarantee", 0.14, [10.0, 0.4, 0.2, 0.2, 9.7]),
    ("Loan-led", 0.13, [9.2, 10.2, 0.1, 0.1, 0.2]),
    ("Loan & guarantee", 0.10, [9.4, 10.0, 0.1, 0.2, 9.6]),
    ("Trade-finance", 0.07, [9.6, 9.4, 6.0, 10.0, 9.2]),
    ("Transfer-led", 0.06, [9.4, 0.3, 10.2, 0.2, 0.1]),
    ("Multi-product premium", 0.05, [10.6, 10.5, 9.8, 9.9, 10.2]),
    ("Deposit & transfer", 0.05, [10.1, 0.3, 9.9, 0.2, 0.2]),
]


def monetary_values(log_centers: list[float], count: int) -> np.ndarray:
    """Create non-negative, right-skewed monetary values with structural zeros."""
    result = np.empty((count, len(log_centers)))
    for j, center in enumerate(log_centers):
        if center < 1:
            result[:, j] = 0
            continue
        values = np.exp(RNG.normal(center, 0.38, size=count)) * 1_000_000
        zero_rate = 0.04 if center >= 9 else 0.12
        values[RNG.random(count) < zero_rate] = 0
        result[:, j] = np.round(values, -3)
    # Every generated active relationship must retain its archetype's dominant
    # product; this prevents random structural zeros from satisfying the
    # explicit inactivity rule.
    dominant = int(np.argmax(log_centers))
    accidentally_inactive = (
        (result[:, 1] == 0)
        & (result[:, 0] < 10_000_000)
        & (result[:, 2] == 0)
        & (result[:, 3] == 0)
        & (result[:, 4] == 0)
    )
    result[accidentally_inactive, dominant] = np.round(np.exp(log_centers[dominant]) * 1_000_000, -3)
    return result


def main() -> None:
    n_total = 12_000
    n_inactive = 7_200
    n_active = n_total - n_inactive

    inactive = np.zeros((n_inactive, 5))
    inactive[:, 0] = np.round(RNG.uniform(0, 9_500_000, n_inactive), -3)

    counts = [int(n_active * row[1]) for row in ARCHETYPES]
    counts[-1] += n_active - sum(counts)

    active_blocks = []
    true_segments = []
    for (label, _, centers), count in zip(ARCHETYPES, counts):
        active_blocks.append(monetary_values(centers, count))
        true_segments.extend([label] * count)

    values = np.vstack([inactive, *active_blocks])
    labels = np.array(["Inactive"] * n_inactive + true_segments)
    order = RNG.permutation(n_total)

    sectors = np.array(["Services", "Manufacturing", "Trade"])
    sector_p = np.array([0.46, 0.34, 0.20])
    frame = pd.DataFrame(
        {
            "customer_id": [f"SYN-{i:06d}" for i in range(1, n_total + 1)],
            "company_age_years": RNG.integers(1, 41, n_total),
            "relationship_years": RNG.integers(1, 17, n_total),
            "sector": RNG.choice(sectors, n_total, p=sector_p),
            "deposit_value": values[:, 0],
            "loan_value": values[:, 1],
            "transfer_value": values[:, 2],
            "letter_of_credit_value": values[:, 3],
            "guarantee_value": values[:, 4],
            "synthetic_archetype": labels,
        }
    ).iloc[order].reset_index(drop=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(frame):,} fictional records to {OUTPUT}")


if __name__ == "__main__":
    main()
