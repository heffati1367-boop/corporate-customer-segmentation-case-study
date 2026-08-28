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
    # label, share among active customers, deposits, loans, transfers, LC,
    # guarantees, fictional average customer profit
    ("Low-profit deposit-led", 0.45, [10.7, 0.0, 0.0, 0.0, 0.0], 6e9),
    ("Mid-profit deposit & loan", 0.12, [10.6, 12.0, 0.0, 0.0, 0.0], 190e9),
    ("Low-profit deposit & guarantee", 0.11, [10.8, 0.0, 0.0, 0.0, 11.2], 72e9),
    ("Low-profit deposit, loan & transfer", 0.07, [10.9, 12.1, 10.0, 0.0, 0.0], 92e9),
    ("Mid-profit deposit, loan & guarantee", 0.09, [11.0, 11.7, 0.0, 0.0, 11.5], 205e9),
    ("Mid-profit deposit & transfer", 0.07, [11.5, 0.0, 10.5, 0.0, 0.0], 185e9),
    ("Loss-making multi-product with trade finance", 0.05, [11.3, 12.3, 10.1, 11.9, 11.6], -420e9),
    ("High-profit diversified without trade finance", 0.04, [11.8, 12.6, 10.7, 0.0, 12.0], 650e9),
]


def monetary_values(log_centers: list[float], count: int) -> np.ndarray:
    """Create non-negative, right-skewed monetary values with structural zeros."""
    result = np.empty((count, len(log_centers)))
    for j, center in enumerate(log_centers):
        if center < 1:
            result[:, j] = 0
            continue
        values = np.exp(RNG.normal(center, 0.38, size=count)) * 1_000_000
        # Product participation is defined by the archetype. Keeping active
        # products non-zero avoids turning random missingness into a separate
        # mathematical cluster during this portfolio demonstration.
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
    profit_blocks = []
    income_blocks = []
    cost_blocks = []
    for (label, _, centers, profit_mean), count in zip(ARCHETYPES, counts):
        active_blocks.append(monetary_values(centers, count))
        true_segments.extend([label] * count)

        profit_scale = max(abs(profit_mean) * 0.18, 2e9)
        profit = RNG.normal(profit_mean, profit_scale, count)
        cost_center = 280e9 if profit_mean >= 0 else 900e9
        cost = np.exp(RNG.normal(np.log(cost_center), 0.32, count))
        income = np.maximum(cost + profit, 1e8)
        profit_blocks.append(profit)
        income_blocks.append(income)
        cost_blocks.append(cost)

    values = np.vstack([inactive, *active_blocks])
    labels = np.array(["Inactive"] * n_inactive + true_segments)
    inactive_cost = np.exp(RNG.normal(np.log(2e9), 0.35, n_inactive))
    inactive_profit = RNG.normal(-0.2e9, 0.12e9, n_inactive)
    customer_profit = np.concatenate([inactive_profit, *profit_blocks])
    customer_cost = np.concatenate([inactive_cost, *cost_blocks])
    customer_income = np.concatenate([np.maximum(inactive_cost + inactive_profit, 1e7), *income_blocks])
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
            "customer_income": np.round(customer_income, -3),
            "customer_cost": np.round(customer_cost, -3),
            "customer_profit": np.round(customer_profit, -3),
            "synthetic_archetype": labels,
        }
    ).iloc[order].reset_index(drop=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(frame):,} fictional records to {OUTPUT}")


if __name__ == "__main__":
    main()
