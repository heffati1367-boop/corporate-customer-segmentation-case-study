from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def money(value: float) -> str:
    sign = "-" if value < 0 else ""
    absolute = abs(value)
    if absolute >= 1e12:
        return f"{sign}${absolute / 1e12:.1f}T"
    if absolute >= 1e9:
        return f"{sign}${absolute / 1e9:.1f}B"
    if absolute >= 1e6:
        return f"{sign}${absolute / 1e6:.1f}M"
    return f"{sign}${absolute:,.0f}"


def main() -> None:
    profiles = pd.read_csv(ROOT / "outputs" / "segment_profiles.csv")
    evaluation = pd.read_csv(ROOT / "outputs" / "cluster_evaluation.csv")
    customers = pd.read_csv(ROOT / "outputs" / "segmented_customers.csv", low_memory=False)

    total = int(len(customers))
    inactive = int((customers["cluster_id"] == 0).sum())
    active = total - inactive
    selected_k = int(profiles["cluster_id"].max())
    selected = evaluation.loc[evaluation["k"] == selected_k].iloc[0]

    palette = ["#94a3b8", "#2563eb", "#14b8a6", "#f59e0b", "#8b5cf6", "#ef4444", "#0ea5e9", "#22c55e", "#f97316"]
    segments = []
    for i, row in profiles.sort_values("cluster_id").reset_index(drop=True).iterrows():
        segments.append(
            {
                "cluster": int(row.cluster_id),
                "name": row.segment,
                "customers": int(row.customers),
                "share": round(float(row.share) * 100, 1),
                "color": palette[i % len(palette)],
                "deposit": money(row.deposit_value),
                "loan": money(row.loan_value),
                "transfer": money(row.transfer_value),
                "lc": money(row.letter_of_credit_value),
                "guarantee": money(row.guarantee_value),
                "profit": money(row.customer_profit),
            }
        )

    payload = {
        "segments": segments,
        "evaluation": evaluation.round(4).to_dict(orient="records"),
        "selected_k": selected_k,
    }
    template = (ROOT / "dashboard" / "template.html").read_text(encoding="utf-8")
    html = (
        template.replace("__TOTAL__", f"{total:,}")
        .replace("__ACTIVE__", f"{active:,}")
        .replace("__INACTIVE_SHARE__", f"{inactive / total:.1%}")
        .replace("__BEST_K__", str(selected_k))
        .replace("__SILHOUETTE__", f"{selected.silhouette:.3f}")
        .replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False))
    )
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "index.html").write_text(html, encoding="utf-8")
    print(f"Built {docs / 'index.html'}")


if __name__ == "__main__":
    main()
