from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.segmentation import run_segmentation, save_outputs


def main() -> None:
    data = pd.read_csv(ROOT / "data" / "synthetic_customers.csv")
    # Eight active clusters are retained for business interpretability and
    # continuity with the reconstructed case-study design. The full k=2..10
    # evaluation remains available for reviewers.
    result = run_segmentation(data, selected_k=8)
    save_outputs(result, ROOT / "outputs")
    print(f"Selected k: {result.selected_k}")
    print(f"Silhouette score: {result.silhouette:.3f}")
    print(result.profiles[["cluster_id", "segment", "customers", "share"]].to_string(index=False))


if __name__ == "__main__":
    main()
