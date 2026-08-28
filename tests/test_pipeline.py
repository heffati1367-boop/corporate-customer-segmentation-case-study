import unittest
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.segmentation import FEATURES, inactive_mask, run_segmentation


class SegmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(ROOT / "data" / "synthetic_customers.csv")
        cls.result = run_segmentation(cls.data, selected_k=8)

    def test_dataset_is_fictional_and_unique(self):
        self.assertTrue(self.data["customer_id"].str.startswith("SYN-").all())
        self.assertFalse(self.data["customer_id"].duplicated().any())

    def test_inactive_business_rule(self):
        mask = inactive_mask(self.data)
        self.assertEqual(int(mask.sum()), 7_200)
        self.assertTrue((self.result.customers.loc[mask, "segment"] == "Inactive").all())

    def test_active_clusters_and_outputs(self):
        active = self.result.customers["cluster_id"] > 0
        self.assertEqual(self.result.customers.loc[active, "cluster_id"].nunique(), 8)
        self.assertGreater(self.result.silhouette, 0.60)
        self.assertFalse(self.result.customers["segment"].isna().any())
        self.assertTrue((self.result.customers[FEATURES] >= 0).all().all())
        self.assertFalse(self.result.customers["segment"].str.contains("Mixed-product").any())
        loss_making = self.result.profiles["segment"].str.startswith("Loss-making")
        high_profit = self.result.profiles["segment"].str.startswith("High-profit")
        self.assertLess(self.result.profiles.loc[loss_making, "customer_profit"].iloc[0], 0)
        self.assertGreater(self.result.profiles.loc[high_profit, "customer_profit"].iloc[0], 0)


if __name__ == "__main__":
    unittest.main()
