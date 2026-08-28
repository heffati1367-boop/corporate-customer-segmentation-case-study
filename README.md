# Corporate Customer Segmentation Case Study

A privacy-safe reconstruction of a real-world corporate customer analytics methodology. The project uses **100% synthetic data** to demonstrate how K-means clustering can turn multi-product financial behavior into actionable customer segments.

> **Confidentiality:** no customer record, identifier, monetary value, company name, or source file from any financial institution is included in this repository.

## Live dashboard

After GitHub Pages is enabled from the `/docs` folder, the dashboard will be available at:

`https://heffati1367-boop.github.io/corporate-customer-segmentation-case-study/`

## Business question

How can a financial-services team identify distinct corporate customer groups based on product usage and translate those groups into practical marketing, relationship-management, and cross-sell strategies?

## What the project demonstrates

- Business-rule separation of inactive customer relationships
- Handling of zero-heavy and highly skewed monetary variables
- `log1p` transformation and standardization
- K-means comparison for `k = 2..10`
- Silhouette-score and inertia-based model assessment
- Product-led segment profiling across:
  - Deposits
  - Loans
  - Transfers
  - Letters of credit
  - Guarantees
- Profitability-aware business interpretation using fictional income, cost, and profit fields
- Responsive, dependency-free portfolio dashboard
- Reproducible data generation and automated tests

## Method

1. Generate fictional corporate customer records with deterministic random seeds.
2. Apply a transparent inactivity rule before clustering.
3. Transform financial values with `log1p` to reduce skewness.
4. Standardize features so product scales are comparable.
5. Evaluate K-means solutions from 2 to 10 clusters using silhouette score and inertia.
6. Retain eight active clusters by balancing statistical quality with business interpretability, then translate them into profitability and product-led profiles.

## Project structure

```text
.
├── dashboard/             # dashboard source template
├── data/                  # generated synthetic input data
├── docs/                  # GitHub Pages output
├── outputs/               # segmentation results and model evaluation
├── scripts/               # data generation, analysis, dashboard build
├── src/                   # reusable segmentation pipeline
└── tests/                 # privacy and pipeline checks
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/generate_synthetic_data.py
python scripts/run_analysis.py
python scripts/build_dashboard.py
python -m unittest discover -s tests -v
```

Then open `docs/index.html` in a browser.

## Portfolio context

This public case study reconstructs an analytical approach previously applied at a larger real-world scale. The public dataset is intentionally smaller and fully synthetic so the complete workflow can be reviewed without exposing confidential information.

## Author

**Hossein Effati**

Data & BI Analyst · Customer Analytics · Python · SQL · Power BI

- [LinkedIn](https://www.linkedin.com/in/hossein-effati)
- [GitHub](https://github.com/heffati1367-boop)
