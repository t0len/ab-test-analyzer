# A/B Test Analysis Tool

Interactive Streamlit app for analyzing A/B experiments with automatic outlier detection, statistical tests, visualizations, and downloadable PDF conclusions.

## Tech stack

- Python
- Streamlit
- pandas / NumPy
- SciPy
- Plotly
- ReportLab for PDF export
- pytest

## Features

- Upload CSV experiment data.
- Select variant and metric columns.
- Detect and optionally remove outliers with the IQR rule.
- Run:
  - Two-proportion Z-test for binary conversion metrics.
  - Welch t-test for mean comparison.
  - Mann-Whitney U-test for non-parametric comparison.
- Visualize distributions and variant-level means.
- Export a PDF report with summary statistics and statistical conclusions.
- Includes a simulated product experiment dataset with around 12% relative lift in conversion rate for Variant B.

## Expected CSV format

Minimum required columns:

```csv
variant,converted
A,0
A,1
B,0
B,1
```

The `variant` column must contain both `A` and `B`. Binary metrics for Z-test must be encoded as `0` and `1`.

Bundled demo file: `data/simulated_ab_test.csv`.

## Local setup

```bash
git clone https://github.com/<your-username>/ab-test-analyzer.git
cd ab-test-analyzer

python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate     # Windows PowerShell

pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Run tests

```bash
pytest -q
```

## Project structure

```text
ab-test-analyzer/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── simulated_ab_test.csv
├── src/
│   ├── __init__.py
│   ├── ab_testing.py
│   └── reporting.py
├── tests/
│   └── test_ab_testing.py
└── .streamlit/
    └── config.toml
```

## CV bullet

Built an interactive Streamlit web app for A/B test analysis using Python, SciPy, and pandas; supported CSV upload, IQR-based outlier detection, Z-test, Welch t-test, Mann-Whitney U-test, visualizations, and PDF report export. Applied the tool to a simulated product experiment showing approximately 12% relative lift in conversion rate.

## Notes on interpretation

Statistical significance should be validated with business context, sample quality, instrumentation checks, and guardrail metrics before product rollout.
