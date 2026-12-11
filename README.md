# Classification Metrics & Business Cost Simulator

An interactive web app that shows how a classifier's decision threshold changes
its confusion matrix, metrics and business cost.

Inspired by [lou.tools/confusion-matrix](https://lou.tools/confusion-matrix/).
Written from scratch in Python.

## Features
- Four business scenarios: card fraud, customer churn, quality control, medical screening
- Upload your own CSV of actual classes and model scores
- Editable cost for false positives and false negatives
- Threshold slider with a one-click "cheapest threshold" button
- Confusion matrix, accuracy, precision, recall and F1
- Cost-versus-threshold chart and score distribution chart

## Setup
Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## Run the tests
```bash
python -m pytest
```

## Using your own data
Upload a CSV with one column for the actual class (exactly two values) and one
for the model's score between 0 and 1. Try `sample_data.csv`.

## Files
| File | Purpose |
|---|---|
| `app.py` | User interface |
| `logic.py` | Metrics, cost and sample data |
| `test_logic.py` | Tests for the logic |

## Limitations
Binary classification only. Sample data and costs are made up. Correct
predictions are treated as costing nothing.
