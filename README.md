# Attrition Lab

**How can a classifier get 84% accuracy and miss every departure?** In the 294-record test set, 247 people stayed. A rule that always predicts “stays” gets those 247 right while missing all 47 departures.

[Try the live dashboard](https://sailesh1002.github.io/Machine-Learning-Project-On-Employee-Attrition-Prediction-Using-Python/) · [Offline HTML](https://github.com/Sailesh1002/Machine-Learning-Project-On-Employee-Attrition-Prediction-Using-Python/raw/refs/heads/main/Attrition_Lab.html) · [Read the model card](MODEL_CARD.md) · [Inspect the results](docs/report.json) · [Run locally](#run-locally)

This rebuild of my MCA employee attrition project compares two classifiers on IBM’s fictional HR dataset. Move the score threshold to see every false alarm and missed departure. The dashboard uses aggregate counts and works without a backend.

[![Dashboard showing 21 detected departures, 26 missed departures and 14 false alarms at the 38% threshold](assets/dashboard.png)](https://sailesh1002.github.io/Machine-Learning-Project-On-Employee-Attrition-Prediction-Using-Python/)

## What changed when I lowered the threshold?

At a 50% cutoff, logistic regression found 15 departures and generated 5 false alarms. At 38%, it found **6 additional departures at the cost of 9 more false alarms**. Accuracy fell from 87.4% to 86.4%. An accuracy-only comparison would hide this trade-off.

| Test results | Threshold | Average precision | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Constant score, always stays | 50% | 0.160 | Undefined | 0.0% | 0.000 | 84.0% |
| Logistic regression | 38% | **0.594** | 60.0% | 44.7% | 0.512 | 86.4% |
| Random forest | 20% | 0.458 | 44.2% | 72.3% | 0.548 | 81.0% |

Logistic regression ranked first by out-of-fold average precision, the selection criterion. Random forest caught more departures at its own selected threshold but raised 43 false alarms. With just 47 departures, the estimates have considerable uncertainty. See the [bootstrap intervals](MODEL_CARD.md#uncertainty).

## Experiment design

1. Verify the [IBM CSV](https://github.com/IBM/employee-attrition-aif360/blob/13287d5f717dc978eda249aef4665e04c7cec8b0/data/emp_attrition.csv) against a pinned SHA-256 checksum. Split 1,470 rows into 1,176 training and 294 test records, stratified by outcome.
2. Fit scaling and one-hot encoding inside each training fold. Compare regularized logistic regression and a 300-tree random forest on the same five folds.
3. Use pooled out-of-fold scores to choose a model by average precision and a threshold per model by F1. Refit on the training set. Evaluate both on the untouched holdout.
4. Publish only aggregate metrics. The slider explores the holdout after evaluation. Choosing a new threshold from this view would require a fresh test set.

## Run locally

Use Python 3.12 from the repository root. To view the dashboard without installing dependencies, run `python -m http.server 8000 --directory docs --bind 127.0.0.1` and open [localhost](http://127.0.0.1:8000/).

For the experiment and API, first create a virtual environment with `python -m venv .venv`. Activate it with `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` on macOS and Linux.

```sh
python -m pip install -r requirements.txt
python -m attrition.train
python -m attrition.export
python -m unittest discover -v
python -m uvicorn attrition.api:app --port 8000
```

The first training or data test downloads the pinned dataset and caches it under `data/`. The API reads the checked-in report at startup. Restart after retraining.

| Local route | Purpose |
|---|---|
| [Dashboard](http://127.0.0.1:8000/) | Compare thresholds and export a CSV |
| [GET /api/metrics?model=forest&threshold=20](http://127.0.0.1:8000/api/metrics?model=forest&threshold=20) | Inspect one threshold from 0 through 100. Omit it for the cross-validation choice |
| [GET /api/health](http://127.0.0.1:8000/api/health) | Check the report size and seed |
| [API documentation](http://127.0.0.1:8000/api/docs) | Try the validated FastAPI endpoints |

For Docker, run `docker build -t attrition-lab .` followed by `docker run --rm -p 127.0.0.1:8000:8000 attrition-lab`. For static hosting, serve the contents of `docs/`. The Python API runs locally or in the container.

## Review the implementation

- [Data contract](attrition/data.py) verifies input integrity and selects 24 features.
- [Training](attrition/train.py) keeps model selection separate from the test set.
- [Metrics](attrition/metrics.py) computes 101 thresholds per model and stratified bootstrap intervals.
- [Tests](tests/test_experiment.py) check the split, unknown categories, invalid API inputs and agreement with scikit-learn. [CI](.github/workflows/ci.yml) reruns training and checks for changes to the committed report.

**Scope** · Educational benchmark on fictional data. It has no defined prediction horizon, real employment outcomes or evidence of causal effects. Do not use it to make decisions about employees.
