# Home Credit Default Risk Assessment

A web app that estimates the risk of a loan applicant defaulting, built on the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) dataset. Enter a customer ID to get a risk score and see how it compares with the decision threshold.

**Stack:** Python 3.8, Flask, LightGBM, XGBoost, scikit-learn, pandas, SQLite, Docker

## Contents

- [Problem](#problem)
- [How it works](#how-it-works)
- [Model performance](#model-performance)
- [Quick start](#quick-start)
- [Using the app](#using-the-app)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Future work](#future-work)

## Problem

Many loan applicants have little or no credit history. The goal is to use their application details and past financial records to estimate how likely they are to have difficulty repaying. It is a binary classification task with imbalanced classes, evaluated with ROC-AUC.

## How it works

```mermaid
flowchart LR
    A[Kaggle CSV files] --> B[build_data.py]
    B --> C[(SQLite database)]
    B --> D[Grouped statistics]
    E[Customer ID] --> F[Flask app]
    C --> F
    F --> G[Feature pipeline]
    D --> G
    G --> H[3 LightGBM models]
    H --> I[Risk score and threshold]
```

1. `build_data.py` turns the Kaggle CSV files into a SQLite database and grouped statistics.
2. The pipeline builds features from the application, credit bureau and payment history.
3. XGBoost models fill in missing external scores.
4. Three LightGBM models are averaged to give the risk score.
5. Scores of 7.18% or higher are flagged. Scores within 1 percentage point of this cut-off are marked **borderline**.

The cut-off is low because defaults are rare (about 8% of the training data).

## Model performance

These figures come from the saved outputs of the original training notebooks, which used the full dataset. They were not re-measured for the Docker setup.

| Model | Cross-validation ROC-AUC |
|---|---|
| Logistic regression (SGD) | about 0.79 |
| LightGBM, 300 features (used by the app) | 0.803 |
| Stacking classifier (best in the experiments) | 0.807 |

The app uses the smaller 300-feature model to reduce computing requirements.

## Quick start

You need Docker Desktop (running) and the Kaggle data. Accept the competition rules on Kaggle, then place these files in `data/raw/`:

```
application_train.csv      application_test.csv
bureau.csv                 bureau_balance.csv
previous_application.csv   installments_payments.csv
POS_CASH_balance.csv       credit_card_balance.csv
```

Build the image:

```bash
docker build -t credit-risk .
```

Run it (Windows Command Prompt):

```bat
docker run -p 5000:5000 -v "%cd%\data:/app/data" credit-risk
```

Run it (macOS or Linux):

```bash
docker run -p 5000:5000 -v "$(pwd)/data:/app/data" credit-risk
```

The first start takes a few minutes while the database is built. Then open http://localhost:5000 and try customer ID `100001`.

## Using the app

1. Open http://localhost:5000 and go to the prediction page.
2. Enter a customer ID from `application_train.csv` or `application_test.csv`.
3. Read the risk score, the cut-off and the client statistics.

If you use a sample of the data, only customers in your sample files are available. History features are meaningful only for customers whose records were included.

To stop the app, find its ID with `docker ps`, then run `docker stop <ID>`.

## Tests

```bash
docker run --rm credit-risk python -m pytest
```

The tests cover page loading, input validation and the missing-database message. They do not check model accuracy.

## Troubleshooting

| Problem | Fix |
|---|---|
| `failed to connect to the docker API` | Start Docker Desktop and wait until the engine is running. |
| Hash mismatch or download failure during build | The download was interrupted. Check your connection and build again. |
| `FileNotFoundError` for a CSV | Check the eight files are in `data/raw/` and that you used the `-v` option. |
| `port is already allocated` | Stop the old container, or use `-p 5001:5000` and open port 5001. |
| `No application found` | That customer is not in your data files. |
| Container stops during the data build | The full dataset needs a lot of memory. Give Docker more, or use a sample. |

## Project structure

| Path | Purpose |
|---|---|
| `Deployment/app.py` | Flask web app |
| `Deployment/pipeline.py` | Preprocessing and prediction |
| `Deployment/Final Pipeline Files/` | Saved models and lookup files |
| `build_data.py` | Builds the database and grouped statistics |
| `tests/` | App tests |
| `EDA - Home Credit Default.ipynb` | Exploratory analysis |
| `Feature Engineering and Modelling.ipynb` | Features and model selection |
| `Deployment Model Trainnig - 300 Features.ipynb` | Smaller model used by the app |
| `Final.ipynb` | End-to-end pipeline |

## Limitations

- The app was run with a sample of the data. Grouped statistics from a sample are approximate, so scores can differ from those of the original model.
- `REGION_RATING_MAX` holds the minimum, and social-circle outliers are not removed. The models were trained this way, so fixing these requires retraining.
- The risk factors listed on the result page are general, not an explanation of an individual score.
- This is a learning project and should not be used for real lending decisions.

## Future work

- Per-customer explanations of each score (for example, with SHAP)
- Retraining with the feature issues fixed
- Automated checks on every push

## Credits

Data from Home Credit Group via Kaggle. This project improves on an earlier Home Credit Default Risk case study, adding bug fixes, a data build script, Docker setup and tests.
