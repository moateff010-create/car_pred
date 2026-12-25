# Used Car Price Prediction

A machine learning project that predicts the price of used cars with **XGBoost**, including data cleaning, outlier handling, exploratory analysis, and model evaluation.

## Overview

The script (`car_price_pred.py`) loads a used-cars dataset, cleans it, explores it with several plots, transforms the target to reduce skewness, and trains a gradient-boosted regression model. Predictions are converted back to the original price scale for evaluation.

## Project Structure

```
.
├── car_price_pred.py   # Full pipeline: cleaning, EDA, training, evaluation
└── README.md
```

The dataset (`used_cars.csv`) is expected at `D:/datasets/used_cars.csv`. Change the path at the top of the script if yours is elsewhere.

## Dataset

The data contains one row per listed car. Columns used in the script include:

| Column | Description |
|---|---|
| `brand`, `model` | Car make and model |
| `model_year` | Year of manufacture |
| `milage` | Mileage (stored as text, e.g. `"51,000 mi."`) |
| `fuel_type` | Fuel type |
| `accident` | Accident / damage history |
| `clean_title` | Title status (dropped) |
| `price` | Target, stored as text (e.g. `"$10,300"`) |

All remaining columns in the file are used as features.

## Pipeline

1. **Duplicates:** count and drop duplicate rows.
2. **Price cleaning:** remove `$` and `,`, convert to integer, and drop listings priced at 300,000 or more.
3. **Mileage cleaning:** remove `mi.` and `,`, convert to integer.
4. **Outliers:** clip `milage` using the IQR rule (Q1 − 1.5·IQR, Q3 + 1.5·IQR).
5. **Missing values:** fill `fuel_type` and `accident` with `"Unknown"`, and drop `clean_title`.
6. **Feature engineering:** `Car_Age = 2026 - model_year`.
7. **EDA:** top brands, mileage vs price, average price by model year, fuel type, and accident status, plus top models by average price.
8. **Target transform:** apply `log1p` to `price` and compare skewness before and after.
9. **Encoding:** convert categorical columns to pandas `category` dtype (handled natively by XGBoost).
10. **Split:** 80% train / 20% test with `random_state=42`.

## Model

`XGBRegressor` with these settings:

| Parameter | Value |
|---|---|
| `n_estimators` | 300 |
| `learning_rate` | 0.05 |
| `max_depth` | 6 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |
| `tree_method` | `hist` |
| `enable_categorical` | `True` |
| `random_state` | 42 |

Predictions are transformed back with `np.expm1` before computing metrics, so errors are in the original price units.

## Evaluation Metrics

- **RMSE** (root mean squared error)
- **R²** score
- **MAE** (mean absolute error)

| Metric | Value |
|---|---|
| RMSE | 22812.61820 |
| R² | 0.65638 |
| MAE | 9995.99849 |

The script also prints a table of the first 10 test rows with actual vs predicted prices.

## Requirements

- Python 3.9+
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn (version with `root_mean_squared_error`, 1.4 or newer)
- xgboost

Install everything with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost
```

## Usage

1. Place `used_cars.csv` in the folder set in the script, or edit the path.
2. Run:

```bash
python car_price_pred.py
```

The script prints cleaning summaries and metrics, and opens the plots one after another.

## Possible Improvements

- Hyperparameter tuning with `GridSearchCV` or `Optuna`.
- Cross-validation instead of a single train/test split.
- Feature engineering from `engine`, `transmission`, and color columns.
- Feature importance and SHAP analysis.
- Save the trained model with `joblib` for reuse.
