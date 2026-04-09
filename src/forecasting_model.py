"""
forecasting_model.py
--------------------
Builds and evaluates disease forecasting models for COVID-19 daily case
prediction in India at the national level.

Models:
  1. ARIMA (statistical baseline)
  2. Random Forest Regressor (with engineered features and mobility data)
  3. Gradient Boosting Regressor (ensemble approach)

Evaluation strategy:
  - Temporal train/test split: training up to Jan 31, 2022; test Feb 1 to Apr 1, 2022
    (captures the Omicron wave decline for non-trivial forecasting)
  - Metrics: MAE, RMSE, MAPE, R-squared
  - Rolling-origin cross-validation (5 folds, 60 days each)

Outputs:
  outputs/model_metrics.csv, outputs/predictions.csv, outputs/cv_results.json
  figures/forecast_comparison.png, feature_importance.png,
  residual_analysis.png, spatial_heatmap.png
"""

import pandas as pd
import numpy as np
import os
import json
import warnings

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

FEATURE_COLS = [
    "lag_1d", "lag_3d", "lag_7d", "lag_14d",
    "rolling_mean_7d", "rolling_mean_14d",
    "rolling_std_7d", "rolling_std_14d",
    "growth_rate_7d",
    "day_of_week", "month", "is_weekend", "days_since_start",
    "retail_and_recreation_7d_avg", "grocery_and_pharmacy_7d_avg",
    "transit_stations_7d_avg", "workplaces_7d_avg", "residential_7d_avg",
]
TARGET = "daily_confirmed"

TEST_START = "2022-02-01"
TEST_END = "2022-04-01"


def mape(y_true, y_pred):
    mask = y_true > 100
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def load_data():
    df = pd.read_csv(os.path.join(DATA_DIR, "processed_national.csv"), parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def split_data(df):
    test_mask = (df["date"] >= TEST_START) & (df["date"] <= TEST_END)
    train = df[(df["date"] < TEST_START)].copy()
    test = df[test_mask].copy()
    print(f"Train: {train['date'].min().date()} to {train['date'].max().date()} ({len(train)} days)")
    print(f"Test:  {test['date'].min().date()} to {test['date'].max().date()} ({len(test)} days)")
    return train, test


def fit_arima(train, n_steps):
    series = train["rolling_mean_7d"].values
    model = ARIMA(series, order=(5, 1, 2))
    fit = model.fit()
    return np.maximum(fit.forecast(steps=n_steps), 0)


def fit_rf(X_train, y_train, X_test):
    rf = RandomForestRegressor(
        n_estimators=300, max_depth=15, min_samples_leaf=5,
        max_features=0.7, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    return rf, np.maximum(rf.predict(X_test), 0)


def fit_gbr(X_train, y_train, X_test):
    gbr = GradientBoostingRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, min_samples_leaf=10, random_state=42
    )
    gbr.fit(X_train, y_train)
    return gbr, np.maximum(gbr.predict(X_test), 0)


def evaluate(y_true, y_pred, name):
    return {
        "Model": name,
        "MAE": round(mean_absolute_error(y_true, y_pred), 1),
        "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 1),
        "MAPE (%)": round(mape(y_true, y_pred), 2),
        "R-squared": round(r2_score(y_true, y_pred), 4),
    }


def rolling_cv(df, model_fn, n_folds=5, fold_size=60):
    scores = []
    cutoff = len(df[df["date"] < TEST_START])
    for i in range(n_folds):
        te_end = cutoff - i * fold_size
        te_start = te_end - fold_size
        if te_start < 100:
            break
        tr = df.iloc[:te_start]
        te = df.iloc[te_start:te_end]
        _, preds = model_fn(tr[FEATURE_COLS].values, tr[TARGET].values, te[FEATURE_COLS].values)
        scores.append(mean_absolute_error(te[TARGET].values, preds))
    return scores


def plot_forecasts(test, y_test, preds_dict):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(test["date"], y_test, "k-", linewidth=2, label="Actual", alpha=0.9)
    colors = {"ARIMA": "#2196F3", "Random Forest": "#4CAF50", "Gradient Boosting": "#FF9800"}
    for name, preds in preds_dict.items():
        ax.plot(test["date"], preds, "--", color=colors[name], linewidth=1.5, label=name, alpha=0.85)
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Confirmed Cases")
    ax.set_title("COVID-19 Daily Case Forecast: India (Feb-Apr 2022, Wave 3 Decline)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "forecast_comparison.png"), dpi=150)
    plt.close()


def plot_feature_importance(model):
    imp = model.feature_importances_
    idx = np.argsort(imp)[::-1][:15]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(range(len(idx)), imp[idx][::-1], color="#5C6BC0")
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([FEATURE_COLS[i] for i in idx][::-1], fontsize=9)
    ax.set_xlabel("Importance")
    ax.set_title("Gradient Boosting: Feature Importance (Top 15)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "feature_importance.png"), dpi=150)
    plt.close()


def plot_residuals(y_test, y_pred):
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].scatter(y_pred, residuals, alpha=0.5, s=15, color="#7E57C2")
    axes[0].axhline(0, color="red", linestyle="--", alpha=0.7)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residuals vs Predicted")
    axes[1].hist(residuals, bins=25, color="#7E57C2", edgecolor="white", alpha=0.8)
    axes[1].set_xlabel("Residual")
    axes[1].set_title("Residual Distribution")
    plot_acf(residuals, lags=20, ax=axes[2], color="#7E57C2")
    axes[2].set_title("Residual Autocorrelation")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "residual_analysis.png"), dpi=150)
    plt.close()


def plot_spatial_heatmap():
    states = pd.read_csv(os.path.join(DATA_DIR, "processed_states.csv"), parse_dates=["date"])
    states["year_month"] = states["date"].dt.to_period("M").astype(str)
    pivot = states.groupby(["state", "year_month"])["daily_confirmed"].mean().reset_index()
    matrix = pivot.pivot(index="state", columns="year_month", values="daily_confirmed")
    cols = matrix.columns[::3]
    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(matrix[cols], cmap="YlOrRd", ax=ax, linewidths=0.3,
                cbar_kws={"label": "Avg. Daily Cases"})
    ax.set_title("State-Level Monthly Average COVID-19 Cases (India)")
    ax.set_xlabel("Month")
    ax.set_ylabel("")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "spatial_heatmap.png"), dpi=150)
    plt.close()


def run_pipeline():
    print("=" * 60)
    print("FORECASTING MODEL PIPELINE")
    print("=" * 60)

    df = load_data()
    train, test = split_data(df)
    X_train, y_train = train[FEATURE_COLS].values, train[TARGET].values
    X_test, y_test = test[FEATURE_COLS].values, test[TARGET].values

    results = []
    preds_dict = {}

    # ARIMA
    print("\n[1/3] ARIMA(5,1,2)...")
    arima_preds = fit_arima(train, len(test))
    results.append(evaluate(y_test, arima_preds, "ARIMA"))
    preds_dict["ARIMA"] = arima_preds

    # Random Forest
    print("[2/3] Random Forest (300 trees)...")
    rf_model, rf_preds = fit_rf(X_train, y_train, X_test)
    results.append(evaluate(y_test, rf_preds, "Random Forest"))
    preds_dict["Random Forest"] = rf_preds

    # Gradient Boosting
    print("[3/3] Gradient Boosting (400 trees)...")
    gbr_model, gbr_preds = fit_gbr(X_train, y_train, X_test)
    results.append(evaluate(y_test, gbr_preds, "Gradient Boosting"))
    preds_dict["Gradient Boosting"] = gbr_preds

    # Cross-validation
    print("\n[CV] Rolling-origin (5 folds)...")
    rf_cv = rolling_cv(df, fit_rf)
    gbr_cv = rolling_cv(df, fit_gbr)
    print(f"  RF  CV-MAE: {np.mean(rf_cv):,.1f} +/- {np.std(rf_cv):,.1f}")
    print(f"  GBR CV-MAE: {np.mean(gbr_cv):,.1f} +/- {np.std(gbr_cv):,.1f}")

    # Save outputs
    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(os.path.join(OUT_DIR, "model_metrics.csv"), index=False)
    print(f"\n{metrics_df.to_string(index=False)}")

    pd.DataFrame({
        "date": test["date"].values,
        "actual": y_test,
        "arima": np.round(arima_preds).astype(int),
        "random_forest": np.round(rf_preds).astype(int),
        "gradient_boosting": np.round(gbr_preds).astype(int),
    }).to_csv(os.path.join(OUT_DIR, "predictions.csv"), index=False)

    json.dump({
        "rf_cv_mae": [round(x, 1) for x in rf_cv],
        "gbr_cv_mae": [round(x, 1) for x in gbr_cv],
        "rf_cv_mean": round(np.mean(rf_cv), 1),
        "gbr_cv_mean": round(np.mean(gbr_cv), 1),
    }, open(os.path.join(OUT_DIR, "cv_results.json"), "w"), indent=2)

    # Figures
    print("\nGenerating figures...")
    plot_forecasts(test, y_test, preds_dict)
    plot_feature_importance(gbr_model)
    plot_residuals(y_test, gbr_preds)
    plot_spatial_heatmap()
    print("Pipeline complete.")


if __name__ == "__main__":
    run_pipeline()
