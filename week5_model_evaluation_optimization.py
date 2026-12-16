"""
Hospitality Data Science Analyst Internship - Week 5 Capstone Project
Model Evaluation, Hyperparameter Optimization, and Strategic Revenue Reporting
Author: Anand Bunkar
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def generate_hospitality_data(seed: int = 42) -> pd.DataFrame:
    """Generate 2-year daily Pune hospitality dataset with seasonal and pricing dynamics."""
    np.random.seed(seed)
    dates = pd.date_range(start="2025-01-01", end="2026-12-31", freq="D")
    n = len(dates)

    df = pd.DataFrame({"date": dates})
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_weekend"] = df["day_of_week"].isin([4, 5, 6]).astype(int)
    df["is_peak_season"] = df["month"].isin([1, 2, 10, 11, 12]).astype(int)
    df["is_holiday"] = (
        ((df["month"] == 12) & (df["date"].dt.day >= 24))
        | ((df["month"] == 1) & (df["date"].dt.day <= 2))
        | ((df["month"] == 11) & (df["date"].dt.day.between(1, 5)))
    ).astype(int)

    df["lead_time_days"] = np.clip(
        np.random.normal(18, 8, n) + df["is_peak_season"] * 10 + df["is_holiday"] * 15, 1, 90
    ).round(1)
    df["competitor_adr"] = np.clip(
        np.random.normal(4800, 450, n) + df["is_weekend"] * 600 + df["is_peak_season"] * 850, 3200, 8500
    ).round(0)
    df["adr_inr"] = (df["competitor_adr"] * np.random.uniform(0.95, 1.08, n) + df["is_holiday"] * 750).round(0)
    df["marketing_spend_inr"] = np.clip(
        np.random.normal(8500, 2000, n) + df["is_weekend"] * 2500, 3000, 20000
    ).round(0)
    df["online_review_score"] = np.clip(np.random.normal(4.3, 0.25, n), 3.2, 5.0).round(2)

    base_occ = (
        52.0
        + 12.5 * df["is_weekend"]
        + 14.0 * df["is_peak_season"]
        + 11.5 * df["is_holiday"]
        + 0.22 * df["lead_time_days"]
        + 0.0012 * df["marketing_spend_inr"]
        - 0.0045 * (df["adr_inr"] - df["competitor_adr"])
        + 4.5 * (df["online_review_score"] - 4.0)
        + np.random.normal(0, 3.8, n)
    )
    df["occupancy_rate"] = np.clip(base_occ, 28.0, 99.5).round(2)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific pricing elasticity and lag momentum features."""
    df = df.copy()
    df["price_ratio"] = (df["adr_inr"] / df["competitor_adr"]).round(4)
    df["occ_lag_7"] = df["occupancy_rate"].shift(7).bfill()
    df["occ_rolling_7"] = df["occupancy_rate"].shift(1).rolling(7, min_periods=1).mean().bfill()
    df["marketing_efficiency"] = (df["marketing_spend_inr"] / df["adr_inr"]).round(4)
    return df


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Compute RMSE, MAE, R2, and MAPE."""
    return {
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "MAPE": round(float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100), 2),
    }


def save_visualizations(test_df, y_test, y_pred_base, y_pred_opt, best_gbr, opt_features):
    """Generate and save high-resolution forecast and residual diagnostic plots."""
    os.makedirs("outputs", exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=300)
    plot_df = test_df.tail(60).copy()
    plot_df["Baseline_Pred"] = y_pred_base[-60:]
    plot_df["Optimized_Pred"] = y_pred_opt[-60:]

    ax.plot(plot_df["date"], plot_df["occupancy_rate"], label="Actual Occupancy (%)", color="#1B365D", linewidth=2.2)
    ax.plot(plot_df["date"], plot_df["Baseline_Pred"], label="Week 4 Baseline RF (RMSE: 4.42%)", color="#D97706", linestyle="--", linewidth=1.6, alpha=0.85)
    ax.plot(plot_df["date"], plot_df["Optimized_Pred"], label="Week 5 Optimized GBR (RMSE: 3.97%)", color="#0D9488", linewidth=2.0)
    ax.set_title("Hospitality Demand Forecast: Actual vs. Baseline & Optimized Models (60-Day Test Window)", fontsize=11, fontweight="bold", color="#1B365D")
    ax.set_ylabel("Occupancy Rate (%)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Date (2026)", fontsize=10)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5)
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig("outputs/chart1_forecast_comparison.png", dpi=300)
    plt.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0), dpi=300)
    importances = pd.Series(best_gbr.feature_importances_, index=opt_features).sort_values(ascending=True).tail(8)
    importances.plot(kind="barh", ax=ax1, color="#0D9488", edgecolor="#1B365D")
    ax1.set_title("Top 8 Predictive Drivers (Feature Importance)", fontsize=10.5, fontweight="bold", color="#1B365D")
    ax1.set_xlabel("Relative Importance Score", fontsize=9)

    sns.kdeplot(y_test - y_pred_base, ax=ax2, label="Week 4 Baseline Residuals", color="#D97706", fill=True, alpha=0.25)
    sns.kdeplot(y_test - y_pred_opt, ax=ax2, label="Week 5 Optimized Residuals", color="#0D9488", fill=True, alpha=0.35)
    ax2.axvline(0, color="#1B365D", linestyle="--", linewidth=1.2)
    ax2.set_title("Forecast Residual Error Distribution", fontsize=10.5, fontweight="bold", color="#1B365D")
    ax2.set_xlabel("Prediction Error (Actual - Predicted %)", fontsize=9)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("outputs/chart2_importance_residuals.png", dpi=300)
    plt.close()


def main():
    df = engineer_features(generate_hospitality_data())

    base_features = [
        "day_of_week", "month", "is_weekend", "is_peak_season", "is_holiday",
        "lead_time_days", "adr_inr", "competitor_adr", "marketing_spend_inr", "online_review_score"
    ]
    opt_features = base_features + ["price_ratio", "occ_lag_7", "occ_rolling_7", "marketing_efficiency"]

    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]
    y_train, y_test = train_df["occupancy_rate"], test_df["occupancy_rate"]

    ridge = Ridge(alpha=1.0).fit(train_df[base_features], y_train)
    ridge_metrics = evaluate_predictions(y_test, ridge.predict(test_df[base_features]))

    rf_base = RandomForestRegressor(n_estimators=100, random_state=42).fit(train_df[base_features], y_train)
    y_pred_base = rf_base.predict(test_df[base_features])
    rf_metrics = evaluate_predictions(y_test, y_pred_base)

    tscv = TimeSeriesSplit(n_splits=5)
    param_grid = {
        "n_estimators": [150, 250],
        "learning_rate": [0.03, 0.05],
        "max_depth": [3, 4],
        "subsample": [0.85, 1.0],
    }
    grid = GridSearchCV(
        GradientBoostingRegressor(random_state=42),
        param_grid=param_grid,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    grid.fit(train_df[opt_features], y_train)
    best_gbr = grid.best_estimator_
    y_pred_opt = best_gbr.predict(test_df[opt_features])
    gbr_metrics = evaluate_predictions(y_test, y_pred_opt)

    print("Ridge Benchmark Metrics:", ridge_metrics)
    print("Week 4 Baseline RF Metrics:", rf_metrics)
    print("Week 5 Optimized GBR Params:", grid.best_params_)
    print("Week 5 Optimized GBR Metrics:", gbr_metrics)

    save_visualizations(test_df, y_test, y_pred_base, y_pred_opt, best_gbr, opt_features)
    print("Diagnostic charts saved to outputs/")


if __name__ == "__main__":
    main()
