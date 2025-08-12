"""
Prediction utilities: predictions with intervals, feature importance, and plots.

Python equivalent of R/R/04_prediction.R using statsmodels.
"""

from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm


def generate_predictions(model, data: pd.DataFrame) -> Dict[str, object]:
    """
    Generate predictions with confidence and prediction intervals.
    
    Creates comprehensive prediction results including intervals, feature importance,
    accuracy metrics, and prediction plots.
    
    Args:
        model: Fitted statsmodels OLS model
        data: DataFrame containing predictor variables
        
    Returns:
        Dictionary containing predictions, feature importance, metrics, and plots
    """
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    # Prepare predictor matrix
    predictors = [name for name in model.params.index if name != "const"]
    X = data[predictors].copy() if predictors else pd.DataFrame(index=data.index)
    X = sm.add_constant(X, has_constant="add")

    # Generate predictions with confidence and prediction intervals
    pred = model.get_prediction(X)
    frame = pred.summary_frame(alpha=0.05)  # 95% intervals

    # Combine results into prediction DataFrame
    df = pd.DataFrame({
        "employee_id": data.get("employee_id", pd.Series(range(len(X)))),
        "performance_score": data.get("performance_score", pd.Series(np.nan, index=X.index)),
        "fitted_values": frame["mean"].to_numpy(),
        "conf_lower": frame["mean_ci_lower"].to_numpy(),    # Confidence interval
        "conf_upper": frame["mean_ci_upper"].to_numpy(),
        "pred_lower": frame["obs_ci_lower"].to_numpy(),     # Prediction interval
        "pred_upper": frame["obs_ci_upper"].to_numpy(),
    })
    df["residuals"] = df["performance_score"] - df["fitted_values"]
    df["abs_residuals"] = df["residuals"].abs()

    # Generate additional analysis components
    feature_importance = analyze_feature_importance(model)
    accuracy_metrics = calculate_prediction_accuracy(df)
    plots = create_prediction_plots(df)

    # Save prediction results
    df.to_csv("data/processed/prediction_results.csv", index=False)

    return {
        "predictions": df,
        "feature_importance": feature_importance,
        "accuracy_metrics": accuracy_metrics,
        "plots": plots,
    }


def analyze_feature_importance(model) -> pd.DataFrame:
    """
    Analyze feature importance based on model coefficients and t-values.
    
    Ranks features by absolute t-value to determine statistical importance.
    
    Args:
        model: Fitted statsmodels OLS model
        
    Returns:
        DataFrame with feature importance metrics and rankings
    """
    params = model.params.copy()
    bse = model.bse
    tvalues = model.tvalues
    pvalues = model.pvalues

    # Handle intercept-only models
    if len(params) <= 1:
        return pd.DataFrame({
            "variable": ["intercept_only"],
            "coefficient": [float(params.iloc[0])],
            "std_error": [float(bse.iloc[0])],
            "t_value": [float(tvalues.iloc[0])],
            "p_value": [float(pvalues.iloc[0])],
            "importance_rank": [1],
        })

    # Create feature importance DataFrame (exclude intercept)
    coef_df = (
        pd.DataFrame({
            "variable": [ix for ix in params.index if ix != "const"],
            "coefficient": [float(params[ix]) for ix in params.index if ix != "const"],
            "std_error": [float(bse[ix]) for ix in bse.index if ix != "const"],
            "t_value": [float(tvalues[ix]) for ix in tvalues.index if ix != "const"],
            "p_value": [float(pvalues[ix]) for ix in pvalues.index if ix != "const"],
        })
        .assign(abs_t_value=lambda d: d["t_value"].abs())
        .sort_values("abs_t_value", ascending=False)  # Rank by |t-value|
        .assign(importance_rank=lambda d: range(1, len(d) + 1))
        .drop(columns=["abs_t_value"]) 
        .reset_index(drop=True)
    )
    return coef_df


def calculate_prediction_accuracy(prediction_results: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate comprehensive prediction accuracy metrics.
    
    Computes RMSE, MAE, MAPE, R-squared, and prediction interval coverage.
    
    Args:
        prediction_results: DataFrame with actual and predicted values
        
    Returns:
        Dictionary containing various accuracy metrics
    """
    actual = prediction_results["performance_score"].to_numpy()
    predicted = prediction_results["fitted_values"].to_numpy()
    residuals = prediction_results["residuals"].to_numpy()

    # Root Mean Square Error
    rmse = float(np.sqrt(np.nanmean(np.square(residuals))))
    
    # Mean Absolute Error
    mae = float(np.nanmean(np.abs(residuals)))
    
    # Mean Absolute Percentage Error (handle division by zero)
    with np.errstate(divide="ignore", invalid="ignore"):
        if np.any(actual == 0):
            mask = actual != 0
            mape = float(np.nanmean(np.abs(residuals[mask] / actual[mask])) * 100.0)
        else:
            mape = float(np.nanmean(np.abs(residuals / actual)) * 100.0)

    # R-squared (correlation coefficient squared)
    if np.all(np.isnan(actual)) or np.all(np.isnan(predicted)):
        r_squared = float("nan")
    else:
        r = np.corrcoef(actual, predicted)[0, 1]
        r_squared = float(r ** 2)

    # 95% Prediction Interval Coverage
    coverage_95 = float(
        np.nanmean(
            (actual >= prediction_results["pred_lower"]) & (actual <= prediction_results["pred_upper"])  # type: ignore
        )
        * 100.0
    )

    return {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "r_squared": r_squared,
        "mean_actual": float(np.nanmean(actual)),
        "mean_predicted": float(np.nanmean(predicted)),
        "coverage_95": coverage_95,
    }


def create_prediction_plots(prediction_results: pd.DataFrame) -> Dict[str, str]:
    """
    Create prediction visualization plots.
    
    Generates actual vs predicted, residual, and confidence interval plots.
    
    Args:
        prediction_results: DataFrame with prediction results and intervals
        
    Returns:
        Dictionary mapping plot names to file paths
    """
    os.makedirs("plots", exist_ok=True)
    plot_paths: Dict[str, str] = {}

    # Actual vs Predicted scatter plot
    if {"performance_score", "fitted_values"}.issubset(prediction_results.columns):
        plt.figure(figsize=(10, 6))
        sns.scatterplot(
            x=prediction_results["performance_score"],
            y=prediction_results["fitted_values"],
            alpha=0.6,
            color="steelblue",
        )
        # Add perfect prediction line (diagonal)
        lims = [
            np.nanmin([prediction_results["performance_score"], prediction_results["fitted_values"]]),
            np.nanmax([prediction_results["performance_score"], prediction_results["fitted_values"]]),
        ]
        plt.plot(lims, lims, "r--", lw=1, label="Perfect Prediction")
        
        # Add regression line
        sns.regplot(
            x=prediction_results["performance_score"],
            y=prediction_results["fitted_values"],
            scatter=False,
            color="darkgreen",
        )
        plt.title("Actual vs Predicted Performance Scores")
        plt.xlabel("Actual Performance Score")
        plt.ylabel("Predicted Performance Score")
        path = "plots/actual_vs_predicted.png"
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.close()
        plot_paths["actual_vs_predicted"] = path

    # Residuals vs Fitted plot
    if {"fitted_values", "residuals"}.issubset(prediction_results.columns):
        plt.figure(figsize=(10, 6))
        sns.scatterplot(
            x=prediction_results["fitted_values"],
            y=prediction_results["residuals"],
            alpha=0.6,
            color="steelblue",
        )
        plt.axhline(0.0, color="red", linestyle="--")  # Reference line at y=0
        sns.regplot(
            x=prediction_results["fitted_values"],
            y=prediction_results["residuals"],
            scatter=False,
            color="darkgreen",
        )
        plt.title("Residuals vs Fitted Values")
        plt.xlabel("Fitted Values")
        plt.ylabel("Residuals")
        path = "plots/prediction_residuals.png"
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.close()
        plot_paths["prediction_residuals"] = path

    # Confidence intervals plot (sample for visualization)
    needed = {"conf_lower", "conf_upper", "performance_score", "fitted_values"}
    if needed.issubset(prediction_results.columns) and len(prediction_results) > 0:
        df = prediction_results.copy().sort_values("fitted_values").reset_index(drop=True)
        # Sample for visualization if dataset is large
        if len(df) > 200:
            df = df.sample(n=200, random_state=42).sort_values("fitted_values").reset_index(drop=True)
        df["index"] = np.arange(1, len(df) + 1)

        plt.figure(figsize=(12, 6))
        # Confidence interval band
        plt.fill_between(df["index"], df["conf_lower"], df["conf_upper"], alpha=0.3, color="lightblue")
        plt.scatter(df["index"], df["performance_score"], s=10, color="red", alpha=0.7, label="Actual")
        plt.scatter(df["index"], df["fitted_values"], s=10, color="blue", alpha=0.7, label="Predicted")
        plt.title("Confidence Intervals for Predictions (Sample)")
        plt.xlabel("Observation Index")
        plt.ylabel("Performance Score")
        plt.legend()
        path = "plots/confidence_intervals.png"
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.close()
        plot_paths["confidence_intervals"] = path

    return plot_paths


__all__ = [
    "generate_predictions",
    "analyze_feature_importance",
    "calculate_prediction_accuracy",
    "create_prediction_plots",
]


