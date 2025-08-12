"""
Modeling utilities including forward stepwise selection and diagnostics.

Python equivalent of R/R/03_modeling.R using statsmodels OLS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.regressionplots import plot_fit
from statsmodels.nonparametric.smoothers_lowess import lowess


@dataclass
class StepInfo:
    """
    Information about a single step in the forward stepwise selection process.
    
    This class stores detailed information about each iteration of the selection
    algorithm, including candidate variables tested and selection decisions.
    
    Attributes:
        step: Current step number in the selection process
        candidates: DataFrame with all candidate variables and their metrics
        selected_var: Variable selected in this step (None if no variable selected)
        adj_r2_improvement: Improvement in adjusted R² from adding selected variable
        current_adj_r2: Adjusted R² before this step
        new_adj_r2: Adjusted R² after this step
    """
    step: int
    candidates: pd.DataFrame
    selected_var: Optional[str]
    adj_r2_improvement: float
    current_adj_r2: float
    new_adj_r2: float


def _fit_ols(data: pd.DataFrame, target: str, predictors: List[str]):
    """
    Fit an OLS regression model using statsmodels.
    
    Args:
        data: DataFrame containing all variables
        target: Name of target variable
        predictors: List of predictor variable names
        
    Returns:
        Fitted statsmodels OLS model
    """
    # Prepare predictor matrix - handle case with no predictors (intercept-only model)
    X = data[predictors].copy() if predictors else pd.DataFrame(index=data.index)
    
    # Add constant term (intercept)
    X = sm.add_constant(X, has_constant="add")
    
    # Get target variable
    y = data[target]
    
    # Fit OLS model with missing value handling
    model = sm.OLS(y, X, missing="drop").fit()
    return model


def _adjusted_r2(model) -> float:
    """
    Extract adjusted R-squared from fitted model.
    
    Args:
        model: Fitted statsmodels model
        
    Returns:
        Adjusted R-squared value or NaN if unavailable
    """
    try:
        return float(model.rsquared_adj)
    except Exception:
        return float("nan")


def forward_stepwise_selection(
    data: pd.DataFrame,
    target_var: str = "performance_score",
    max_features: int = 4,
    p_threshold: float = 0.05,
) -> Dict[str, object]:
    """
    Forward Stepwise Selection
    
    Custom implementation of forward stepwise selection using p-values and adjusted R².
    Python equivalent of the R forward_stepwise_selection function.
    
    Args:
        data: Data frame with predictors and target
        target_var: Name of target variable (default: "performance_score")
        max_features: Maximum number of features to select (default: 4)
        p_threshold: P-value threshold for inclusion (default: 0.05)
        
    Returns:
        Dictionary with selected variables and selection process details
    """
    # Prepare data - exclude employee_id and target variable from predictors
    predictors = [c for c in data.columns if c not in {"employee_id", target_var}]
    selected_vars: List[str] = []
    selection_process: List[StepInfo] = []

    # Start with null model (intercept only)
    print("Starting forward stepwise selection...")
    current_model = _fit_ols(data, target_var, selected_vars)
    current_adj_r2 = _adjusted_r2(current_model)
    print(f"Initial model: Adjusted R² = {current_adj_r2:.4f}\n")

    # Forward selection loop
    for step in range(1, max_features + 1):
        # Get remaining variables not yet selected
        remaining_vars = [v for v in predictors if v not in selected_vars]
        if not remaining_vars:
            break

        # Initialize best candidate tracking
        best_var: Optional[str] = None
        best_adj_r2 = current_adj_r2
        best_p_value = 1.0
        candidate_rows = []

        # Test each remaining variable
        for var in remaining_vars:
            # Create test model with current variables + new candidate
            test_vars = selected_vars + [var]
            test_model = _fit_ols(data, target_var, test_vars)
            test_adj_r2 = _adjusted_r2(test_model)
            
            # Get p-value for the new variable; handle potential aliasing/singularity
            pvalues = test_model.pvalues
            var_p_value = float(pvalues.get(var, 1.0))

            # Record candidate information
            candidate_rows.append({
                "variable": var,
                "adj_r2": test_adj_r2,
                "p_value": var_p_value,
            })

            # Check if this is the best candidate
            # compared to the best from remaining_vars so far
            if (var_p_value < p_threshold) and (test_adj_r2 > current_adj_r2):
                # Updating new best_var
                best_var = var
                # Updating the best_adj_r2 by the new best_adj_r2, which is better
                best_adj_r2 = test_adj_r2
                # Updating new best_p_value
                best_p_value = var_p_value

        # Record step details
        candidates_df = pd.DataFrame(candidate_rows)
        step_info = StepInfo(
            step=step,
            candidates=candidates_df,
            selected_var=best_var,
            adj_r2_improvement=(0.0 if best_var is None else best_adj_r2 - current_adj_r2),
            current_adj_r2=current_adj_r2,
            new_adj_r2=(current_adj_r2 if best_var is None else best_adj_r2),
        )
        selection_process.append(step_info)

        # Stop if no improvement found
        if best_var is None:
            print(f"Step {step}: No variable meets criteria (p < {p_threshold})")
            break

        # Add best variable to selected set
        selected_vars.append(best_var)
        current_adj_r2 = best_adj_r2
        
        print(f"Step {step}: Added {best_var} | Adj R² = {best_adj_r2:.4f} | p-value = {best_p_value:.4f}")

    print(f"\nFinal selected variables: {', '.join(selected_vars)}")

    return {
        "selected_variables": selected_vars,
        "selection_process": selection_process,
        "final_adj_r2": current_adj_r2,
    }


def build_stepwise_model(
    data: pd.DataFrame,
    max_features: int = 4,
    p_threshold: float = 0.05,
) -> Dict[str, object]:
    """
    Build Stepwise Model
    
    Builds linear regression model using forward stepwise selection.
    Python equivalent of the R build_stepwise_model function.
    
    Args:
        data: Cleaned data frame
        max_features: Maximum number of features to select (default: 4)
        p_threshold: P-value threshold for inclusion (default: 0.05)
        
    Returns:
        Dictionary with model results and diagnostics
    """
    # Perform forward stepwise selection
    selection_results = forward_stepwise_selection(
        data, target_var="performance_score", max_features=max_features, p_threshold=p_threshold
    )

    # Build final model with selected variables
    final_predictors = selection_results["selected_variables"]
    final_model = _fit_ols(data, "performance_score", final_predictors)

    # Create model diagnostics (equivalent to R's diagnostic plots)
    diagnostics = perform_model_diagnostics(final_model)

    # Calculate performance metrics
    fitted_values = final_model.fittedvalues
    residuals = final_model.resid
    rmse = float(np.sqrt(np.mean(np.square(residuals))))  # Root Mean Square Error
    mae = float(np.mean(np.abs(residuals)))               # Mean Absolute Error
    aic = float(final_model.aic)                          # Akaike Information Criterion
    bic = float(final_model.bic)                          # Bayesian Information Criterion

    performance_metrics = {
        "r_squared": float(final_model.rsquared),
        "adj_r_squared": float(final_model.rsquared_adj),
        "rmse": rmse,
        "mae": mae,
        "aic": aic,
        "bic": bic,
    }

    return {
        "final_model": final_model,
        "model_summary": final_model.summary().as_text(),
        "selection_results": selection_results,
        "performance_metrics": performance_metrics,
        "diagnostics": diagnostics,
    }


def perform_model_diagnostics(model) -> Dict[str, str]:
    """
    Perform Model Diagnostics
    
    Conducts diagnostic tests for linear regression assumptions.
    Creates diagnostic plots similar to R's plot(lm_model).
    Python equivalent of the R perform_model_diagnostics function.
    
    Args:
        model: Fitted statsmodels OLS model
        
    Returns:
        Dictionary with diagnostic plot file paths
    """
    # Ensure plots directory exists
    os.makedirs("plots", exist_ok=True)
    plot_paths: Dict[str, str] = {}
    
    # Create diagnostic plots - 2x2 grid like R's plot(model)
    # This mimics R's par(mfrow = c(2, 2)); plot(model)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Extract model components
    fitted = model.fittedvalues
    resid = model.resid
    
    # 1. Residuals vs Fitted (top-left)
    # Tests linearity and homoscedasticity assumptions
    axes[0, 0].scatter(fitted, resid, alpha=0.6)
    axes[0, 0].axhline(y=0, color='red', linestyle='--')
    axes[0, 0].set_xlabel('Fitted values')
    axes[0, 0].set_ylabel('Residuals')
    axes[0, 0].set_title('Residuals vs Fitted')
    
    # 2. Normal Q-Q (top-right) - Use standardized residuals like R
    # In R's plot(lm), the Q-Q plot uses standardized residuals, not raw residuals
    # This tests normality assumption
    standardized_resid = resid / np.sqrt(model.mse_resid)
    sm.qqplot(standardized_resid, line='45', ax=axes[0, 1])
    axes[0, 1].set_title('Normal Q-Q')
    axes[0, 1].set_ylabel('Standardized residuals')
    
    # 3. Scale-Location (bottom-left) - Use standardized residuals like R
    # Tests homoscedasticity (constant variance) assumption
    sqrt_abs_std_resid = np.sqrt(np.abs(standardized_resid))
    axes[1, 0].scatter(fitted, sqrt_abs_std_resid, alpha=0.6)
    axes[1, 0].set_xlabel('Fitted values')
    axes[1, 0].set_ylabel('√|Standardized residuals|')
    axes[1, 0].set_title('Scale-Location')
    
    # 4. Residuals vs Leverage (bottom-right) - Use standardized residuals like R
    # Identifies influential observations
    try:
        influence = model.get_influence()
        leverage = influence.hat_matrix_diag
        axes[1, 1].scatter(leverage, standardized_resid, alpha=0.6)
        axes[1, 1].axhline(y=0, color='red', linestyle='--')
        axes[1, 1].set_xlabel('Leverage')
        axes[1, 1].set_ylabel('Standardized residuals')
        axes[1, 1].set_title('Residuals vs Leverage')
    except:
        # Fallback if leverage calculation fails
        axes[1, 1].scatter(range(len(resid)), resid, alpha=0.6)
        axes[1, 1].axhline(y=0, color='red', linestyle='--')
        axes[1, 1].set_xlabel('Observation')
        axes[1, 1].set_ylabel('Residuals')
        axes[1, 1].set_title('Residual Plot')
    
    plt.tight_layout()
    
    # Save the combined diagnostic plot (main output)
    path_combined = "plots/model_diagnostics.png"
    fig.savefig(path_combined, dpi=150, bbox_inches='tight')
    plt.close(fig)
    plot_paths["model_diagnostics"] = path_combined
    
    # Create individual plots for backward compatibility
    # (Similar to R's individual ggplot outputs)
    
    # Individual Residuals vs Fitted plot
    plt.figure(figsize=(8, 6))
    plt.scatter(fitted, resid, alpha=0.6)
    plt.axhline(y=0, color='red', linestyle='--')
    plt.xlabel('Fitted values')
    plt.ylabel('Residuals')
    plt.title('Residuals vs Fitted Values')
    path_rvf = "plots/residuals_vs_fitted.png"
    plt.tight_layout()
    plt.savefig(path_rvf, dpi=120)
    plt.close()
    plot_paths["residuals_vs_fitted"] = path_rvf

    # Individual Q-Q plot
    plt.figure(figsize=(6, 6))
    sm.qqplot(resid, line='45')
    plt.title('Normal Q-Q')
    path_qq = "plots/model_diagnostics_qq.png"
    plt.tight_layout()
    plt.savefig(path_qq, dpi=120)
    plt.close()
    plot_paths["qq_plot"] = path_qq

    return plot_paths


__all__ = [
    "forward_stepwise_selection",
    "build_stepwise_model",
    "perform_model_diagnostics",
]


