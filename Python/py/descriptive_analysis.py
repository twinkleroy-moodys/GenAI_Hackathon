"""
Descriptive analysis utilities.

Mirrors the functionality of R/R/02_descriptive_analysis.R:
- Summary statistics
- Correlation matrix and correlations with target
- EDA plots (saved to plots/ directory)
"""

from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def _ensure_plots_dir(path: str = "plots") -> None:
    """Create plots directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def perform_descriptive_analysis(data: pd.DataFrame) -> Dict[str, object]:
    """
    Perform comprehensive descriptive analysis.
    
    Generates summary statistics, correlation analysis, and EDA plots.
    
    Args:
        data: Cleaned DataFrame for analysis
        
    Returns:
        Dictionary containing summary statistics, correlations, and plot paths
    """
    # Prepare numeric data (exclude ID columns)
    numeric_df = data.drop(columns=[c for c in ["employee_id"] if c in data.columns], errors="ignore").select_dtypes(include=[np.number])
    
    # Calculate summary statistics
    if not numeric_df.empty:
        summary_stats = pd.DataFrame(
            {
                "mean": numeric_df.mean(skipna=True).round(2),
                "median": numeric_df.median(skipna=True).round(2),
                "sd": numeric_df.std(skipna=True).round(2),
                "min": numeric_df.min(skipna=True),
                "max": numeric_df.max(skipna=True),
            }
        ).reset_index().rename(columns={"index": "variable"})
    else:
        summary_stats = pd.DataFrame(columns=["variable", "mean", "median", "sd", "min", "max"]) 

    # Calculate correlation matrix
    correlation_matrix = numeric_df.corr() if not numeric_df.empty else pd.DataFrame()

    # Extract target variable correlations
    if not correlation_matrix.empty and "performance_score" in correlation_matrix.columns:
        target_correlations = (
            correlation_matrix["performance_score"].drop(labels=["performance_score"], errors="ignore")
            .reset_index().rename(columns={"index": "variable", "performance_score": "correlation"})
            .assign(abs_corr=lambda df: df["correlation"].abs())
            .sort_values("abs_corr", ascending=False)
            .drop(columns=["abs_corr"])
        )
    else:
        target_correlations = pd.DataFrame(columns=["variable", "correlation"]) 

    # Create EDA plots
    plots = create_eda_plots(data)

    # Create correlation heatmap
    _ensure_plots_dir()
    if not correlation_matrix.empty:
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_matrix, cmap="coolwarm", annot=False, square=True, cbar=True)
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig("plots/correlation_heatmap.png", dpi=120)
        plt.close()

    return {
        "summary_stats": summary_stats,
        "correlation_matrix": correlation_matrix,
        "target_correlations": target_correlations,
        "plots": plots,
    }


def create_eda_plots(data: pd.DataFrame) -> Dict[str, str]:
    """
    Create exploratory data analysis plots.
    
    Generates target distribution, key relationships, and outlier detection plots.
    
    Args:
        data: DataFrame for plotting
        
    Returns:
        Dictionary mapping plot names to file paths
    """
    _ensure_plots_dir()
    plot_paths: Dict[str, str] = {}

    # Target variable distribution plot
    if "performance_score" in data.columns:
        plt.figure(figsize=(10, 6))
        sns.histplot(data["performance_score"].dropna(), bins=30, color="steelblue")
        plt.title("Distribution of Performance Score")
        plt.xlabel("Performance Score")
        plt.ylabel("Frequency")
        path = "plots/target_distribution.png"
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.close()
        plot_paths["target_distribution"] = path

    # Key relationships plots (scatter plots with regression lines)
    key_vars = ["age", "log_income", "education_years", "experience_years"]
    present_keys = [k for k in key_vars if k in data.columns]
    if "performance_score" in data.columns and present_keys:
        n_cols = min(2, len(present_keys))
        n_rows = int(np.ceil(len(present_keys) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 6 * n_rows))
        axes = np.array(axes).reshape(-1)
        
        # Create scatter plots with regression lines
        for ax, var in zip(axes, present_keys):
            sns.scatterplot(x=data[var], y=data["performance_score"], alpha=0.5, color="steelblue", ax=ax)
            sns.regplot(x=data[var], y=data["performance_score"], scatter=False, color="red", ax=ax)
            ax.set_title(f"Performance Score vs {var}")
            ax.set_xlabel(var)
            ax.set_ylabel("Performance Score")
            
        # Hide unused subplots
        for ax in axes[len(present_keys):]:
            ax.axis("off")
            
        fig.tight_layout()
        path = "plots/key_relationships.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        plot_paths["key_relationships"] = path

    # Outlier detection using box plots
    outlier_vars = ["age", "log_income", "education_years", "experience_years", "performance_score"]
    present_out = [v for v in outlier_vars if v in data.columns]
    if present_out:
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.boxplot(data=data[present_out], ax=ax)
        ax.set_title("Outlier Detection - Key Variables")
        ax.set_xlabel("Variable")
        ax.set_ylabel("Value")
        plt.xticks(rotation=45, ha="right")
        path = "plots/outlier_detection.png"
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.close(fig)
        plot_paths["outlier_detection"] = path

    return plot_paths


__all__ = [
    "perform_descriptive_analysis",
    "create_eda_plots",
]


