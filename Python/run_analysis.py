"""
Data Science Project - Main Execution Script (Python)

Mirrors the R pipeline in exercise-R/run_analysis.R

Pipeline steps:
1. Load raw data
2. Clean and preprocess
3. Descriptive analysis and plots
4. Forward stepwise model and diagnostics
5. Predictions, intervals, feature importance, metrics and plots
6. Save artifacts under data/processed, plots/, models/
"""

from __future__ import annotations

import json
import os
from datetime import date

import joblib
import pandas as pd

from py.data_cleaning import clean_and_preprocess, get_data_quality_summary
from py.descriptive_analysis import perform_descriptive_analysis
from py.modeling import build_stepwise_model
from py.prediction import generate_predictions
from py.report_generator import generate_analysis_report


# Configuration Parameters ----
MAX_FEATURES = 4  # Maximum number of features to select
P_THRESHOLD = 0.05  # P-value threshold for variable inclusion


def _setup_paths() -> None:
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("plots", exist_ok=True)
    os.makedirs("models", exist_ok=True)


def main() -> None:
    print("Configuration:")
    print("- Maximum features:", MAX_FEATURES)
    print("- P-value threshold:", P_THRESHOLD)

    _setup_paths()

    # Save configuration
    config_params = {
        "max_features": MAX_FEATURES,
        "p_threshold": P_THRESHOLD,
        "analysis_date": str(date.today()),
    }
    with open("data/processed/config_params.json", "w", encoding="utf-8") as f:
        json.dump(config_params, f, indent=2)

    # Step 1: Load, clean and preprocess data
    print("1. Loading, cleaning and preprocessing data...")
    raw_data = pd.read_csv("data/raw/synthetic_data.csv")
    clean_data = clean_and_preprocess(raw_data)
    clean_data.to_csv("data/processed/clean_data.csv", index=False)

    # Optional: data quality summary
    quality = get_data_quality_summary(raw_data)
    quality_missing_path = "data/processed/missing_summary.csv"
    if quality["missing_summary"] is not None and not getattr(quality["missing_summary"], "empty", True):
        quality["missing_summary"].to_csv(quality_missing_path, index=False)

    # Step 2: Descriptive analysis
    print("2. Performing descriptive analysis...")
    descriptive_results = perform_descriptive_analysis(clean_data)
    descriptive_results["summary_stats"].to_csv("data/processed/summary_stats.csv", index=False)
    # Save target correlations if available
    if "target_correlations" in descriptive_results and descriptive_results["target_correlations"] is not None:
        descriptive_results["target_correlations"].to_csv(
            "data/processed/target_correlations.csv", index=False
        )

    # Step 3: Model building with config parameters
    print("3. Building model with forward stepwise selection...")
    model_results = build_stepwise_model(clean_data, max_features=4, p_threshold=P_THRESHOLD)
    # Persist model
    joblib.dump(model_results["final_model"], "models/final_model.joblib")
    with open("models/final_model_summary.txt", "w", encoding="utf-8") as f:
        f.write(model_results["model_summary"])  # statsmodels summary text

    # Step 4: Predictions
    print("4. Generating predictions...")
    prediction_results = generate_predictions(model_results["final_model"], clean_data)
    with open("data/processed/accuracy_metrics.json", "w", encoding="utf-8") as f:
        json.dump(prediction_results["accuracy_metrics"], f, indent=2)

    # Step 5: Generate comprehensive report
    print("5. Generating comprehensive analysis report...")
    report_path = generate_analysis_report(".")
    print(f"Report generated: {report_path}")

    print("Analysis complete! Check reports/, plots/, and data/processed/ for results.")


if __name__ == "__main__":

    main()


