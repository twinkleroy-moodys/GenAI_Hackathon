"""
Data cleaning and preprocessing utilities.

Mirrors the functionality of R/R/01_data_cleaning.R:
- Handle missing values (groupwise and global medians)
- Derive transformed variables
- Select modeling columns
- Provide data quality summaries
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


SELECTED_COLUMNS: List[str] = [
    "employee_id",
    "performance_score",
    "age",
    "log_income",
    "education_years",
    "experience_years",
    "gender_num",
    "city_size_num",
    "department_num",
    "has_degree",
    "remote_work",
]


def _impute_income_by_department(data: pd.DataFrame) -> pd.Series:
    """
    Impute missing income values using department-wise medians.
    
    Args:
        data: DataFrame containing income and department columns
        
    Returns:
        Series with imputed income values
    """
    income = data["income"].copy()
    if income.isna().sum() == 0:
        return income

    dept_col = "department"
    if dept_col in data.columns:
        # Use department-wise medians for imputation
        medians = (
            data.groupby(dept_col)["income"].transform(lambda s: s.median(skipna=True))
        )
        global_median = income.median(skipna=True)
        imputed = income.fillna(global_median)
        # Fallback to global median if department median is missing
        imputed = imputed.fillna(global_median)
        return imputed
    else:
        # Use global median if no department information
        return income.fillna(income.median(skipna=True))


def _impute_education_years(data: pd.DataFrame) -> pd.Series:
    """
    Impute missing education years using median imputation.
    
    Args:
        data: DataFrame containing education_years column
        
    Returns:
        Series with imputed education years
    """
    education = data["education_years"].copy()
    return education.fillna(education.median(skipna=True))


def _impute_experience_years(data: pd.DataFrame) -> pd.Series:
    """
    Impute missing experience years using logical estimation.
    
    Uses age - education_years - 6 as estimate (6 years before starting school).
    
    Args:
        data: DataFrame containing age, education_years, and experience_years columns
        
    Returns:
        Series with imputed experience years
    """
    experience = data["experience_years"].copy()
    if experience.isna().sum() == 0:
        return experience
    
    # Estimate experience as age - education - 6 (pre-school years)
    estimate = (data["age"] - data["education_years"] - 6).clip(lower=0)
    return experience.fillna(estimate)


def clean_and_preprocess(data: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and preprocess the raw data for modeling.
    
    Performs missing value imputation, creates derived variables,
    and selects modeling columns.
    
    Args:
        data: Raw DataFrame from CSV
        
    Returns:
        Cleaned and preprocessed DataFrame ready for modeling
    """
    data_clean = data.copy()

    # Impute missing values using appropriate strategies
    if "income" in data_clean.columns:
        data_clean["income"] = _impute_income_by_department(data_clean)

    if "education_years" in data_clean.columns:
        data_clean["education_years"] = _impute_education_years(data_clean)

    if "experience_years" in data_clean.columns:
        data_clean["experience_years"] = _impute_experience_years(data_clean)

    # Create derived variables
    if "income" in data_clean.columns:
        data_clean["log_income"] = np.log(data_clean["income"].astype(float) + 1.0)

    # Select only required columns for modeling
    existing_cols = [c for c in SELECTED_COLUMNS if c in data_clean.columns]
    data_processed = data_clean[existing_cols].copy()
    return data_processed


def get_data_quality_summary(data: pd.DataFrame) -> Dict[str, object]:
    """
    Generate comprehensive data quality summary.
    
    Analyzes missing values and provides numeric summaries for data assessment.
    
    Args:
        data: DataFrame to analyze
        
    Returns:
        Dictionary containing missing value summary, numeric summaries, and data dimensions
    """
    total_rows = len(data)
    total_columns = data.shape[1]

    # Analyze missing values
    missing_counts = data.isna().sum()
    missing_summary = (
        missing_counts[missing_counts > 0]
        .reset_index()
        .rename(columns={"index": "variable", 0: "missing_count"})
    )
    if not missing_summary.empty:
        missing_summary["missing_percent"] = (
            (missing_summary["missing_count"] / float(total_rows)) * 100.0
        ).round(2)

    # Generate numeric summaries
    numeric_df = data.select_dtypes(include=[np.number]).copy()
    if not numeric_df.empty:
        numeric_summary = pd.DataFrame(
            {
                "mean": numeric_df.mean(skipna=True).round(2),
                "median": numeric_df.median(skipna=True).round(2),
                "sd": numeric_df.std(skipna=True).round(2),
                "min": numeric_df.min(skipna=True),
                "max": numeric_df.max(skipna=True),
            }
        ).reset_index().rename(columns={"index": "variable"})
    else:
        numeric_summary = pd.DataFrame(columns=["variable", "mean", "median", "sd", "min", "max"]) 

    return {
        "missing_summary": missing_summary,
        "numeric_summary": numeric_summary,
        "total_rows": total_rows,
        "total_columns": total_columns,
    }


__all__ = [
    "clean_and_preprocess",
    "get_data_quality_summary",
    "SELECTED_COLUMNS",
]


