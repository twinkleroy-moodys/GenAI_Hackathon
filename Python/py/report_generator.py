"""
Report Generation Module for Data Science Project

This module creates comprehensive markdown reports that mirror the R analysis pipeline.
Generates both technical analysis and executive-friendly summaries.
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


class AnalysisReportGenerator:
    """Generates comprehensive markdown reports for data science analysis."""
    
    def __init__(self, project_dir: str = "."):
        """Initialize the report generator with project directory."""
        self.project_dir = Path(project_dir)
        self.reports_dir = self.project_dir / "reports"
        self.plots_dir = self.project_dir / "plots"
        self.data_dir = self.project_dir / "data"
        self.models_dir = self.project_dir / "models"
        
        # Ensure reports directory exists
        self.reports_dir.mkdir(exist_ok=True)
    
    def load_analysis_data(self) -> Dict[str, Any]:
        """Load all analysis results and data."""
        data = {}
        
        # Load clean data
        try:
            data['clean_data'] = pd.read_csv(self.data_dir / "processed" / "clean_data.csv")
        except FileNotFoundError:
            data['clean_data'] = None
        
        # Load raw data for categorical analysis
        try:
            data['raw_data'] = pd.read_csv(self.data_dir / "raw" / "synthetic_data.csv")
        except FileNotFoundError:
            data['raw_data'] = None
        
        # Load configuration parameters
        try:
            with open(self.data_dir / "processed" / "config_params.json", 'r') as f:
                data['config_params'] = json.load(f)
        except FileNotFoundError:
            data['config_params'] = {}
        
        # Load model
        try:
            data['final_model'] = joblib.load(self.models_dir / "final_model.joblib")
        except FileNotFoundError:
            data['final_model'] = None
        
        # Load model summary
        try:
            with open(self.models_dir / "final_model_summary.txt", 'r') as f:
                data['model_summary'] = f.read()
        except FileNotFoundError:
            data['model_summary'] = ""
        
        # Load accuracy metrics
        try:
            with open(self.data_dir / "processed" / "accuracy_metrics.json", 'r') as f:
                data['accuracy_metrics'] = json.load(f)
        except FileNotFoundError:
            data['accuracy_metrics'] = {}
        
        return data
    
    def generate_executive_summary(self, data: Dict[str, Any]) -> str:
        """Generate executive summary section."""
        clean_data = data.get('clean_data')
        accuracy_metrics = data.get('accuracy_metrics', {})
        config_params = data.get('config_params', {})
        
        if clean_data is None:
            return "# Executive Summary\n\nData not available for analysis.\n\n"
        
        # Calculate basic metrics
        n_observations = len(clean_data)
        n_features = len(clean_data.columns) - 2  # Exclude employee_id and target
        
        # Extract model performance metrics
        r2 = accuracy_metrics.get('r_squared', 0)
        rmse = accuracy_metrics.get('rmse', 0)
        mae = accuracy_metrics.get('mae', 0)
        
        summary = f"""# Executive Summary

This report presents a comprehensive analysis of employee performance using synthetic data. We employed a custom forward stepwise selection algorithm to build a linear regression model with a maximum of {config_params.get('max_features', 4)} features, using p-values and adjusted R² as selection criteria.

## Key Findings

• Dataset contains {n_observations:,} employee records with {n_features} potential predictors
• Model explains {r2*100:.1f}% of variance in performance scores (R² = {r2:.3f})
• Root Mean Square Error (RMSE): {rmse:.2f} points on performance scale
• Mean Absolute Error (MAE): {mae:.2f} points
• Model successfully identifies key performance drivers through statistical validation

## Configuration Used
- **Maximum Features**: {config_params.get('max_features', 4)} variables
- **P-value Threshold**: {config_params.get('p_threshold', 0.05)} (for variable inclusion)
- **Analysis Date**: {config_params.get('analysis_date', str(date.today()))}

"""
        return summary
    
    def generate_data_overview(self, data: Dict[str, Any]) -> str:
        """Generate data overview section."""
        clean_data = data.get('clean_data')
        raw_data = data.get('raw_data')
        
        if clean_data is None:
            return "# Data Overview\n\nData not available.\n\n"
        
        overview = f"""# Data Overview

## Dataset Characteristics

The dataset contains **{len(clean_data):,} observations** and **{len(clean_data.columns)} variables** after preprocessing.

### Sample Data (First 10 Rows)

```
{clean_data.head(10).to_string()}
```

## Variable Descriptions

| Variable | Type | Description |
|----------|------|-------------|
| employee_id | int64 | Unique employee identifier |
| performance_score | float64 | Target variable: Employee performance score (0-100) |
| age | float64 | Employee age in years |
| log_income | float64 | Log-transformed income (log(income + 1)) |
| education_years | float64 | Years of education completed |
| experience_years | float64 | Years of work experience |
| gender_num | float64 | Gender numeric encoding (1 = Female, 2 = Male) |
| city_size_num | float64 | City size numeric encoding (1 = Large, 2 = Medium, 3 = Small) |
| department_num | float64 | Department numeric encoding (1 = Engineering, 2 = Finance, 3 = HR, 4 = Marketing, 5 = Sales) |
| has_degree | float64 | Degree indicator (1 = Has degree, 0 = No degree) |
| remote_work | float64 | Remote work indicator (1 = Remote, 0 = On-site) |

"""
        
        # Add categorical statistics if raw data is available
        if raw_data is not None:
            overview += self._generate_categorical_stats(raw_data)
        
        return overview
    
    def _generate_categorical_stats(self, raw_data: pd.DataFrame) -> str:
        """Generate categorical variable statistics."""
        stats_section = """## Categorical Variable Statistics

"""
        
        # Gender distribution
        if 'gender' in raw_data.columns:
            gender_counts = raw_data['gender'].value_counts()
            gender_pcts = (gender_counts / len(raw_data) * 100).round(1)
            
            stats_section += "### Gender Distribution\n\n"
            stats_section += "| Gender | Count | Percentage (%) |\n"
            stats_section += "|--------|-------|----------------|\n"
            for gender, count in gender_counts.items():
                pct = gender_pcts[gender]
                stats_section += f"| {gender} | {count} | {pct} |\n"
            stats_section += "\n"
        
        # City size distribution
        if 'city_size' in raw_data.columns:
            city_counts = raw_data['city_size'].value_counts()
            city_pcts = (city_counts / len(raw_data) * 100).round(1)
            
            stats_section += "### City Size Distribution\n\n"
            stats_section += "| City Size | Count | Percentage (%) |\n"
            stats_section += "|-----------|-------|----------------|\n"
            for city, count in city_counts.items():
                pct = city_pcts[city]
                stats_section += f"| {city} | {count} | {pct} |\n"
            stats_section += "\n"
        
        # Department distribution
        if 'department' in raw_data.columns:
            dept_counts = raw_data['department'].value_counts()
            dept_pcts = (dept_counts / len(raw_data) * 100).round(1)
            
            stats_section += "### Department Distribution\n\n"
            stats_section += "| Department | Count | Percentage (%) |\n"
            stats_section += "|------------|-------|----------------|\n"
            for dept, count in dept_counts.items():
                pct = dept_pcts[dept]
                stats_section += f"| {dept} | {count} | {pct} |\n"
            stats_section += "\n"
        
        # Binary variables
        binary_vars = ['has_degree', 'remote_work']
        stats_section += "### Binary Variables\n\n"
        stats_section += "| Variable | Percentage Yes (%) |\n"
        stats_section += "|----------|-------------------|\n"
        
        for var in binary_vars:
            if var in raw_data.columns:
                pct_yes = (raw_data[var].mean() * 100).round(1)
                var_display = var.replace('_', ' ').title()
                stats_section += f"| {var_display} | {pct_yes} |\n"
        
        stats_section += "\n"
        return stats_section
    
    def generate_eda_section(self, data: Dict[str, Any]) -> str:
        """Generate exploratory data analysis section."""
        clean_data = data.get('clean_data')
        
        if clean_data is None:
            return "# Exploratory Data Analysis\n\nData not available.\n\n"
        
        # Calculate summary statistics
        numeric_cols = ['performance_score', 'age', 'log_income', 'education_years', 'experience_years']
        available_cols = [col for col in numeric_cols if col in clean_data.columns]
        
        summary_stats = clean_data[available_cols].describe().round(2)
        
        eda_section = f"""# Exploratory Data Analysis

## Target Variable Distribution

The performance scores show the following distribution characteristics:
- **Mean**: {clean_data['performance_score'].mean():.2f}
- **Median**: {clean_data['performance_score'].median():.2f}
- **Standard Deviation**: {clean_data['performance_score'].std():.2f}
- **Range**: {clean_data['performance_score'].min():.1f} - {clean_data['performance_score'].max():.1f}

<img src="../plots/target_distribution.png" width="600">

## Summary Statistics

### Key Variables Summary

```
{summary_stats.to_string()}
```

## Correlation Analysis

The correlation matrix reveals relationships between variables:

"""
        
        # Calculate correlations
        numeric_data = clean_data.select_dtypes(include=[np.number])
        if 'employee_id' in numeric_data.columns:
            numeric_data = numeric_data.drop('employee_id', axis=1)
        
        corr_matrix = numeric_data.corr().round(3)
        
        eda_section += f"""
### Correlation Matrix

```
{corr_matrix.to_string()}
```

<img src="../plots/correlation_heatmap.png" width="600">

## Key Relationships

<img src="../plots/key_relationships.png" width="700">

### Strongest Correlations with Performance Score

"""
        
        # Find strongest correlations with target
        if 'performance_score' in corr_matrix.columns:
            target_corrs = corr_matrix['performance_score'].drop('performance_score').abs().sort_values(ascending=False)
            
            for i, (var, corr) in enumerate(target_corrs.head(5).items()):
                direction = "positive" if corr_matrix.loc[var, 'performance_score'] > 0 else "negative"
                eda_section += f"{i+1}. **{var}**: {corr:.3f} ({direction} correlation)\n"
        
        eda_section += "\n"
        return eda_section
    
    def generate_model_section(self, data: Dict[str, Any]) -> str:
        """Generate model development section."""
        model_summary = data.get('model_summary', '')
        config_params = data.get('config_params', {})
        accuracy_metrics = data.get('accuracy_metrics', {})
        
        model_section = f"""# Model Development

## Forward Stepwise Selection Process

**Configuration Parameters Used:**
- **Maximum Features**: {config_params.get('max_features', 4)} variables
- **P-value Threshold**: {config_params.get('p_threshold', 0.05)} (for variable inclusion)
- **Selection Criterion**: Adjusted R² improvement and p-value threshold
- **Stopping Rules**: No significant improvement or maximum features reached
- **Analysis Date**: {config_params.get('analysis_date', str(date.today()))}

Our custom forward stepwise selection algorithm uses these configuration parameters to systematically build the optimal model.

## Final Model Summary

### Model Coefficients and Statistics

```
{model_summary}
```

### Model Performance Metrics

| Metric | Value |
|--------|-------|
| R-squared | {accuracy_metrics.get('r_squared', 0):.4f} |
| RMSE | {accuracy_metrics.get('rmse', 0):.2f} |
| MAE | {accuracy_metrics.get('mae', 0):.2f} |
| MAPE (%) | {accuracy_metrics.get('mape', 0):.2f} |

"""
        
        return model_section
    
    def generate_diagnostics_section(self, data: Dict[str, Any]) -> str:
        """Generate model diagnostics section."""
        return """# Model Diagnostics

## Residual Analysis

The following 2×2 grid shows comprehensive model diagnostics similar to R's `plot(lm_model)` output:

<img src="../plots/model_diagnostics.png" width="800">

### Plot Interpretation

**1. Residuals vs Fitted (Top Left)**: 
- Tests linearity assumption and homoscedasticity
- Points should be randomly scattered around horizontal line at 0
- Red dashed line at y=0 for reference

**2. Normal Q-Q (Top Right)**:
- Tests normality assumption of standardized residuals
- Points should follow the diagonal line closely
- Deviations indicate non-normal residuals

**3. Scale-Location (Bottom Left)**:
- Tests homoscedasticity (constant variance)
- Shows √|standardized residuals| vs fitted values
- Should show random scatter with no clear pattern

**4. Residuals vs Leverage (Bottom Right)**:
- Identifies influential observations using standardized residuals
- Shows relationship between leverage and residual magnitude
- Points with high leverage and large residuals may be influential

## Assumption Testing

### Normality of Residuals
The Q-Q plot provides visual assessment of the normality assumption. Points following the diagonal line indicate normally distributed residuals.

### Homoscedasticity
Both the residuals vs fitted and scale-location plots help assess whether the assumption of constant variance is met across all fitted values.

### Outlier Detection
<img src="../plots/outlier_detection.png" width="600">

"""
    
    def generate_predictions_section(self, data: Dict[str, Any]) -> str:
        """Generate predictions and results section."""
        accuracy_metrics = data.get('accuracy_metrics', {})
        
        predictions_section = f"""# Predictions and Results

## Prediction Accuracy

The model's predictive performance is summarized below:

| Metric | Value | Description |
|--------|-------|-------------|
| **RMSE** | {accuracy_metrics.get('rmse', 0):.2f} | Root Mean Square Error |
| **MAE** | {accuracy_metrics.get('mae', 0):.2f} | Mean Absolute Error |
| **MAPE (%)** | {accuracy_metrics.get('mape', 0):.2f} | Mean Absolute Percentage Error |
| **R-squared** | {accuracy_metrics.get('r_squared', 0):.4f} | Coefficient of Determination |

## Actual vs Predicted

<img src="../plots/actual_vs_predicted.png" width="600">

The plot shows:
- Scatter plot of actual vs predicted values
- Perfect prediction line (diagonal)
- Correlation between actual and predicted values

The strong correlation indicates good model performance in capturing the underlying patterns in the data.

## Confidence Intervals

<img src="../plots/confidence_intervals.png" width="600">

## Prediction Residuals

<img src="../plots/prediction_residuals.png" width="600">

"""
        return predictions_section
    
    def generate_conclusions_section(self, data: Dict[str, Any]) -> str:
        """Generate conclusions and recommendations section."""
        accuracy_metrics = data.get('accuracy_metrics', {})
        config_params = data.get('config_params', {})
        clean_data = data.get('clean_data')
        
        r2 = accuracy_metrics.get('r_squared', 0)
        rmse = accuracy_metrics.get('rmse', 0)
        
        conclusions = f"""# Conclusions and Recommendations

## Key Insights

1. **Model Performance**: The final model explains {r2*100:.1f}% of the variance in employee performance scores, indicating strong predictive capability.

2. **Prediction Accuracy**: The model achieves an RMSE of {rmse:.2f} points on the performance scale, demonstrating good precision in predictions.

3. **Model Reliability**: The forward stepwise selection process ensures that only statistically significant variables (p < {config_params.get('p_threshold', 0.05)}) are included, providing confidence in the results.

4. **Feature Selection**: The systematic approach to feature selection (maximum {config_params.get('max_features', 4)} features) prevents overfitting while maintaining interpretability.

## Business Recommendations

Based on the analysis results:

1. **Focus on Key Drivers**: Prioritize the variables identified as most important for performance improvement initiatives.

2. **Data Collection**: Continue collecting data on the identified key variables to refine the model over time.

3. **Performance Monitoring**: Use the model to identify employees who may benefit from additional support or development opportunities.

4. **Model Updates**: Regularly retrain the model with new data to maintain prediction accuracy.

5. **Decision Support**: Implement the model as part of a broader decision support system for HR and management.

## Technical Notes

- **Model Type**: Linear regression with forward stepwise selection
- **Selection Criteria**: p-value < {config_params.get('p_threshold', 0.05)} and adjusted R² improvement
- **Maximum Features**: {config_params.get('max_features', 4)} variables
- **Sample Size**: {len(clean_data) if clean_data is not None else 'N/A'} observations
- **Missing Data**: Handled through median imputation and logical inference
- **Software**: Python {'.'.join(map(str, [3, 8]))} with scikit-learn, pandas, numpy

## Reproducibility

This analysis can be fully reproduced by running:
```bash
python run_analysis.py
```

All code, data preprocessing steps, and model parameters are documented and version-controlled.

---

*Report generated on {date.today()} using Python Data Science Pipeline*
"""
        return conclusions
    
    def generate_full_report(self) -> str:
        """Generate the complete markdown report."""
        print("Loading analysis data...")
        data = self.load_analysis_data()
        
        print("Generating report sections...")
        
        # Build the complete report
        report_sections = [
            "# Employee Performance Analysis: Data Science Report",
            f"**Generated on:** {date.today()}",
            f"**Project:** Python Data Science Pipeline",
            "",
            self.generate_executive_summary(data),
            self.generate_data_overview(data),
            self.generate_eda_section(data),
            self.generate_model_section(data),
            self.generate_diagnostics_section(data),
            self.generate_predictions_section(data),
            self.generate_conclusions_section(data)
        ]
        
        return "\n".join(report_sections)
    
    def save_report(self, filename: str = "analysis_report.md") -> str:
        """Generate and save the complete report."""
        report_content = self.generate_full_report()
        
        report_path = self.reports_dir / filename
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"Report saved to: {report_path}")
        return str(report_path)


def generate_analysis_report(project_dir: str = ".") -> str:
    """
    Main function to generate the analysis report.
    
    Args:
        project_dir: Path to the project directory
        
    Returns:
        Path to the generated report file
    """
    generator = AnalysisReportGenerator(project_dir)
    return generator.save_report()


if __name__ == "__main__":
    # Generate report if run directly
    generate_analysis_report()
