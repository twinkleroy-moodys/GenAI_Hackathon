# Employee Performance Analysis - Data Science Project (Python)

A comprehensive data science project that analyzes provided synthetic employee data, performs exploratory data analysis, builds a linear regression model with custom forward stepwise selection, and creates detailed reports.

## Project Overview

This project demonstrates a complete data science workflow including:
- Data cleaning and preprocessing of provided synthetic data
- Comprehensive exploratory data analysis
- Custom forward stepwise feature selection (max 4 features)
- Linear regression modeling using statsmodels OLS
- Prediction and model evaluation
- Professional Markdown reporting

## Project Structure

```
ai-tools-exercise-nyc-Python/
├── data/
│   ├── raw/                    # Provided synthetic data
│   └── processed/              # Cleaned/transformed data
├── py/
│   ├── data_cleaning.py        # Data preprocessing functions
│   ├── descriptive_analysis.py # EDA functions
│   ├── modeling.py             # Model building and selection
│   ├── prediction.py           # Prediction functions
│   └── report_generator.py     # Report generation utilities
├── reports/
├── plots/                      # Generated visualizations
├── models/                     # Saved model objects
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── run_analysis.py             # Main execution script
```

## Features

### Provided Dataset
- 1,200 synthetic employee records (provided in `data/raw/synthetic_data.csv`)
- 10+ variables including demographics, education, and performance metrics
- Realistic relationships between variables
- Controlled missing values for data cleaning practice

### Analysis Components
- **Descriptive Analysis**: Summary statistics, correlations, visualizations
- **Feature Selection**: Custom forward stepwise selection using p-values and adjusted R²
- **Modeling**: Linear regression with maximum 4 features
- **Validation**: Model diagnostics and assumption testing
- **Reporting**: Professional Markdown report with embedded visualizations

### Key Technologies
- **Core**: pandas, numpy for data manipulation
- **Modeling**: statsmodels OLS for linear regression
- **Visualization**: matplotlib, seaborn
- **Reporting**: Markdown generation with embedded plots
- **Model Persistence**: joblib for model serialization

## Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation and Execution

1. **Clone or download the project**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the complete analysis**:
   ```bash
   python run_analysis.py
   ```

The script will automatically:
- Check and install required packages
- Load and clean the provided synthetic data
- Perform all analyses
- Create visualizations
- Generate the Markdown report

## Configuration

### Stepwise Selection Parameters

You can easily customize the forward stepwise selection algorithm by modifying the configuration parameters at the beginning of `run_analysis.py`:

```python
# Configuration Parameters ----
# Stepwise Selection Parameters
MAX_FEATURES = 4        # Maximum number of features to select
P_THRESHOLD = 0.05      # P-value threshold for variable inclusion
```

#### Available Parameters

- **MAX_FEATURES**: Maximum number of variables to include in the final model
  - Default: `4`
  - Range: 1 to number of available predictors
  - Example: Set to `6` for more complex models

- **P_THRESHOLD**: Statistical significance threshold for variable inclusion
  - Default: `0.05` (5% significance level)
  - Range: 0.001 to 0.10 (typically)
  - Example: Set to `0.01` for more stringent selection

#### Example Configurations

**Conservative Model (Fewer Features, Stricter Significance)**:
```python
MAX_FEATURES = 3
P_THRESHOLD = 0.01
```

**Liberal Model (More Features, Relaxed Significance)**:
```python
MAX_FEATURES = 6
P_THRESHOLD = 0.10
```

**Minimal Model (Very Conservative)**:
```python
MAX_FEATURES = 2
P_THRESHOLD = 0.001
```

#### How It Works

1. The configuration parameters are set at the top of `run_analysis.py`
2. They are automatically passed to the modeling functions
3. The same parameters are used in the report generation for consistency
4. The final report displays the exact configuration used

This ensures complete reproducibility and transparency in the analysis process.

### Manual Execution

You can also run individual components:

```python
# Import modules
from py.data_cleaning import clean_and_preprocess
from py.descriptive_analysis import perform_descriptive_analysis
from py.modeling import build_stepwise_model
from py.prediction import generate_predictions
import pandas as pd

# Load and clean data
raw_data = pd.read_csv("data/raw/synthetic_data.csv")
clean_data = clean_and_preprocess(raw_data)

# Perform EDA
eda_results = perform_descriptive_analysis(clean_data)

# Build model
model_results = build_stepwise_model(clean_data, max_features=4, p_threshold=0.05)

# Generate predictions
predictions = generate_predictions(model_results["final_model"], clean_data)
```

## Model Details

### Forward Stepwise Selection Algorithm

Our custom implementation uses:
- **Selection Criteria**: p-value < 0.05 AND adjusted R² improvement
- **Maximum Features**: 4 variables
- **Stopping Rules**: 
  - No variable meets significance threshold
  - Maximum features reached
  - No improvement in adjusted R²

### Model Performance

The model typically achieves:
- Adjusted R² > 0.40
- RMSE < 16 points on performance scale
- 95% confidence interval coverage ~95%

## Output Files

After running the analysis, you'll find:

### Data Files
- `data/raw/synthetic_data.csv` - Original provided synthetic data
- `data/processed/clean_data.csv` - Preprocessed data
- `data/processed/prediction_results.csv` - Model predictions
- `data/processed/accuracy_metrics.json` - Model performance metrics
- `data/processed/config_params.json` - Configuration parameters used

### Visualizations
- `plots/target_distribution.png` - Performance score distribution
- `plots/correlation_heatmap.png` - Variable correlation matrix
- `plots/key_relationships.png` - Predictor-target relationships
- `plots/actual_vs_predicted.png` - Model prediction accuracy
- `plots/model_diagnostics.png` - Residual analysis plots (2x2 grid)
- `plots/confidence_intervals.png` - Prediction confidence intervals
- `plots/outlier_detection.png` - Outlier detection visualization

### Models
- `models/final_model.joblib` - Saved final regression model
- `models/final_model_summary.txt` - Model summary statistics

### Reports
- `reports/analysis_report.md` - Complete analysis report

## Customization

### Modify Data Processing
Edit `py/data_cleaning.py` to:
- Adjust missing value imputation strategies
- Modify variable transformations
- Add new data preprocessing steps
- Change variable selection for modeling

### Adjust Model Selection
Modify the configuration parameters at the top of `run_analysis.py` to:
- Change maximum features (default: 4)
- Modify p-value threshold (default: 0.05)

For advanced customization, edit `py/modeling.py` to:
- Add different selection criteria
- Implement alternative algorithms
- Modify stopping rules

### Customize Reporting
Edit `py/report_generator.py` to:
- Add new sections
- Modify visualizations
- Include additional analyses

## Code Quality

The project follows best practices:
- **PEP 8 Style**: Consistent with Python style guidelines
- **Type Hints**: Comprehensive type annotations
- **Documentation**: Detailed docstrings and comments
- **Modularity**: Clean separation of concerns
- **Reproducibility**: Fixed random seeds and dependency management

## Dependencies

Required Python packages (see `requirements.txt`):
- numpy>=1.24 (numerical computations)
- pandas>=2.0 (data manipulation)
- matplotlib>=3.7 (plotting)
- seaborn>=0.12 (statistical visualization)
- statsmodels>=0.13 (statistical modeling)
- joblib>=1.3 (model persistence)

## Troubleshooting

### Common Issues

1. **Package Installation Errors**:
   ```bash
   # Update pip and try again
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Memory Issues with Large Datasets**:
   - Consider sampling the provided dataset for testing
   - Use chunking for very large datasets

3. **Plot Generation Errors**:
   - Ensure plots/ directory exists (automatically created)
   - Check matplotlib backend settings

4. **Module Import Errors**:
   - Ensure you're running from the project root directory
   - Check that all files are in the correct locations

### Getting Help

- Check function documentation: `help(function_name)`
- Review error messages in the console
- Ensure all required packages are installed
- Verify file paths are correct

---

*Generated with Python 3.8+ and the scientific Python ecosystem*

