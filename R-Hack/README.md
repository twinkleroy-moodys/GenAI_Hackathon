# Employee Performance Analysis - Data Science Project

A comprehensive data science project that analyzes provided synthetic employee data, performs exploratory data analysis, builds a linear regression model with custom forward stepwise selection, and creates detailed reports.

## Project Overview

This project demonstrates a complete data science workflow including:
- Data cleaning and preprocessing of provided synthetic data
- Comprehensive exploratory data analysis
- Custom forward stepwise feature selection (max 4 features)
- Linear regression modeling using base R `lm()`
- Prediction and model evaluation
- Professional R Markdown reporting

## Project Structure

```
test-R/
├── data/
│   ├── raw/                    # Provided synthetic data
│   └── processed/              # Cleaned/transformed data
├── R/
│   ├── 01_data_cleaning.R      # Data preprocessing functions
│   ├── 02_descriptive_analysis.R # EDA functions
│   ├── 03_modeling.R           # Model building and selection
│   └── 04_prediction.R         # Prediction functions
├── reports/
│   ├── analysis_report.Rmd     # Main analysis report
│   └── analysis_report.html    # Exported HTML report
├── plots/                      # Generated visualizations
├── models/                     # Saved model objects
├── DataScienceProject.Rproj    # RStudio project file
├── README.md                   # This file
└── run_analysis.R              # Main execution script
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
- **Reporting**: Professional HTML report with interactive elements

### Key Technologies
- **Core**: tidyverse ecosystem (dplyr, ggplot2, tidyr, readr)
- **Modeling**: Base R lm(), broom for model tidying
- **Visualization**: ggplot2, corrplot
- **Reporting**: R Markdown, knitr, DT for interactive tables

## Quick Start

### Prerequisites
- R (version 4.0 or higher)
- RStudio (recommended)

### Installation and Execution

1. **Clone or download the project**
2. **Open the RStudio project**:
   ```r
   # Open DataScienceProject.Rproj in RStudio
   ```

3. **Run the complete analysis**:
   ```r
   source("run_analysis.R")
   ```

The script will automatically:
- Check and install required packages
- Load and clean the provided synthetic data
- Perform all analyses
- Create visualizations
- Generate the HTML report

## Configuration

### Stepwise Selection Parameters

You can easily customize the forward stepwise selection algorithm by modifying the configuration parameters at the beginning of `run_analysis.R`:

```r
# Configuration Parameters ----
# Stepwise Selection Parameters
MAX_FEATURES <- 4        # Maximum number of features to select
P_THRESHOLD <- 0.05      # P-value threshold for variable inclusion
REPORT_TYPE <- "RMD"     # Report type: "RMD" for HTML report, "MD" for Markdown report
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

- **REPORT_TYPE**: Format of the generated report
  - Default: `"RMD"` (R Markdown HTML report)
  - Options: `"RMD"` or `"MD"`
  - `"RMD"`: Generates interactive HTML report with embedded plots and tables
  - `"MD"`: Generates simple Markdown report (useful if R Markdown rendering fails)

#### Example Configurations

**Conservative Model (Fewer Features, Stricter Significance)**:
```r
MAX_FEATURES <- 3
P_THRESHOLD <- 0.01
REPORT_TYPE <- "RMD"
```

**Liberal Model (More Features, Relaxed Significance)**:
```r
MAX_FEATURES <- 6
P_THRESHOLD <- 0.10
REPORT_TYPE <- "RMD"
```

**Minimal Model (Very Conservative)**:
```r
MAX_FEATURES <- 2
P_THRESHOLD <- 0.001
REPORT_TYPE <- "RMD"
```

**Markdown Report (For Users with R Markdown Issues)**:
```r
MAX_FEATURES <- 4
P_THRESHOLD <- 0.05
REPORT_TYPE <- "MD"
```

#### How It Works

1. The configuration parameters are set at the top of `run_analysis.R`
2. They are automatically passed to the modeling functions
3. The same parameters are used in the R Markdown report for consistency
4. The final report displays the exact configuration used

This ensures complete reproducibility and transparency in the analysis process.

### Manual Execution

You can also run individual components:

```r
# Load packages
source("run_analysis.R")  # Just the package loading part

# Load and clean data
source("R/01_data_cleaning.R")
raw_data <- read.csv("data/raw/synthetic_data.csv")
clean_data <- clean_and_preprocess(raw_data)

# Perform EDA
source("R/02_descriptive_analysis.R")
eda_results <- perform_descriptive_analysis(clean_data)

# Build model
source("R/03_modeling.R")
model_results <- build_stepwise_model(clean_data)

# Generate predictions
source("R/04_prediction.R")
predictions <- generate_predictions(model_results$final_model, clean_data)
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
- Adjusted R² > 0.85
- RMSE < 5 points on performance scale
- 95% confidence interval coverage ~95%

## Output Files

After running the analysis, you'll find:

### Data Files
- `data/raw/synthetic_data.csv` - Original provided synthetic data
- `data/processed/clean_data.csv` - Preprocessed data
- `data/processed/prediction_results.csv` - Model predictions

### Visualizations
- `plots/target_distribution.png` - Performance score distribution
- `plots/correlation_heatmap.png` - Variable correlation matrix
- `plots/key_relationships.png` - Predictor-target relationships
- `plots/actual_vs_predicted.png` - Model prediction accuracy
- `plots/model_diagnostics.png` - Residual analysis plots

### Models
- `models/final_model.rds` - Saved final regression model

### Reports
- `reports/analysis_report.html` - Complete HTML analysis report (when REPORT_TYPE = "RMD")
- `reports/analysis_report.md` - Complete Markdown analysis report (when REPORT_TYPE = "MD")

## Customization

### Modify Data Processing
Edit `R/01_data_cleaning.R` to:
- Adjust missing value imputation strategies
- Modify variable transformations
- Add new data preprocessing steps
- Change variable selection for modeling

### Adjust Model Selection
Modify the configuration parameters at the top of `run_analysis.R` to:
- Change maximum features (default: 4)
- Modify p-value threshold (default: 0.05)

For advanced customization, edit `R/03_modeling.R` to:
- Add different selection criteria
- Implement alternative algorithms
- Modify stopping rules

### Customize Reporting
Edit `reports/analysis_report.Rmd` to:
- Add new sections
- Modify visualizations
- Include additional analyses

## Code Quality

The project follows best practices:
- **Tidyverse Style**: Consistent with tidyverse style guide
- **Documentation**: Comprehensive roxygen2 documentation
- **Modularity**: Clean separation of concerns
- **Reproducibility**: Fixed random seeds and package management

## Dependencies

Required R packages (automatically installed):
- tidyverse (data manipulation and visualization)
- broom (model tidying)
- corrplot (correlation plots)
- rmarkdown (report generation)
- knitr (document processing)
- DT (interactive tables)

## Troubleshooting

### Common Issues

1. **Package Installation Errors**:
   ```r
   # Manual installation
   install.packages(c("tidyverse", "broom", "corrplot", "rmarkdown", "knitr", "DT"))
   ```

2. **R Markdown Rendering Issues**:
   - If HTML report generation fails, set `REPORT_TYPE <- "MD"` in `run_analysis.R`
   - The MD report contains the same analysis content in plain Markdown format
   - Plots are still generated separately and referenced in the MD report

3. **Memory Issues with Large Datasets**:
   - Consider sampling the provided dataset for testing
   - Use data.table for larger datasets

4. **Plot Generation Errors**:
   - Ensure plots/ directory exists
   - Check graphics device settings

### Getting Help

- Check function documentation: `?function_name`
- Review error messages in the console
- Ensure all required packages are installed
- Verify file paths are correct

## License

This project is for educational and demonstration purposes. Feel free to modify and adapt for your own use cases.

---

*Generated with R `r R.version.string`* 