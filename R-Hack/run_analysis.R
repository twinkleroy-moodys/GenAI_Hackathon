# Data Science Project - Main Execution Script
# Author: Data Science Team
# Description: Main script to run the complete data science pipeline

# Configuration Parameters ----
# Stepwise Selection Parameters
MAX_FEATURES <- 4        # Maximum number of features to select
P_THRESHOLD <- 0.05      # P-value threshold for variable inclusion
REPORT_TYPE <- "MD"      # Report type: "RMD" for HTML report, "MD" for Markdown report

cat("Configuration:\n")
cat("- Maximum features:", MAX_FEATURES, "\n")
cat("- P-value threshold:", P_THRESHOLD, "\n")
cat("- Report type:", REPORT_TYPE, "\n\n")

# Save configuration for use in reports
config_params <- list(
  max_features = MAX_FEATURES,
  p_threshold = P_THRESHOLD,
  report_type = REPORT_TYPE,
  analysis_date = Sys.Date()
)

# Create required directories if they don't exist
required_dirs <- c("data/processed", "plots", "models")
sapply(required_dirs[!dir.exists(required_dirs)], dir.create, recursive = TRUE)

saveRDS(config_params, "data/processed/config_params.rds")

# Package Management ----
required_packages <- c("tidyverse", "broom", "corrplot", "rmarkdown", "knitr", "DT", "kableExtra")

install_if_missing <- function(packages) {
  new_packages <- packages[!(packages %in% installed.packages()[,"Package"])]
  if(length(new_packages)) {
    cat("Installing missing packages:", paste(new_packages, collapse = ", "), "\n")
    install.packages(new_packages, dependencies = TRUE)
  }
  invisible(lapply(packages, library, character.only = TRUE))
}

cat("Checking and loading required packages...\n")
install_if_missing(required_packages)

# Source all R scripts ----
cat("Loading analysis functions...\n")
source("R/01_data_cleaning.R") 
source("R/02_descriptive_analysis.R")
source("R/03_modeling.R")
source("R/04_prediction.R")
source("R/05_generate_md_report.R")

# Execute Analysis Pipeline ----
cat("Starting data science pipeline...\n")

# Step 1: Load, clean and preprocess data
cat("1. Loading, cleaning and preprocessing data...\n")
raw_data <- read.csv("data/raw/synthetic_data.csv")
clean_data <- clean_and_preprocess(raw_data)

# Ensure data/processed directory exists before writing
if (!dir.exists("data/processed")) {
  dir.create("data/processed", recursive = TRUE)
}

write_csv(clean_data, "data/processed/clean_data.csv")

# Step 2: Descriptive analysis
cat("2. Performing descriptive analysis...\n")
descriptive_results <- perform_descriptive_analysis(clean_data)

# Step 3: Model building with forward stepwise selection
cat("3. Building model with forward stepwise selection...\n")
model_results <- build_stepwise_model(clean_data, 
                                     max_features = 4, 
                                     p_threshold = P_THRESHOLD)

# Step 4: Generate predictions
cat("4. Generating predictions...\n")
prediction_outputs <- generate_predictions(model_results$final_model, clean_data)

# Step 5: Generate report based on configuration
if (REPORT_TYPE == "MD") {
  cat("5. Generating Markdown report...\n")
  generate_markdown_report(clean_data, prediction_outputs$predictions, model_results$final_model, 
                          config_params, output_file = "reports/analysis_report.md")
  cat("Analysis complete! Check reports/analysis_report.md for results.\n")
} else {
  cat("5. Generating HTML report...\n")
  rmarkdown::render("reports/analysis_report.Rmd", 
                    output_file = "analysis_report.html",
                    output_dir = "reports")
  cat("Analysis complete! Check reports/analysis_report.html for results.\n")
} 