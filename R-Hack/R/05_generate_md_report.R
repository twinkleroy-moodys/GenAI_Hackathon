#' Generate Markdown Report
#' 
#' Creates a comprehensive markdown report with the same content as the RMD version
#' but in plain markdown format for users who have issues with R Markdown rendering.
#' 
#' @param clean_data Cleaned dataset
#' @param prediction_results Prediction results from model
#' @param final_model Final fitted model object
#' @param config_params Configuration parameters used in analysis
#' @param output_file Output file path for the markdown report
#' @return NULL (writes file to disk)
#' @export
generate_markdown_report <- function(clean_data, prediction_results, final_model, 
                                    config_params, output_file = "reports/analysis_report.md") {
  
  # Load required libraries
  suppressMessages({
    library(tidyverse)
    library(broom)
    library(corrplot)
  })
  
  # Source analysis functions
  source("R/01_data_cleaning.R")
  source("R/02_descriptive_analysis.R") 
  source("R/03_modeling.R")
  source("R/04_prediction.R")
  
  # Create reports directory if it doesn't exist
  if (!dir.exists("reports")) {
    dir.create("reports", recursive = TRUE)
  }
  
  # Start building the report content
  report_content <- c()
  
  # Header and title
  report_content <- c(report_content, 
    "# Employee Performance Analysis: Data Science Report",
    "",
    paste("**Author:** Data Science Team"),
    paste("**Date:** ", Sys.Date()),
    "",
    "---",
    ""
  )
  
  # Executive Summary
  report_content <- c(report_content,
    "## Executive Summary",
    "",
    "This report presents a comprehensive analysis of employee performance using synthetic data. We employed a custom forward stepwise selection algorithm to build a linear regression model with a maximum of 4 features, using p-values and adjusted R² as selection criteria.",
    ""
  )
  
  # Key Findings
  model_summary <- summary(final_model)
  selected_vars <- names(coef(final_model))[-1]  # Exclude intercept
  fitted_vals <- fitted(final_model)
  residuals_vals <- residuals(final_model)
  rmse <- sqrt(mean(residuals_vals^2))
  adj_r2 <- model_summary$adj.r.squared
  
  report_content <- c(report_content,
    "### Key Findings",
    "",
    paste("• Final model includes", length(selected_vars), "variables:", paste(selected_vars, collapse = ", "), "\n"),
    paste("• Model explains", round(adj_r2 * 100, 1), "% of variance in performance scores \n"),
    paste("• Root Mean Square Error (RMSE):", round(rmse, 2), "\n"),
    "• Model successfully identifies key performance drivers \n",
    ""
  )
  
  # Data Overview
  report_content <- c(report_content,
    "## Data Overview",
    "",
    "### Dataset Characteristics",
    "",
    paste("Dataset contains", nrow(clean_data), "observations and", ncol(clean_data), "variables"),
    ""
  )
  
  # Sample data table
  sample_data <- clean_data %>% head(10)
  report_content <- c(report_content, 
    "**Sample of Complete Clean Dataset (First 10 rows):**",
    ""
  )
  
  # Create table headers
  headers <- paste("|", paste(names(sample_data), collapse = " | "), "|")
  separator <- paste("|", paste(rep("---", ncol(sample_data)), collapse = " | "), "|")
  report_content <- c(report_content, headers, separator)
  
  # Add data rows
  for(i in 1:nrow(sample_data)) {
    row_data <- paste("|", paste(sample_data[i,], collapse = " | "), "|")
    report_content <- c(report_content, row_data)
  }
  report_content <- c(report_content, "")
  
  # Variable descriptions
  variable_descriptions <- data.frame(
    Variable = names(clean_data),
    Type = sapply(clean_data, function(x) class(x)[1]),
    Description = c(
      "Unique employee identifier",
      "Target variable: Employee performance score (0-100)",
      "Employee age in years", 
      "Log-transformed income (log(income + 1))",
      "Years of education completed",
      "Years of work experience",
      "Gender numeric encoding (1 = Female, 2 = Male)",
      "City size numeric encoding (1 = Large, 2 = Medium, 3 = Small)",
      "Department numeric encoding (1 = Engineering, 2 = Finance, 3 = HR, 4 = Marketing, 5 = Sales)",
      "Degree indicator (1 = Has degree, 0 = No degree)",
      "Remote work indicator (1 = Remote, 0 = On-site)"
    ),
    stringsAsFactors = FALSE
  )
  
  report_content <- c(report_content,
    "### Variable Descriptions",
    "",
    "| Variable | Type | Description |",
    "|----------|------|-------------|"
  )
  
  for(i in 1:nrow(variable_descriptions)) {
    row <- paste("|", variable_descriptions$Variable[i], "|", 
                variable_descriptions$Type[i], "|", 
                variable_descriptions$Description[i], "|")
    report_content <- c(report_content, row)
  }
  report_content <- c(report_content, "")
  
  # Categorical variable statistics
  raw_data <- read_csv("data/raw/synthetic_data.csv", show_col_types = FALSE)
  
  # Gender distribution
  gender_stats <- raw_data %>%
    count(gender) %>%
    mutate(percentage = round(n / sum(n) * 100, 1))
  
  # City size distribution  
  city_stats <- raw_data %>%
    count(city_size) %>%
    mutate(percentage = round(n / sum(n) * 100, 1))
  
  # Department distribution
  dept_stats <- raw_data %>%
    count(department) %>% 
    mutate(percentage = round(n / sum(n) * 100, 1))
  
  # Binary variables
  binary_stats <- raw_data %>%
    summarise(
      has_degree_pct = round(mean(has_degree, na.rm = TRUE) * 100, 1),
      remote_work_pct = round(mean(remote_work, na.rm = TRUE) * 100, 1)
    )
  
  report_content <- c(report_content,
    "### Categorical Variable Statistics",
    "",
    "**Gender Distribution:**",
    "",
    "| Gender | Count | Percentage (%) |",
    "|--------|-------|----------------|"
  )
  
  for(i in 1:nrow(gender_stats)) {
    row <- paste("|", gender_stats$gender[i], "|", gender_stats$n[i], "|", gender_stats$percentage[i], "|")
    report_content <- c(report_content, row)
  }
  
  report_content <- c(report_content, "",
    "**City Size Distribution:**",
    "",
    "| City Size | Count | Percentage (%) |",
    "|-----------|-------|----------------|"
  )
  
  for(i in 1:nrow(city_stats)) {
    row <- paste("|", city_stats$city_size[i], "|", city_stats$n[i], "|", city_stats$percentage[i], "|")
    report_content <- c(report_content, row)
  }
  
  report_content <- c(report_content, "",
    "**Department Distribution:**",
    "",
    "| Department | Count | Percentage (%) |",
    "|------------|-------|----------------|"
  )
  
  for(i in 1:nrow(dept_stats)) {
    row <- paste("|", dept_stats$department[i], "|", dept_stats$n[i], "|", dept_stats$percentage[i], "|")
    report_content <- c(report_content, row)
  }
  
  report_content <- c(report_content, "",
    "**Binary Variables:**",
    "",
    "| Variable | Percentage Yes (%) |",
    "|----------|-------------------|",
    paste("| Has Degree |", binary_stats$has_degree_pct, "|"),
    paste("| Remote Work |", binary_stats$remote_work_pct, "|"),
    ""
  )
  
  # Data Quality Assessment
  quality_summary <- get_data_quality_summary(raw_data)
  
  report_content <- c(report_content,
    "### Data Quality Assessment",
    ""
  )
  
  if(nrow(quality_summary$missing_summary) > 0) {
    report_content <- c(report_content,
      "**Missing Values in Original Data:**",
      "",
      "| Variable | Missing Count | Missing Percentage (%) |",
      "|----------|---------------|----------------------|"
    )
    
    for(i in 1:nrow(quality_summary$missing_summary)) {
      row <- paste("|", quality_summary$missing_summary$variable[i], "|", 
                  quality_summary$missing_summary$missing_count[i], "|",
                  quality_summary$missing_summary$missing_percent[i], "|")
      report_content <- c(report_content, row)
    }
  } else {
    report_content <- c(report_content, "No missing values detected in the dataset.")
  }
  report_content <- c(report_content, "")
  
  # Summary Statistics
  summary_stats <- clean_data %>%
    select(performance_score, age, log_income, education_years, experience_years) %>%
    summarise_all(list(
      Mean = ~round(mean(., na.rm = TRUE), 2),
      Median = ~round(median(., na.rm = TRUE), 2),
      SD = ~round(sd(., na.rm = TRUE), 2),
      Min = ~min(., na.rm = TRUE),
      Max = ~max(., na.rm = TRUE)
    )) %>%
    gather(variable, value) %>%
    separate(variable, into = c("variable", "statistic"), sep = "_(?=[^_]+$)") %>%
    spread(statistic, value)
  
  report_content <- c(report_content,
    "## Exploratory Data Analysis",
    "",
    "### Summary Statistics for Key Variables",
    "",
    "| Variable | Mean | Median | SD | Min | Max |",
    "|----------|------|--------|----|----|-----|"
  )
  
  for(i in 1:nrow(summary_stats)) {
    row <- paste("|", summary_stats$variable[i], "|", summary_stats$Mean[i], "|",
                summary_stats$Median[i], "|", summary_stats$SD[i], "|",
                summary_stats$Min[i], "|", summary_stats$Max[i], "|")
    report_content <- c(report_content, row)
  }
  report_content <- c(report_content, "")
  
  # Target distribution info
  mean_performance <- round(mean(clean_data$performance_score), 1)
  median_performance <- round(median(clean_data$performance_score), 1)
  sd_performance <- round(sd(clean_data$performance_score), 1)
  
  report_content <- c(report_content,
    "### Target Variable Distribution",
    "",
    paste("**Performance Score Statistics:**"),
    paste("- Mean:", mean_performance),
    paste("- Median:", median_performance), 
    paste("- Standard Deviation:", sd_performance),
    "",
    "![Target Distribution](../plots/target_distribution.png)",
    "",
    "*Performance score distribution showing the spread and central tendency of employee performance.*",
    ""
  )
  
  # Correlation Analysis
  numeric_vars <- clean_data %>%
    select(-employee_id) %>%
    select_if(is.numeric)
  
  correlation_matrix <- cor(numeric_vars, use = "complete.obs")
  
  report_content <- c(report_content,
    "### Correlation Analysis",
    "",
    "**Key Correlations with Performance Score:**",
    ""
  )
  
  # Get correlations with performance score
  perf_corr <- correlation_matrix[,"performance_score"]
  perf_corr <- perf_corr[names(perf_corr) != "performance_score"]
  perf_corr <- sort(abs(perf_corr), decreasing = TRUE)
  
  for(i in 1:length(perf_corr)) {
    corr_val <- correlation_matrix["performance_score", names(perf_corr)[i]]
    report_content <- c(report_content, 
      paste("-", names(perf_corr)[i], ":", round(corr_val, 3))
    )
  }
  
  report_content <- c(report_content, "",
    "![Correlation Matrix](../plots/correlation_heatmap.png)",
    "",
    "*Correlation matrix showing relationships between all numeric variables in the dataset.*",
    "",
    "### Key Relationships Between Variables",
    "",
    "![Key Relationships](../plots/key_relationships.png)",
    "",
    "*Scatter plots showing the relationship between performance score and key predictor variables.*",
    ""
  )
  
  # Model Development
  report_content <- c(report_content,
    "## Model Development",
    "",
    "### Forward Stepwise Selection Process",
    "",
    "**Configuration Parameters Used:**",
    paste("- **Maximum Features**:", config_params$max_features, "variables"),
    paste("- **P-value Threshold**:", config_params$p_threshold, "(for variable inclusion)"),
    "- **Selection Criterion**: Adjusted R² improvement and p-value threshold",
    "- **Stopping Rules**: No significant improvement or maximum features reached",
    paste("- **Analysis Date**:", as.character(config_params$analysis_date)),
    ""
  )
  
  # Recreate selection process
  selection_results <- forward_stepwise_selection(clean_data, 
                                                 max_features = config_params$max_features,
                                                 p_threshold = config_params$p_threshold)
  
  if(length(selection_results$selection_process) > 0) {
    report_content <- c(report_content,
      "**Forward Stepwise Selection Steps:**",
      "",
      "| Step | Variable Added | Adj R-Squared | Improvement |",
      "|------|----------------|---------------|-------------|"
    )
    
    for(step in selection_results$selection_process) {
      if(!is.null(step$selected_var)) {
        row <- paste("|", step$step, "|", step$selected_var, "|", 
                    round(step$new_adj_r2, 4), "|", 
                    round(step$adj_r2_improvement, 4), "|")
        report_content <- c(report_content, row)
      }
    }
  }
  report_content <- c(report_content, "")
  
  # Final Model Summary
  tidy_model <- tidy(final_model)
  
  report_content <- c(report_content,
    "### Final Model Summary",
    "",
    "**Model Coefficients:**",
    "",
    "| Term | Estimate | Std Error | t-statistic | p-value |",
    "|------|----------|-----------|-------------|---------|"
  )
  
  for(i in 1:nrow(tidy_model)) {
    row <- paste("|", tidy_model$term[i], "|", round(tidy_model$estimate[i], 4), "|",
                round(tidy_model$std.error[i], 4), "|", round(tidy_model$statistic[i], 2), "|",
                round(tidy_model$p.value[i], 4), "|")
    report_content <- c(report_content, row)
  }
  
  report_content <- c(report_content, "",
    "**Model Performance Metrics:**",
    paste("- R-squared:", round(model_summary$r.squared, 4)),
    paste("- Adjusted R-squared:", round(model_summary$adj.r.squared, 4)),
    paste("- F-statistic:", round(model_summary$fstatistic[1], 2)),
    paste("- F-test p-value:", format.pval(pf(model_summary$fstatistic[1], 
                                             model_summary$fstatistic[2], 
                                             model_summary$fstatistic[3], 
                                             lower.tail = FALSE))),
    ""
  )
  
  # Feature Importance
  feature_importance <- analyze_feature_importance(final_model)
  
  if(nrow(feature_importance) > 1 || feature_importance$variable[1] != "intercept_only") {
    report_content <- c(report_content,
      "### Feature Importance (Ranked by |t-value|)",
      "",
      "| Variable | Coefficient | Std Error | t-value | p-value | Rank |",
      "|----------|-------------|-----------|---------|---------|------|"
    )
    
    for(i in 1:nrow(feature_importance)) {
      row <- paste("|", feature_importance$variable[i], "|", 
                  round(feature_importance$coefficient[i], 4), "|",
                  round(feature_importance$std_error[i], 4), "|",
                  round(feature_importance$t_value[i], 2), "|",
                  round(feature_importance$p_value[i], 4), "|",
                  feature_importance$importance_rank[i], "|")
      report_content <- c(report_content, row)
    }
  } else {
    report_content <- c(report_content, "Model contains only intercept term.")
  }
  report_content <- c(report_content, "")
  
  # Model Diagnostics
  residuals_vals <- residuals(final_model)
  normality_test <- shapiro.test(residuals_vals)
  
  report_content <- c(report_content,
    "## Model Diagnostics",
    "",
    "### Assumption Testing",
    "",
    "**Shapiro-Wilk Normality Test:**",
    paste("- W =", round(normality_test$statistic, 4)),
    paste("- p-value =", format.pval(normality_test$p.value)),
    ""
  )
  
  if(normality_test$p.value > 0.05) {
    report_content <- c(report_content, "**Conclusion**: Residuals appear to be normally distributed (p > 0.05)")
  } else {
    report_content <- c(report_content, "**Conclusion**: Residuals may not be normally distributed (p ≤ 0.05)")
  }
  
  report_content <- c(report_content, "",
    "### Model Diagnostic Plots",
    "",
    "![Model Diagnostics](../plots/model_diagnostics.png)",
    "",
    "*Standard diagnostic plots for linear regression: residuals vs fitted, Q-Q plot, scale-location, and residuals vs leverage.*",
    ""
  )
  
  # Predictions and Results
  accuracy_metrics <- calculate_prediction_accuracy(prediction_results)
  
  report_content <- c(report_content,
    "## Predictions and Results",
    "",
    "### Prediction Accuracy Metrics",
    "",
    "| Metric | Value |",
    "|--------|-------|",
    paste("| RMSE |", round(accuracy_metrics$rmse, 2), "|"),
    paste("| MAE |", round(accuracy_metrics$mae, 2), "|"),
    paste("| MAPE (%) |", round(accuracy_metrics$mape, 2), "|"),
    paste("| R-squared |", round(accuracy_metrics$r_squared, 4), "|"),
    paste("| 95% Coverage (%) |", round(accuracy_metrics$coverage_95, 1), "|"),
    ""
  )
  
  # Actual vs Predicted correlation
  correlation <- cor(prediction_results$performance_score, prediction_results$fitted_values)
  report_content <- c(report_content,
    paste("**Correlation between actual and predicted values:** ", round(correlation, 4)),
    "",
    "### Model Prediction Visualizations",
    "",
    "![Actual vs Predicted](../plots/actual_vs_predicted.png)",
    "",
    "*Scatter plot comparing actual vs predicted performance scores. Points close to the diagonal line indicate good predictions.*",
    "",
    "![Confidence Intervals](../plots/confidence_intervals.png)",
    "",
    "*95% confidence intervals for model predictions showing the uncertainty around each prediction.*",
    "",
    "![Outlier Detection](../plots/outlier_detection.png)",
    "",
    "*Outlier detection analysis showing potential data points that may be influencing the model disproportionately.*",
    ""
  )
  
  # Conclusions
  report_content <- c(report_content,
    "## Conclusions and Recommendations",
    "",
    "### Key Insights",
    "",
    paste("1. **Model Performance**: The final model explains", round(adj_r2 * 100, 1), "% of the variance in employee performance scores."),
    ""
  )
  
  if(length(selected_vars) > 0) {
    report_content <- c(report_content, "2. **Key Drivers**: The most important predictors of performance are:")
    feature_imp <- analyze_feature_importance(final_model)
    if(nrow(feature_imp) > 1 || feature_imp$variable[1] != "intercept_only") {
      for(i in 1:min(3, nrow(feature_imp))) {
        report_content <- c(report_content, 
          paste("   -", feature_imp$variable[i], "(coefficient:", round(feature_imp$coefficient[i], 3), ")")
        )
      }
    }
    report_content <- c(report_content, "")
  }
  
  report_content <- c(report_content,
    paste("3. **Prediction Accuracy**: The model achieves an RMSE of", round(rmse, 2), "points on the performance scale."),
    "",
    paste("4. **Model Reliability**: The forward stepwise selection process ensures that only statistically significant variables (p <", config_params$p_threshold, ") are included."),
    ""
  )
  
  # Business Recommendations
  report_content <- c(report_content,
    "### Business Recommendations",
    "",
    "Based on the analysis results:",
    "",
    "1. **Focus on Key Drivers**: Prioritize the variables identified as most important for performance improvement initiatives.",
    "",
    "2. **Data Collection**: Continue collecting data on the identified key variables to refine the model over time.",
    "",
    "3. **Performance Monitoring**: Use the model to identify employees who may benefit from additional support or development opportunities.",
    "",
    "4. **Model Updates**: Regularly retrain the model with new data to maintain prediction accuracy.",
    ""
  )
  
  # Technical Notes
  report_content <- c(report_content,
    "### Technical Notes",
    "",
    "- **Model Type**: Linear regression with forward stepwise selection",
    paste("- **Selection Criteria**: p-value <", config_params$p_threshold, "and adjusted R² improvement"),
    paste("- **Maximum Features**:", config_params$max_features, "variables"),
    paste("- **Sample Size**:", nrow(clean_data), "observations"),
    "- **Missing Data**: Handled through median imputation and logical inference",
    "",
    "### Generated Files",
    "",
    "This analysis generates the following output files:",
    "",
    "**Data Files:**",
    "- `data/processed/clean_data.csv` - Preprocessed data",
    "- `data/processed/prediction_results.csv` - Model predictions",
    "",
    "**Visualizations (embedded above, also saved in plots/ directory):**",
    "- `target_distribution.png` - Performance score distribution",
    "- `correlation_heatmap.png` - Variable correlation matrix", 
    "- `key_relationships.png` - Predictor-target relationships",
    "- `actual_vs_predicted.png` - Model prediction accuracy",
    "- `model_diagnostics.png` - Residual analysis plots",
    "- `residuals_vs_fitted.png` - Residuals vs fitted values",
    "- `confidence_intervals.png` - Prediction confidence intervals",
    "- `prediction_residuals.png` - Prediction residual distribution",
    "- `outlier_detection.png` - Outlier detection analysis",
    "",
    "**Models:**",
    "- `models/final_model.rds` - Saved final regression model",
    "",
    "---",
    "",
    paste("*Report generated on", Sys.Date(), "using R", R.version.string, "*")
  )
  
  # Write the report to file
  writeLines(report_content, output_file)
  
  cat("Markdown report generated successfully:", output_file, "\n")
  
  return(invisible(NULL))
}
