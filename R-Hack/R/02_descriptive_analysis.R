#' Perform Descriptive Analysis
#' 
#' Conducts comprehensive exploratory data analysis including visualizations
#' and correlation analysis.
#' 
#' @param data Cleaned data frame
#' @return List containing analysis results and plots
#' @export
perform_descriptive_analysis <- function(data) {
  
  # Summary statistics
  summary_stats <- data %>%
    select(-employee_id) %>%
    select_if(is.numeric) %>%
    summarise_all(list(
      mean = ~round(mean(., na.rm = TRUE), 2),
      median = ~round(median(., na.rm = TRUE), 2),
      sd = ~round(sd(., na.rm = TRUE), 2),
      min = ~min(., na.rm = TRUE),
      max = ~max(., na.rm = TRUE)
    )) %>%
    gather(variable, value) %>%
    separate(variable, into = c("variable", "statistic"), sep = "_(?=[^_]+$)") %>%
    spread(statistic, value)
  
  # Correlation matrix
  numeric_vars <- data %>%
    select(-employee_id) %>%
    select_if(is.numeric)
  
  correlation_matrix <- cor(numeric_vars, use = "complete.obs")
  
  # Target variable correlations
  target_correlations <- correlation_matrix[,"performance_score"] %>%
    as.data.frame() %>%
    rownames_to_column("variable") %>%
    rename(correlation = ".") %>%
    arrange(desc(abs(correlation))) %>%
    filter(variable != "performance_score")
  
  # Create visualizations
  plots <- create_eda_plots(data)
  
  # Save correlation plot
  png("plots/correlation_heatmap.png", width = 800, height = 600)
  corrplot(correlation_matrix, method = "color", type = "upper", 
           order = "hclust", tl.cex = 0.8, tl.col = "black")
  dev.off()
  
  return(list(
    summary_stats = summary_stats,
    correlation_matrix = correlation_matrix,
    target_correlations = target_correlations,
    plots = plots
  ))
}

#' Create EDA Plots
#' 
#' Creates exploratory data analysis visualizations.
#' 
#' @param data Data frame for plotting
#' @return List of ggplot objects
#' @export
create_eda_plots <- function(data) {
  
  # Target variable distribution
  p1 <- ggplot(data, aes(x = performance_score)) +
    geom_histogram(bins = 30, fill = "steelblue", alpha = 0.7) +
    labs(title = "Distribution of Performance Score",
         x = "Performance Score", y = "Frequency") +
    theme_minimal()
  
  png("plots/target_distribution.png", width = 800, height = 600)
  print(p1)
  dev.off()
  
  # Key relationships with target
  p2 <- data %>%
    select(performance_score, age, log_income, education_years, experience_years) %>%
    gather(variable, value, -performance_score) %>%
    ggplot(aes(x = value, y = performance_score)) +
    geom_point(alpha = 0.5, color = "steelblue") +
    geom_smooth(method = "lm", se = TRUE, color = "red") +
    facet_wrap(~variable, scales = "free_x") +
    labs(title = "Performance Score vs Key Predictors",
         x = "Predictor Value", y = "Performance Score") +
    theme_minimal()
  
  png("plots/key_relationships.png", width = 1200, height = 800)
  print(p2)
  dev.off()
  
  # Outlier detection plot
  p3 <- data %>%
    select(age, log_income, education_years, experience_years, performance_score) %>%
    gather(variable, value) %>%
    ggplot(aes(x = variable, y = value)) +
    geom_boxplot(fill = "lightblue", alpha = 0.7) +
    labs(title = "Outlier Detection - Key Variables",
         x = "Variable", y = "Value") +
    theme_minimal() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
  
  png("plots/outlier_detection.png", width = 1000, height = 600)
  print(p3)
  dev.off()
  
  return(list(
    target_distribution = p1,
    key_relationships = p2,
    outlier_detection = p3
  ))
} 