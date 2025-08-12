#' Forward Stepwise Selection
#' 
#' Custom implementation of forward stepwise selection using p-values and adjusted R².
#' 
#' @param data Data frame with predictors and target
#' @param target_var Name of target variable
#' @param max_features Maximum number of features to select (default: 4)
#' @param p_threshold P-value threshold for inclusion (default: 0.05)
#' @return List with selected variables and selection process details
#' @export
forward_stepwise_selection <- function(data, target_var = "performance_score", 
                                     max_features = 4, p_threshold = 0.05) {
  
  # Prepare data
  predictors <- setdiff(names(data), c("employee_id", target_var))
  selected_vars <- character(0)
  selection_process <- list()
  
  # Start with null model
  current_formula <- paste(target_var, "~ 1")
  current_model <- lm(as.formula(current_formula), data = data)
  current_adj_r2 <- summary(current_model)$adj.r.squared
  
  cat("Starting forward stepwise selection...\n")
  cat("Initial model: Adjusted R² =", round(current_adj_r2, 4), "\n\n")
  
  # Forward selection loop
  for (step in 1:max_features) {
    
    remaining_vars <- setdiff(predictors, selected_vars)
    if (length(remaining_vars) == 0) break
    
    best_var <- NULL
    best_adj_r2 <- current_adj_r2
    best_p_value <- 1
    candidates <- data.frame(
      variable = character(0),
      adj_r2 = numeric(0),
      p_value = numeric(0),
      stringsAsFactors = FALSE
    )
    
    # Test each remaining variable
    for (var in remaining_vars) {
      test_vars <- c(selected_vars, var)
      test_formula <- paste(target_var, "~", paste(test_vars, collapse = " + "))
      test_model <- lm(as.formula(test_formula), data = data)
      test_summary <- summary(test_model)
      
      # Get p-value for the new variable; handle potential aliasing/singularity
      if (var %in% rownames(test_summary$coefficients)) {
        var_p_value <- test_summary$coefficients[var, "Pr(>|t|)"]
      } else {
        var_p_value <- 1
      }
      test_adj_r2 <- test_summary$adj.r.squared
      
      candidates <- rbind(candidates, data.frame(
        variable = var,
        adj_r2 = test_adj_r2,
        p_value = var_p_value,
        stringsAsFactors = FALSE
      ))
      
      # Check if this is the best candidate
      # compared to the best from remaining_vars so far
      if (var_p_value < p_threshold && test_adj_r2 > current_adj_r2) {
        # Updating new best_var
        best_var <- var
        # Updating the best_adj_r2 by the new best_adj_r2, which is better
        best_adj_r2 <- test_adj_r2
        # Updating new best_p_value
        best_p_value <- var_p_value
      }
    }
    
    # Record step details
    step_info <- list(
      step = step,
      candidates = candidates,
      selected_var = best_var,
      adj_r2_improvement = ifelse(is.null(best_var), 0, best_adj_r2 - current_adj_r2),
      current_adj_r2 = current_adj_r2,
      new_adj_r2 = best_adj_r2
    )
    
    selection_process[[step]] <- step_info
    
    # Stop if no improvement found
    if (is.null(best_var)) {
      cat("Step", step, ": No variable meets criteria (p <", p_threshold, ")\n")
      break
    }
    
    # Add best variable
    selected_vars <- c(selected_vars, best_var)
    current_adj_r2 <- best_adj_r2
    
    cat("Step", step, ": Added", best_var, 
        "| Adj R² =", round(best_adj_r2, 4),
        "| p-value =", round(best_p_value, 4), "\n")
  }
  
  cat("\nFinal selected variables:", paste(selected_vars, collapse = ", "), "\n")
  
  return(list(
    selected_variables = selected_vars,
    selection_process = selection_process,
    final_adj_r2 = current_adj_r2
  ))
}

#' Build Stepwise Model
#' 
#' Builds linear regression model using forward stepwise selection.
#' 
#' @param data Cleaned data frame
#' @param max_features Maximum number of features to select (default: 4)
#' @param p_threshold P-value threshold for inclusion (default: 0.05)
#' @return List with model results and diagnostics
#' @export
build_stepwise_model <- function(data, max_features = 4, p_threshold = 0.05) {
  
  # Perform forward stepwise selection
  selection_results <- forward_stepwise_selection(data, 
                                                 max_features = max_features,
                                                 p_threshold = p_threshold)
  
  # Build final model
  if (length(selection_results$selected_variables) > 0) {
    final_formula <- paste("performance_score ~", 
                          paste(selection_results$selected_variables, collapse = " + "))
  } else {
    final_formula <- "performance_score ~ 1"
  }
  
  final_model <- lm(as.formula(final_formula), data = data)
  model_summary <- summary(final_model)
  
  # Model diagnostics
  diagnostics <- perform_model_diagnostics(final_model, data)
  
  # Performance metrics
  fitted_values <- fitted(final_model)
  residuals <- residuals(final_model)
  
  performance_metrics <- list(
    r_squared = model_summary$r.squared,
    adj_r_squared = model_summary$adj.r.squared,
    rmse = sqrt(mean(residuals^2)),
    mae = mean(abs(residuals)),
    aic = AIC(final_model),
    bic = BIC(final_model)
  )
  
  # Save model
  saveRDS(final_model, "models/final_model.rds")
  
  return(list(
    final_model = final_model,
    model_summary = model_summary,
    selection_results = selection_results,
    performance_metrics = performance_metrics,
    diagnostics = diagnostics
  ))
}

#' Perform Model Diagnostics
#' 
#' Conducts diagnostic tests for linear regression assumptions.
#' 
#' @param model Fitted lm model
#' @param data Original data
#' @return List with diagnostic results and plots
#' @export
perform_model_diagnostics <- function(model, data) {
  
  # Create diagnostic plots
  png("plots/model_diagnostics.png", width = 1200, height = 800)
  par(mfrow = c(2, 2), mar = c(4, 4, 2, 1))
  plot(model)
  dev.off()
  
  # Residual analysis
  residuals <- residuals(model)
  fitted_vals <- fitted(model)
  
  # Normality test (Shapiro-Wilk)
  normality_test <- shapiro.test(residuals)
  
  # Residuals vs fitted plot
  p1 <- data.frame(fitted = fitted_vals, residuals = residuals) %>%
    ggplot(aes(x = fitted, y = residuals)) +
    geom_point(alpha = 0.6) +
    geom_hline(yintercept = 0, color = "red", linetype = "dashed") +
    geom_smooth(se = FALSE, color = "blue") +
    labs(title = "Residuals vs Fitted Values",
         x = "Fitted Values", y = "Residuals") +
    theme_minimal()
  
  png("plots/residuals_vs_fitted.png", width = 800, height = 600)
  print(p1)
  dev.off()
  
  return(list(
    normality_test = normality_test,
    residual_plot = p1
  ))
} 