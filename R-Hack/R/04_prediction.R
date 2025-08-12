#' Generate Predictions
#' 
#' Generates predictions, confidence intervals, and feature importance analysis.
#' 
#' @param model Fitted lm model
#' @param data Data frame for predictions
#' @return List with prediction results and analysis
#' @export
generate_predictions <- function(model, data) {
  
  # Generate fitted values and confidence intervals
  predictions <- predict(model, newdata = data, interval = "confidence", level = 0.95)
  prediction_intervals <- predict(model, newdata = data, interval = "prediction", level = 0.95)
  
  # Combine results
  prediction_results <- data %>%
    select(employee_id, performance_score) %>%
    mutate(
      fitted_values = predictions[,"fit"],
      conf_lower = predictions[,"lwr"],
      conf_upper = predictions[,"upr"],
      pred_lower = prediction_intervals[,"lwr"],
      pred_upper = prediction_intervals[,"upr"],
      residuals = performance_score - fitted_values,
      abs_residuals = abs(residuals)
    )
  
  # Feature importance analysis
  feature_importance <- analyze_feature_importance(model)
  
  # Prediction accuracy metrics
  accuracy_metrics <- calculate_prediction_accuracy(prediction_results)
  
  # Create prediction plots
  prediction_plots <- create_prediction_plots(prediction_results, model)
  
  # Save prediction results
  write_csv(prediction_results, "data/processed/prediction_results.csv")
  
  return(list(
    predictions = prediction_results,
    feature_importance = feature_importance,
    accuracy_metrics = accuracy_metrics,
    plots = prediction_plots
  ))
}

#' Analyze Feature Importance
#' 
#' Analyzes the importance of features in the final model.
#' 
#' @param model Fitted lm model
#' @return Data frame with feature importance metrics
#' @export
analyze_feature_importance <- function(model) {
  
  model_summary <- summary(model)
  coefficients <- model_summary$coefficients
  
  if (nrow(coefficients) == 1) {
    # Intercept-only model
    return(data.frame(
      variable = "intercept_only",
      coefficient = coefficients[1, "Estimate"],
      std_error = coefficients[1, "Std. Error"],
      t_value = coefficients[1, "t value"],
      p_value = coefficients[1, "Pr(>|t|)"],
      importance_rank = 1
    ))
  }
  
  # Extract coefficient information (excluding intercept)
  feature_info <- coefficients[-1, , drop = FALSE] %>%
    as.data.frame() %>%
    rownames_to_column("variable") %>%
    rename(
      coefficient = Estimate,
      std_error = `Std. Error`,
      t_value = `t value`,
      p_value = `Pr(>|t|)`
    ) %>%
    mutate(
      abs_t_value = abs(t_value),
      importance_rank = rank(-abs_t_value, ties.method = "first")
    ) %>%
    arrange(importance_rank)
  
  return(feature_info)
}

#' Calculate Prediction Accuracy
#' 
#' Calculates various accuracy metrics for predictions.
#' 
#' @param prediction_results Data frame with predictions and actuals
#' @return List with accuracy metrics
#' @export
calculate_prediction_accuracy <- function(prediction_results) {
  
  actual <- prediction_results$performance_score
  predicted <- prediction_results$fitted_values
  residuals <- prediction_results$residuals
  
  # Calculate metrics
  metrics <- list(
    rmse = sqrt(mean(residuals^2)),
    mae = mean(abs(residuals)),
    mape = ifelse(any(actual == 0, na.rm = TRUE),
                  mean(abs(residuals[actual != 0] / actual[actual != 0]), na.rm = TRUE) * 100,
                  mean(abs(residuals / actual), na.rm = TRUE) * 100),
    r_squared = cor(actual, predicted)^2,
    mean_actual = mean(actual),
    mean_predicted = mean(predicted),
    coverage_95 = mean(actual >= prediction_results$pred_lower & 
                      actual <= prediction_results$pred_upper) * 100
  )
  
  return(metrics)
}

#' Create Prediction Plots
#' 
#' Creates visualizations for prediction analysis.
#' 
#' @param prediction_results Data frame with prediction results
#' @param model Fitted model
#' @return List of ggplot objects
#' @export
create_prediction_plots <- function(prediction_results, model) {
  
  # Actual vs Predicted plot
  p1 <- ggplot(prediction_results, aes(x = performance_score, y = fitted_values)) +
    geom_point(alpha = 0.6, color = "steelblue") +
    geom_abline(intercept = 0, slope = 1, color = "red", linetype = "dashed") +
    geom_smooth(method = "lm", se = TRUE, color = "darkgreen") +
    labs(title = "Actual vs Predicted Performance Scores",
         x = "Actual Performance Score", 
         y = "Predicted Performance Score") +
    theme_minimal()
  
  png("plots/actual_vs_predicted.png", width = 800, height = 600)
  print(p1)
  dev.off()
  
  # Residuals plot
  p2 <- ggplot(prediction_results, aes(x = fitted_values, y = residuals)) +
    geom_point(alpha = 0.6, color = "steelblue") +
    geom_hline(yintercept = 0, color = "red", linetype = "dashed") +
    geom_smooth(se = TRUE, color = "darkgreen") +
    labs(title = "Residuals vs Fitted Values",
         x = "Fitted Values", y = "Residuals") +
    theme_minimal()
  
  png("plots/prediction_residuals.png", width = 800, height = 600)
  print(p2)
  dev.off()
  
  # Confidence intervals plot
  p3 <- prediction_results %>%
    arrange(fitted_values) %>%
    mutate(index = row_number()) %>%
    slice_sample(n = min(200, nrow(.))) %>%
    ggplot(aes(x = index)) +
    geom_ribbon(aes(ymin = conf_lower, ymax = conf_upper), alpha = 0.3, fill = "lightblue") +
    geom_point(aes(y = performance_score), color = "red", alpha = 0.7) +
    geom_point(aes(y = fitted_values), color = "blue", alpha = 0.7) +
    labs(title = "Confidence Intervals for Predictions (Sample)",
         x = "Observation Index", y = "Performance Score",
         subtitle = "Red: Actual, Blue: Predicted, Band: 95% Confidence Interval") +
    theme_minimal()
  
  png("plots/confidence_intervals.png", width = 1000, height = 600)
  print(p3)
  dev.off()
  
  return(list(
    actual_vs_predicted = p1,
    residuals_plot = p2,
    confidence_intervals = p3
  ))
} 