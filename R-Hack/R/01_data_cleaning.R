#' Clean and Preprocess Data
#' 
#' Handles missing values, creates dummy variables, and prepares data for modeling.
#' 
#' @param data Raw data frame to clean
#' @return Cleaned and preprocessed data frame
#' @export
clean_and_preprocess <- function(data) {
  
  # Handle missing values
  data_clean <- data %>%
    mutate(
      # Impute missing income with median by department
      income = case_when(
        is.na(income) ~ median(income[department == department & !is.na(income)], na.rm = TRUE),
        TRUE ~ income
      ),
      # Impute missing education with median
      education_years = case_when(
        is.na(education_years) ~ median(education_years, na.rm = TRUE),
        TRUE ~ education_years
      ),
      # Impute missing experience with age-based estimate
      experience_years = case_when(
        is.na(experience_years) ~ pmax(0, age - education_years - 6),
        TRUE ~ experience_years
      )
    )
  
  # Prepare processed data
  data_processed <- data_clean %>%
    mutate(
      # Log transform income for better linearity
      log_income = log(income + 1)
    ) %>%
    # Select relevant variables for modeling
    select(
      employee_id,
      performance_score,  # Target variable
      age,
      log_income,
      education_years,
      experience_years,
      gender_num,
      city_size_num,
      department_num,
      has_degree,
      remote_work
    )
  
  return(data_processed)
}

#' Get Data Quality Summary
#' 
#' Provides summary statistics about data quality issues.
#' 
#' @param data Data frame to analyze
#' @return List with quality metrics
#' @export
get_data_quality_summary <- function(data) {
  
  missing_summary <- data %>%
    summarise_all(~sum(is.na(.))) %>%
    gather(variable, missing_count) %>%
    mutate(missing_percent = round(missing_count / nrow(data) * 100, 2)) %>%
    filter(missing_count > 0)
  
  numeric_summary <- data %>%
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
  
  return(list(
    missing_summary = missing_summary,
    numeric_summary = numeric_summary,
    total_rows = nrow(data),
    total_columns = ncol(data)
  ))
} 