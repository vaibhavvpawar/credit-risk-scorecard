CREATE DATABASE IF NOT EXISTS credit_risk;

USE credit_risk;

CREATE TABLE IF NOT EXISTS stg_cs_training (
  id BIGINT UNSIGNED NOT NULL PRIMARY KEY,
  serious_dlq_in_2yrs TINYINT UNSIGNED NOT NULL,
  revolving_util_of_unsecured_lines DOUBLE NULL,
  age SMALLINT UNSIGNED NULL,
  num_30_59_days_past_due_not_worse INT UNSIGNED NULL,
  debt_ratio DOUBLE NULL,
  monthly_income DOUBLE NULL,
  num_open_credit_lines_and_loans INT UNSIGNED NULL,
  num_90_days_late INT UNSIGNED NULL,
  num_real_estate_loans_or_lines INT UNSIGNED NULL,
  num_60_89_days_past_due_not_worse INT UNSIGNED NULL,
  num_dependents TINYINT UNSIGNED NULL,
  ingested_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

  INDEX idx_target_age (serious_dlq_in_2yrs, age)
);