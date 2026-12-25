USE credit_risk;

-- 1. Target frequency & class balance
SELECT
  COUNT(*) AS total_rows,
  SUM(CASE WHEN serious_dlq_in_2yrs = 1 THEN 1 ELSE 0 END) AS bad_count,
  SUM(CASE WHEN serious_dlq_in_2yrs = 0 THEN 1 ELSE 0 END) AS good_count,
  ROUND(AVG(serious_dlq_in_2yrs) * 100, 4) AS default_rate_pct
FROM stg_cs_training;

-- 2. Column-level NULL counts and missingness rates
SELECT 'revolving_util_of_unsecured_lines' AS column_name,
       SUM(revolving_util_of_unsecured_lines IS NULL) AS null_count,
       ROUND(AVG(revolving_util_of_unsecured_lines IS NULL) * 100, 2) AS null_pct
FROM stg_cs_training
UNION ALL
SELECT 'age', SUM(age IS NULL), ROUND(AVG(age IS NULL) * 100, 2) FROM stg_cs_training
UNION ALL
SELECT 'num_30_59_days_past_due_not_worse', SUM(num_30_59_days_past_due_not_worse IS NULL),
       ROUND(AVG(num_30_59_days_past_due_not_worse IS NULL) * 100, 2) FROM stg_cs_training
UNION ALL
SELECT 'debt_ratio', SUM(debt_ratio IS NULL), ROUND(AVG(debt_ratio IS NULL) * 100, 2) FROM stg_cs_training
UNION ALL
SELECT 'monthly_income', SUM(monthly_income IS NULL), ROUND(AVG(monthly_income IS NULL) * 100, 2) FROM stg_cs_training
UNION ALL
SELECT 'num_open_credit_lines_and_loans', SUM(num_open_credit_lines_and_loans IS NULL),
       ROUND(AVG(num_open_credit_lines_and_loans IS NULL) * 100, 2) FROM stg_cs_training
UNION ALL
SELECT 'num_90_days_late', SUM(num_90_days_late IS NULL), ROUND(AVG(num_90_days_late IS NULL) * 100, 2) FROM stg_cs_training
UNION ALL
SELECT 'num_real_estate_loans_or_lines', SUM(num_real_estate_loans_or_lines IS NULL),
       ROUND(AVG(num_real_estate_loans_or_lines IS NULL) * 100, 2) FROM stg_cs_training
UNION ALL
SELECT 'num_60_89_days_past_due_not_worse', SUM(num_60_89_days_past_due_not_worse IS NULL),
       ROUND(AVG(num_60_89_days_past_due_not_worse IS NULL) * 100, 2) FROM stg_cs_training
UNION ALL
SELECT 'num_dependents', SUM(num_dependents IS NULL), ROUND(AVG(num_dependents IS NULL) * 100, 2) FROM stg_cs_training;

-- 3. Quantiles (P50, P95, P99, Max), mean, and right-skew diagnostics on continuous features
WITH ranked AS (
  SELECT
    revolving_util_of_unsecured_lines AS util,
    debt_ratio,
    monthly_income,
    age,
    PERCENT_RANK() OVER (ORDER BY revolving_util_of_unsecured_lines) AS pr_util,
    PERCENT_RANK() OVER (ORDER BY debt_ratio) AS pr_debt,
    PERCENT_RANK() OVER (ORDER BY monthly_income) AS pr_inc,
    PERCENT_RANK() OVER (ORDER BY age) AS pr_age
  FROM stg_cs_training
)
SELECT
  'revolving_util' AS metric,
  COUNT(util) AS non_null_n,
  ROUND(AVG(util), 4) AS mean_val,
  ROUND(MAX(CASE WHEN pr_util >= 0.50 THEN util END), 4) AS p50_approx,
  ROUND(MAX(CASE WHEN pr_util >= 0.95 THEN util END), 4) AS p95_approx,
  ROUND(MAX(CASE WHEN pr_util >= 0.99 THEN util END), 4) AS p99_approx,
  ROUND(MAX(util), 4) AS max_val,
  ROUND(AVG(util) / NULLIF(MAX(CASE WHEN pr_util >= 0.50 THEN util END), 0), 2) AS mean_to_median_ratio
FROM ranked
UNION ALL
SELECT
  'debt_ratio',
  COUNT(debt_ratio),
  ROUND(AVG(debt_ratio), 4),
  ROUND(MAX(CASE WHEN pr_debt >= 0.50 THEN debt_ratio END), 4),
  ROUND(MAX(CASE WHEN pr_debt >= 0.95 THEN debt_ratio END), 4),
  ROUND(MAX(CASE WHEN pr_debt >= 0.99 THEN debt_ratio END), 4),
  ROUND(MAX(debt_ratio), 4),
  ROUND(AVG(debt_ratio) / NULLIF(MAX(CASE WHEN pr_debt >= 0.50 THEN debt_ratio END), 0), 2)
FROM ranked
UNION ALL
SELECT
  'monthly_income',
  COUNT(monthly_income),
  ROUND(AVG(monthly_income), 2),
  ROUND(MAX(CASE WHEN pr_inc >= 0.50 THEN monthly_income END), 2),
  ROUND(MAX(CASE WHEN pr_inc >= 0.95 THEN monthly_income END), 2),
  ROUND(MAX(CASE WHEN pr_inc >= 0.99 THEN monthly_income END), 2),
  ROUND(MAX(monthly_income), 2),
  ROUND(AVG(monthly_income) / NULLIF(MAX(CASE WHEN pr_inc >= 0.50 THEN monthly_income END), 0), 2)
FROM ranked
UNION ALL
SELECT
  'age',
  COUNT(age),
  ROUND(AVG(age), 2),
  ROUND(MAX(CASE WHEN pr_age >= 0.50 THEN age END), 2),
  ROUND(MAX(CASE WHEN pr_age >= 0.95 THEN age END), 2),
  ROUND(MAX(CASE WHEN pr_age >= 0.99 THEN age END), 2),
  ROUND(MAX(age), 2),
  ROUND(AVG(age) / NULLIF(MAX(CASE WHEN pr_age >= 0.50 THEN age END), 0), 2)
FROM ranked;

-- 4. Known credit-risk domain anomalies & extreme delinquency codes (e.g., 96 / 98)
SELECT
  SUM(age < 18 OR age > 100 OR age IS NULL) AS age_anomalies,
  SUM(revolving_util_of_unsecured_lines > 1.0) AS util_gt_100pct,
  SUM(num_30_59_days_past_due_not_worse IN (96, 98)) AS past_due_30_59_code_96_98,
  SUM(num_60_89_days_past_due_not_worse IN (96, 98)) AS past_due_60_89_code_96_98,
  SUM(num_90_days_late IN (96, 98)) AS late_90_code_96_98
FROM stg_cs_training;

-- 5. Age band distribution and default rate
SELECT
  CASE
    WHEN age IS NULL THEN 'Missing'
    WHEN age < 25 THEN '<25'
    WHEN age BETWEEN 25 AND 34 THEN '25-34'
    WHEN age BETWEEN 35 AND 44 THEN '35-44'
    WHEN age BETWEEN 45 AND 54 THEN '45-54'
    WHEN age BETWEEN 55 AND 64 THEN '55-64'
    ELSE '65+'
  END AS age_band,
  COUNT(*) AS borrower_count,
  ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS share_pct,
  SUM(serious_dlq_in_2yrs) AS bad_count,
  ROUND(AVG(serious_dlq_in_2yrs) * 100, 2) AS default_rate_pct
FROM stg_cs_training
GROUP BY age_band
ORDER BY FIELD(age_band, '<25', '25-34', '35-44', '45-54', '55-64', '65+', 'Missing');

-- 6. Monthly income band distribution (including explicit Missing bucket)
SELECT
  CASE
    WHEN monthly_income IS NULL THEN 'Missing'
    WHEN monthly_income = 0 THEN '0'
    WHEN monthly_income < 3000 THEN '<3k'
    WHEN monthly_income < 6000 THEN '3k-6k'
    WHEN monthly_income < 10000 THEN '6k-10k'
    WHEN monthly_income < 20000 THEN '10k-20k'
    ELSE '20k+'
  END AS income_band,
  COUNT(*) AS borrower_count,
  ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS share_pct,
  SUM(serious_dlq_in_2yrs) AS bad_count,
  ROUND(AVG(serious_dlq_in_2yrs) * 100, 2) AS default_rate_pct
FROM stg_cs_training
GROUP BY income_band
ORDER BY FIELD(income_band, 'Missing', '0', '<3k', '3k-6k', '6k-10k', '10k-20k', '20k+');