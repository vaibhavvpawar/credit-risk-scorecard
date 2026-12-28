# Model Card: Credit Risk Scorecard & Guarded Memo (`v1.0`)

Governance format: SR 26-2-style model risk documentation covering conceptual soundness, data lineage, validation, fairness, AI guardrails, residual risks, and monitoring.

## 1. Model Identity & Governance Metadata

| Field                   | Detail                                                                                                                                                                                                             |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Model / System Name** | `credit-risk-scorecard` (release `v1.0`)                                                                                                                                                                           |
| **Model Components**    | (1) Calibrated WoE Logistic Regression baseline, (2) Calibrated XGBoost challenger, (3) TreeSHAP explainer, (4) Guarded LLM underwriting memo writer                                                               |
| **Primary Target**      | `serious_dlq_in_2yrs` (`SeriousDlqin2yrs`: 1 = severe delinquency within 2 years, 0 = otherwise)                                                                                                                   |
| **Source Artifacts**    | `src/scorecard_baseline.py`, `src/challenger_xgb.py`, `src/explain_shap.py`, `src/fairness_slice.py`, `src/memo_guard.py`, `src/observability.py`                                                                  |
| **Runtime Stack**       | Python with `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `xgboost 3.5.0`, `shap 0.54.1`, `matplotlib 3.11.2`, `mysql-connector-python 26.10.0`, `pydantic` v2, `tiktoken`, `pytest 9.2.0` |
| **Status / Scope**      | Portfolio / prototype release; not approved for live regulated credit underwriting without independent model validation and legal review                                                                           |

## 2. Intended Use & Out-of-Scope Uses

- **Intended use:** Calibrated binary probability-of-default (PD) estimation for retail credit risk benchmarking, borrower-level risk driver attribution (top-3 SHAP factors), subgroup parity diagnostics, and structured underwriting memo drafting.
- **Role boundary:** Calibrated ML models own every numeric score and threshold decision (`approve` / `decline`). The LLM acts solely as a technical writer converting verified JSON payloads into prose.
- **Out-of-scope uses:** Automated adverse-action notices without compliance review, standalone LLM credit scoring, deployment outside the source distribution (`cs-training.csv`), or using unlabeled `cs-test.csv` for performance/fairness claims.

## 3. Conceptual Soundness & Key Design Decisions

- **Interpretable baseline vs. nonlinear challenger:** WoE-encoded `LogisticRegression` serves as the monotonic, regulatory-friendly benchmark. `XGBClassifier` (`objective="binary:logistic"`, `eval_metric="logloss"`, `tree_method="hist"`) serves as the challenger to test whether nonlinear interactions improve ranking or calibration.
- **Held-out probability calibration:** Both models wrap a frozen base estimator in `CalibratedClassifierCV(estimator=FrozenEstimator(...), method="sigmoid" | "isotonic")` fit strictly on a separate calibration split. This avoids memorizing in-sample probabilities and improves expected-loss reliability (`PD x LGD x EAD`).
- **Explainability space:** `shap.TreeExplainer` runs on `raw_model` in log-odds space (`feature_perturbation="tree_path_dependent"`, `model_output="raw"`). Local outputs pair calibrated PD with top-3 drivers (`feature`, `value`, `shap_impact`, `direction`), encoding `NaN` values as JSON `null`.
- **Selective abstention:** Borderline probabilities within `decision_threshold +/- borderline_half_width` route to `manual_review` before invoking the LLM.

## 4. Data, Preprocessing & Leakage Controls

- **Dataset:** Kaggle _Give Me Some Credit_ `cs-training.csv` (`150,000` rows used, `0` age rows dropped, `6.68%` historical default rate — `10,026` bad / `139,974` good). Unlabeled `cs-test.csv` is excluded from supervised evaluation, calibration, and FPR auditing because `SeriousDlqin2yrs` contains `NA` values; it is reserved for schema stress-testing and covariate/score drift (PSI) checks.
- **Ingestion & validation:** Parameterized MySQL 8 staging load (`sql/00_schema_staging.sql`, `src/ingest_mysql.py`), SQL EDA profiling (`sql/01_eda_profile.sql`), and fail-fast schema, bounds, `NaN`/`Inf`, and SQL-safety validation (`src/validation.py`).
- **Missingness & sentinel handling:**
  - `monthly_income` missing values are retained rather than dropped to reduce selection bias.
  - Past-due sentinel codes (`96`, `98`) appear in `269` rows in each of `num_30_59_days_past_due_not_worse`, `num_60_89_days_past_due_not_worse`, and `num_90_days_late`; they are isolated from numeric bin fitting and masked to `NaN` in `prepare_xgb_features` so tree splits treat them as missingness rather than extreme counts.
  - Non-sentinel bound violations audited on the raw file: `revolving_util_of_unsecured_lines`: `230`, `age`: `1`, and `0` across all remaining features (`debt_ratio`, `monthly_income`, `num_open_credit_lines_and_loans`, `num_real_estate_loans_or_lines`, `num_dependents`, and the three delinquency counters).
- **Split hygiene:** Stratified Train / Calibration / Test splits (fixed `random_state=42`) and stratified k-fold CV with fold-internal WoE fitting and calibration splits.

## 5. Evaluation & Validation Summary

Measured outputs generated by `src/run_experiments.py` on `data/raw/cs-training.csv` (artifacts saved under `data/processed/experiments/`):

### 5.1 Dataset Audit

| Audit Field                                | Value                                                                                                             |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| **Rows used (raw / dropped age rows)**     | `150000` (`150000` / `0`)                                                                                         |
| **Default rate (bad / good)**              | `6.68%` (`10026` / `139974`)                                                                                      |
| **Sentinel `96`/`98` counts**              | `num_30_59_days_past_due_not_worse`: `269`, `num_60_89_days_past_due_not_worse`: `269`, `num_90_days_late`: `269` |
| **Bound violations (excluding sentinels)** | `revolving_util_of_unsecured_lines`: `230`, `age`: `1`, all other 8 features: `0`                                 |

### 5.2 5-Fold Stratified Cross-Validation Comparison

| model               | n_splits | roc_auc_mean | roc_auc_std | ks_mean | ks_std | brier_mean | brier_std |
| ------------------- | -------- | ------------ | ----------- | ------- | ------ | ---------- | --------- |
| `logistic_baseline` | 5        | 0.8145       | 0.0085      | 0.4966  | 0.0149 | 0.0546     | 0.0005    |
| `xgb_challenger`    | 5        | 0.8658       | 0.0036      | 0.5773  | 0.0073 | 0.0490     | 0.0006    |

Relative to `logistic_baseline`, `xgb_challenger` improves mean CV `ROC-AUC` by `+0.0513`, `KS` by `+0.0807`, and `Brier score` by `-0.0056` (~10.3% lower mean squared probability error), with lower fold-to-fold variance on both ranking metrics.

### 5.3 Holdout Split Metrics (Calibration & Test)

| model               | split       | roc_auc | ks_statistic | brier_score |
| ------------------- | ----------- | ------- | ------------ | ----------- |
| `logistic_baseline` | calibration | 0.8142  | 0.5007       | 0.0551      |
| `logistic_baseline` | test        | 0.8171  | 0.4954       | 0.0544      |
| `xgb_challenger`    | calibration | 0.8627  | 0.5669       | 0.0496      |
| `xgb_challenger`    | test        | 0.8650  | 0.5740       | 0.0492      |

Calibration and test metrics align closely with 5-fold CV averages, indicating minimal overfitting between the held-out calibration and test splits.

### 5.4 Global SHAP Feature Importance (`xgb_challenger`, `n=2000` test sample)

| feature                             | mean_abs_shap | mean_signed_shap |
| ----------------------------------- | ------------- | ---------------- |
| `revolving_util_of_unsecured_lines` | 0.7811        | -0.3581          |
| `num_90_days_late`                  | 0.3386        | -0.1739          |
| `num_30_59_days_past_due_not_worse` | 0.3367        | -0.1067          |
| `age`                               | 0.2242        | -0.0768          |
| `num_60_89_days_past_due_not_worse` | 0.1838        | -0.0620          |
| `num_open_credit_lines_and_loans`   | 0.1614        | -0.0063          |
| `monthly_income`                    | 0.1300        | -0.0368          |
| `debt_ratio`                        | 0.1241        | -0.0062          |
| `num_real_estate_loans_or_lines`    | 0.0812        | -0.0163          |
| `num_dependents`                    | 0.0319        | -0.0064          |

### 5.5 Top-3 Local SHAP Risk Drivers (Sample Test Borrowers)

| source_row_id | predicted_pd | rank | feature                             | value   | shap_impact | direction      |
| ------------- | ------------ | ---- | ----------------------------------- | ------- | ----------- | -------------- |
| 87646         | 0.8827       | 1    | `num_90_days_late`                  | 7.0000  | 1.7100      | increases_risk |
| 87646         | 0.8827       | 2    | `num_60_89_days_past_due_not_worse` | 2.0000  | 0.9765      | increases_risk |
| 87646         | 0.8827       | 3    | `num_real_estate_loans_or_lines`    | 6.0000  | 0.7251      | increases_risk |
| 36828         | 0.0218       | 1    | `revolving_util_of_unsecured_lines` | 0.3104  | -0.2873     | decreases_risk |
| 36828         | 0.0218       | 2    | `num_90_days_late`                  | 0.0000  | -0.2779     | decreases_risk |
| 36828         | 0.0218       | 3    | `num_30_59_days_past_due_not_worse` | 0.0000  | -0.2464     | decreases_risk |
| 62326         | 0.0029       | 1    | `revolving_util_of_unsecured_lines` | 0.0003  | -1.1324     | decreases_risk |
| 62326         | 0.0029       | 2    | `age`                               | 77.0000 | -0.5004     | decreases_risk |
| 62326         | 0.0029       | 3    | `debt_ratio`                        | 0.0000  | -0.3130     | decreases_risk |
| 91426         | 0.6947       | 1    | `num_90_days_late`                  | 1.0000  | 1.0480      | increases_risk |
| 91426         | 0.6947       | 2    | `num_60_89_days_past_due_not_worse` | 2.0000  | 0.9823      | increases_risk |
| 91426         | 0.6947       | 3    | `revolving_util_of_unsecured_lines` | 1.0033  | 0.9471      | increases_risk |
| 9686          | 0.6360       | 1    | `num_90_days_late`                  | N/A     | 1.3798      | increases_risk |
| 9686          | 0.6360       | 2    | `num_60_89_days_past_due_not_worse` | N/A     | 0.8667      | increases_risk |
| 9686          | 0.6360       | 3    | `num_30_59_days_past_due_not_worse` | N/A     | 0.5355      | increases_risk |

Row `9686` illustrates sentinel-masked delinquency counters (`96`/`98` converted to `NaN` / `N/A`) contributing positively to risk log-odds (`+1.3798`, `+0.8667`, `+0.5355`), confirming XGBoost learns an informative missingness branch rather than ignoring masked error codes.

### 5.6 Artifact Provenance

| Evaluation Artifact      | Source File                                                                            | Metrics Captured                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| **5-Fold Stratified CV** | `data/processed/experiments/cv_comparison.json`                                        | Mean and std of `ROC-AUC`, `KS statistic`, and `Brier score` for `logistic_baseline` vs. `xgb_challenger`           |
| **Holdout Metrics**      | `data/processed/experiments/baseline_holdout_metrics.json`, `xgb_holdout_metrics.json` | Calibration and test `ROC-AUC`, `KS statistic`, and `Brier score`                                                   |
| **Global SHAP Ranking**  | `data/processed/experiments/shap_global_importance.csv`, `shap_global_summary.png`     | Portfolio `mean(\|SHAP\|)`, `mean_signed_shap`, and beeswarm distribution                                           |
| **Local SHAP Drivers**   | `data/processed/experiments/shap_top3_sample_drivers.json`                             | Strict JSON top-3 drivers for diverse test borrowers (high, median, low risk, missing income, sentinel delinquency) |
| **Raw Data Audit**       | `data/processed/experiments/data_audit.json`                                           | Row counts, default rate, null counts, `96`/`98` sentinel counts, and bound violations                              |

Why raw accuracy is excluded: on a `6.68%` default rate (`10,026` / `150,000`), a trivial all-non-default classifier scores `93.32%` accuracy while missing defaults. Evaluation pairs ranking (`ROC-AUC`, `KS`) with probability calibration (`Brier score`).

## 6. Subgroup Fairness & Parity Diagnostics

- **Slices audited (`src/fairness_slice.py`):** `age_band` (`<25`, `25-34`, `35-44`, `45-54`, `55-64`, `65+`, `Missing`) and `income_band` (`Missing`, `0`, `<3k`, `3k-6k`, `6k-10k`, `10k-20k`, `20k+`), aligned with `sql/01_eda_profile.sql`. No `Missing` age rows appeared in the `30,000`-row test split.
- **Operating threshold:** `0.0561` (KS-optimal threshold derived strictly on the calibration split, rather than `0.50`, so FPR comparisons reflect active underwriting rejection volume).
- **Uncertainty & power controls:** Wilson score intervals for binomial metrics (FPR, approval rate) and deterministic bootstrap percentile intervals for ROC-AUC (`n_bootstrap=300`, `random_state=42`). Slices below `min_slice_size=30` (or fewer than 10 goods / 5 bads) emit `low_sample_warning=True` to discourage threshold adjustments on sparse data.
- **Overall holdout metrics (at threshold `0.0561`):** `ROC-AUC`: `0.8650` | `FPR`: `0.2463` | `Approval rate`: `0.7161`
- **Reference bands:** `{"age_band": "45-54", "income_band": "3k-6k"}`
- **Max FPR gap:** `{"age_band": 0.4507, "income_band": 0.237}`
- **Min approval ratio vs. reference:** `{"age_band": 0.6595, "income_band": 0.9141}`
- **Recorded outputs:** `data/processed/experiments/fairness_slice_table.csv` and `fairness_slice_report.json`.

### 6.1 Measured Subgroup Fairness Table (`xgb_challenger`, test split `n=30,000`)

| attribute     | band      | n_total | n_bads | low_sample_warning | approval_rate | fpr    | fpr_ci_low | fpr_ci_high | roc_auc | fpr_diff_vs_ref | approval_ratio_vs_ref |
| ------------- | --------- | ------- | ------ | ------------------ | ------------- | ------ | ---------- | ----------- | ------- | --------------- | --------------------- |
| `age_band`    | `<25`     | 402     | 47     | False              | 0.4403        | 0.5127 | 0.4608     | 0.5643      | 0.8244  | 0.2213          | 0.6595                |
| `age_band`    | `25-34`   | 3414    | 390    | False              | 0.5023        | 0.4441 | 0.4265     | 0.4619      | 0.8472  | 0.1527          | 0.7525                |
| `age_band`    | `35-44`   | 5755    | 515    | False              | 0.5793        | 0.3788 | 0.3658     | 0.3920      | 0.8355  | 0.0874          | 0.8678                |
| `age_band`    | `45-54`   | 7169    | 549    | False              | 0.6676        | 0.2914 | 0.2806     | 0.3025      | 0.8514  | 0.0000          | 1.0000                |
| `age_band`    | `55-64`   | 6989    | 348    | False              | 0.8097        | 0.1622 | 0.1535     | 0.1712      | 0.8581  | -0.1292         | 1.2129                |
| `age_band`    | `65+`     | 6271    | 156    | False              | 0.9266        | 0.0620 | 0.0562     | 0.0683      | 0.8749  | -0.2294         | 1.3880                |
| `income_band` | `Missing` | 5933    | 351    | False              | 0.7819        | 0.1784 | 0.1686     | 0.1887      | 0.9094  | -0.1210         | 1.1841                |
| `income_band` | `0`       | 332     | 19     | False              | 0.8584        | 0.1086 | 0.0788     | 0.1480      | 0.8339  | -0.1908         | 1.3001                |
| `income_band` | `<3k`     | 4420    | 418    | False              | 0.6036        | 0.3456 | 0.3310     | 0.3605      | 0.8603  | 0.0462          | 0.9141                |
| `income_band` | `3k-6k`   | 8702    | 676    | False              | 0.6603        | 0.2994 | 0.2895     | 0.3095      | 0.8473  | 0.0000          | 1.0000                |
| `income_band` | `6k-10k`  | 6622    | 375    | False              | 0.7443        | 0.2265 | 0.2163     | 0.2371      | 0.8444  | -0.0729         | 1.1273                |
| `income_band` | `10k-20k` | 3529    | 147    | False              | 0.8101        | 0.1694 | 0.1572     | 0.1824      | 0.8419  | -0.1300         | 1.2269                |
| `income_band` | `20k+`    | 462     | 19     | False              | 0.7706        | 0.2054 | 0.1704     | 0.2455      | 0.8442  | -0.0940         | 1.1670                |

### 6.2 Key Fairness Observations

- **Age parity gap:** Every populated band cleared `low_sample_warning=False`. Relative to the `45-54` reference band (`approval_rate=0.6676`, `fpr=0.2914`), `<25` (`approval_ratio_vs_ref=0.6595`, `fpr=0.5127` [95% CI `0.4608–0.5643`]) and `25-34` (`approval_ratio_vs_ref=0.7525`, `fpr=0.4441` [95% CI `0.4265–0.4619`]) fall below the `0.80` disparate-impact approval ratio, producing a `0.4507` max FPR gap across age bands (`<25`: `0.5127` vs. `65+`: `0.0620`).
- **Income parity profile:** All income bands exceed the `0.80` approval ratio relative to `3k-6k` (minimum is `<3k` at `0.9141`), though the FPR gap across income bands reaches `0.237` (`<3k`: `0.3456` vs. `0`: `0.1086`).
- **Missing & zero-income behavior:** `Missing` income exhibits the strongest discrimination (`ROC-AUC=0.9094`) and lower FPR (`0.1784`) than `3k-6k` (`0.2994`), while `0` income (`n=332`, `19` bads) shows the highest approval rate (`0.8584`) and lowest FPR (`0.1086`). These patterns likely reflect latent data-reporting differences and warrant stability monitoring before operational use.
- **Boundary-age handling:** The single raw `age` bound violation (`age == 0`) is excluded from `Missing` because `assign_age_band` maps numeric values `<25` to `<25`; re-running with `--filter-valid-age` isolates whether removing that record shifts `<25` statistics.

## 7. Guarded LLM Memo, Security & Observability Controls

- **Pre-call defenses (`src/memo_guard.py`):**
  - Regex PII redaction (`labeled_name`, `email`, `card_number`, `ssn`, `account_id`, `phone`) before prompt assembly, preserving numeric risk indicators.
  - Prompt-injection pattern detection (`override_previous_instructions`, `disregard_system_rules`, `bypass_risk_controls`, `force_approval_outcome`, `exfiltrate_prompt`, `delimiter_spoofing`) short-circuiting to `manual_review`.
  - Delimited untrusted text (`<untrusted_applicant_notes>`) separated from trusted JSON metrics.
- **Schema & grounding defenses:** Strict Pydantic v2 `CreditMemoDraft` (`extra="forbid"`, `frozen=True`), sanitized retry feedback (`include_input=False`), deterministic verification of `reported_pd`, `recommendation`, exact top-3 SHAP keys/values/impacts/directions, and post-generation PII scanning on `summary`.
- **PII-free telemetry (`src/observability.py`):** Thread-safe JSONL emitter recording `trace_id`, `tenant_id`, salted HMAC `applicant_id_hash`, `model`, `prompt_version`, `temperature`, `latency_ms`, `llm_call_count`, `retry_count`, `tiktoken` prompt/completion/total tokens, `est_cost_usd`, `abstained`, `abstention_reason`, `guardrail_triggered`, `grounding_verified`, and `redacted_categories`—no raw prompts, notes, summaries, or exception strings. Rollups report both `cost_per_1000_apps_usd` and `cost_per_1000_llm_calls_usd`.
- **Golden evaluation fixture (`tests/test_golden_eval.py`):** 20 deterministic cases asserting expected behavior across happy/boundary cases (4), prompt injections (5), abstention/error resilience (5), PII redaction/log audits (2), and SHAP faithfulness rejections (4). In that fixture mix, expected assertions specify 15/20 abstentions, 13/20 guardrail triggers, 5/20 grounded approvals/declines, 12 LLM-invoked requests, 13 total calls, and 1 retry.

## 8. Residual Risks, Limitations & Failure Modes

- **Regex evasion:** Obfuscated PII or novel prompt-injection phrasing (homoglyphs, encoding, indirect phrasing) can evade pattern rules. Mitigation: keep the memo LLM without tool or write access, expand red-team golden cases regularly, and layer provider safety controls.
- **Free-prose nuance:** Grounding verification enforces structured fields (`reported_pd`, `recommendation`, `cited_drivers`), while subtle qualitative phrasing inside `summary` still benefits from periodic human QA and live-model eval sweeps.
- **Collinearity in TreeSHAP:** Correlated delinquency or debt features share Shapley credit; individual feature rankings should be reviewed alongside correlation/VIF diagnostics rather than read in isolation.
- **Proxy bias & observed age disparity:** Even without race or gender columns, `age` (rank #4 globally, `mean(|SHAP|)=0.2242`) and `monthly_income` correlate with credit risk; measured slices at threshold `0.0561` show a `0.4507` age FPR gap and `<25` / `25-34` approval ratios below `0.80` (`0.6595` and `0.7525`). Mitigation: assess fairness-constrained calibration, feature governance (including legal review of age inclusion), and underwriting overrides prior to regulated deployment.
- **Sentinel-masked delinquency interpretation:** Row `9686` shows masked `96`/`98` delinquency codes pushing PD upward to `0.6360` with `value=N/A` in SHAP payloads. Adverse-action templates must translate missing/sentinel inputs cleanly so reviewers do not treat `N/A` as a zero or literal count.
- **Dataset vintage & scope:** `cs-training.csv` reflects historical anonymized US retail credit records with known anomalies (`age` bound violation: `1`, `revolving_util_of_unsecured_lines` bound violations: `230`, sentinel codes: `269` per delinquency column) and should not be assumed calibrated to current macroeconomic regimes or other geographies.
- **Live billing vs. local token estimates:** `TiktokenCounter` approximates prompt density better than character heuristics, but provider chat-template overhead and reasoning tokens vary; reconcile `est_cost_usd` against provider usage headers in live environments.
- **IEEE-754 boundary precision & log growth:** Exact decimal checks at `decision_threshold +/- borderline_half_width` can differ slightly under binary floating point; JSONL logs require external rotation and TTL policies to uphold data minimization.

## 9. Ongoing Monitoring & Change Control

- **Drift & stability:** Track weekly Population Stability Index (PSI) on features and predicted PD distributions (overall and per subgroup), plus missingness spikes, before 2-year default labels mature.
- **Model/prompt drift:** Correlate evaluation shifts via pinned `model`, `prompt_version`, and `temperature` telemetry fields.
- **Change management:** Develop on short-lived feature branches, run `uv run python -m pytest -q` (including the 20-case golden suite) as a merge gate, merge via `--no-ff` or pull request into `main`, and tag validated releases.
