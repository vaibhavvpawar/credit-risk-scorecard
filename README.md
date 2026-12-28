# Credit Risk Scorecard & Guarded Memo (`v1.0`)

End-to-end credit-risk modeling and explainable memo pipeline built on the Kaggle _Give Me Some Credit_ dataset (`cs-training.csv`, `150,000` rows, `6.68%` default rate). Deterministic calibrated ML models produce default probabilities and SHAP risk drivers; a guardrailed LLM layer drafts structured memos strictly grounded in those verified outputs with PII-free JSONL observability.

## Architecture

GitHub renders the Mermaid diagram below natively.

```mermaid
flowchart TB
    subgraph Data["Data & Validation Layer"]
        CSV["data/raw/cs-training.csv<br/>(150,000 rows, 6.68% default)"] --> ING["src/ingest_mysql.py<br/>(sql/00_schema_staging.sql)"]
        ING --> EDA["sql/01_eda_profile.sql<br/>(EDA & anomaly profile)"]
        CSV --> VAL["src/validation.py<br/>(schema, bounds, NaN/Inf, SQL safety)"]
    end

    subgraph Modeling["Scorecard, Explainability & Fairness"]
        VAL --> WOE["src/features_woe.py<br/>(fit-on-train WoE/IV)"]
        WOE --> LR["src/scorecard_baseline.py<br/>(Calibrated Logistic Regression)"]
        VAL --> XGB["src/challenger_xgb.py<br/>(Calibrated XGBoost + Stratified k-Fold CV)"]
        XGB --> SHAP["src/explain_shap.py<br/>(TreeSHAP global + top-3 drivers)"]
        XGB --> FAIR["src/fairness_slice.py<br/>(age/income AUC, FPR, Wilson & bootstrap CIs)"]
        LR --> RUN["src/run_experiments.py<br/>(data/processed/experiments/)"]
        XGB --> RUN
        SHAP --> RUN
        FAIR --> RUN
    end

    subgraph Memo["Guarded LLM Memo & Telemetry"]
        NOTES["Applicant Notes<br/>(untrusted text)"] --> PII["scrub_pii() +<br/>detect_prompt_injection()"]
        SHAP --> GUARD["src/memo_guard.py<br/>(borderline abstention, Pydantic v2,<br/>sanitized retry, SHAP grounding)"]
        PII --> GUARD
        GUARD --> LLM["LLMClient<br/>(prose writer only)"]
        LLM --> GUARD
        GUARD --> OUT["GuardedMemoResult<br/>(approve / decline / manual_review)"]
        GUARD --> OBS["src/observability.py<br/>(tiktoken, cost/1k apps, JSONL logs)"]
    end
```

## Key Capabilities

- **SQL & input governance:** Parameterized MySQL 8 staging ingestion, EDA profiling, strict numeric bounds, and handling of delinquency sentinel codes (`96`, `98` — `269` records per delinquency counter).
- **Calibrated modeling:** Reproducible stratified Train / Calibration / Test splits and 5-fold CV comparing `LogisticRegression` (WoE) against `XGBClassifier` via `ROC-AUC`, `KS statistic`, and `Brier score`, calibrated on held-out folds with `FrozenEstimator`.
- **Explainability & fairness:** Global `mean(|SHAP|)` ranking, headless beeswarm plots, strict JSON top-3 borrower drivers, and subgroup fairness slices across age and income bands with Wilson and bootstrap confidence intervals.
- **Guarded memo generation:** Pre-call PII redaction and prompt-injection screening, borderline-PD human abstention, Pydantic v2 schema validation with sanitized auto-retry, deterministic SHAP-faithfulness verification, and post-generation PII scanning.
- **Cost & latency observability:** PII-free JSONL telemetry recording `trace_id`, salted HMAC `applicant_id_hash`, `model`, `prompt_version`, `latency_ms`, retry-aware `tiktoken` token counts, and projected cost per 1,000 applications.

## Repository Structure

```text
credit-risk-scorecard/
├── sql/
│   ├── 00_schema_staging.sql      # MySQL 8 staging table DDL
│   └── 01_eda_profile.sql         # Null rates, skew, sentinel, and band profiling
├── src/
│   ├── ingest_mysql.py            # Chunked parameterized ingestion
│   ├── validation.py              # Schema, bounds, NaN/Inf, and SQL-safety checks
│   ├── features_woe.py            # Fit-on-train Weight of Evidence / IV encoder
│   ├── scorecard_baseline.py      # Calibrated Logistic Regression baseline
│   ├── challenger_xgb.py          # Calibrated XGBoost challenger & StratifiedKFold CV
│   ├── explain_shap.py            # TreeSHAP global plot & top-3 local drivers
│   ├── fairness_slice.py          # Age/income parity slicing with CIs
│   ├── run_experiments.py         # End-to-end modeling, SHAP & fairness runner
│   ├── memo_guard.py              # PII masking, injection guard, retry & SHAP verifier
│   └── observability.py           # JSONL telemetry, tiktoken metering & cost rollups
├── tests/
│   ├── test_pipeline.py
│   ├── test_scorecard_baseline.py
│   ├── test_challenger_xgb.py
│   ├── test_explain_shap.py
│   ├── test_fairness_slice.py
│   ├── test_memo_guard.py
│   ├── test_observability.py
│   └── test_golden_eval.py        # 20-case golden safety & faithfulness suite
├── MODEL_CARD.md                  # SR 26-2-style model risk card
├── README.md
└── pyproject.toml
```

## Quickstart

### 1. Install Dependencies

Target versions pinned in `pyproject.toml` / `uv.lock` include `numpy 2.5.5`, `pandas 3.1.2`, `scikit-learn 1.10.0`, `scipy 1.18.1`, `xgboost 3.5.0`, `shap 0.54.1`, `matplotlib 3.11.2`, `mysql-connector-python 26.10.0`, `pytest 9.2.0`, `pydantic` (v2), and `tiktoken`.

```bash
uv sync
```

### 2. Place Dataset

Download `cs-training.csv` from the Kaggle _Give Me Some Credit_ dataset and place it at:

```text
data/raw/cs-training.csv
```

_Note:_ `cs-test.csv` is unlabeled (`SeriousDlqin2yrs = NA`) and is not used for local evaluation, calibration, or fairness metrics. Raw audit of `cs-training.csv` confirms `150,000` rows (`10,026` bad / `139,974` good, `6.68%` default rate), `269` sentinel `96`/`98` records per delinquency column, and non-sentinel bound violations in `revolving_util_of_unsecured_lines` (`230`) and `age` (`1`).

### 3. Run the Test & Golden Evaluation Suites

```bash
uv run python -m pytest -q
uv run python -m pytest tests/test_golden_eval.py -v
```

### 4. Run Modeling, SHAP & Fairness Experiments

```bash
uv run python -m src.run_experiments --output-dir data/processed/experiments
# Optional: filter age to [18, 115] and override the fairness reject threshold
uv run python -m src.run_experiments --output-dir data/processed/experiments --filter-valid-age --fairness-threshold 0.20
```

Generated artifacts under `data/processed/experiments/` include `data_audit.json`, `baseline_scorecard.pkl`, `baseline_holdout_metrics.json`, `cv_comparison.json`, `xgb_challenger.pkl`, `xgb_holdout_metrics.json`, `shap_global_importance.csv`, `shap_global_summary.png`, `shap_top3_sample_drivers.json`, `fairness_slice_table.csv`, `fairness_slice_report.json`, and the Markdown summary.

## Evaluation Summary

| Dimension                                  | Artifact / Suite                                        | Measured Result                                                                                                                                                                                       |
| ------------------------------------------ | ------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Logistic vs. XGBoost (5-Fold CV)**       | `data/processed/experiments/cv_comparison.json`         | `xgb_challenger` reaches `0.8658` ROC-AUC (`+0.0513`), `0.5773` KS (`+0.0807`), and `0.0490` Brier (`-0.0056`) vs. `logistic_baseline`                                                                |
| **Holdout Test Performance**               | `data/processed/experiments/xgb_holdout_metrics.json`   | `xgb_challenger` test split (`n=30,000`): `0.8650` ROC-AUC, `0.5740` KS, `0.0492` Brier (`logistic_baseline`: `0.8171` / `0.4954` / `0.0544`)                                                         |
| **Top Global SHAP Drivers**                | `data/processed/experiments/shap_global_importance.csv` | `revolving_util_of_unsecured_lines` (`0.7811`), `num_90_days_late` (`0.3386`), `num_30_59_days_past_due_not_worse` (`0.3367`)                                                                         |
| **Subgroup Fairness (Threshold `0.0561`)** | `data/processed/experiments/fairness_slice_table.csv`   | Overall `0.8650` AUC / `0.2463` FPR / `0.7161` approval; `age_band` max FPR gap `0.4507`, min approval ratio `0.6595` (`<25`); `income_band` max FPR gap `0.237`, min approval ratio `0.9141` (`<3k`) |
| **Guardrail & Faithfulness Eval**          | `tests/test_golden_eval.py`                             | 20 deterministic cases covering happy/edge paths (4), prompt injection (5), abstention/faults (5), PII redaction (2), and SHAP grounding (4)                                                          |
| **Unit Economics & Latency**               | `src/observability.py`                                  | `summarize_telemetry()` reports `cost_per_1000_apps_usd`, `cost_per_1000_llm_calls_usd`, and p50/p95/p99 latency                                                                                      |

### 1. Model Benchmarks (`cs-training.csv`)

**5-Fold Stratified Cross-Validation**

| Model               | Splits | ROC-AUC (mean ± std) | KS Statistic (mean ± std) | Brier Score (mean ± std) |
| ------------------- | ------ | -------------------- | ------------------------- | ------------------------ |
| `logistic_baseline` | 5      | `0.8145 ± 0.0085`    | `0.4966 ± 0.0149`         | `0.0546 ± 0.0005`        |
| `xgb_challenger`    | 5      | `0.8658 ± 0.0036`    | `0.5773 ± 0.0073`         | `0.0490 ± 0.0006`        |

**Holdout Calibration & Test Splits**

| Model               | Split       | ROC-AUC  | KS Statistic | Brier Score |
| ------------------- | ----------- | -------- | ------------ | ----------- |
| `logistic_baseline` | Calibration | `0.8142` | `0.5007`     | `0.0551`    |
| `logistic_baseline` | Test        | `0.8171` | `0.4954`     | `0.0544`    |
| `xgb_challenger`    | Calibration | `0.8627` | `0.5669`     | `0.0496`    |
| `xgb_challenger`    | Test        | `0.8650` | `0.5740`     | `0.0492`    |

### 2. Top-5 Global SHAP Feature Importance (`n=2,000` test sample)

| Rank | Feature                             | Mean `\|SHAP\|` | Mean Signed SHAP |
| ---- | ----------------------------------- | --------------- | ---------------- |
| 1    | `revolving_util_of_unsecured_lines` | `0.7811`        | `-0.3581`        |
| 2    | `num_90_days_late`                  | `0.3386`        | `-0.1739`        |
| 3    | `num_30_59_days_past_due_not_worse` | `0.3367`        | `-0.1067`        |
| 4    | `age`                               | `0.2242`        | `-0.0768`        |
| 5    | `num_60_89_days_past_due_not_worse` | `0.1838`        | `-0.0620`        |

### 3. Subgroup Fairness Snapshot (`xgb_challenger`, test split `n=30,000`, threshold `0.0561`)

- **Operating cutoff:** `0.0561` (KS-optimal on calibration split), yielding overall `0.8650` ROC-AUC, `0.2463` FPR, and `0.7161` approval rate across all 13 populated slices (`low_sample_warning=False` for every band).

| Attribute     | Reference Band                            | Max FPR Gap | Highest vs. Lowest FPR Band                                                             | Min Approval Ratio vs. Ref | Parity Note                                                                                 |
| ------------- | ----------------------------------------- | ----------- | --------------------------------------------------------------------------------------- | -------------------------- | ------------------------------------------------------------------------------------------- |
| `age_band`    | `45-54` (`0.2914` FPR, `0.6676` approval) | `0.4507`    | `<25` (`0.5127` [95% CI `0.4608–0.5643`]) vs. `65+` (`0.0620` [95% CI `0.0562–0.0683`]) | `0.6595` (`<25`)           | `<25` (`0.6595`) and `25-34` (`0.7525`) fall below `0.80` approval ratio                    |
| `income_band` | `3k-6k` (`0.2994` FPR, `0.6603` approval) | `0.237`     | `<3k` (`0.3456` [95% CI `0.3310–0.3605`]) vs. `0` (`0.1086` [95% CI `0.0788–0.1480`])   | `0.9141` (`<3k`)           | All income bands remain above `0.80` approval ratio; `Missing` income achieves `0.9094` AUC |

Full 13-band fairness metrics and sample local SHAP borrower records are documented in [MODEL_CARD.md](MODEL_CARD.md).

## Governance & Documentation

- See [MODEL_CARD.md](MODEL_CARD.md) for intended use, calibration rationale, complete fairness tables, residual risks, limitations, and ongoing monitoring guidelines.
- Branching convention: create a feature branch off `main`, verify with `uv run python -m pytest -q`, merge via `--no-ff` or pull request, and tag validated releases (`v1.0`).
