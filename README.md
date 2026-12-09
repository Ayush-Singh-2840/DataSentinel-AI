# DataSentinel AI

> **PromptWars x Rungta University — Challenge 2: Intelligence & Prediction — Make Data Think.**

**DataSentinel AI** is a production-ready predictive intelligence web application that transforms raw time-series CSV datasets into statistical diagnostics, Isolation Forest anomaly alerts, chronologically validated forecasts with baseline comparisons, and actionable Google Gemini recommendations.

---

## Core Capabilities & Problem Alignment

| Feature | How It Solves the Challenge |
| --- | --- |
| **Strict CSV Validation & Hygiene** | Enforces UTF-8, size/dimension bounds, and detects missing values, invalid timestamps, and duplicate rows before modeling. |
| **Vectorized Statistical Analysis** | Computes cadence, dispersion (IQR, CV%, skewness, kurtosis), trend momentum, and lag-1 / lag-7 autocorrelation via Pandas & NumPy. |
| **Isolation Forest Anomaly Detection** | Engineers rolling median residuals, local z-scores, and 1st/2nd differences to flag multivariate anomalies ranked by severity (`Critical`, `High`, `Medium`). |
| **Chronological Forecasting & Baselines** | Evaluates a causal Ridge autoregressive + cyclical harmonic pipeline on a strict chronological holdout window against **Naive Persistence** and **7-Step Moving Average** baselines using actual **MAE, RMSE, and MAPE**. |
| **Google Gemini Decision Intelligence** | Sends only compact, sanitized summary statistics to `google-genai` (`gemini-3.5-flash-lite`) with prompt-injection boundaries and timeouts—falling back gracefully to a deterministic rule-based engine when unavailable. |
| **Downloadable Reports & Accessibility** | Exports sanitized Markdown, JSON, and formula-safe CSV reports; implements WCAG 2.2 AA semantics, keyboard navigation, high-contrast dark navy UI, and tabular alternatives for all charts. |

---

## Project Structure

```text
DataSentinel-AI/
├── app.py                     # Flask application factory, routes, security headers
├── services/
│   ├── config.py              # Environment configuration loader
│   ├── rate_limiter.py        # Sliding-window per-IP rate limiter
│   ├── validator.py           # In-memory CSV validation & identifier sanitization
│   ├── analyzer.py            # Missing/duplicate detection & vectorized stats
│   ├── anomaly.py             # Isolation Forest anomaly detection
│   ├── forecaster.py          # Chronological validation, baselines & forecasts
│   ├── gemini_service.py      # google-genai integration & deterministic fallback
│   └── report_service.py      # Markdown, JSON & formula-safe CSV exports
├── templates/index.html       # Semantic WCAG 2.2 AA dashboard
├── static/                    # High-contrast dark navy CSS, Chart.js & XSS-safe JS
├── data/demo_telemetry.csv    # 182-row synthetic telemetry demo dataset
├── tests/                     # Pytest unit & integration suite
├── .github/workflows/ci.yml   # GitHub Actions CI pipeline
├── Dockerfile                 # Cloud Run production container
├── .dockerignore
├── .env.example
├── requirements.txt
└── SECURITY.md
```

---

## Local Setup & Execution

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables (optional for fallback mode; required for live Gemini)
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=...

# 4. Run locally
python app.py
# Or production WSGI server:
gunicorn --bind 0.0.0.0:8080 --workers 2 --threads 4 app:app
```

Open `http://localhost:8080` in your browser and click **Run Demo Analysis** for an instant walkthrough.

---

## Testing & Coverage

```bash
pytest --cov=services --cov=app --cov-report=term-missing
```

All Gemini API calls are mocked in unit/integration tests, while `test_app.py` verifies the full `/api/demo`, `/api/analyze`, `/api/export`, `/health`, rate limiting, and security headers.

---

## Google Cloud Run Deployment

```bash
gcloud run deploy datasentinel-ai \
  --source . \
  --platform managed \
  --region asia-south1 \
  --allow-unauthenticated \
  --set-env-vars "FLASK_DEBUG=false,GEMINI_MODEL=gemini-3.5-flash-lite" \
  --set-secrets "GEMINI_API_KEY=GEMINI_API_KEY:latest"
```

---

## Prediction Limitations

- **Univariate Scope**: Forecasts rely solely on historical target values and calendar harmonics; unmodeled external events (outages, marketing launches, policy shifts) cannot be anticipated.
- **Error Compounding**: Multi-step recursive forecasts feed prior predictions into subsequent lags, widening estimated uncertainty bounds over longer horizons.
- **Sample Size Sensitivity**: Short series limit multi-season generalization in chronological validation.
- **Contamination Assumptions**: Isolation Forest assumes anomalies form a small minority (<10%) of observations.

## Quality Assurance and Evaluation

### Code Quality and Security

- Ruff: All checks passed.
- Bandit: No security issues detected.
- pip-audit: No known dependency vulnerabilities detected.
- Pytest: 47 tests passed.
- Code coverage: 90%.

### Backend Performance Benchmark

| Dataset Size | Processing Time | Peak RSS |
|---|---:|---:|
| 100 rows | 0.0646 s | 173.62 MB |
| 1,000 rows | 0.0773 s | 175.92 MB |
| 10,000 rows | 0.1826 s | 178.69 MB |
| 50,000 rows | 0.6217 s | 216.84 MB |

Benchmark performed locally on Apple MacBook Air M5 using synthetic time-series data. Includes validation, statistical analysis, anomaly detection and forecasting. Excludes Gemini API, network and browser latency. Peak RSS is cumulative process memory.

### Google Lighthouse Audit

| Category | Score |
|---|---:|
| Performance | 95/100 |
| Accessibility | 100/100 |
| Best Practices | 100/100 |
| SEO | 100/100 |

- Average Lighthouse score: 98.75/100.
- Largest Contentful Paint: 2.4 seconds.
- Total Blocking Time: 0 milliseconds.
- Cumulative Layout Shift: 0.
- Tested using Lighthouse 13.7.0 with mobile emulation and Slow 4G throttling.
- Audit date: December 9, 2026.

[View Lighthouse Audit Report](docs/lighthouse-report.html)

These results represent local automated testing, not official hackathon scores or guarantees of complete security and accessibility.

## Production Validation and Regression Testing

- Successfully deployed on Vercel.
- Live Gemini AI integration verified.
- Custom CSV upload and analysis verified.
- Markdown, JSON and CSV report exports verified.
- Minimum row, timestamp and numeric column validation verified.
- Final automated test suite: 47 tests passed.
- Overall statement coverage: 90%.
- Anomaly detection module coverage: 100%.
- Ruff: All checks passed.
- Bandit: No issues detected.
- pip-audit: No known vulnerabilities found.

### Anomaly Detection Improvement

Tested on a synthetic dataset containing 120 observations
and three intentionally injected anomalies.

| Metric | Before | After |
|---|---:|---:|
| True positives | 3 | 3 |
| False positives | 3 | 0 |
| Precision | 50% | 100% |
| Recall | 100% | 100% |
| F1 score | 66.67% | 100% |

These metrics apply to this specific synthetic dataset
and do not guarantee equivalent results on unseen data.

### Live Application

https://data-sentinel-ai-pied.vercel.app


### Gemini API Resilience

- Bounded automatic retries with exponential backoff and jitter.
- Handles HTTP 429, 500, 502, 503 and 504.
- Maximum three attempts per model request.
- Deterministic fallback preserves analysis availability.
- Dedicated regression tests for retry configuration and 503 fallback.

- Explicit critical anomaly counts improve Gemini factual grounding.

## Final Engineering Validation

| Quality Parameter | Verified Result |
|---|---|
| Automated Tests | 47 passed |
| Statement Coverage | 91% |
| Ruff Linting | All checks passed |
| Bandit Security Scan | Zero findings |
| Python Dependency Audit | No known vulnerabilities |
| Lines Scanned by Bandit | 1,715 |

### Reliability and Security Improvements

- Gemini transient-error retries and deterministic fallback.
- Explicit distinction between total and critical anomalies.
- Deterministic risk classification cannot be downgraded by Gemini.
- Causal forward-fill preprocessing prevents future-value imputation leakage.
- Forecast metrics exclude imputed holdout observations.
- Constant and zero-value time series supported.
- Duplicate CSV headers and infinite metric values rejected.
- CSV formula-injection protection across dynamic export fields.
- Malformed API inputs return controlled HTTP 400 responses.
- Strict JSON export rejects non-finite numeric values.

### Known Limitations

- Rate limiting is process-local, not distributed.
- Comprehensive concurrent load testing remains outstanding.
- Nested export schema validation is partial.
- Prediction intervals are heuristic, not calibrated guarantees.
- Forecast accuracy depends on dataset characteristics.
- Automated security scans do not guarantee absence of vulnerabilities.
- Previously recorded Lighthouse scores apply to the audited deployment.
- 79 executable statements remain uncovered by automated tests.

## Second Iteration: Performance and Code Quality Optimization

The second engineering iteration improves maintainability,
computational efficiency, and external API resource management.

### Verified Performance Benchmarks

Benchmarks compare the original submitted implementation
against the optimized implementation using identical synthetic
datasets and median execution times across five local runs.

| Operation | Rows | Original | Optimized | Runtime Reduction |
|---|---:|---:|---:|---:|
| Forecasting | 10,000 | 16.154 ms | 9.960 ms | 38.34% |
| Forecasting | 50,000 | 45.965 ms | 39.603 ms | 13.84% |
| Anomaly detection | 10,000 | 150.053 ms | 120.286 ms | 19.84% |
| Anomaly detection | 50,000 | 478.486 ms | 348.969 ms | 27.07% |

### Engineering Improvements

- Modular CSV validation with dedicated validation helpers.
- Validator orchestration complexity reduced from 33 to 2.
- Analyzer orchestration complexity reduced from 26 to 1.
- Average measured cyclomatic complexity reduced from 6.35 to 5.60.
- Combined fitted StandardScaler and Ridge coefficients into
  an equivalent affine prediction transformation.
- Removed redundant Isolation Forest scoring operations.
- Preserved identical complete forecasting and anomaly outputs
  on both benchmark datasets.
- Detected all 20 injected spikes across both synthetic datasets.
- Added guaranteed Gemini client cleanup on success and failure.
- Added four regression tests covering Gemini resource management.

### Latest Quality Verification

| Quality Metric | Result |
|---|---|
| Automated tests | 51 passed |
| Statement coverage | 91% |
| Anomaly detection coverage | 100% |
| Forecasting coverage | 97% |
| Gemini service coverage | 93% |
| Ruff lint checks | Passed |
| Bandit security findings | 0 |
| Security-scanned lines | 1,768 |
| Known dependency vulnerabilities | 0 |
| Maintainability grades | A across scanned modules |

### Benchmark Scope and Limitations

These are local component benchmarks, not production API
latency measurements. Gemini network latency is excluded.
Output equivalence was verified on the benchmark datasets,
not every possible input.

The 10,000-row anomaly benchmark flagged 233 observations,
including all 10 injected spikes. The 50,000-row benchmark
flagged exactly the 10 injected spikes. Detection precision
therefore remains dataset-dependent.

Function decomposition improves separation of responsibilities,
although numerical maintainability indices decreased slightly
in the validator and analyzer modules.

Security scans do not guarantee the absence of vulnerabilities.

Forecast uncertainty bounds are heuristic residual-based estimates, not statistically calibrated 95% prediction intervals.

## Final Engineering Audit — Second Submission

| Quality Metric | Verified Result |
|---|---|
| Automated Tests | 81 passed |
| Python Statement Coverage | 96% |
| Covered Statements | 853 / 891 |
| Ruff Lint | All checks passed |
| Bandit Security Scan | Zero findings |
| Python Lines Scanned | 1,772 |
| Dependency Vulnerabilities | None known |
| JavaScript Syntax | Passed |
| Average Cyclomatic Complexity | B (5.60) |
| Configuration Coverage | 100% |
| Rate Limiter Coverage | 100% |
| Validator Coverage | 97% |
| Analyzer Coverage | 97% |
| Anomaly Detection Coverage | 100% |

### Additional Engineering Improvements

- Accessible historical data pagination with 100 rows per page.
- Chart downsampling preserves detected anomalies and bucket extrema.
- Full historical observations remain available through pagination.
- Thread-safe rate limiter tested with 100 concurrent requests.
- Expanded malformed CSV and dataset boundary validation.
- Additional timestamp cadence and statistical edge-case tests.
- Accurate separation of imputed and removed leading observations.
- Transparent labeling of heuristic forecast uncertainty bounds.

### Verification Limitations

- Security scans do not guarantee the absence of vulnerabilities.
- Rate limiting is process-local, not distributed across server instances.
- Forecast uncertainty bounds are not statistically calibrated intervals.
- Frontend rendering latency improvements have not been benchmarked.
- Model accuracy depends on dataset characteristics.
- Python statement coverage does not measure frontend test coverage.

## Final Engineering Audit — Second Submission

| Quality Metric | Verified Result |
|---|---|
| Automated Tests | 81 passed |
| Python Statement Coverage | 96% |
| Covered Statements | 853 / 891 |
| Ruff Lint | All checks passed |
| Bandit Security Scan | Zero findings |
| Python Lines Scanned | 1,772 |
| Dependency Vulnerabilities | None known |
| JavaScript Syntax | Passed |
| Average Cyclomatic Complexity | B (5.60) |
| Configuration Coverage | 100% |
| Rate Limiter Coverage | 100% |
| Validator Coverage | 97% |
| Analyzer Coverage | 97% |
| Anomaly Detection Coverage | 100% |

### Additional Engineering Improvements

- Accessible historical data pagination with 100 rows per page.
- Chart downsampling preserves detected anomalies and bucket extrema.
- Full historical observations remain available through pagination.
- Thread-safe rate limiter tested with 100 concurrent requests.
- Expanded malformed CSV and dataset boundary validation.
- Additional timestamp cadence and statistical edge-case tests.
- Accurate separation of imputed and removed leading observations.
- Transparent labeling of heuristic forecast uncertainty bounds.

### Verification Limitations

- Security scans do not guarantee the absence of vulnerabilities.
- Rate limiting is process-local, not distributed across server instances.
- Forecast uncertainty bounds are not statistically calibrated intervals.
- Frontend rendering latency improvements have not been benchmarked.
- Model accuracy depends on dataset characteristics.
- Python statement coverage does not measure frontend test coverage.

### Final Production Lighthouse Audit

- Performance: 100/100
- Accessibility: 100/100
- Best Practices: 100/100
- SEO: 100/100
- Agentic Browsing: 2/2
- First Contentful Paint: 0.5 seconds
- Largest Contentful Paint: 0.5 seconds
- Total Blocking Time: 0 ms
- Cumulative Layout Shift: 0
- Speed Index: 0.8 seconds

Measured using Lighthouse desktop audit on the deployed
production homepage. Results may vary between runs.
