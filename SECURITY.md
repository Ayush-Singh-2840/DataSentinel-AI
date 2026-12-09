# Security Policy — DataSentinel AI

## Supported Versions
| Version | Supported |
| --- | --- |
| `main` (v1.x) | Yes |

## Implemented Security Controls
1. **Secret Management**:
   - `GEMINI_API_KEY` is loaded exclusively server-side via environment variables / `.env` (`python-dotenv`).
   - `.env` is excluded in `.gitignore` and `.dockerignore`. API keys are never returned to the frontend or logged.
2. **Strict Input & File Validation**:
   - Uploads are restricted to `.csv` files under `MAX_UPLOAD_BYTES` (default 5 MB), valid UTF-8 encoding, and bounded row/column counts (`50,000` rows, `50` columns).
   - Binary null bytes (`\x00`) and malformed CSV payloads are rejected.
   - All CSV parsing occurs in memory (`io.StringIO`) with zero untrusted disk writes, eliminating path traversal risks.
3. **XSS & Formula Injection Protection**:
   - Frontend rendering uses `textContent` and explicit DOM construction (`createElement`), avoiding raw `innerHTML` interpolation.
   - Strict HTTP security headers are applied to every response (`Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`).
   - Exported CSV reports neutralize spreadsheet formula prefixes (`=`, `+`, `-`, `@`, `\t`, `\r`).
4. **Prompt Injection Defense**:
   - Raw CSV text rows are never forwarded to Google Gemini; only compact, numeric/categorical summary statistics are serialized.
   - Dataset and column identifiers are sanitized via a strict character allowlist and isolated inside `<telemetry_summary_json>` tags with explicit system instructions.
5. **Availability & Runtime Hardening**:
   - Thread-safe sliding-window per-IP rate limiting protects `/api/*` endpoints (`429 Too Many Requests` + `Retry-After`).
   - Gemini API calls enforce strict HTTP timeouts and fall back gracefully to a deterministic local engine.
   - Production debug mode is disabled by default (`FLASK_DEBUG=false`), and the Docker container runs as a non-root user.

## Reporting a Vulnerability
Please open a private security advisory or contact the project maintainer directly without disclosing credentials or exploit payloads publicly.
