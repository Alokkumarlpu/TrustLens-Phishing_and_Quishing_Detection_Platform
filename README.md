# TrustLens — Phishing & Quishing Detection Platform

Capstone project. A user submits a **QR code, URL or webpage** and gets a 0–100 risk score, a
verdict (`safe` / `suspicious` / `malicious`), per-layer results and the top reasons.
TrustLens gives a risk estimate, not a legal judgement.

> **Status: Phase 1 in progress.** Layer 2 (URL intelligence) is real. Layer 4 scores with model v0
> once `backend/models/model_v0.joblib` has been trained from `data/raw/urls.csv`; until then it
> returns the labelled stub score (`model_unavailable` flag). Layers 1 and 3 are still stubs.

## Layout

```
backend/app/                  FastAPI routes, schemas, DB models, validation, pipeline
backend/layers/contract.py    LayerResult + timed() wrapper (the layer JSON contract)
backend/layers/qr_intel/      L1 analyze_qr(image_bytes)   - stub
backend/layers/url_intel/     L2 analyze_url(url)          - real (lexical + RDAP/DNS/redirects)
backend/layers/webpage_intel/ L3 analyze_page(url)         - stub
backend/layers/risk_engine/   L4 score(results)            - model v0 (stub if no model file)
backend/tests/                pytest suite
sandbox/  frontend/  data/  notebooks/  docs/  design/
```

## Run with Docker (api + postgres + redis + worker)

```bash
cp .env.example .env          # then change POSTGRES_PASSWORD
docker compose up --build
```

The API listens on `http://localhost:8000` (bound to localhost only). Interactive docs are at
`http://localhost:8000/docs`.

```bash
curl -X POST localhost:8000/api/scan/url -d '{"url":"https://example.com"}'
# {"scan_id":"…","status":"queued","poll_url":"/api/scan/…"}
curl localhost:8000/api/scan/<scan_id>
```

On Windows PowerShell 5.1, `curl` is an alias for `Invoke-WebRequest`, so use `curl.exe` and
escape the quotes: `curl.exe -X POST localhost:8000/api/scan/url -d '{\"url\":\"https://example.com\"}'`.

QR upload: `curl -F "file=@qr.png;type=image/png" localhost:8000/api/scan/qr`

## Run tests and linters (Python 3.11)

```bash
cd backend
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
ruff check . && black --check . && pytest
```

No Python 3.11 locally? Use Docker:

```bash
cd backend
docker build --build-arg INSTALL_DEV=true -t trustlens-dev .
docker run --rm trustlens-dev sh -c "ruff check . && black --check . && pytest -p no:cacheprovider"
```

Tests use a temporary SQLite database, run scans in-process (`TASK_MODE=inline`) and replace DNS
with a fake resolver, so they need no network, Postgres or Redis.

Local dev without Docker: `cd backend && uvicorn app.main:app --reload` (SQLite + inline mode by default).

## API

| Method | Path | Notes |
|---|---|---|
| POST | `/api/scan/qr` | multipart `file` (PNG/JPG/WEBP, ≤10 MB) → 202 `scan_id` |
| POST | `/api/scan/url` | `{"url": "..."}` → 202 `scan_id` |
| POST | `/api/scan/webpage` | `{"url": "..."}` → 202 `scan_id` |
| GET | `/api/scan/{id}` | status, score, verdict, reasons, coverage, per-layer results |
| GET | `/api/history` | `page`, `page_size`, `verdict`, `input_type`, `date_from`, `date_to`, `q` |
| POST | `/api/feedback` | `{"scan_id", "feedback_type", "comment"}` → 201 |
| GET | `/api/health` | `{"status": "ok", "model_version": "..."}` |

Rejected input: non-http(s) URLs, and hosts that are (or resolve to) private, loopback,
link-local, CGNAT or cloud-metadata addresses → **400**. Uploads over 10 MB → **413**; anything
that is not PNG/JPG/WEBP by magic bytes → **415**.

## Layer 2: URL intelligence

```python
from layers.url_intel import analyze_url, extract_url_features, normalise_url
normalise_url("HTTPS://Meridianbank.COM/a?utm_source=x&id=1")   # 'https://meridianbank.com/a?id=1'
extract_url_features("http://192.0.2.1/login")["is_ip_host"]      # True (pure, no network)
r = analyze_url("https://example.com/")   # + RDAP/WHOIS age, DNS, redirect chain
r.status            # 'ok', or 'partial' when a lookup failed (value None + 'missing:<group>' flag)
```

Env switches: `URL_INTEL_NETWORK=0` disables all lookups; `URL_INTEL_FOLLOW_REDIRECTS=0` disables
only the redirect follower (HEAD requests, max 10 hops, 5 s, SSRF-checked before every hop).

## Layer 4: training model v0

```bash
cd backend
python -m layers.risk_engine.train            # reads ../data/raw/urls.csv
```

Writes `docs/results_v0.md`, appends `docs/data_log.md` and saves `backend/models/model_v0.joblib`
(calibrated model + base model for SHAP + version + feature list). Stops with exit code 2 if the
CSV is missing. `notebooks/01_model_v0.ipynb` wraps the same script.

## Layer usage

Every layer returns the same contract:

```python
from layers.url_intel import analyze_url
r = analyze_url("https://example.com")
r.to_dict()
# {'layer': 'url_intel', 'status': 'ok', 'features': {'stub': True, ...},
#  'flags': ['stub'], 'duration_ms': 0}
```

```python
from layers.qr_intel import analyze_qr
from layers.webpage_intel import analyze_page
from layers.risk_engine import score

results = [analyze_qr(open("qr.png", "rb").read())]
url = results[0].features["decoded_url"]
results += [analyze_url(url), analyze_page(url)]
final = score(results)          # features: score, verdict, reasons, model_version
```

`@timed("<layer>")` on each entry point measures `duration_ms` and turns any exception into
`status="failed"` with an `error:<ExceptionType>` flag, so a broken layer never crashes a scan.
