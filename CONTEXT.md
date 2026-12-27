# Call Tone

## Decision and scope

Earnings call sentiment analyzer. Use actual public transcripts such as https://huggingface.co/datasets/lamini/earnings-calls-qa or an alternative dated public corpus, deduplicate by company and call. Train or apply a genuine documented financial NLP classifier (e.g. trained TF-IDF from labeled financial sentiment data), validate on held-out labels, aggregate per call. Align to subsequent stock and benchmark returns with lag for after-hours releases and a transparent event-window study. Compare groups with uncertainty, counts, skipped records and chronological holdout where possible. No transcript reproduction or invented returns. Controls for window, score threshold, issuer or date. Show matched call scores and measured outcomes.

## Engineering contract

The specialist owns the entire functional analytical core. Work exclusively inside this repository on the assigned feature branch. The lead owns all web UI, shared service integration, verification and publishing. Use no other repository for edits. Read this file and ARCHITECTURE.md, check git status, log your handoff here. Exclude credentials, bulk data, private rows, caches and environments. Do not publish or delegate. Run the work and commit only relevant files.

Use Python 3.11 with uv, a root package `engine/` with `__init__.py` exporting `catalog()` and `analyze(params)`, `python -m engine.build` for repeatable data and analysis, `tests/` for pytest. Supply pyproject.toml and uv.lock. Include fastapi, uvicorn, reportlab, httpx, pytest and ruff as dependencies along with what you use. No project installation required. The application must work from its own checkout offline with permitted compact derived results. Cache large raw data in ignored data/raw/. Public ingestion must use timeouts, retry, validation and recovery. Include reproducible scripted EDA, baseline and held-out metrics, trained artifact or deterministic backtest with provenance. Provide docs/methods.md with exact math, data URL, licensing, rebuild instructions and limitations. Test data integrity, timing/leakage, metrics, parameters and deterministic outcomes. No mock, placeholder or hardcoded outputs. Explicit simulations are allowed where specified.

### Interface to the common service

Return plain JSON-safe Python dicts, lists and scalars. Finite numbers only. All listed keys required unless marked optional. Endpoint code is provided separately, so do not edit service.py. If the brief requires extra functionality export `custom_routes(app)` from engine to attach dedicated FastAPI routes. Document and test those endpoints.

- `catalog()` returns `{title, description, source, source_url, snapshot, methods, controls}`. All are strings except methods (list of explanatory strings) and controls (list). Include data time span and source type. Use absolute public source URL.
- Each control is `{key,label,type,default}`. Type `select` adds `options:[{value,label}]` with string values and string default. Type `range` adds numeric `min,max,step` and numeric default, optional string unit. Type `date` adds ISO min,max and default. For date ranges use start and end. Set useful meaningful defaults. Use 3–6 controls. At least one control must change a decision or measured outcome.
- `analyze(params)` receives a dict of normalized values in catalog types, merges any missing defaults itself, and raises ValueError for invalid combinations. Return `{metrics,chart,rows,note,extra}`. Include a useful reason for supported empty results. Provide sensible limits on work and payload. No network or training per request.
- `metrics` is a list of exactly four `{label,value,unit,detail}`. Value is numeric or null for undefined. Unit and detail are strings. Include a meaningful comparison vs baseline or prior period in detail where applicable. Percent values use 0–100 scale.
- `chart` is `{title,unit,a,b,points}`. a and b are short names of TWO directly comparable numeric series in the same units, e.g. measured vs predicted. points is a list of `{x,a,b}` with x being a date, category or label string and a,b finite numbers or null. Optional lo,hi for bands. Aim for 12–500 points. Preserve peaks and correct aggregation. Never invent observations to fill gaps.
- `rows` is a list of flat dicts with consistent human-readable keys, primitives only, e.g. event, score, action and actual outcome. Expose meaningful evidence, not KPI copies. Name exclusions and units in `note`, a short plain text string. `extra` is a dict for project-specific structured data, possibly empty. No HTML.
- Common service will provide GET /healthz, /api/v1/catalog, /api/v1/analyze and /api/v1/report.csv or report.pdf with query controls. It binds evidence, charts, reports and the UI to the same inputs.

### Handoff

Append exact modules and schemas, data dates, refresh commands, actual metrics, test counts, limitations and any extra API contract. Run uv sync --python 3.11, uv run --locked pytest -q, uv run --locked ruff check . and uv run --locked ruff format --check . before returning. Commit and record the commit in .ai/STATE.md. The lead will make the final handoff after integration.

## Module log

The design is approved. The analytical branch owns the next entry.

### 2026-12-27 — Analytical core handoff (`feat/analytics`)

- **Modules & artifacts:**
  - `engine/__init__.py`: offline `catalog()` and `analyze(params)` (5 controls: `window`, `threshold`, `issuer`, `start`, `end`; 4 metrics, mean excess-return path chart, flat evidence rows, plain-text `note`, structured `extra`). No `custom_routes(app)` required; `service.py` untouched.
  - `engine/sources.py`: pinned Hugging Face byte-range/file downloads with timeout (45 s), 3 retries, HTTP 206 verification, 10 MB cap, SHA-256 verification against `engine/manifest.json` (48 entries), and atomic `.part` replace into ignored `data/raw/`.
  - `engine/model.py`: text normalization, overlap-free label splitting (`split_labels`), `TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)` + balanced `LogisticRegression(C=4, class_weight="balanced", max_iter=500, random_state=42)` fit single-threaded (`threadpool_limits(limits=1)`), sentence-level scoring (`known >= 30`, turn-start speaker stripping, net Bullish − Bearish × 100).
  - `engine/build.py`: `python -m engine.build [--offline] [--check]`, strict scope/timing/dedupe selection (`select`), 2023 tone standardization (`calibration`), next-session-close consecutive-session return alignment (`event_path`), and full 900-row reconciliation writing text-free `data/study.json` (122.8 KB).
  - `data/study.json`: `{eda, calibration, labels, calendar, events}` — no transcript text.
  - `docs/methods.md`: pinned URLs, commit SHAs, byte ranges, exact math, reconciliation, EDA, sensitivity tables, leakage guards, limitations, and rebuild commands.
  - `tests/test_api.py` & `tests/test_pipeline.py`: 35 pytest tests (API contract, determinism, mutation isolation, invalid inputs, timing/leakage guards, dedupe/conflict/overlap splitting, offline/mocked fetch validation, and raw-guarded full offline rebuild equality).
- **Data dates & sample:** Kurry S&P 500 transcripts row groups 0–2 (900 raw rows, 2019–2025, `A`–`ARE` complete + 19 `ATO` boundary rows excluded); 2022 Twitter Financial News labels (`9,253` unique train / `2,242` non-overlapping validation posts); `AmirTrader` daily stock closes and `Xmm` SPY closes (`2023-01-01` to `2025-06-13`, 614 sessions). After exclusions (`474` outside dates, `19` boundary ticker `ATO`, `14` ambiguous timestamps outside weekday `06:00–18:59`, `1` incomplete 20-session window `AMAT` Q2 2025 `2025-05-15`), retained **161 calibration calls (2023, 41 issuers including `ANSS`, excluding `ABT`)** and **231 holdout calls (`2024-01-24` to `2025-05-08`, 41 issuers including `ABT`, excluding `ANSS`; 159 in 2024, 72 in 2025)**.
- **Source audit & conservative timing filter:** Abbott (`ABT`) Q4 2023 carries source timestamp `2024-01-23 23:15:00`, one day earlier than the issuer-confirmed Jan 24 call. Excluded all weekend timestamps and hours outside `06:00–18:59` (14 calls: 7 in 2023, 3 in 2024, 4 in 2025) and entered strictly on the next SPY close (`date < entry`).
- **Actual metrics:**
  - Financial-news validation (`n = 2,242`, `8,578` features): TF-IDF + LR **accuracy 0.8100, macro-F1 0.7465** (Bearish 0.6445, Bullish 0.7175, Neutral 0.8776) vs majority baseline **accuracy 0.6601, macro-F1 0.2651**.
  - 2023 calibration (`n = 161`): mean `+4.004807`, population SD `2.608040`. Zero uncovered sentences across `172,758` scored sentences.
  - Holdout 20-session excess return (`threshold = 0 SD`): Higher (`n = 115`) **-0.3230 pp**, Lower (`n = 116`) **-0.2269 pp**, High − Low **-0.0961 pp** (95% issuer bootstrap CI **-1.66 to +1.52 pp**).
  - Other horizons at `0 SD`: 1d `+0.1295 pp` (`-0.35` to `+0.56`), 5d `-0.2180 pp` (`-1.18` to `+0.68`), 10d `-0.1339 pp` (`-1.53` to `+1.09`). 2024 alone `-0.8771 pp` vs 2025 alone `+1.9298 pp`.
- **Verification:** `uv sync --locked --python 3.11`, `uv run --locked python -m engine.build --offline --check` (exit 0), `uv run --locked ruff check .` (clean), `uv run --locked ruff format --check .` (9 files formatted), `uv run --locked pytest -q` (35 passed in 19.26 s), `uv run --locked python verify_analysis.py --core` (`PASS call-tone 0.15 sec`, `unchanged []`).
- **Refresh commands:** `uv sync --locked --python 3.11`; `uv run --locked python -m engine.build` (online) or `uv run --locked python -m engine.build --offline --check` (offline verification); `uv run --locked pytest -q`; `uv run --locked ruff check .`; `uv run --locked ruff format --check .`.
- **Limitations:** No ground-truth earnings call sentiment labels; news-to-call domain shift (calls average `+4.00 pts`); alphabetical `A`–`ARE` sample (41 matched issuers); price returns exclude dividends; residual timestamp risk inside `06:00–18:59`; overlapping macro waves and modest power; `Xmm` SPY column labeled `Adj Close` matches price closes. Verify upstream dataset licenses on Hugging Face before redistributing raw files.

## Service integration

Verified f60c562 with the FastAPI service on 27 December 2026. The 48 Python tests passed, including evidence checks against the installed engine. The service normalizes query inputs and tags each response with an identifier derived from the inputs and the result. CSV and PDF export routes share the same identifier. Run uv run --locked python -m pytest -q to verify the integration.

## Web release

The React and TypeScript application lives in `web/src`. `Experience.tsx` implements the call sentiment view. The dashboard reuses the service parameters in the URL and both downloads. The default response, alternative settings, phone widths, retry behavior and evidence table are exercised in `web/tests`. The release check passed 48 Python tests and 4 browser tests, including all 5 catalog controls. The original brief above records design intent. See [methods](docs/methods.md) for the implemented assumptions.
