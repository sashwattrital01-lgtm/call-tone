# Call Tone — Methods, Sources, and Limitations

## Research question

Did S&P 500 issuers in an alphabetical sample (`A`–`ARE`) exhibit different post-earnings excess stock returns following calls with higher versus lower financial sentiment, measured strictly out-of-sample using a frozen financial-news classifier?

**Bottom line:** No reliable separation appears in the 2024–May 2025 holdout. At the default 20-session horizon and 0 SD threshold, higher-tone calls (n = 115) returned **-0.3230 pp** vs SPY and lower-tone calls (n = 116) returned **-0.2269 pp** vs SPY, for a spread of **-0.0961 pp** (95% issuer-clustered bootstrap interval **-1.66 to +1.52 pp**). Every tested horizon (1, 5, 10, and 20 sessions) spans zero.

## Data sources and provenance

All external inputs are pinned by immutable Hugging Face commit SHA and verified by SHA-256 digest in [`engine/manifest.json`](../engine/manifest.json). No credentials are required; raw files are cached under ignored `data/raw/`. The committed derived artifact [`data/study.json`](../data/study.json) (122.8 KB) contains no transcript text.

| Input | Public source URL (pinned revision) | Local cache | Notes |
| --- | --- | --- | --- |
| Earnings call transcripts | <https://huggingface.co/datasets/kurry/sp500_earnings_transcripts/resolve/8efb90f11a1b2e2df38ed0ece88fbf94602e9a82/default/train/0000.parquet> | `calls-0.bin`, `calls-1.bin`, `calls-2.bin`, `tail` | First 3 Parquet row groups (900 rows; byte ranges `0–8,491,078`, `16,669,768–24,648,010`, `32,224,771–40,325,813`, footer `1,789,803,294–1,790,003,293`). Covers `A`–`ARE` completely plus 19 rows of boundary ticker `ATO`. |
| Labeled financial sentiment | <https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment/resolve/b02e6b2a4decd7514b454f91e35399ab9631c9a7/> (`sent_train.csv`, `sent_valid.csv`) | `sent_train.csv`, `sent_valid.csv` | 3-class labels (`0` = Bearish, `1` = Bullish, `2` = Neutral). 2022 public financial-news snapshot; no date column is stored in the CSVs. |
| Daily stock closes | <https://huggingface.co/datasets/AmirTrader/YahooFinance/resolve/998c54447b17ef7d511301835c65927a8c3559b4/data/daily/> (`{TICKER}.parquet`) | 41 issuer `.parquet` files (`A`–`ARE`, excluding `ANSS`) | Uses the `close` column (split-adjusted, excluding dividends) across `2023-01-01` to `2025-06-13`. |
| Benchmark SPY | <https://huggingface.co/datasets/Xmm/stock-data-dataset/resolve/8b2fbae398b3a9a16414b994b7a2b8169151511f/SPY/train-00000-of-00001.parquet> | `SPY.parquet` | 614 trading sessions from `2023-01-01` to `2025-06-13`. The source names the column `Adj Close`; its values match direct SPY price closes over the study window. |

**Licensing:** Verify each upstream dataset's license terms directly on its Hugging Face dataset card before redistributing raw inputs. This repository commits only derived numerical summaries (`data/study.json`), model code, and SHA-256 digests—no raw transcripts, tweets, or bulk price tables.

## Sample selection and reconciliation

The 900 raw transcript rows across row groups 0–2 (`43` unique symbols, spanning 2019–2025) reconcile exactly as follows:

| Stage / disposition | Rows | Notes |
| --- | ---: | --- |
| Raw rows inspected | 900 | First 3 Parquet row groups (300 rows each) |
| Excluded: partial boundary ticker | 19 | `ATO` (incomplete ticker span across row-group boundary) |
| Excluded: outside study dates | 474 | Call date outside `2023-01-01` to `2025-05-15` |
| Excluded: ambiguous timestamp | 14 | Weekday hour outside `06:00–18:59` or weekend (7 in 2023, 3 in 2024, 4 in 2025) |
| Excluded: blank text / duplicate / <30 sentences / missing ticker | 0 | Checked and deduplicated by `(symbol, date)`, `(symbol, year, quarter)`, and normalized text SHA-256 |
| **Retained: 2023 calibration** | **161** | 41 issuers (`A`–`ARE` excluding `ABT`, including `ANSS` with 4 calls) |
| Excluded: incomplete 20-session window | 1 | `AMAT` Q2 2025 (`2025-05-15 16:30:00`): 20 SPY sessions follow (`2025-05-16` to `2025-06-13`), 1 session short of the 21 closes needed (entry + 20 sessions) |
| **Retained: 2024–May 2025 holdout** | **231** | 41 issuers (`A`–`ARE` excluding `ANSS`, including `ABT`; 159 calls in 2024 across 41 issuers, 72 calls in 2025 across 40 issuers) |

Reconciliation check enforced in [`engine/build.py`](../engine/build.py): `161 + 231 + 19 + 474 + 14 + 1 = 900`.

### Timestamp audit finding

A source audit found that **Abbott Laboratories (`ABT`) Q4 2023** carries source timestamp `2024-01-23 23:15:00`, one day earlier than the issuer-confirmed January 24 conference call. Inspecting the in-scope hour distribution (`A`–`ARE`, `2023-01-01` to `2025-05-15`) showed a cluster of atypical late-night and early-morning timestamps:

- **2023 (7 excluded):** `ABT` (4 calls: `22:45`/`23:00`), `ADM` Q1 (`02:00`), `AMGN` Q1 (`20:15`), `AMZN` Q3 (`05:00`). Because all four `ABT` 2023 calls were flagged, `ABT` contributes 0 calls to calibration and 5 calls to the holdout (`2024 Q1–Q4`, `2025 Q1`, all `09:00–09:30`).
- **2024 (3 excluded):** `ABT` Q4 2023 (`2024-01-23 23:15:00`), `AMGN` Q1 (`22:45`), `APO` Q3 (`22:45`).
- **2025 (4 excluded):** `AAPL` Q2 (`19:13`), `ABBV` Q4 2024 (`03:00`), `ABBV` Q1 (`21:00`), `AON` Q4 2024 (`02:30`). Excluding both 2025 `ABBV` calls leaves 40 issuers in 2025.

To prevent mis-dated calls from leaking into either calibration or return windows, `select()` conservatively drops all timestamps on weekends or outside `06:00–18:59` local timestamp hour, and `event_path()` always enters at the **first trading session strictly after the recorded call date** (`bisect_right`).

## Model, scoring, and statistical math

### 1. Frozen financial-news sentiment classifier

- **Normalization:** Lowercase, strip URLs (`https?://\S+`) and `$`/`@` cashtags/mentions, then keep alphabetic tokens of length $\ge 2$ (`[a-z]{2,}`).
- **Leak-free label cleaning (`split_labels`):** Deduplicate on the exact normalized token sequence used by the vectorizer. Drop empty rows and conflicting-label duplicates. Remove from validation every normalized sequence that appears in training.
  - Training: `9,543` raw → `258` repeated, `19` empty, `13` conflicts → **`9,253` unique posts** (`[1,414 Bearish, 1,860 Bullish, 5,979 Neutral]`).
  - Validation: `2,388` raw → `127` overlap with train, `15` repeated, `4` empty, `0` conflicts → **`2,242` unique non-overlapping posts** (`[315 Bearish, 447 Bullish, 1,480 Neutral]`).
- **Model:** `TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)` (`8,578` features) → `LogisticRegression(C=4, class_weight="balanced", max_iter=500, random_state=42)`, fit single-threaded (`threadpool_limits(limits=1)`) for deterministic output.
- **Held-out financial-news validation:**

| Model | Accuracy | Macro-F1 | Bearish (0) F1 | Bullish (1) F1 | Neutral (2) F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | **0.8100** | **0.7465** | 0.6445 | 0.7175 | 0.8776 |
| Majority class baseline (Neutral) | 0.6601 | 0.2651 | 0.0000 | 0.0000 | 0.7953 |

Confusion matrix (rows = actual `[Bearish, Bullish, Neutral]`, columns = predicted `[Bearish, Bullish, Neutral]`):

```text
[[ 213,   38,   64],
 [  34,  334,   79],
 [  99,  112, 1269]]
```

### 2. Call-level tone aggregation and 2023 standardization

For each transcript line, strip an optional turn-start speaker prefix (`^[^:]{1,60}:\s*`), split into sentences on `[.!?]\s+`, normalize identically to training, and retain sentences with $\ge 5$ tokens (analyst Q&A is included). Keep only sentences with at least one in-vocabulary feature (`known >= 30` required per call; all 392 scored calls met this threshold with `0` uncovered sentences out of `172,758` scored sentences).

$$
\text{tone}_i = \frac{100}{m_i} \sum_{j=1}^{m_i} \left( P(\text{Bullish} \mid s_{i,j}) - P(\text{Bearish} \mid s_{i,j}) \right)
$$

Standardize using **only the 2023 calls** (`date < 2024-01-01`, $n = 161$), with mean $\mu_{2023} = 4.004807$ and population SD $\sigma_{2023} = 2.608040$:

$$
z_i = \frac{\text{tone}_i - \mu_{2023}}{\sigma_{2023}}
$$

Note the structural domain shift: corporate earnings calls average `+4.00` net bullish probability points vs financial news tweets, so only 16 of 231 holdout calls have raw $\text{tone}_i < 0$.

### 3. Event-window excess returns and issuer bootstrap

For call date $d_i$, let $t_0$ be the first SPY session strictly after $d_i$ (`bisect_right(calendar, d_i)`). For horizon $h \in \{1, 5, 10, 20\}$, require consecutive SPY sessions $t_0, \dots, t_{20}$ with no missing stock closes (never shifting a window across gaps):

$$
R_{i,h}^{\text{stock}} = 100 \left(\frac{C_{i,t_h}}{C_{i,t_0}} - 1\right), \quad
R_{i,h}^{\text{SPY}} = 100 \left(\frac{C_{\text{SPY},t_h}}{C_{\text{SPY},t_0}} - 1\right), \quad
E_{i,h} = R_{i,h}^{\text{stock}} - R_{i,h}^{\text{SPY}} \text{ (pp)}
$$

Given threshold $\tau \in [-2, 2]$ SD (step $0.25$), assign calls with $z_i \ge \tau$ to **Higher** ($H$) and $z_i < \tau$ to **Lower** ($L$). The spread is $\bar{E}_{H,h} - \bar{E}_{L,h}$. Uncertainty is estimated by a **2,000-draw issuer-clustered bootstrap** (seed `2024`), resampling issuers with replacement while preserving all calls per issuer in both groups, requiring at least **5 distinct issuers in each group** before reporting the 2.5th–97.5th percentile interval.

## Exploratory summary and holdout results

### EDA quartiles (`study.json`)

| Metric | Min | Q25 | Median | Q75 | Max | Scope |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Sentences scored / call | 165.0 | 395.0 | 440.0 | 482.0 | 789.0 | 392 scored calls (`172,758` total, `0` uncovered) |
| Raw call tone (pts) | -4.50 | 2.35 | 4.07 | 5.87 | 13.00 | 392 scored calls (2023–2025) |
| 20-session excess return (pp) | -23.18 | -3.78 | -0.74 | 4.21 | 16.50 | 231 matched holdout calls |

### Holdout results by horizon (threshold = 0 SD)

| Window | Higher ($n=115$) | Lower ($n=116$) | High minus low (pp) | 95% issuer bootstrap CI (pp) |
| --- | ---: | ---: | ---: | --- |
| 1 session | +0.1203 | -0.0092 | +0.1295 | -0.35 to +0.56 |
| 5 sessions | -0.1352 | +0.0828 | -0.2180 | -1.18 to +0.68 |
| 10 sessions | -0.2827 | -0.1488 | -0.1339 | -1.53 to +1.09 |
| **20 sessions (default)** | **-0.3230** | **-0.2269** | **-0.0961** | **-1.66 to +1.52** |

### Regime and threshold sensitivity (20 sessions)

| Slice | Higher calls | Lower calls | High minus low (pp) | 95% issuer bootstrap CI (pp) |
| --- | ---: | ---: | ---: | --- |
| 2024 only (`2024-01-24` to `2024-12-31`, 41 issuers) | 83 | 76 | -0.8771 | -2.55 to +0.78 |
| 2025 only (`2025-01-01` to `2025-05-08`, 40 issuers) | 32 | 40 | +1.9298 | -1.58 to +5.25 |
| Threshold `-1.0 SD` | 200 | 31 | +0.0993 | -1.85 to +2.24 |
| Threshold `-0.5 SD` | 157 | 74 | +0.1584 | -1.40 to +1.78 |
| Threshold `0.0 SD` | 115 | 116 | -0.0961 | -1.66 to +1.52 |
| Threshold `+0.5 SD` | 79 | 152 | +0.6394 | -1.09 to +2.21 |
| Threshold `+1.0 SD` | 48 | 183 | -0.3336 | -2.72 to +1.75 |

The sign flip between 2024 (`-0.88 pp`) and early 2025 (`+1.93 pp`) and the wide bootstrap intervals across every threshold reinforce that no stable sentiment-return effect is established in this sample.

## Leakage and timing controls

1. **Temporal split:** 2022 financial-news labels → 2023 tone calibration → 2024–May 2025 return holdout. No call text or price data enters model fitting; no holdout call enters calibration.
2. **Label overlap removal:** Validation rows whose normalized token sequence appears in training are dropped (`127` removed).
3. **Post-call entry lag:** Entry is strictly the next trading session close after the recorded call date (`date < entry`), avoiding same-day announcement prices and intraday lookahead.
4. **No gap shifting:** Missing stock closes on any session inside the 21-date window drop the event instead of pulling later dates forward.
5. **Offline API isolation:** `engine.catalog()` and `engine.analyze()` read only `data/study.json`; no network access or model fitting occurs per request, and cached state is protected from caller mutation.

## Limitations

- **No ground-truth earnings call sentiment labels:** The classifier is validated on short financial-news posts, not earnings call sentences or analyst Q&A; validation F1 (`0.747`) does not measure call-level semantic accuracy.
- **Domain shift:** Earnings call language skews optimistic relative to news tweets (`mean = +4.00 pts`). Sentence-level averaging ignores emphasis, guidance revisions, and consensus expectations (earnings surprises are not controlled).
- **Alphabetical sample:** Only tickers `A`–`ARE` (41 matched holdout issuers, 41 calibration issuers including `ANSS` only in 2023 and excluding `ABT` in 2023) are studied; this is not a representative S&P 500 sample.
- **Price returns exclude dividends:** Stock closes exclude cash dividends (spot checks show `~0.7–0.8 pp` cumulative divergence between `close` and `adj_close` for `A` and `AAPL` over the 17-month span).
- **Residual timestamp uncertainty:** The `06:00–18:59` weekday screen catches obvious late-night/early-morning anomalies (including `ABT` Q4 2023), but cannot guarantee every remaining timestamp matches the exact UTC/ET call hour.
- **Market overlap and small-sample power:** Earnings cluster in seasonal waves, so macro moves affect both groups simultaneously; `41` issuers limit statistical power for detecting small effects.
- **Benchmark column labeling:** The `Xmm` SPY dataset names its price column `Adj Close`; spot values match SPY price closes rather than dividend-adjusted total return.

## Rebuild and verification commands

```powershell
# Install locked Python 3.11 environment
uv sync --locked --python 3.11

# Rebuild from validated local cache and verify byte-level equality with data/study.json
uv run --locked python -m engine.build --offline --check

# Re-download missing/corrupt raw inputs (explicit online rebuild only)
uv run --locked python -m engine.build

# Lint, format check, and tests
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q

# Shared portfolio core audit
uv run --locked python ../work/portfolio-integrity-1227/audit.py --core
```
