# Call Tone architecture

## Decision

Earnings call sentiment analyzer. Use actual public transcripts such as https://huggingface.co/datasets/lamini/earnings-calls-qa or an alternative dated public corpus, deduplicate by company and call. Train or apply a genuine documented financial NLP classifier (e.g. trained TF-IDF from labeled financial sentiment data), validate on held-out labels, aggregate per call. Align to subsequent stock and benchmark returns with lag for after-hours releases and a transparent event-window study. Compare groups with uncertainty, counts, skipped records and chronological holdout where possible. No transcript reproduction or invented returns. Controls for window, score threshold, issuer or date. Show matched call scores and measured outcomes.

## Data flow

```mermaid
flowchart LR
  A[Source and manifest] --> B[Validated local snapshot]
  B --> C[EDA and checks]
  B --> D[Baseline and evaluation]
  D --> E[Scenario engine]
  E --> F[FastAPI]
  F --> G[Web application]
  F --> H[CSV and PDF]
```

The analytical package owns source validation, transformations, scoring and scenarios. The API normalizes requests, records the run identity and serves outputs. The web client presents the returned evidence. Every specialist records units, state, limitations and tests in [CONTEXT.md](CONTEXT.md). A clean checkout must reproduce the included demonstration without credentials.
