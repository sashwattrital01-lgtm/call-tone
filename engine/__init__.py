"""Offline scenario API for the historical event study."""

import json
from copy import deepcopy
from datetime import date
from functools import lru_cache
from math import isfinite
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _study():
    return json.loads(
        (Path(__file__).parent.parent / "data/study.json").read_text(encoding="utf8")
    )


def catalog():
    data = _study()
    events = data["events"]
    issuers = sorted(data["eda"]["matched_by_issuer"])
    first, last = events[0]["date"], events[-1]["date"]
    reference = data["calibration"]["calls"]
    labels = data["labels"]
    return {
        "title": "Call Tone",
        "description": "How did stocks perform after earnings calls with higher and lower financial sentiment?",
        "source": "Kurry transcripts, Twitter Financial News labels, AmirTrader stock closes and Xmm SPY prices",
        "source_url": "https://huggingface.co/datasets/kurry/sp500_earnings_transcripts",
        "snapshot": f"{len(events)} calls across {len(issuers)} issuers, {first} to {last}. Prices through {data['calendar'][-1]}.",
        "methods": [
            f"A TF-IDF classifier scored {labels['classifier']['macro_f1']:.3f} macro-F1 on {labels['validation']['used']:,} held-out financial news posts. The majority baseline scored {labels['majority']['macro_f1']:.3f}. Call sentiment has no ground-truth labels.",
            f"Average bullish minus bearish probability over call sentences. The threshold uses standard deviations from the mean of {reference} calls in 2023. Higher includes ties.",
            "Measure each stock's price return minus SPY from the first session close after the recorded call date. The chart follows each group from that close.",
            "The 95% interval resamples issuers 2,000 times. This alphabetical sample supports historical comparisons only. Overlapping market moves can affect both groups.",
        ],
        "controls": [
            {
                "key": "window",
                "label": "Return window",
                "type": "select",
                "default": "20",
                "options": [
                    {"value": str(n), "label": f"{n} session" + ("s" if n != 1 else "")}
                    for n in (1, 5, 10, 20)
                ],
            },
            {
                "key": "threshold",
                "label": "Tone threshold",
                "type": "range",
                "default": 0,
                "min": -2,
                "max": 2,
                "step": 0.25,
                "unit": "SD",
            },
            {
                "key": "issuer",
                "label": "Issuer",
                "type": "select",
                "default": "all",
                "options": [{"value": "all", "label": "All issuers"}]
                + [{"value": s, "label": s} for s in issuers],
            },
            *[
                {
                    "key": key,
                    "label": label,
                    "type": "date",
                    "default": v,
                    "min": first,
                    "max": last,
                }
                for key, label, v in (
                    ("start", "First call", first),
                    ("end", "Last call", last),
                )
            ],
        ],
    }


def _settings(params):
    controls = {c["key"]: c for c in catalog()["controls"]}
    if not isinstance(params, dict) or params.keys() - controls.keys():
        raise ValueError("Unknown controls")
    options = {key: params.get(key, c["default"]) for key, c in controls.items()}
    for key, c in controls.items():
        value = options[key]
        if c["type"] == "select":
            ok = isinstance(value, str) and value in (
                item["value"] for item in c["options"]
            )
        elif c["type"] == "date":
            ok = (
                isinstance(value, str)
                and len(value) == 10
                and c["min"] <= value <= c["max"]
                and date.fromisoformat(value).isoformat() == value
            )
        else:
            ok = (
                type(value) in (float, int)
                and c["min"] <= value <= c["max"]
                and isfinite(value)
                and (value - c["min"]) % c["step"] == 0
            )
        if not ok:
            raise ValueError(f"Invalid {key}")
    if options["start"] > options["end"]:
        raise ValueError("First call must precede or equal last call")
    return options


def _interval(selected, threshold, horizon):
    # One row per issuer. Keep all calls from both groups when a company is drawn.
    totals = {}
    for r in selected:
        parts = totals.setdefault(r["symbol"], [0.0, 0, 0.0, 0])
        i = 0 if r["z"] >= threshold else 2
        parts[i] += r["stock"][horizon - 1] - r["spy"][horizon - 1]
        parts[i + 1] += 1
    if any(sum(v[col] > 0 for v in totals.values()) < 5 for col in (1, 3)):
        return None
    matrix = np.asarray(list(totals.values()))
    rng = np.random.default_rng(2024)
    idx = rng.integers(len(matrix), size=(2000, len(matrix)))
    high, nh, low, nl = matrix[idx].sum(axis=1).T
    keep = (nh > 0) & (nl > 0)
    spreads = high[keep] / nh[keep] - low[keep] / nl[keep]
    return [round(float(v), 4) for v in np.percentile(spreads, [2.5, 97.5])]


def _mean_path(group, horizon):
    if not group:
        return [None] * (horizon + 1)
    excess = np.asarray([r["stock"][:horizon] for r in group]) - np.asarray(
        [r["spy"][:horizon] for r in group]
    )
    return [0.0] + np.mean(excess, axis=0).tolist()


def _round(value):
    return round(value, 4) if value is not None else None


def analyze(params):
    cfg = _settings(params)
    study = _study()
    n, threshold = int(cfg["window"]), cfg["threshold"]
    selected = [
        e
        for e in study["events"]
        if cfg["start"] <= e["date"] <= cfg["end"]
        and cfg["issuer"] in ("all", e["symbol"])
    ]
    high = [r for r in selected if r["z"] >= threshold]
    low = [r for r in selected if r["z"] < threshold]
    a, b = _mean_path(high, n), _mean_path(low, n)
    spread = a[-1] - b[-1] if high and low else None
    ci = _interval(selected, threshold, n)
    detail = (
        f"95% issuer interval {ci[0]:+.2f} to {ci[1]:+.2f} pp"
        if ci
        else "Interval needs five issuers per group"
    )
    index = {d: i for i, d in enumerate(study["calendar"])}
    rows = [
        {
            "Call": e["date"],
            "Issuer": e["symbol"],
            "Tone (SD)": e["z"],
            "Group": "Higher" if e["z"] >= threshold else "Lower",
            "Entry": e["entry"],
            "Exit": study["calendar"][index[e["entry"]] + n],
            "Stock (%)": e["stock"][n - 1],
            "SPY (%)": e["spy"][n - 1],
            "Excess (pp)": round(e["stock"][n - 1] - e["spy"][n - 1], 6),
            "Sentences": e["sentences"],
        }
        for e in reversed(selected)
    ]
    skipped = study["eda"]["skipped"]
    note = (
        f"Price returns exclude dividends. Excess is stock minus SPY in percentage points (pp) from next-session close. "
        f"Excluded {skipped['ambiguous_time']} calls with uncertain timing and {skipped['incomplete_path']} incomplete window across the study."
    )
    if not selected:
        note = (
            "No matched calls for this issuer and date range. Widen the dates or select all issuers. "
            + note
        )
    elif not high or not low:
        note = (
            "All matching calls fall on one side of the threshold. The spread is undefined. "
            + note
        )
    return {
        "metrics": [
            {
                "label": "Matched calls",
                "value": len(selected),
                "unit": "",
                "detail": f"{len({r['symbol'] for r in selected})} issuers in the selected period",
            },
            {
                "label": "Higher tone",
                "value": _round(a[-1]),
                "unit": "pp",
                "detail": f"{len(high)} calls at or above {threshold:g} SD vs SPY",
            },
            {
                "label": "Lower tone",
                "value": _round(b[-1]),
                "unit": "pp",
                "detail": f"{len(low)} calls below {threshold:g} SD vs SPY",
            },
            {
                "label": "High minus low",
                "value": _round(spread),
                "unit": "pp",
                "detail": detail,
            },
        ],
        "chart": {
            "title": "Mean excess return by session after entry",
            "unit": "pp",
            "a": "Higher tone",
            "b": "Lower tone",
            "points": [
                {"x": str(i), "a": _round(a[i]), "b": _round(b[i])}
                for i in range(n + 1)
            ]
            if selected
            else [],
        },
        "rows": rows,
        "note": note,
        "extra": {
            "spread_ci_95_pp": ci,
            "higher_calls": len(high),
            "lower_calls": len(low),
            "all_calls_excess_pp": _round(_mean_path(selected, n)[-1]),
            "validation": deepcopy(study["labels"]),
            "calibration": deepcopy(study["calibration"]),
            "exclusions": deepcopy(skipped),
        },
    }
