"""Rebuild the compact, text-free study. Run with python -m engine.build."""

import argparse
import hashlib
import json
from bisect import bisect_right
from collections import Counter
from datetime import datetime
from statistics import mean, pstdev

import numpy as np

from . import model, sources

HOLDOUT = "2024-01-01"
HORIZON = 20
OUTPUT = sources.HERE.parent / "data" / "study.json"


def select(rows, skipped):
    seen_dates, seen_periods, seen_texts = set(), set(), set()
    for row in rows:
        symbol = row["symbol"]
        stamp = datetime.fromisoformat(row["date"])
        day = stamp.date().isoformat()
        period = (symbol, row["year"], row["quarter"])
        text = row["content"]
        if not "A" <= symbol <= "ARE":
            skipped["partial_boundary_ticker"] += 1
            continue
        if not "2023-01-01" <= day <= "2025-05-15":
            skipped["outside_dates"] += 1
            continue
        # Very late source timestamps can precede the actual call by a day.
        if not 6 <= stamp.hour < 19 or stamp.weekday() > 4:
            skipped["ambiguous_time"] += 1
            continue
        if not text or not text.strip():
            skipped["blank_text"] += 1
            continue
        digest = hashlib.sha256(" ".join(text.lower().split()).encode()).digest()
        if (
            (symbol, day) in seen_dates
            or period in seen_periods
            or digest in seen_texts
        ):
            skipped["duplicate"] += 1
            continue
        seen_dates.add((symbol, day))
        seen_periods.add(period)
        seen_texts.add(digest)
        yield symbol, day, text


def event_path(day, calendar, stock, market, horizon=HORIZON):
    """Use consecutive benchmark sessions. Missing stock observations never shift a window."""
    entry = bisect_right(calendar, day)
    dates = calendar[entry : entry + horizon + 1]
    if len(dates) != horizon + 1 or any(d not in stock for d in dates):
        return None

    def returns(values):
        return [round(100 * (values[d] / values[dates[0]] - 1), 6) for d in dates[1:]]

    return {"entry": dates[0], "stock": returns(stock), "spy": returns(market)}


def calibration(scored):
    reference = [r["tone"] for r in scored if r["date"] < HOLDOUT]
    if len(reference) < 2 or not pstdev(reference):
        raise ValueError("Cannot standardize scores")
    return {"calls": len(reference), "mean": mean(reference), "sd": pstdev(reference)}


def quantiles(values):
    return [round(float(v), 6) for v in np.percentile(values, [0, 25, 50, 75, 100])]


def build(offline=False):
    sources.sync(offline)
    classifier, performance = model.train()
    skipped = Counter(
        duplicate=0,
        blank_text=0,
        insufficient_sentences=0,
        incomplete_path=0,
        missing_ticker=0,
    )
    calls = []
    for symbol, day, text in select(sources.call_rows(), skipped):
        features = model.score(classifier, text)
        if features is None:
            skipped["insufficient_sentences"] += 1
            continue
        calls.append({"symbol": symbol, "date": day, **features})
    standard = calibration(calls)
    market = sources.prices("SPY")
    calendar = sorted(market)
    stocks = {}
    matched = []
    missing = Counter()
    for call in sorted(calls, key=lambda r: (r["date"], r["symbol"])):
        day, symbol = call["date"], call["symbol"]
        if day < HOLDOUT:
            continue
        if f"{symbol}.parquet" not in sources.DIGESTS:
            skipped["missing_ticker"] += 1
            missing[symbol] += 1
            continue
        if symbol not in stocks:
            stocks[symbol] = sources.prices(symbol)
        path = event_path(day, calendar, stocks[symbol], market)
        if path is None:
            skipped["incomplete_path"] += 1
            continue
        z = (call["tone"] - standard["mean"]) / standard["sd"]
        matched.append({**call, "z": round(z, 6), **path})
    if not matched or len(matched) + standard["calls"] + sum(skipped.values()) != 900:
        raise ValueError("Broken source reconciliation")
    eda = {
        "input_rows": 900,
        "skipped": dict(skipped),
        "missing_tickers": dict(missing),
        "scored_by_year": dict(Counter(c["date"][:4] for c in calls)),
        "matched_by_year": dict(Counter(c["date"][:4] for c in matched)),
        "matched_by_issuer": dict(
            sorted(Counter(c["symbol"] for c in matched).items())
        ),
        "sentences_scored": sum(c["sentences"] for c in calls),
        "uncovered_sentences": sum(c["uncovered"] for c in calls),
        "sentence_quartiles": quantiles([c["sentences"] for c in calls]),
        "tone_quartiles": quantiles([c["tone"] for c in calls]),
        "excess_20_quartiles": quantiles(
            [c["stock"][-1] - c["spy"][-1] for c in matched]
        ),
    }
    data = {
        "eda": eda,
        "calibration": standard,
        "labels": performance,
        "calendar": calendar[calendar.index(matched[0]["entry"]) :],
        "events": matched,
    }
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Only read validated cached inputs"
    )
    parser.add_argument(
        "--check", action="store_true", help="Compare rebuild to committed study"
    )
    args = parser.parse_args()
    result = build(args.offline)
    print(
        json.dumps(
            {key: result[key] for key in ("labels", "calibration", "eda")}, indent=2
        )
    )
    if args.check:
        if json.loads(OUTPUT.read_text()) != result:
            raise SystemExit("The checked-in study differs from the rebuild")
    else:
        tmp = OUTPUT.with_suffix(".part")
        tmp.write_text(
            json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n",
            encoding="utf8",
        )
        tmp.replace(OUTPUT)


if __name__ == "__main__":
    main()
