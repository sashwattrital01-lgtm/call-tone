"""Tests for the offline catalog() and analyze() contract."""

import json
import math
from copy import deepcopy
from pathlib import Path

import pytest

import engine

STUDY = json.loads(
    (Path(__file__).parent.parent / "data" / "study.json").read_text(encoding="utf8")
)


def _defaults():
    return {c["key"]: c["default"] for c in engine.catalog()["controls"]}


def test_catalog_contract():
    cat = engine.catalog()
    expected_keys = {
        "title",
        "description",
        "source",
        "source_url",
        "snapshot",
        "methods",
        "controls",
    }
    assert set(cat) == expected_keys
    for key in ("title", "description", "source", "source_url", "snapshot"):
        assert isinstance(cat[key], str) and cat[key].strip()
    assert cat["source_url"].startswith("https://")
    assert isinstance(cat["methods"], list) and len(cat["methods"]) >= 3
    assert all(isinstance(m, str) and m.strip() for m in cat["methods"])

    controls = cat["controls"]
    assert 3 <= len(controls) <= 6
    keys = [c["key"] for c in controls]
    assert keys == ["window", "threshold", "issuer", "start", "end"]
    assert len(set(keys)) == len(keys)

    for c in controls:
        assert {"key", "label", "type", "default"} <= set(c)
        if c["type"] == "select":
            vals = [opt["value"] for opt in c["options"]]
            assert all(isinstance(v, str) for v in vals)
            assert isinstance(c["default"], str) and c["default"] in vals
        elif c["type"] == "range":
            assert c["min"] <= c["default"] <= c["max"]
            assert c["step"] > 0
        elif c["type"] == "date":
            assert c["min"] <= c["default"] <= c["max"]
        else:
            pytest.fail(f"Unexpected control type: {c['type']}")


def test_analyze_default_schema_and_determinism():
    first = engine.analyze({})
    second = engine.analyze(_defaults())
    assert json.dumps(first, sort_keys=True, allow_nan=False) == json.dumps(
        second, sort_keys=True, allow_nan=False
    )

    assert set(first) == {"metrics", "chart", "rows", "note", "extra"}
    assert len(first["metrics"]) == 4
    for m in first["metrics"]:
        assert set(m) == {"label", "value", "unit", "detail"}
        assert isinstance(m["label"], str) and m["label"]
        assert isinstance(m["unit"], str)
        assert isinstance(m["detail"], str)
        assert m["value"] is None or (
            type(m["value"]) in (int, float) and math.isfinite(m["value"])
        )

    matched, high, low, spread = first["metrics"]
    assert matched["value"] == len(STUDY["events"]) == 231
    assert first["extra"]["higher_calls"] + first["extra"]["lower_calls"] == 231
    assert spread["value"] == pytest.approx(high["value"] - low["value"], abs=2e-4)

    chart = first["chart"]
    assert set(chart) == {"title", "unit", "a", "b", "points"}
    assert chart["unit"] == "pp"
    assert len(chart["points"]) == 21
    assert chart["points"][0] == {"x": "0", "a": 0.0, "b": 0.0}
    assert chart["points"][-1]["a"] == high["value"]
    assert chart["points"][-1]["b"] == low["value"]

    rows = first["rows"]
    assert len(rows) == matched["value"]
    row_keys = set(rows[0])
    assert row_keys == {
        "Call",
        "Issuer",
        "Tone (SD)",
        "Group",
        "Entry",
        "Exit",
        "Stock (%)",
        "SPY (%)",
        "Excess (pp)",
        "Sentences",
    }
    for row in rows:
        assert set(row) == row_keys
        assert all(
            v is None or type(v) in (str, int, float, bool) for v in row.values()
        )
        assert row["Call"] < row["Entry"] < row["Exit"]
        assert row["Excess (pp)"] == pytest.approx(
            row["Stock (%)"] - row["SPY (%)"], abs=1e-5
        )
        assert row["Group"] in ("Higher", "Lower")
        expected_group = "Higher" if row["Tone (SD)"] >= 0 else "Lower"
        assert row["Group"] == expected_group

    # Rows are ordered most recent call date first.
    dates = [r["Call"] for r in rows]
    assert dates == sorted(dates, reverse=True)

    # Note names units and exclusions; no HTML in outputs.
    assert "pp" in first["note"]
    assert "14" in first["note"]
    assert "1" in first["note"]
    assert "<" not in first["note"] and ">" not in first["note"]


def test_every_control_changes_output():
    baseline = engine.analyze({})
    defaults = _defaults()
    for key, alt in [
        ("window", "5"),
        ("threshold", 0.5),
        ("issuer", "AAPL"),
        ("start", "2025-01-01"),
        ("end", "2024-06-30"),
    ]:
        changed = engine.analyze({**defaults, key: alt})
        assert changed != baseline, f"Control {key}={alt!r} did not alter output"


def test_window_entry_exit_and_chart_length():
    calendar = STUDY["calendar"]
    index = {d: i for i, d in enumerate(calendar)}
    for w in ("1", "5", "10", "20"):
        res = engine.analyze({"window": w})
        n = int(w)
        assert len(res["chart"]["points"]) == n + 1
        assert res["chart"]["points"][0]["a"] == 0.0
        assert res["chart"]["points"][0]["b"] == 0.0
        for row in res["rows"]:
            assert index[row["Exit"]] - index[row["Entry"]] == n


def test_empty_result_and_single_sided_group():
    empty = engine.analyze(
        {"issuer": "AMZN", "start": "2024-01-24", "end": "2024-01-24"}
    )
    assert empty["metrics"][0]["value"] == 0
    assert all(m["value"] is None for m in empty["metrics"][1:])
    assert empty["chart"]["points"] == []
    assert empty["rows"] == []
    assert empty["extra"]["spread_ci_95_pp"] is None
    assert "No matched calls" in empty["note"]

    # Guaranteed single-sided split using an issuer whose calls are all below +2 SD.
    single = engine.analyze({"issuer": "A", "threshold": 2})
    assert single["extra"]["higher_calls"] == 0
    assert single["metrics"][1]["value"] is None
    assert single["metrics"][3]["value"] is None
    assert single["extra"]["spread_ci_95_pp"] is None
    assert "one side of the threshold" in single["note"]


def test_threshold_tie_goes_to_higher_group():
    event = STUDY["events"][0]
    # Exact tie cannot happen on the 0.25 step grid unless z is a multiple; test helper directly.
    selected = [
        {
            "symbol": f"S{i}",
            "z": 0.0 if i < 5 else -0.5,
            "stock": [1.0 if i < 5 else 0.0],
            "spy": [0.0],
        }
        for i in range(10)
    ]
    ci = engine._interval(selected, threshold=0.0, horizon=1)
    assert ci == [1.0, 1.0]
    # Also ensure real study row honors >= threshold rule.
    res = engine.analyze({"issuer": event["symbol"], "threshold": -2})
    assert all(r["Group"] == "Higher" for r in res["rows"] if r["Tone (SD)"] >= -2)


def test_interval_requires_five_issuers_per_group():
    # 4 issuers in higher group, 5 in lower group -> None.
    selected = [
        {"symbol": f"H{i}", "z": 1.0, "stock": [2.0], "spy": [0.0]} for i in range(4)
    ] + [{"symbol": f"L{i}", "z": -1.0, "stock": [0.0], "spy": [0.0]} for i in range(5)]
    assert engine._interval(selected, threshold=0.0, horizon=1) is None

    # 5 calls from 1 issuer in higher group still counts as only 1 issuer -> None.
    concentrated = [
        {"symbol": "H0", "z": 1.0, "stock": [2.0], "spy": [0.0]} for _ in range(5)
    ] + [{"symbol": f"L{i}", "z": -1.0, "stock": [0.0], "spy": [0.0]} for i in range(5)]
    assert engine._interval(concentrated, threshold=0.0, horizon=1) is None

    # 5 distinct issuers per group -> deterministic [lo, hi].
    balanced = [
        {"symbol": f"H{i}", "z": 1.0, "stock": [float(i)], "spy": [0.0]}
        for i in range(5)
    ] + [{"symbol": f"L{i}", "z": -1.0, "stock": [0.0], "spy": [0.0]} for i in range(5)]
    ci1 = engine._interval(balanced, threshold=0.0, horizon=1)
    ci2 = engine._interval(balanced, threshold=0.0, horizon=1)
    assert ci1 is not None and ci1 == ci2 and ci1[0] <= ci1[1]


def test_mutation_does_not_corrupt_cached_study():
    original = deepcopy(engine.analyze({}))
    mutated = engine.analyze({})
    mutated["extra"]["validation"]["classifier"]["macro_f1"] = -999
    mutated["extra"]["exclusions"]["ambiguous_time"] = 999
    mutated["rows"][0]["Issuer"] = "CORRUPT"
    after = engine.analyze({})
    assert after == original


@pytest.mark.parametrize(
    "bad_params",
    [
        "not-a-dict",
        {"unknown": 1},
        {"window": 20},
        {"window": "30"},
        {"threshold": True},
        {"threshold": "0"},
        {"threshold": float("nan")},
        {"threshold": float("inf")},
        {"threshold": 0.1},
        {"threshold": -2.25},
        {"threshold": 2.25},
        {"issuer": "MSFT"},
        {"issuer": 123},
        {"start": "2024-2-01"},
        {"start": "2024-02-30"},
        {"start": "2023-12-31"},
        {"end": "2025-12-31"},
        {"start": "2024-06-01", "end": "2024-05-01"},
    ],
)
def test_invalid_params_raise_value_error(bad_params):
    with pytest.raises(ValueError):
        engine.analyze(bad_params)
