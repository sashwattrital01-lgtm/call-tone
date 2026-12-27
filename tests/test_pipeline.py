"""Tests for data integrity, timing/leakage guards, model helpers, and offline caching."""

import json
from hashlib import sha256
from pathlib import Path

import httpx
import pytest

from engine import build, model, sources

ROOT = Path(__file__).parent.parent
STUDY = json.loads((ROOT / "data" / "study.json").read_text(encoding="utf8"))
HAS_RAW = (ROOT / "data" / "raw" / "sent_train.csv").exists()


def test_study_reconciliation_and_no_transcript_text():
    eda = STUDY["eda"]
    cal = STUDY["calibration"]
    events = STUDY["events"]
    assert (
        len(events) + cal["calls"] + sum(eda["skipped"].values()) == eda["input_rows"]
    )
    assert eda["input_rows"] == 900
    assert cal["calls"] == 161
    assert len(events) == 231
    assert eda["skipped"]["ambiguous_time"] == 14
    assert eda["skipped"]["incomplete_path"] == 1
    assert eda["skipped"]["duplicate"] == 0
    assert eda["skipped"]["missing_ticker"] == 0

    # Strict holdout separation and no duplicate (issuer, date) events.
    keys = [(e["symbol"], e["date"]) for e in events]
    assert len(keys) == len(set(keys))
    assert events == sorted(events, key=lambda e: (e["date"], e["symbol"]))
    for e in events:
        assert "2024-01-01" <= e["date"] <= "2025-05-15"
        assert "A" <= e["symbol"] <= "ARE"
        assert e["date"] < e["entry"]
        assert len(e["stock"]) == 20 and len(e["spy"]) == 20
        assert set(e) == {
            "symbol",
            "date",
            "sentences",
            "uncovered",
            "tone",
            "z",
            "entry",
            "stock",
            "spy",
        }
        expected_z = (e["tone"] - cal["mean"]) / cal["sd"]
        assert e["z"] == pytest.approx(expected_z, abs=1e-5)

    # Confirm no long text payloads (transcripts) exist inside study.json.
    for e in events:
        for val in e.values():
            if isinstance(val, str):
                assert len(val) <= 10


def test_label_metrics_consistency():
    labels = STUDY["labels"]
    cm = labels["classifier"]["confusion"]
    total = sum(sum(row) for row in cm)
    assert total == labels["validation"]["used"]
    assert labels["classifier"]["macro_f1"] > labels["majority"]["macro_f1"]
    assert labels["classifier"]["accuracy"] > labels["majority"]["accuracy"]
    assert labels["validation"]["overlap"] > 0


def test_select_filters_timing_scope_blanks_and_duplicates():
    text_a = (
        "Revenue expanded sharply across every operating segment this quarter. " * 5
    ).strip()
    text_b = (
        "Operating margins remained stable while capital spending declined. " * 5
    ).strip()
    rows = [
        # Valid call
        {
            "symbol": "AAPL",
            "year": 2024,
            "quarter": 1,
            "date": "2024-02-01 17:00:00",
            "content": text_a,
        },
        # Duplicate by (symbol, day)
        {
            "symbol": "AAPL",
            "year": 2024,
            "quarter": 2,
            "date": "2024-02-01 16:00:00",
            "content": text_b,
        },
        # Duplicate by (symbol, year, quarter)
        {
            "symbol": "AAPL",
            "year": 2024,
            "quarter": 1,
            "date": "2024-02-02 10:00:00",
            "content": text_b,
        },
        # Duplicate by normalized text across another issuer
        {
            "symbol": "ABT",
            "year": 2024,
            "quarter": 1,
            "date": "2024-04-17 09:00:00",
            "content": text_a.upper(),
        },
        # Abbott Q4 2023 late-night timestamp (day before issuer-confirmed call)
        {
            "symbol": "ABT",
            "year": 2023,
            "quarter": 4,
            "date": "2024-01-23 23:15:00",
            "content": text_b,
        },
        # Early-morning timestamp (< 06:00)
        {
            "symbol": "ADM",
            "year": 2023,
            "quarter": 1,
            "date": "2023-04-25 02:00:00",
            "content": text_b,
        },
        # Evening timestamp (>= 19:00)
        {
            "symbol": "AMGN",
            "year": 2024,
            "quarter": 1,
            "date": "2024-05-01 19:00:00",
            "content": text_b,
        },
        # Weekend timestamp (Saturday)
        {
            "symbol": "AMD",
            "year": 2024,
            "quarter": 1,
            "date": "2024-05-04 10:00:00",
            "content": text_b,
        },
        # Outside ticker boundary A..ARE
        {
            "symbol": "ATO",
            "year": 2024,
            "quarter": 1,
            "date": "2024-05-09 10:00:00",
            "content": text_b,
        },
        # Outside date window
        {
            "symbol": "A",
            "year": 2022,
            "quarter": 4,
            "date": "2022-11-21 16:30:00",
            "content": text_b,
        },
        # Blank text
        {
            "symbol": "A",
            "year": 2024,
            "quarter": 1,
            "date": "2024-02-27 16:30:00",
            "content": "   ",
        },
        # Valid boundary hour 06:00
        {
            "symbol": "ARE",
            "year": 2024,
            "quarter": 1,
            "date": "2024-01-30 06:00:00",
            "content": text_b,
        },
    ]
    from collections import Counter

    skipped = Counter()
    kept = list(build.select(rows, skipped))
    assert [(s, d) for s, d, _ in kept] == [
        ("AAPL", "2024-02-01"),
        ("ARE", "2024-01-30"),
    ]
    assert skipped == {
        "duplicate": 3,
        "ambiguous_time": 4,
        "partial_boundary_ticker": 1,
        "outside_dates": 1,
        "blank_text": 1,
    }


def test_event_path_uses_strict_next_session_and_rejects_gaps():
    calendar = [
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
        "2024-01-05",
        "2024-01-08",
    ]
    stock = {
        "2024-01-02": 100.0,
        "2024-01-03": 100.0,
        "2024-01-04": 105.0,
        "2024-01-05": 110.0,
        "2024-01-08": 102.0,
    }
    market = {
        "2024-01-02": 500.0,
        "2024-01-03": 500.0,
        "2024-01-04": 505.0,
        "2024-01-05": 510.0,
        "2024-01-08": 505.0,
    }
    # Call on 2024-01-02 enters on 2024-01-03 close (strictly after call date).
    path = build.event_path("2024-01-02", calendar, stock, market, horizon=2)
    assert path == {"entry": "2024-01-03", "stock": [5.0, 10.0], "spy": [1.0, 2.0]}

    # Missing benchmark-session stock observation must return None (never shift window).
    gapped = {k: v for k, v in stock.items() if k != "2024-01-04"}
    assert build.event_path("2024-01-02", calendar, gapped, market, horizon=2) is None

    # Insufficient post-entry sessions returns None.
    assert build.event_path("2024-01-04", calendar, stock, market, horizon=2) is None


def test_calibration_excludes_holdout_and_guards_degenerate():
    scored = [
        {"date": "2023-03-01", "tone": 2.0},
        {"date": "2023-09-01", "tone": 6.0},
        {"date": "2024-02-01", "tone": 100.0},  # Must not leak into calibration.
    ]
    cal = build.calibration(scored)
    assert cal == {"calls": 2, "mean": 4.0, "sd": 2.0}

    with pytest.raises(ValueError):
        build.calibration([{"date": "2023-03-01", "tone": 1.0}])
    with pytest.raises(ValueError):
        build.calibration(
            [
                {"date": "2023-03-01", "tone": 1.0},
                {"date": "2023-06-01", "tone": 1.0},
            ]
        )


def test_split_labels_deduplicates_drops_conflicts_and_overlap():
    rows = [
        {"text": "$AAPL gains strongly https://t.co/abc", "label": "1"},
        {"text": "$MSFT gains strongly https://t.co/xyz", "label": "1"},  # Repeated
        {"text": "Flat guidance issued", "label": "0"},
        {"text": "flat guidance issued!", "label": "1"},  # Conflict -> both dropped
        {"text": "$SPY https://t.co/only", "label": "2"},  # Empty after cleaning
    ]
    unique, counts = model.split_labels(rows)
    assert unique == {"gains strongly": 1}
    assert counts == {
        "raw": 5,
        "repeated": 2,  # Same-label repeat + conflicting-label repeat
        "empty": 1,
        "conflicts": 1,
        "used": 1,
    }

    val_rows = [
        {"text": "Gains strongly!", "label": "1"},  # Overlaps train
        {"text": "Shares drop on weaker demand", "label": "0"},
    ]
    val, vcounts = model.split_labels(val_rows, excluded=unique)
    assert val == {"shares drop on weaker demand": 0}
    assert vcounts["overlap"] == 1 and vcounts["used"] == 1

    with pytest.raises(ValueError):
        model.split_labels([{"text": "hello world", "label": "9"}])


def test_sentences_strip_speaker_labels_and_score_enforces_minimum():
    transcript = (
        "CEO: Our quarterly operating revenue grew strongly across every region.\n"
        "Analyst: Could you share more details on margin expansion next year?\n"
        "Too short."
    )
    parsed = list(model.sentences(transcript))
    assert len(parsed) == 2
    assert not parsed[0].startswith("ceo")
    assert not parsed[1].startswith("analyst")

    class _DummyVec:
        def transform(self, texts):
            import scipy.sparse as sp

            return sp.csr_matrix([[1.0]] * len(texts))

    class _DummyClf:
        def predict_proba(self, matrix):
            import numpy as np

            # bearish=0.2, bullish=0.5, neutral=0.3 -> +30.0 tone
            return np.tile([0.2, 0.5, 0.3], (matrix.shape[0], 1))

    dummy = (_DummyVec(), _DummyClf())
    assert model.score(dummy, transcript) is None  # < 30 known sentences

    long_transcript = "\n".join(
        f"Speaker: Revenue expanded steadily in segment number {i} this quarter."
        for i in range(30)
    )
    scored = model.score(dummy, long_transcript)
    assert scored == {"sentences": 30, "uncovered": 0, "tone": 30.0}


def test_fetch_offline_and_validation_guards(tmp_path, monkeypatch):
    name = "sample.csv"
    payload = b"text,label\nhello world,1\n"
    monkeypatch.setitem(sources.DIGESTS, name, sha256(payload).hexdigest())

    # Missing file offline raises ValueError.
    with httpx.Client() as client:
        with pytest.raises(ValueError, match="Missing or corrupt"):
            sources.fetch(name, client, offline=True, folder=tmp_path)

        # Corrupt cache offline raises ValueError.
        (tmp_path / name).write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="Missing or corrupt"):
            sources.fetch(name, client, offline=True, folder=tmp_path)

    # Online SHA-256 mismatch is rejected and does not leave a final file.
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    monkeypatch.setattr(sources.time, "sleep", lambda _: None)
    bad_transport = httpx.MockTransport(lambda req: httpx.Response(200, content=b"bad"))
    with (
        httpx.Client(transport=bad_transport) as client,
        pytest.raises(ValueError, match="Cannot verify input"),
    ):
        sources.fetch(name, client, offline=False, folder=bad_dir)
    assert not (bad_dir / name).exists()

    # Valid online download writes atomically and validates cached reuse offline.
    good_dir = tmp_path / "good"
    good_dir.mkdir()
    good_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, content=payload)
    )
    with httpx.Client(transport=good_transport) as client:
        sources.fetch(name, client, offline=False, folder=good_dir)
        assert (good_dir / name).read_bytes() == payload
        sources.fetch(name, client, offline=True, folder=good_dir)

    # Range-request entry rejects non-206 status.
    range_name = "tail"
    monkeypatch.setitem(sources.DIGESTS, range_name, sha256(payload).hexdigest())
    range_dir = tmp_path / "range"
    range_dir.mkdir()
    non_206 = httpx.MockTransport(lambda req: httpx.Response(200, content=payload))
    with (
        httpx.Client(transport=non_206) as client,
        pytest.raises(ValueError, match="Cannot verify input"),
    ):
        sources.fetch(range_name, client, offline=False, folder=range_dir)


@pytest.mark.skipif(not HAS_RAW, reason="raw cache not present in clean checkout")
def test_offline_rebuild_matches_committed_study():
    rebuilt = build.build(offline=True)
    assert rebuilt == STUDY
