"""Pinned data inputs. Downloads run only during an explicit rebuild."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path

import httpx
import pyarrow.parquet as pq

HERE = Path(__file__).parent
RAW = HERE.parent / "data" / "raw"
DIGESTS = json.loads((HERE / "manifest.json").read_text())
HF = "https://huggingface.co/datasets/"
CALLS = (
    HF
    + "kurry/sp500_earnings_transcripts/resolve/8efb90f11a1b2e2df38ed0ece88fbf94602e9a82/default/train/0000.parquet"
)
TRAIN = (
    HF
    + "zeroshot/twitter-financial-news-sentiment/resolve/b02e6b2a4decd7514b454f91e35399ab9631c9a7/"
)
STOCK = (
    HF
    + "AmirTrader/YahooFinance/resolve/998c54447b17ef7d511301835c65927a8c3559b4/data/daily/"
)
SPY = (
    HF
    + "Xmm/stock-data-dataset/resolve/8b2fbae398b3a9a16414b994b7a2b8169151511f/SPY/train-00000-of-00001.parquet"
)
# Inclusive byte offsets for the footer and symbol through content columns.
RANGES = {
    "tail": (1789803294, 1790003293),
    "calls-0.bin": (0, 8491078),
    "calls-1.bin": (16669768, 24648010),
    "calls-2.bin": (32224771, 40325813),
}


def fetch(name, client, offline=False, folder=RAW):
    path = folder / name
    expected = DIGESTS[name]
    if path.exists() and sha256(path.read_bytes()).hexdigest() == expected:
        return
    if offline:
        raise ValueError(f"Missing or corrupt cache entry: {name}. Rebuild online.")
    headers = {}
    if name in RANGES:
        start, end = RANGES[name]
        headers["Range"] = f"bytes={start}-{end}"
        url = CALLS
    elif name.endswith(".csv"):
        url = TRAIN + name
    else:
        url = SPY if name == "SPY.parquet" else STOCK + name
    for attempt in range(3):
        try:
            with client.stream("GET", url, headers=headers) as response:
                response.raise_for_status()
                if headers and response.status_code != 206:
                    raise ValueError("Server did not honor byte range")
                data = bytearray()
                for chunk in response.iter_bytes():
                    data.extend(chunk)
                    if len(data) > 10_000_000:
                        raise ValueError("Unexpected download size")
            if sha256(data).hexdigest() != expected:
                raise ValueError("SHA-256 mismatch")
            temp = path.with_suffix(path.suffix + ".part")
            temp.write_bytes(data)
            temp.replace(path)
            return
        except (httpx.HTTPError, ValueError) as exc:
            if attempt == 2:
                raise ValueError(f"Cannot verify input {name}") from exc
            time.sleep(2**attempt)


def sync(offline):
    RAW.mkdir(parents=True, exist_ok=True)
    with (
        httpx.Client(timeout=45, follow_redirects=True) as client,
        ThreadPoolExecutor(3) as pool,
    ):
        list(pool.map(lambda name: fetch(name, client, offline), DIGESTS))


def call_rows():
    metadata = pq.read_metadata(RAW / "tail")
    for i in range(3):
        name = f"calls-{i}.bin"
        # Parquet offsets are absolute. The highest offset here is below 41 MB.
        stream = BytesIO()
        stream.seek(RANGES[name][0])
        stream.write((RAW / name).read_bytes())
        stream.seek(0)
        table = pq.ParquetFile(stream, metadata=metadata).read_row_group(
            i, columns=["symbol", "year", "quarter", "date", "content"]
        )
        if table.num_rows != 300:
            raise ValueError("Unexpected transcript block")
        yield from table.to_pylist()


def prices(symbol):
    # Xmm calls this field Adj Close. Its values match SPY price closes.
    day_key, price_key = ("Date", "Adj Close") if symbol == "SPY" else ("date", "close")
    table = pq.read_table(RAW / f"{symbol}.parquet", columns=[day_key, price_key])
    result = {}
    for row in table.to_pylist():
        day = date.fromisoformat(str(row[day_key])).isoformat()
        if not "2023-01-01" <= day <= "2025-06-13":
            continue
        price = row[price_key]
        if day in result or not isfinite(price) or price <= 0:
            raise ValueError(f"Invalid {symbol} close on {day}")
        result[day] = price
    if symbol == "SPY" and len(result) != 614:
        raise ValueError("Incomplete benchmark calendar")
    return result
