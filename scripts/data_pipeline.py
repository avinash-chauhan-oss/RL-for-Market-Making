"""Download Binance USD-M futures BTCUSDT best quotes and trades and aggregate them to 1-second bars.

For each day we keep, per second:
  bid, ask (last best quote), mid, spread,
  buy_vol / sell_vol (aggressor side), n_buy / n_sell,
  min_sell_px: lowest price of seller-initiated trades (these hit resting bids),
  max_buy_px: highest price of buyer-initiated trades (these lift resting asks),
  bid_qty, ask_qty: best-level queue sizes at the end of the second,
  ofi: best-level order-flow imbalance (Cont, Kukanov & Stoikov 2014) summed over the second.
Raw zips are deleted after processing. Output: data/bars/YYYY-MM-DD.parquet

Usage: python scripts/data_pipeline.py 2024-03-04 2024-03-31
"""
import io
import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
import os
BAR_MS = int(os.environ.get("BAR_MS", "1000"))
BARS = ROOT / "data" / ("bars" if BAR_MS == 1000 else f"bars_{BAR_MS}ms")
BASE = "https://data.binance.vision/data/futures/um/daily"


def fetch(kind: str, day: str) -> pd.DataFrame:
    url = f"{BASE}/{kind}/BTCUSDT/BTCUSDT-{kind}-{day}.zip"
    path = RAW / f"{kind}-{day}-{BAR_MS}.zip"
    if not path.exists():
        tmp = path.with_suffix(".part")
        with urlopen(url, timeout=600) as r:
            tmp.write_bytes(r.read())
        tmp.rename(path)
    with zipfile.ZipFile(path) as z:
        name = z.namelist()[0]
        with z.open(name) as f:
            head = f.read(200).decode()
        has_header = not head[0].isdigit()
        with z.open(name) as f:
            df = pd.read_csv(f, header=0 if has_header else None)
    path.unlink()
    return df


def process(day: str):
    out = BARS / f"{day}.parquet"
    if out.exists():
        return
    bt = fetch("bookTicker", day)
    bt.columns = ["update_id", "bid", "bid_qty", "ask", "ask_qty", "tx_time", "event_time"][: bt.shape[1]]
    bt = bt.sort_values(["tx_time", "update_id"])
    b, bq, a, aq = (bt[c].to_numpy(float) for c in ["bid", "bid_qty", "ask", "ask_qty"])
    e = np.zeros(len(bt))
    e[1:] = (
        (b[1:] >= b[:-1]) * bq[1:] - (b[1:] <= b[:-1]) * bq[:-1]
        - (a[1:] <= a[:-1]) * aq[1:] + (a[1:] >= a[:-1]) * aq[:-1]
    )
    bt["ofi"] = e
    bt["sec"] = bt["tx_time"] // BAR_MS
    q = bt.groupby("sec").agg(bid=("bid", "last"), ask=("ask", "last"), bid_qty=("bid_qty", "last"),
                              ask_qty=("ask_qty", "last"), ofi=("ofi", "sum"))

    tr = fetch("aggTrades", day)
    tr.columns = ["agg_id", "price", "qty", "first_id", "last_id", "time", "is_buyer_maker"][: tr.shape[1]]
    tr["sec"] = tr["time"] // BAR_MS
    sell = tr[tr["is_buyer_maker"].astype(str).str.lower() == "true"]  # seller-initiated: hits bids
    buy = tr[tr["is_buyer_maker"].astype(str).str.lower() == "false"]
    s = sell.groupby("sec").agg(sell_vol=("qty", "sum"), n_sell=("qty", "size"), min_sell_px=("price", "min"))
    bb = buy.groupby("sec").agg(buy_vol=("qty", "sum"), n_buy=("qty", "size"), max_buy_px=("price", "max"))

    per_day = 86_400_000 // BAR_MS
    start = (q.index.min() // per_day) * per_day
    idx = pd.RangeIndex(start, start + per_day, name="sec")
    df = q.reindex(idx)
    df[["bid", "ask", "bid_qty", "ask_qty"]] = df[["bid", "ask", "bid_qty", "ask_qty"]].ffill().bfill()
    df["ofi"] = df["ofi"].fillna(0.0)
    df = df.join(s).join(bb)
    for c in ["sell_vol", "n_sell", "buy_vol", "n_buy"]:
        df[c] = df[c].fillna(0)
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    df["spread"] = df["ask"] - df["bid"]
    BARS.mkdir(parents=True, exist_ok=True)
    df.reset_index().to_parquet(out)
    print(day, len(df), "rows; mean spread", round(df["spread"].mean(), 3), "trades", int(df["n_buy"].sum() + df["n_sell"].sum()), flush=True)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    d0, d1 = (date.fromisoformat(x) for x in sys.argv[1:3])
    d = d0
    while d <= d1:
        try:
            process(d.isoformat())
        except Exception as ex:  # keep going; report the failed day
            print(d.isoformat(), "FAILED", repr(ex), flush=True)
        d += timedelta(days=1)
