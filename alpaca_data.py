import json
import os
import urllib.request
from datetime import datetime, timedelta

import pandas as pd

"""
Real-time(ish) stock prices via Alpaca's free IEX feed (one exchange's data,
not the full consolidated SIP tape - that needs a paid plan, ~$99/mo) - a
meaningful upgrade over yfinance's ~15-min-delayed quotes, at no cost.
Env vars are read lazily INSIDE the function, not at module import time,
since this module can get imported before bot.py's load_dotenv() runs.
"""


def get_alpaca_price(symbol: str):
    """Latest actual trade price for a US stock symbol, or None if Alpaca
    isn't configured, the symbol is crypto (different API, not wired here),
    or the request fails for any reason - callers must fall back to yfinance."""
    if "-USD" in symbol:
        return None
    key_id = os.getenv("ALPACA_API_KEY_ID")
    secret = os.getenv("ALPACA_SECRET_KEY")
    if not key_id or not secret:
        return None
    try:
        req = urllib.request.Request(
            f"https://data.alpaca.markets/v2/stocks/{symbol}/trades/latest",
            headers={"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
        return float(data["trade"]["p"])
    except Exception:
        return None


def get_alpaca_snapshots_bulk(symbols):
    """Latest trade price + previous daily close for many US stocks in ONE
    request. latestTrade includes pre-market / after-hours prints, so 'price'
    here IS the pre-market price during pre-market. Returns
    {symbol: {'price': float, 'prev_close': float|None}}; absent for symbols
    Alpaca doesn't return; {} if not configured / on failure.
    ponytail: prev_close uses prevDailyBar (last completed session) so a
    % change reads as the pre-market/intraday move vs the prior close."""
    key_id = os.getenv("ALPACA_API_KEY_ID")
    secret = os.getenv("ALPACA_SECRET_KEY")
    syms = [s for s in symbols if "-USD" not in s]
    if not key_id or not secret or not syms:
        return {}
    try:
        url = (f"https://data.alpaca.markets/v2/stocks/snapshots"
               f"?symbols={','.join(syms)}&feed=iex")
        req = urllib.request.Request(
            url, headers={"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read())
    except Exception:
        return {}

    snaps = data.get("snapshots", data)
    out = {}
    for sym, snap in (snaps or {}).items():
        if not isinstance(snap, dict):
            continue
        price = (snap.get("latestTrade") or {}).get("p")
        if price is None:
            continue
        prev = (snap.get("prevDailyBar") or snap.get("dailyBar") or {}).get("c")
        out[sym] = {"price": float(price), "prev_close": float(prev) if prev else None}
    return out


def get_alpaca_bars_bulk(symbols, days=200):
    """Daily OHLCV history for many US-stock symbols at once via Alpaca's free
    IEX feed - same shape callers get from yfinance (DataFrame with
    Open/High/Low/Close/Volume, DatetimeIndex), keyed by symbol. Returns {} if
    Alpaca isn't configured; any symbol Alpaca doesn't return just won't be a
    key in the result, so callers fall back to yfinance for those only. Avoids
    yfinance's rate-limit wall, which was silently dropping live opportunities
    (real liquid stocks coming back "possibly delisted" under load)."""
    key_id = os.getenv("ALPACA_API_KEY_ID")
    secret = os.getenv("ALPACA_SECRET_KEY")
    if not key_id or not secret:
        return {}
    headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}
    start = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
    syms = [s for s in symbols if "-USD" not in s]

    result = {}
    CHUNK = 200
    for i in range(0, len(syms), CHUNK):
        batch = syms[i:i + CHUNK]
        bars_by_symbol = {}
        page_token = None
        while True:
            url = (f"https://data.alpaca.markets/v2/stocks/bars?symbols={','.join(batch)}"
                   f"&timeframe=1Day&start={start}&feed=iex&limit=10000&adjustment=raw")
            if page_token:
                url += f"&page_token={page_token}"
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read())
            except Exception:
                break
            for sym, bars in (data.get("bars") or {}).items():
                bars_by_symbol.setdefault(sym, []).extend(bars)
            page_token = data.get("next_page_token")
            if not page_token:
                break

        for sym, bars in bars_by_symbol.items():
            if not bars:
                continue
            df = pd.DataFrame(bars)
            df["t"] = pd.to_datetime(df["t"])
            df = df.set_index("t").rename(
                columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"}
            )
            result[sym] = df[["Open", "High", "Low", "Close", "Volume"]]
    return result
