import json
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).parent
DATA = Path(os.getenv("DATA_DIR", "/data"))
DATA.mkdir(parents=True, exist_ok=True)
CONFIG, CACHE = DATA / "watchlist.json", DATA / "cache.json"
if not CONFIG.exists():
    shutil.copy(BASE / "watchlist.default.json", CONFIG)
REFRESH_MIN = int(os.getenv("REFRESH_MINUTES", "30"))
HISTORY = os.getenv("HISTORY_PERIOD", "max")
PC_BASIS = os.getenv("PC_BASIS", "eq_etp_w")  # equity, total, total_w, eq_etp_w, eq_etp_avg
DEFAULTS = {"pivot_window": 5, "lookback": 252, "cluster_pct": 1.5,
            "min_touches": 2, "breach_buffer_pct": 1.0, "breach_recent_days": 20,
            "swing_atr_mult": 1.5, "structure": "swing", "vix_bands": [15, 20, 30],
            "pc_equity_bands": [0.65, 0.78, 0.86], "pc_total_bands": [0.80, 1.00, 1.10]}


# ---- Signals --------------------------------------------------------------
# Each takes (daily OHLC DataFrame, settings) and returns
# {"level": "good" | "warn" | "bad" | "na", "label": str, "detail": str}.
# To add a column, write another function and register it in SIGNALS below.

def sma200(df, s):
    c = df["Close"]
    sma = c.rolling(200).mean()
    if sma.notna().sum() < 2:
        return {"level": "na", "label": "No data", "detail": "needs 200 days of history"}
    above = (c > sma)[sma.notna()]
    cur = bool(above.iloc[-1])
    diff = np.where(above.values != cur)[0]
    days = len(above) - 1 - (diff[-1] if len(diff) else -1)  # bars on this side of the SMA
    pct = (c.iloc[-1] / sma.iloc[-1] - 1) * 100
    prev = sma.iloc[-21]
    slope = "rising" if sma.iloc[-1] > prev else "falling" if sma.iloc[-1] < prev else "flat"
    fresh = days <= 5
    if cur:
        label, level = ("Just reclaimed", "warn") if fresh else ("Above", "good")
    else:
        label, level = ("Just broke", "bad") if fresh else ("Below", "bad")
    cross = (f"crossed {days - 1}d ago" if len(diff) and days > 1
             else "crossed today" if len(diff) else f"no cross in {days}d")
    return {"level": level, "label": label,
            "detail": f"{pct:+.1f}% from {sma.iloc[-1]:.2f}, {cross}, SMA {slope}"}


def _tag(t):
    return "manual" if t == 0 else f"{t} touches"


def support(df, s):
    w, lb = s["pivot_window"], s["lookback"]
    lows, closes = df["Low"].values[-lb:], df["Close"].values[-lb:]
    n = len(lows)
    if n < 4 * w:
        return {"level": "na", "label": "No data", "detail": "not enough history"}
    # Swing lows, then cluster nearby ones into levels; touches = swing lows in the cluster
    pivots = sorted(p for _, p in _swings(df, s, False))
    clusters = []
    for p in pivots:
        if clusters and p <= clusters[-1][0] * (1 + s["cluster_pct"] / 100):
            clusters[-1].append(p)
        else:
            clusters.append([p])
    if s.get("support"):  # manual override replaces auto-detection for this ticker
        levels = [(float(x), 0) for x in s["support"]]
    else:
        levels = [(float(np.mean(c)), len(c)) for c in clusters if len(c) >= s["min_touches"]]
    levels += [(float(x), 0) for x in s.get("support_add", [])]  # manual extras on top of auto
    px, buf = closes[-1], 1 - s["breach_buffer_pct"] / 100
    broken = [l for l in levels if px < l[0] * buf]
    intact = [l for l in levels if px >= l[0] * buf]
    if broken:
        lvl, t = min(broken)  # nearest level above price
        days = 0
        for x in closes[::-1]:
            if x >= lvl * buf:
                break
            days += 1
        if days <= s["breach_recent_days"]:
            return {"level": "bad", "label": "Breached",
                    "detail": f"{lvl:.2f} ({_tag(t)}), closed below {days}d"}
    if intact:
        lvl, t = max(intact)  # nearest level below price
        d = (px / lvl - 1) * 100
        return {"level": "good" if d > 3 else "warn", "label": "Holding",
                "detail": f"{lvl:.2f} ({_tag(t)}), {d:.1f}% above"}
    return {"level": "na", "label": "No level", "detail": "no confirmed support"}


def _swings(df, s, hi):
    """Swing highs (hi=True) or lows as (bar index, price) within the lookback.
    A swing normally needs pivot_window bars on both sides. One too close to the latest bar for
    that is accepted once price has moved away from it by swing_atr_mult x ATR."""
    w, mult = s["pivot_window"], s["swing_atr_mult"]
    d = df.iloc[-s["lookback"]:]
    h, l, c = d["High"].values, d["Low"].values, d["Close"].values
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    atr = pd.Series(tr).rolling(14, min_periods=1).mean().values
    v, x, y = (h, -h, -l) if hi else (l, l, h)  # look for lows of x; y is the opposite side
    pts = []
    for i in range(w, len(x) - 1):
        right = x[i + 1:i + w + 1]
        if x[i] > x[i - w:i].min() or x[i] > right.min():
            continue
        if len(right) < w and y[i + 1:].max() - x[i] < mult * atr[i]:
            continue  # too close to the latest bar to confirm by bars, and no big enough reversal yet
        if pts and i - pts[-1][0] <= w:  # equal or nearby extremes count once, keeping the more extreme
            if x[i] < x[pts[-1][0]]:
                pts[-1] = (i, v[i])
            continue
        pts.append((i, v[i]))
    return pts


def _structure(df, s, hi):
    v = df["High" if hi else "Low"].values
    if s.get("structure") == "swing":
        v = v[-s["lookback"]:]
        pts = _swings(df, s, hi)
        if len(pts) < 2:
            return {"level": "na", "label": "No data", "detail": "not enough swings"}
        (_, a), (i, b) = pts[-2], pts[-1]
        if hi:  # latest swing high is below the one before, and price has not taken it out
            yes = bool(b < a and v[i:].max() <= b)
            detail = f"swing high {b:.2f} vs {a:.2f} before"
        else:  # latest swing low is below the one before, or price is undercutting it now
            yes = bool(b < a or v[-1] < b)
            detail = f"swing low {b:.2f} vs {a:.2f} before" + (f", now {v[-1]:.2f}" if v[-1] < b else "")
    else:  # latest daily bar vs the previous one
        a, b = v[-2], v[-1]
        yes = bool(b < a)
        detail = f"{b:.2f} vs {a:.2f} prior bar"
    return {"level": "warn" if yes else "na", "label": "Yes" if yes else "No", "flag": yes,
            "detail": detail}


SIGNALS = {"200d SMA": sma200, "Support": support,
           "Lower high": lambda df, s: _structure(df, s, True),
           "Lower low": lambda df, s: _structure(df, s, False)}


# ---- Data + refresh ---------------------------------------------------------
# Market-wide tiles (shown above the table). Each takes settings and returns
# {"name", "value", "label", "level", "detail"}. Register new ones in MARKET.
def vix(s, frames, asof=None):
    df = frames.get("^VIX")
    if df is None or len(df) < 2:
        return {"name": "VIX", "value": "n/a", "label": "No data", "level": "na", "detail": ""}
    c = df["Close"]
    v, chg = float(c.iloc[-1]), float(c.iloc[-1] / c.iloc[-2] - 1) * 100
    lo, mid, hi = s["vix_bands"]
    label, level = (("Complacent", "warn") if v < lo else ("Normal", "na") if v < mid
                    else ("Elevated", "warn") if v < hi else ("Fear", "bad"))
    return {"name": "VIX", "value": f"{v:.2f}", "label": label, "level": level,
            "detail": f"{chg:+.1f}% on the day, {df.index[-1].date()}"}


PC_FILE = DATA / "putcall.json"
PC = {}  # "YYYY-MM-DD" -> {"EQUITY": ratio, "TOTAL": ratio}; {} means Cboe had no data that day
try:
    PC.update(json.loads(PC_FILE.read_text()))
except Exception:
    pass


def cboe_urls(d):
    return (f"https://cdn.cboe.com/data/us/options/market_statistics/daily/{d}_daily_options",
            f"https://www.cboe.com/us/options/market_statistics/daily/?dt={d}")


def http_get(url, tries=3):
    """GET with a couple of retries, since a container's DNS lookups can fail transiently."""
    for k in range(tries):
        try:
            return requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        except requests.exceptions.ConnectionError:
            if k == tries - 1:
                raise
            time.sleep(1 + k)


SECTIONS = {"EQUITY": "EQUITY OPTIONS", "ETP": "EXCHANGE TRADED PRODUCTS(?! PUT)", "ALL": "SUM OF ALL PRODUCTS"}


def cboe_day(d):
    """Cboe put/call data for one date: ratios plus call/put volumes per product.
    {} if Cboe has none, None if it could not be reached."""
    reached = False
    for url in cboe_urls(d):
        try:
            r = http_get(url)
            if r.status_code != 200:
                print(f"cboe {d}: HTTP {r.status_code} from {url.split('/')[2]}", flush=True)
                continue
            reached = True
            text = re.sub(r"<[^>]+>", " ", r.text)
            out = {}
            for key in ("EQUITY", "TOTAL"):
                m = re.search(key + r" PUT/CALL RATIO[^0-9]{0,80}([0-9]+\.[0-9]+)", text)
                if m and float(m.group(1)) > 0:
                    out[key] = float(m.group(1))
            vol = {}
            for key, head in SECTIONS.items():
                m = re.search(head + r".{0,160}?VOLUME[^0-9]{0,40}([0-9,]+)[^0-9]{1,40}([0-9,]+)", text, re.S)
                if m:
                    vol[key] = [int(m.group(1).replace(",", "")), int(m.group(2).replace(",", ""))]  # call, put
            if out:
                out["V"] = vol
                print(f"cboe {d} ok via {url.split('/')[2]}", flush=True)
                return out
        except Exception as e:
            print(f"cboe {d} failed: {e}", flush=True)
    return {} if reached else None


def pc_fill(upto, n=8):
    """Weekdays up to a date (oldest first), with their put/call ratios loaded into PC."""
    d, days = datetime.strptime(upto, "%Y-%m-%d").date(), []
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d.isoformat())
        d -= timedelta(days=1)
    days.reverse()
    cutoff = (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()
    need = [x for x in days if x not in PC or x >= cutoff or (PC[x] and "V" not in PC[x])]  # recent days can still change
    if need:
        with ThreadPoolExecutor(2) as ex:
            for x, v in zip(need, ex.map(cboe_day, need)):
                if v is not None:
                    PC[x] = v
        try:
            PC_FILE.write_text(json.dumps(PC))
        except Exception:
            pass
    return days


def pc_tile(name, key, avg, bands, asof):
    days = pc_fill(asof or datetime.now(timezone.utc).date().isoformat())
    got = [(d, PC[d][key]) for d in days if PC.get(d, {}).get(key)]
    if not got:
        return {"name": name, "value": "n/a", "label": "No data", "level": "na",
                "detail": "could not read Cboe data"}
    vals = [v for _, v in got][-5:]
    mean = sum(vals) / len(vals)
    shown = mean if avg else vals[-1]
    lo, mid, hi = bands
    label, level = (("Complacent", "warn") if shown < lo else ("Normal", "na") if shown < mid
                    else ("Elevated", "warn") if shown < hi else ("Fear", "bad"))
    detail = (f"{len(vals)}-day avg to {got[-1][0]}, latest {vals[-1]:.2f}" if avg
              else f"{got[-1][0]}, 5-day avg {mean:.2f}")
    return {"name": name, "value": f"{shown:.2f}", "label": label, "level": level, "detail": detail}


def pc_candidates(days):
    """Variants of the 5-day put/call ratio over the last 5 days that have Cboe data."""
    rows = [(d, PC[d]) for d in days if PC.get(d, {}).get("EQUITY")][-5:]
    if not rows:
        return {}
    mean = lambda xs: sum(xs) / len(xs)
    out = {"asof": rows[-1][0], "equity": mean([r["EQUITY"] for _, r in rows])}
    tot = [r["TOTAL"] for _, r in rows if "TOTAL" in r]
    if tot:
        out["total"] = mean(tot)
    vs = [r.get("V", {}) for _, r in rows]
    if all("ALL" in v for v in vs):
        out["total_w"] = sum(v["ALL"][1] for v in vs) / sum(v["ALL"][0] for v in vs)
    if all("EQUITY" in v and "ETP" in v for v in vs):
        c = [v["EQUITY"][0] + v["ETP"][0] for v in vs]
        p = [v["EQUITY"][1] + v["ETP"][1] for v in vs]
        out["eq_etp_w"] = sum(p) / sum(c)
        out["eq_etp_avg"] = mean([a / b for a, b in zip(p, c)])
    return out


def pc_cnn(s, frames, asof=None):
    cand = pc_candidates(pc_fill(asof or datetime.now(timezone.utc).date().isoformat()))
    basis = PC_BASIS if PC_BASIS in cand else "equity"  # falls back if volumes could not be read
    name = "P/C 5d avg (CNN-style)"
    if basis not in cand:
        return {"name": name, "value": "n/a", "label": "No data", "level": "na",
                "detail": "could not read Cboe data"}
    v, (lo, mid, hi) = cand[basis], s["pc_equity_bands"]
    label, level = (("Complacent", "warn") if v < lo else ("Normal", "na") if v < mid
                    else ("Elevated", "warn") if v < hi else ("Fear", "bad"))
    return {"name": name, "value": f"{v:.2f}", "label": label, "level": level,
            "detail": f"{basis.replace('_', ' ')}, 5 days to {cand['asof']}"}


def pc_total(s, frames, asof=None):
    return pc_tile("P/C total", "TOTAL", False, s["pc_total_bands"], asof)


MARKET = [vix, pc_cnn, pc_total]
state = {"updated": None, "columns": list(SIGNALS), "market": [], "rows": []}
lock = threading.Lock()
FRAMES = {}  # last fetched price history per symbol, used for the as-of view


def fetch(sym):
    try:
        t = yf.Ticker(sym)
        df = t.history(period=HISTORY, interval="1d", auto_adjust=False).dropna(subset=["Close"])
        try:  # the long request can lag by a bar; a short one often has the newest
            r = t.history(period="5d", interval="1d", auto_adjust=False).dropna(subset=["Close"])
            if len(df) and len(r):
                df = pd.concat([df, r[r.index > df.index[-1]]])
        except Exception:
            pass
        return sym, (df if len(df) else None)
    except Exception as e:
        print(f"fetch {sym} failed: {e}", flush=True)
        return sym, None


def build_row(sym, name, df, settings):
    c = df["Close"]
    row = {"symbol": sym, "name": name, "price": round(float(c.iloc[-1]), 2),
           "chg": round(float(c.iloc[-1] / c.iloc[-2] - 1) * 100, 2) if len(c) > 1 else 0,
           "asof": str(df.index[-1].date()), "signals": {}}
    for key, fn in SIGNALS.items():
        try:
            res = fn(df, settings)
            res.setdefault("flag", res["level"] == "bad")
            row["signals"][key] = res
        except Exception as e:
            row["signals"][key] = {"level": "na", "label": "Error", "detail": str(e)}
    return row


def make_state(frames, items, settings, asof=None):
    if asof:  # historical view: pretend the data ends on that date
        frames = {k: v.loc[:asof] for k, v in frames.items()}
    rows = []
    for i in items:
        df, name = frames.get(i["symbol"]), i.get("name", "")
        if df is None or len(df) < 30:
            rows.append({"symbol": i["symbol"], "name": name, "price": None, "chg": None, "signals": {}})
        else:
            manual = {k: i[k] for k in ("support", "support_add") if k in i}
            rows.append(build_row(i["symbol"], name, df, {**settings, **manual}))
    market = []
    for fn in MARKET:
        try:
            market.append(fn(settings, frames, asof))
        except Exception as e:
            market.append({"name": fn.__name__.upper(), "value": "n/a", "label": "Error",
                           "level": "na", "detail": str(e)})
    return {"columns": list(SIGNALS), "market": market, "rows": rows}


def load_config():
    cfg = json.loads(CONFIG.read_text())
    settings = {**DEFAULTS, **cfg.get("settings", {})}
    items = [t if isinstance(t, dict) else {"symbol": t} for t in cfg["tickers"]]
    return settings, items


def refresh():
    settings, items = load_config()
    symbols = list(dict.fromkeys([i["symbol"] for i in items] + ["^VIX"]))
    with ThreadPoolExecutor(8) as ex:
        data = {k: v for k, v in ex.map(fetch, symbols) if v is not None}
    new = make_state(data, items, settings)  # network lookups happen here, outside the lock
    with lock:
        FRAMES.clear()
        FRAMES.update(data)
        state.update(updated=datetime.now(timezone.utc).isoformat(), **new)
        CACHE.write_text(json.dumps(state))


def loop():
    while True:
        try:
            refresh()
        except Exception as e:
            print(f"refresh failed: {e}", flush=True)
        time.sleep(REFRESH_MIN * 60)


app = FastAPI()


@app.on_event("startup")
def start():
    try:
        state.update(json.loads(CACHE.read_text()))
    except Exception:
        pass
    threading.Thread(target=loop, daemon=True).start()


@app.get("/api/data")
def get_data(asof: Optional[str] = None):
    if not asof:
        with lock:
            return state
    try:
        datetime.strptime(asof, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(400, "asof must look like 2020-03-23")
    settings, items = load_config()
    with lock:
        frames, updated = dict(FRAMES), state["updated"]
    if not frames:  # still loading after a restart
        return {"updated": None, "columns": list(SIGNALS), "market": [], "rows": []}
    return {"updated": updated, "asof": asof, **make_state(frames, items, settings, asof)}


@app.post("/api/refresh")
def force_refresh():
    threading.Thread(target=refresh, daemon=True).start()
    return {"ok": True}


@app.get("/api/debug/{symbol}")
def debug(symbol: str):
    """Raw last bars for both requests, to see exactly what Yahoo returned."""
    t, out = yf.Ticker(symbol), {"yfinance": yf.__version__}
    for p in (HISTORY, "5d"):
        try:
            out[p] = t.history(period=p, interval="1d", auto_adjust=False).tail(4).reset_index().astype(str).to_dict("records")
        except Exception as e:
            out[p] = str(e)
    return out


CNN_READINGS = {"2025-12-15": 0.60, "2026-04-02": 0.95, "2026-04-08": 0.95, "2026-06-03": 0.58,
                "2026-06-29": 0.85, "2026-11-18": 0.88, "2026-11-19": 0.90, "2026-11-20": 0.94,
                "2026-11-23": 0.91, "2026-11-24": 0.90, "2026-11-25": 0.92, "2026-11-27": 0.86}
CANDS = ("equity", "total", "total_w", "eq_etp_w", "eq_etp_avg")


@app.get("/api/debug/pc/fit")
def debug_pc_fit():
    """Score each put/call variant against CNN's published 5-day values. Slow the first time."""
    rows, errs = [], {k: [] for k in CANDS}
    for d, cnn in sorted(CNN_READINGS.items()):
        cand = pc_candidates(pc_fill(d, n=9))
        row = {"date": d, "cnn": cnn}
        for k in CANDS:
            if k in cand:
                row[k] = round(cand[k], 3)
                errs[k].append(abs(cand[k] - cnn))
        rows.append(row)
    summary = {k: {"mean_abs_error": round(sum(v) / len(v), 3), "dates": len(v)} for k, v in errs.items() if v}
    sample = None
    try:
        r = requests.get(cboe_urls("2026-11-20")[1], headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        t = re.sub(r"<[^>]+>", " ", r.text)
        i = t.find("EQUITY OPTIONS")
        sample = re.sub(r"\s+", " ", t[i:i + 1500]) if i >= 0 else None
    except Exception as e:
        sample = str(e)
    return {"summary": summary, "rows": rows, "sample_text": sample}


@app.get("/api/debug/pc/{d}")
def debug_pc(d: str):
    """What Cboe returned for one date, to check the put/call parsing."""
    try:
        datetime.strptime(d, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(400, "date must look like 2026-11-20")
    out = {}
    for url in cboe_urls(d):
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            i = r.text.find("PUT/CALL RATIO")
            out[url] = {"status": r.status_code, "bytes": len(r.text),
                        "around_ratio": r.text[max(0, i - 80):i + 200] if i >= 0 else None}
        except Exception as e:
            out[url] = str(e)
    out["parsed"] = cboe_day(d)
    return out


NAMES = {"ES=F": "E-mini S&P 500", "NQ=F": "E-mini Nasdaq 100"}


class TickerIn(BaseModel):
    symbol: str = Field(pattern=r"^[A-Za-z0-9.\-^=/]{1,15}$")
    name: str = Field("", max_length=60)
    support: Optional[List[float]] = None
    support_add: Optional[List[float]] = None


class SettingsIn(BaseModel):
    pivot_window: int = Field(5, ge=1, le=30)
    swing_atr_mult: float = Field(1.5, ge=0.5, le=10)
    lookback: int = Field(252, ge=60, le=1000)
    cluster_pct: float = Field(1.5, gt=0, le=10)
    min_touches: int = Field(2, ge=1, le=10)
    breach_buffer_pct: float = Field(1.0, ge=0, le=10)
    breach_recent_days: int = Field(20, ge=1, le=250)
    structure: Literal["swing", "bar"] = "swing"
    vix_bands: List[float] = Field([15, 20, 30], min_length=3, max_length=3)
    pc_equity_bands: List[float] = Field([0.65, 0.78, 0.86], min_length=3, max_length=3)
    pc_total_bands: List[float] = Field([0.80, 1.00, 1.10], min_length=3, max_length=3)


class ConfigIn(BaseModel):
    settings: SettingsIn = SettingsIn()
    tickers: List[TickerIn] = Field(max_length=100)


@app.get("/api/config")
def get_config():
    cfg = json.loads(CONFIG.read_text())
    return {"settings": {**DEFAULTS, **cfg.get("settings", {})}, "defaults": DEFAULTS,
            "tickers": [t if isinstance(t, dict) else {"symbol": t} for t in cfg["tickers"]]}


@app.put("/api/config")
def put_config(cfg: ConfigIn):
    for k in ("vix_bands", "pc_equity_bands", "pc_total_bands"):
        b = getattr(cfg.settings, k)
        if b != sorted(b):
            raise HTTPException(422, f"{k} must be in ascending order")
    out, seen = {"settings": cfg.settings.model_dump(), "tickers": []}, set()
    for t in cfg.tickers:
        sym = t.symbol.upper()
        if sym.startswith("/"):  # thinkorswim style futures, e.g. /ES becomes ES=F
            sym = sym[1:] + "=F"
        if sym in seen:
            continue
        seen.add(sym)
        d = {"symbol": sym, "name": t.name or NAMES.get(sym, "")}
        for k in ("support", "support_add"):
            if getattr(t, k):
                d[k] = getattr(t, k)
        out["tickers"].append(d)
    tmp = CONFIG.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(CONFIG)
    threading.Thread(target=refresh, daemon=True).start()
    return {"ok": True}


app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")
