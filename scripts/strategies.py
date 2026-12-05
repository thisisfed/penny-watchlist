"""A fixed list of published trading patterns, tested honestly.

Eight candidates, chosen from the research literature and written down (with their parameters) on 05 12 2026
before any of them was run. None is tuned. Each is judged twice:
  development  : decisions 2012-2019
  hold-out     : decisions 2020-today (never looked at while choosing the rules)
A candidate "works" only if it beats its benchmark on a risk-adjusted basis (Sharpe ratio) in BOTH periods, makes
more than cash in the hold-out, AND the full-period edge survives a block-bootstrap test at 5% split eight ways
(Bonferroni: 99.375% confidence), because testing eight ideas makes one lucky winner likely.

All fills are at the next US open after a decision taken on a close, with costs per side. Idle money earns the
13-week T-bill rate. Stocks: current S&P 500 members (survivorship bias: see the page). Index: SPY.

Writes data/strategies.json. Runs once per finished US session, or with --force; --mock for offline tests.
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "strategies.json"
START = "2011-01-01"
SPLIT = "2020-01-01"
STOCK_COST = 0.0010   # 0.10% per side
ETF_COST = 0.0003     # 0.03% per side
TOP_N = 20
N_TESTS = 10   # 8 from 05 12 2026 10:20, plus PEG and HMA added 05 12 2026 11:00: the bar covers all ten
ALPHA = 0.05
BOOT = 2000
SEED = 11
VERSION = 3          # bump when the code changes so the next run recomputes even within a session
NOTE = ("The first eight candidates and their settings were fixed on 05 12 2026, before the first run. Stewie's PEG and the HMA setup "
        "were added later the same day, with settings fixed before they were run. None is to be tuned on these results.")
EARNINGS = ROOT / "data" / "earnings.json"
EARN_BUDGET_S = 480   # seconds per run spent fetching earnings dates (cached; refreshed monthly)

CANDIDATES = [
    {"id": "mom", "name": "Momentum", "kind": "stocks", "freq": "monthly",
     "idea": f"Each month, hold the {TOP_N} S&P 500 stocks with the biggest 12-month gain, skipping the latest month.",
     "source": "Jegadeesh & Titman (1993)"},
    {"id": "mom_trend", "name": "Momentum, only in uptrends", "kind": "stocks", "freq": "monthly",
     "idea": f"Same {TOP_N} momentum stocks, but sit in cash in any month that starts with SPY below its 200-day average.",
     "source": "Daniel & Moskowitz (2016), momentum crashes"},
    {"id": "hi52", "name": "Near 52-week highs", "kind": "stocks", "freq": "monthly",
     "idea": f"Each month, hold the {TOP_N} S&P 500 stocks trading closest to their 52-week high.",
     "source": "George & Hwang (2004)"},
    {"id": "reversal", "name": "Last week's losers", "kind": "stocks", "freq": "weekly",
     "idea": f"Each week, hold the {TOP_N} S&P 500 stocks that fell most in the past 5 sessions, for one week.",
     "source": "Lehmann (1990); Jegadeesh (1990)"},
    {"id": "gap", "name": "Gap-up drift", "kind": "stocks", "freq": "daily",
     "idea": "Buy any S&P 500 stock that opens 5%+ higher, holds the gap into the close on 3x volume; hold 40 sessions.",
     "source": "Earnings-announcement drift (Bernard & Thomas 1989); gap studies"},
    {"id": "trend", "name": "SPY above its 200-day average", "kind": "index", "freq": "monthly",
     "idea": "At each month end, hold SPY for the next month if it closed above its 200-day average; otherwise T-bills.",
     "source": "Faber (2007); Moskowitz, Ooi & Pedersen (2012)"},
    {"id": "rsi2", "name": "SPY short-term dip (RSI 2)", "kind": "index", "freq": "daily",
     "idea": "Buy SPY after a close with 2-day RSI under 10 while above its 200-day average; sell after the first close above its 5-day average.",
     "source": "Connors & Alvarez (2008)"},
    {"id": "peg", "name": "Power earnings gap (Stewie's PEG)", "kind": "stocks", "freq": "daily",
     "idea": "Buy at the next open after an S&P 500 stock gaps up 5%+ on its earnings report, on 2x+ its 50-day volume, closing in the "
             "top half of the day's range and above its 200-day average. Sell after any close below the gap day's low, or after 40 sessions.",
     "source": "@traderstewie's power earnings gap; earnings drift (Bernard & Thomas 1989)"},
    {"id": "hma", "name": "SPY Hull moving average (HMA 16)", "kind": "index", "freq": "daily",
     "idea": "Hold SPY while its 16-day Hull moving average is rising (decided at each close, traded at the next open); T-bills otherwise.",
     "source": "Alan Hull (2005), his default 16-period setting. Han Akamatsu's own settings are not public."},
    {"id": "ibs", "name": "SPY weak close (IBS)", "kind": "index", "freq": "daily",
     "idea": "Buy SPY after a close in the bottom 20% of the day's range; sell at the next open.",
     "source": "Internal bar strength studies, e.g. Pagonidis (2014)"},
]
UNTESTABLE = [
    {"name": "@bankrollstockz", "why": "The account is private, so its posts can't be read, and it publishes no written rules. Reports from paying "
     "members say winning trades get announced and losing ones go quiet, so even a full feed would be a selected record. "
     "There is nothing fixed to test.", "checked": "2026-12-05"},
    {"name": "Han Akamatsu's Heatseeker", "why": "Locked for paying subscribers, and his current method reads options-dealer positioning "
     "(gamma exposure), which needs options data this site doesn't have. The HMA test above uses Alan Hull's published default instead.",
     "checked": "2026-12-05"},
]
PPY = {"monthly": 12, "weekly": 52, "daily": 252}
BLOCK = {"monthly": 6, "weekly": 13, "daily": 63}


# ---------------------------------------------------------------- data
def sp500(errors) -> list[str]:
    import requests
    try:
        r = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", timeout=30,
                         headers={"User-Agent": "penny-watchlist research (github.com/thisisfed/penny-watchlist)"})
        r.raise_for_status()
        t = pd.read_html(StringIO(r.text))[0]
        syms = sorted({str(s).strip().replace(".", "-") for s in t["Symbol"]})
        if len(syms) > 400:
            return syms
    except Exception as e:  # noqa: BLE001
        errors.append(f"S&P 500 list from Wikipedia failed: {e}")
    try:
        import yfinance as yf
        from yfinance import EquityQuery as Q
        q = Q("and", [Q("gt", ["intradaymarketcap", 1.5e10]), Q("eq", ["region", "us"])])
        out = []
        for off in (0, 250):
            out += [g["symbol"] for g in yf.screen(q, offset=off, size=250, sortField="intradaymarketcap", sortAsc=False).get("quotes", [])]
        errors.append("using Yahoo's largest US companies instead of the S&P 500 list")
        return sorted({s for s in out if "." not in s})
    except Exception as e:  # noqa: BLE001
        errors.append(f"large-cap fallback failed: {e}")
        return []


def download(tickers, errors) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    frames = {k: [] for k in ("Open", "High", "Low", "Close", "Volume")}
    for i in range(0, len(tickers), 120):
        chunk = tickers[i:i + 120]
        h = None
        for attempt in range(2):
            try:
                h = yf.download(chunk, start=START, interval="1d", group_by="column", auto_adjust=True,
                                actions=False, progress=False, threads=True)
                if h is not None and len(h):
                    break
            except Exception as e:  # noqa: BLE001
                if attempt:
                    errors.append(f"download {i}: {e}")
            time.sleep(4)
        if h is None or not len(h):
            continue
        for k in frames:
            f = h[k] if isinstance(h.columns, pd.MultiIndex) else h[[k]].rename(columns={k: chunk[0]})
            frames[k].append(f)
        time.sleep(1)
    out = {k: pd.concat(v, axis=1).sort_index() for k, v in frames.items() if v}
    idx = out["Close"].index
    return {k: v.reindex(idx) for k, v in out.items()}


# ---------------------------------------------------------------- engines
def periodic(dec, select, O, C, cash_d, cost):
    """Hold select(d) from the open after decision d to the open after the next decision. Equal weight.
    Returns per-period returns, their decision dates, and per-period cash returns."""
    Of = O.where(O > 0).fillna(C.ffill()).to_numpy()
    cols = {c: j for j, c in enumerate(O.columns)}
    n = len(O)
    rets, dates, cash, prev = [], [], [], []
    ccum = np.r_[0, np.cumsum(np.nan_to_num(cash_d))]
    for i in range(len(dec) - 1):
        d, d2 = dec[i], dec[i + 1]
        e, x = d + 1, d2 + 1
        if x >= n:
            break
        cp = ccum[x] - ccum[e]
        names = select(d)
        if names:
            j = [cols[t] for t in names]
            r = Of[x, j] / Of[e, j] - 1
            r = float(np.nanmean(r)) if np.isfinite(r).any() else cp
            new = len(set(names) - set(prev)) / len(names)
            gone = (len(set(prev) - set(names)) / len(prev)) if prev else 0
            r -= cost * (new + gone)
        else:
            r = cp - (cost if prev else 0)
        rets.append(r)
        dates.append(O.index[d])
        cash.append(cp)
        prev = names
    return np.array(rets), dates, np.array(cash)


def calendar(positions, O, C, cash_d, cost):
    """Daily equal-weight return of all open positions (ticker, entry_idx, exit_idx), filled at opens.
    Days with nothing open earn cash. Returns daily returns, exposure share."""
    n = len(C)
    o, c = O.to_numpy(), C.to_numpy()
    cols = {t: j for j, t in enumerate(C.columns)}
    s, k = np.zeros(n), np.zeros(n)
    for t, e, x in positions:
        j = cols[t]
        x = min(x, n - 1)
        if e >= n:
            continue
        seg = []
        if x == e:
            continue
        seg.append((e, c[e, j] / o[e, j] - 1 - cost))
        for d in range(e + 1, x):
            seg.append((d, c[d, j] / c[d - 1, j] - 1))
        seg.append((x, o[x, j] / c[x - 1, j] - 1 - cost))
        for d, r in seg:
            if np.isfinite(r):
                s[d] += r
                k[d] += 1
    r = np.where(k > 0, s / np.maximum(k, 1), np.nan_to_num(cash_d))
    return r, float((k > 0).mean())


# ---------------------------------------------------------------- indicators
def sma(C, n):
    return C.rolling(n, min_periods=n).mean()


def rsi(c: pd.Series, n=2):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def wma(a: np.ndarray, n: int) -> np.ndarray:
    w = np.arange(1, n + 1, dtype=float)
    out = np.full(len(a), np.nan)
    if len(a) >= n:
        out[n - 1:] = np.convolve(a, w[::-1], "valid") / w.sum()
    return out


def hma(a, n=16):
    a = np.asarray(a, float)
    raw = 2 * wma(a, n // 2) - wma(a, n)
    ok = np.isfinite(raw)
    out = np.full(len(a), np.nan)
    first = int(np.argmax(ok))
    out[first:] = wma(raw[first:], int(round(math.sqrt(n))))
    return out


def period_ends(idx: pd.DatetimeIndex, freq: str) -> list[int]:
    key = idx.to_period("M") if freq == "monthly" else idx.to_period("W-FRI")
    s = pd.Series(np.arange(len(idx)), index=idx)
    return s.groupby(key).max().tolist()


# ---------------------------------------------------------------- metrics
def metrics(r, cash, ppy) -> dict:
    r, cash = np.asarray(r, float), np.asarray(cash, float)
    if len(r) < 3:
        return {}
    eq = np.cumprod(1 + r)
    yrs = len(r) / ppy
    sd = r.std(ddof=1)
    return {"cagr": round(float(eq[-1] ** (1 / yrs) - 1) * 100, 2),
            "vol": round(float(sd * math.sqrt(ppy)) * 100, 2),
            "sharpe": round(float((r - cash).mean() / sd * math.sqrt(ppy)), 2) if sd > 0 else None,
            "maxdd": round(float((eq / np.maximum.accumulate(eq) - 1).min()) * 100, 1),
            "total": round(float(eq[-1] - 1) * 100, 1), "years": round(yrs, 1)}


def sharpe(r, cash):
    x = r - cash
    sd = r.std(ddof=1)
    return x.mean() / sd if sd > 0 else 0.0


def boot_p(s, b, cash, block) -> float:
    """Share of block-bootstrap resamples in which the strategy's Sharpe beats the benchmark's."""
    s, b, cash = (np.asarray(x, float) for x in (s, b, cash))
    n = len(s)
    if n < 2 * block:
        return 0.0
    rng = np.random.default_rng(SEED)
    nb = int(math.ceil(n / block))
    wins = 0
    for _ in range(BOOT):
        st = rng.integers(0, n - block + 1, nb)
        idx = (st[:, None] + np.arange(block)).ravel()[:n]
        wins += sharpe(s[idx], cash[idx]) > sharpe(b[idx], cash[idx])
    return wins / BOOT


def judge(full, dev, hold, p, cash_hold) -> dict:
    need = 1 - ALPHA / N_TESTS
    dev_ok = (dev["s"].get("sharpe") or -9) > (dev["b"].get("sharpe") or -9)
    hold_ok = (hold["s"].get("sharpe") or -9) > (hold["b"].get("sharpe") or -9)
    cash_ok = (hold["s"].get("cagr") or -99) > cash_hold
    checks = [["Beat the benchmark 2012–2019", dev_ok], ["Beat it again 2020–today, on unseen data", hold_ok],
              ["Made more than cash 2020–today", cash_ok],
              [f"Edge unlikely to be luck ({need * 100:.2f}%+ of resamples, {round(p * 100, 1)}% here)", p >= need]]
    if dev_ok and hold_ok and cash_ok and p >= need:
        tier = "works"
    elif dev_ok and hold_ok and cash_ok and p >= 1 - ALPHA:
        tier = "promising"
    elif dev_ok and hold_ok and cash_ok:
        tier = "weak"
    else:
        tier = "fails"
    return {"tier": tier, "checks": checks}


# ---------------------------------------------------------------- the candidates
def run(D: dict, irx: pd.Series | None, errors) -> dict:
    O, H, L, C, V = (D[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    idx = C.index
    n = len(idx)
    cash_d = ((irx.reindex(idx).ffill().fillna(0) / 100 / 252).to_numpy() if irx is not None else np.zeros(n))
    stocks = [t for t in C.columns if t not in ("SPY",)]
    Cs, Os, Hs, Vs = C[stocks], O[stocks], H[stocks], V[stocks]
    dv = (Cs * Vs).rolling(60, min_periods=40).mean()
    elig = (Cs >= 5) & (dv >= 1e7) & (Cs.notna().rolling(252, min_periods=252).sum() >= 252)
    spy = C["SPY"]
    spy_up = (spy > sma(spy, 200)).to_numpy()
    E, Cv = elig.to_numpy(), Cs.to_numpy()
    mom = (Cs.shift(21) / Cs.shift(252) - 1).to_numpy()
    hi52 = (Cs / Hs.rolling(252, min_periods=252).max()).to_numpy()
    rev5 = (Cs / Cs.shift(5) - 1).to_numpy()
    cols = np.array(stocks)

    def top(score, d, k=TOP_N, low=False):
        sc = np.where(E[d] & np.isfinite(score[d]), score[d], np.nan)
        ok = np.flatnonzero(np.isfinite(sc))
        if len(ok) < 50:
            return []
        order = ok[np.argsort(sc[ok])]
        pick = order[:k] if low else order[::-1][:k]
        return cols[pick].tolist()

    def everyone(d):
        return cols[np.flatnonzero(E[d])].tolist()

    first = int(np.argmax(np.isfinite(mom).any(axis=1) & E.any(axis=1)))
    months = [d for d in period_ends(idx, "monthly") if d >= max(first, 260)]
    weeks = [d for d in period_ends(idx, "weekly") if d >= max(first, 260)]

    sel = {
        "mom": (months, lambda d: top(mom, d), "Equal-weight S&P 500", everyone, Os, Cs, STOCK_COST),
        "mom_trend": (months, lambda d: top(mom, d) if spy_up[d] else [], "Equal-weight S&P 500", everyone, Os, Cs, STOCK_COST),
        "hi52": (months, lambda d: top(hi52, d), "Equal-weight S&P 500", everyone, Os, Cs, STOCK_COST),
        "reversal": (weeks, lambda d: top(rev5, d, low=True), "Equal-weight S&P 500", everyone, Os, Cs, STOCK_COST),
        "trend": (months, lambda d: ["SPY"] if spy_up[d] else [], "SPY, always held", lambda d: ["SPY"], O[["SPY"]], C[["SPY"]], ETF_COST),
    }
    out = {}
    for cand in CANDIDATES:
        cid = cand["id"]
        try:
            if cid in sel:
                dec, f, bname, bf, OO, CC, cost = sel[cid]
                s, dates, cash = periodic(dec, f, OO, CC, cash_d, cost)
                b, _, _ = periodic(dec, bf, OO, CC, cash_d, cost if cid == "trend" else 0.0)
                expo = None
                if cid == "mom_trend":
                    expo = float(np.mean([bool(spy_up[d]) for d in dec[:len(s)]]))
                elif cid == "trend":
                    expo = float(np.mean([bool(spy_up[d]) for d in dec[:len(s)]]))
                ntr = len(s)
                live = live_periodic(cid, dec, f, idx, C, spy, spy_up)
            else:
                positions, bname, live = events(cid, D, elig, spy, idx)
                OO, CC, cost = (Os, Cs, STOCK_COST) if cid in ("gap", "peg") else (O[["SPY"]], C[["SPY"]], ETF_COST)
                r, expo = calendar(positions, OO, CC, cash_d, cost)
                if cid in ("gap", "peg"):
                    bench = np.nanmean(np.where(E, Cs.pct_change().to_numpy(), np.nan), axis=1)
                else:
                    bench = spy.pct_change().to_numpy()
                lo = 261
                s, b, cash, dates = r[lo:], np.nan_to_num(bench[lo:]), cash_d[lo:], list(idx[lo:])
                ntr = len(positions)
            ppy = PPY[cand["freq"]]
            dts = pd.DatetimeIndex(dates)
            dev_m, hold_m = dts < SPLIT, dts >= SPLIT
            part = lambda m: {"s": metrics(s[m], cash[m], ppy), "b": metrics(b[m], cash[m], ppy)}
            full, dev, hold = part(np.ones(len(s), bool)), part(dev_m), part(hold_m)
            p = boot_p(s, b, cash, BLOCK[cand["freq"]])
            cash_hold = metrics(cash[hold_m], cash[hold_m], ppy).get("cagr", 0) if hold_m.any() else 0
            res = {**cand, "bench": bname, "full": full, "dev": dev, "hold": hold, "p": round(p, 4),
                   "exposure": round(expo * 100) if expo is not None else None, "trades": ntr,
                   "curve": curve(dts, s, b), "live": live}
            res.update(judge(full, dev, hold, p, cash_hold))
            out[cid] = res
            print(f"  {cid:10} {res['tier']:9} sharpe dev {dev['s'].get('sharpe')} vs {dev['b'].get('sharpe')} | "
                  f"hold {hold['s'].get('sharpe')} vs {hold['b'].get('sharpe')} | cagr hold {hold['s'].get('cagr')} vs "
                  f"{hold['b'].get('cagr')} | maxdd {full['s'].get('maxdd')} vs {full['b'].get('maxdd')} | p {p:.3f} | n {ntr}")
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            errors.append(f"{cid} failed: {e}")
    return out


def curve(dts, s, b, pts=160):
    es, eb = np.cumprod(1 + s), np.cumprod(1 + b)
    step = max(1, len(s) // pts)
    keep = list(range(0, len(s), step)) + [len(s) - 1]
    return {"d": [dts[i].strftime("%Y-%m-%d") for i in keep], "s": [round(float(es[i]), 4) for i in keep],
            "b": [round(float(eb[i]), 4) for i in keep]}


def events(cid, D, elig, spy, idx):
    O, H, L, C, V = (D[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    n = len(idx)
    pos, live = [], {}
    if cid == "gap":
        st = [t for t in C.columns if t != "SPY"]
        o, c, v = O[st].to_numpy(), C[st].to_numpy(), V[st].to_numpy()
        av = V[st].shift(1).rolling(50, min_periods=30).mean().to_numpy()
        pc = C[st].shift(1).to_numpy()
        E = elig.to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            sig = E & (o / pc - 1 >= 0.05) & (c >= o) & (v >= 3 * av) & (o / pc - 1 < 1)
        sig = np.nan_to_num(sig, nan=0).astype(bool)
        opened, recent = [], []
        for j, t in enumerate(st):
            busy = -1
            for d in np.flatnonzero(sig[:, j]):
                if d <= busy:
                    continue
                e, x = d + 1, d + 41
                busy = x - 1
                if e < n:
                    pos.append((t, e, x))
                if x >= n:   # still running (or entering at the next open)
                    entry = float(o[e, j]) if e < n else None
                    opened.append({"t": t, "sig": idx[d].strftime("%Y-%m-%d"), "entry": entry,
                                   "price": round(float(c[-1, j]), 2), "days": max(0, n - e),
                                   "left": max(0, x - n + 1) if e < n else 40,
                                   "gain": round((c[-1, j] / entry - 1) * 100, 1) if entry else None,
                                   "action": "buy" if e >= n else "hold"})
        opened.sort(key=lambda r: r["sig"], reverse=True)
        live = {"kind": "positions", "rows": opened[:40],
                "text": f"{sum(r['action'] == 'buy' for r in opened)} new signal(s) to buy at the next open; {sum(r['action'] == 'hold' for r in opened)} open."}
        return pos, "Equal-weight S&P 500, always held", live
    if cid == "peg":
        return peg_events(D, elig, idx)
    o, c, h, l = (x["SPY"].to_numpy() for x in (O, C, H, L))
    if cid == "hma":
        hm = hma(c, 16)
        up = np.r_[False, hm[1:] > hm[:-1]]
        d = 200
        cur = None
        while d < n:
            if up[d] and cur is None:
                cur = d + 1
            elif not up[d] and cur is not None:
                pos.append(("SPY", cur, d + 1))
                cur = None
            d += 1
        if cur is not None:
            pos.append(("SPY", cur, n))
        state = ("buy" if not up[-2] else "hold") if up[-1] else ("sell" if up[-2] else "flat")
        txt = {"buy": "HMA turned up at the last close: buy SPY at the next open.", "hold": "HMA rising: hold SPY.",
               "sell": "HMA turned down at the last close: sell SPY at the next open.", "flat": "HMA falling: in T-bills / cash."}[state]
        return pos, "SPY, always held", {"kind": "single", "state": state, "text": txt,
                                         "values": {"SPY": round(float(c[-1]), 2), "HMA 16": round(float(hm[-1]), 2), "HMA 16 yesterday": round(float(hm[-2]), 2)}}
    s200, s5 = sma(C["SPY"], 200).to_numpy(), sma(C["SPY"], 5).to_numpy()
    state = "flat"
    if cid == "rsi2":
        r2 = rsi(C["SPY"], 2).to_numpy()
        d = 200
        entry_d = None
        while d < n:
            if r2[d] < 10 and c[d] > s200[d]:
                e = d + 1
                k = e
                while k < n and not (c[k] > s5[k]):
                    k += 1
                pos.append(("SPY", e, k + 1))
                if k + 1 >= n:
                    entry_d = d
                d = k + 1
            else:
                d += 1
        if entry_d is not None:
            e = entry_d + 1
            if e >= n:
                state = "buy"
            elif c[-1] > s5[-1]:
                state = "sell"
            else:
                state = "hold"
        txt = {"buy": "Signal: buy SPY at the next open.", "hold": "Holding SPY: sell after the first close above its 5-day average.",
               "sell": "Sell SPY at the next open (closed above its 5-day average).",
               "flat": f"No position. 2-day RSI is {r2[-1]:.0f} (buys under 10, only while SPY is above its 200-day average)."}[state]
        live = {"kind": "single", "state": state, "text": txt, "values": {"RSI(2)": round(float(r2[-1]), 1),
                "SPY": round(float(c[-1]), 2), "200-day avg": round(float(s200[-1]), 2), "5-day avg": round(float(s5[-1]), 2)}}
        return pos, "SPY, always held", live
    # ibs
    with np.errstate(invalid="ignore", divide="ignore"):
        ibs = np.where(h - l > 0, (c - l) / (h - l), 0.5)
    for d in range(200, n):
        if ibs[d] < 0.2:
            pos.append(("SPY", d + 1, d + 2))
    state = "buy" if ibs[-1] < 0.2 else "flat"
    live = {"kind": "single", "state": state,
            "text": "Signal: buy SPY at the next open, sell at the open after." if state == "buy" else f"No signal. Last close was {ibs[-1] * 100:.0f}% of the way up the day's range (buys under 20%).",
            "values": {"IBS": round(float(ibs[-1]), 2), "SPY": round(float(c[-1]), 2)}}
    return pos, "SPY, always held", live


def load_earnings() -> dict:
    try:
        return json.loads(EARNINGS.read_text())
    except (OSError, ValueError):
        return {}


def fetch_earnings(tickers, errors) -> dict:
    """Past and upcoming earnings dates per ticker from Yahoo, cached in data/earnings.json and refreshed monthly."""
    import yfinance as yf
    cache = load_earnings()
    today = datetime.now(timezone.utc).date()
    todo = sorted(tickers, key=lambda t: (cache.get(t) or {}).get("fetched", ""))
    todo = [t for t in todo if (today - datetime.fromisoformat((cache.get(t) or {}).get("fetched", "2000-01-01")).date()).days >= 30]
    t0, done, fails = time.time(), 0, 0
    for t in todo:
        if time.time() - t0 > EARN_BUDGET_S:
            break
        try:
            df = yf.Ticker(t).get_earnings_dates(limit=64)
            ds = sorted({x.strftime("%Y-%m-%d") for x in (df.index if df is not None else [])})
            if ds:
                cache[t] = {"dates": ds, "fetched": today.isoformat()}
                done += 1
            else:
                fails += 1
        except Exception:  # noqa: BLE001
            fails += 1
        time.sleep(0.25)
    if done or fails:
        print(f"  earnings dates: fetched {done}, failed {fails}, {len(todo) - done - fails} left for later runs")
        EARNINGS.write_text(json.dumps(cache, separators=(",", ":")) + "\n")
    return cache


EARN = {}


def peg_events(D, elig, idx):
    O, H, L, C, V = (D[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    st = [t for t in C.columns if t != "SPY" and t in EARN]
    n = len(idx)
    pos, opened = [], []
    if not st:
        return pos, "Equal-weight S&P 500, always held", {"kind": "positions", "rows": [], "text": "No earnings dates loaded yet."}
    o, h, l, c, v = (x[st].to_numpy() for x in (O, H, L, C, V))
    av = V[st].shift(1).rolling(50, min_periods=30).mean().to_numpy()
    s200 = sma(C[st], 200).to_numpy()
    pc = C[st].shift(1).to_numpy()
    E = elig[st].to_numpy()
    days = idx.strftime("%Y-%m-%d").to_numpy()
    prevday = np.concatenate([days[:1], days[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        rng = h - l
        posn = np.where(rng > 0, (c - l) / np.where(rng > 0, rng, 1), 1.0)
        tech = E & (o / pc - 1 >= 0.05) & (o / pc - 1 < 1) & (v >= 2 * av) & (posn >= 0.5) & (c > s200)
    tech = np.nan_to_num(tech, nan=0).astype(bool)
    for j, t in enumerate(st):
        ed = np.array(EARN[t]["dates"])
        busy = -1
        for d in np.flatnonzero(tech[:, j]):
            if d <= busy:
                continue
            # an earnings date on the gap day (before the open) or since the previous session (after its close)
            k = np.searchsorted(ed, prevday[d], side="left")
            if not (k < len(ed) and ed[k] <= days[d]):
                continue
            e = d + 1
            stop = l[d, j]
            x = None
            for i in range(e, min(n, e + 40)):
                if c[i, j] < stop:
                    x = i + 1
                    break
            if x is None:
                x = e + 40
            busy = x - 1
            if e < n:
                pos.append((t, e, x))
            if x >= n:
                entry = float(o[e, j]) if e < n else None
                opened.append({"t": t, "sig": days[d], "entry": entry, "price": round(float(c[-1, j]), 2),
                               "stop": round(float(stop), 2), "gain": round((c[-1, j] / entry - 1) * 100, 1) if entry else None,
                               "action": "buy" if e >= n else ("sell" if c[-1, j] < stop else "hold")})
    opened.sort(key=lambda r: r["sig"], reverse=True)
    live = {"kind": "positions", "rows": opened[:40], "coverage": len(st),
            "text": f"{sum(r['action'] == 'buy' for r in opened)} to buy at the next open, {sum(r['action'] == 'sell' for r in opened)} to sell, "
                    f"{sum(r['action'] == 'hold' for r in opened)} open. Earnings dates found for {len(st)} stocks."}
    return pos, "Equal-weight S&P 500, always held", live


def live_periodic(cid, dec, f, idx, C, spy, spy_up):
    d = len(idx) - 1
    names = f(d)
    last_dec = dec[-1]
    nxt = idx[-1] + pd.offsets.BDay(1)
    same = (nxt.to_period("M") == idx[-1].to_period("M")) if cid != "reversal" else (nxt.to_period("W-FRI") == idx[-1].to_period("W-FRI"))
    if last_dec == d and same and len(dec) > 1:   # today isn't a real period end: the live holding came from the one before
        last_dec = dec[-2]
    held = f(last_dec)
    freq = "week" if cid == "reversal" else "month"
    if cid in ("trend",):
        return {"kind": "single", "state": "hold" if spy_up[d] else "cash",
                "text": f"Decided at the {idx[last_dec]:%d %m %Y} month end: {'hold SPY' if held else 'T-bills / cash'} this month. "
                        + f"As of the last close SPY is {'above' if spy_up[d] else 'below'} its 200-day average; the next check is at the month end.",
                "values": {"SPY": round(float(spy.iloc[-1]), 2), "200-day avg": round(float(sma(spy, 200).iloc[-1]), 2)}}
    px = lambda t: round(float(C[t].iloc[-1]), 2)
    return {"kind": "list", "held": [{"t": t, "price": px(t)} for t in held], "decided": idx[last_dec].strftime("%Y-%m-%d"),
            "now": [{"t": t, "price": px(t)} for t in names],
            "text": (f"Holding since the open after {idx[last_dec]:%d %m %Y}." if held else f"In cash since the open after {idx[last_dec]:%d %m %Y} (SPY was below its 200-day average).")
                    + f" Rebalanced at the open after each {freq} end; 'if decided today' shows how the list looks now."}


# ---------------------------------------------------------------- main
def last_session(now):
    from zoneinfo import ZoneInfo
    ny = now.astimezone(ZoneInfo("America/New_York"))
    d = ny.date()
    if not (d.weekday() < 5 and (ny.hour, ny.minute) >= (16, 20)):
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.isoformat()


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def mock():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2011-01-03", "2026-12-04")
    n = len(idx)
    tk = [f"S{i:03d}" for i in range(120)] + ["SPY"]
    mk = rng.normal(0.0004, 0.011, n)
    r = mk[:, None] * rng.uniform(0.6, 1.4, len(tk)) + rng.normal(0, 0.018, (n, len(tk)))
    r[:, -1] = mk
    C = pd.DataFrame(50 * np.exp(np.cumsum(r, 0)), idx, tk)
    O = C.shift(1).fillna(C) * np.exp(rng.normal(0, 0.004, C.shape))
    H = np.maximum(O, C) * 1.006
    L = np.minimum(O, C) * 0.994
    V = pd.DataFrame(rng.lognormal(15, 0.5, C.shape), idx, tk)
    return {"Open": O, "High": H, "Low": L, "Close": C, "Volume": V}, pd.Series(2.0, idx)


def main():
    force, is_mock = "--force" in sys.argv, "--mock" in sys.argv
    now = datetime.now(timezone.utc)
    session = last_session(now)
    try:
        prev = json.loads(OUT.read_text())
    except (OSError, ValueError):
        prev = {}
    if not (force or is_mock) and prev.get("session") == session and prev.get("version") == VERSION:
        print(f"strategies: already done for {session}, skipping")
        return
    errors: list[str] = []
    t0 = time.time()
    if is_mock:
        D, irx = mock()
        universe = len(D["Close"].columns) - 1
    else:
        tick = sp500(errors)
        if len(tick) < 300:
            print("strategies: no usable stock list, keeping previous results", errors)
            return
        D = download(tick + ["SPY", "^IRX"], errors)
        irx = D["Close"]["^IRX"] if "^IRX" in D["Close"] else None
        D = {k: v.drop(columns=["^IRX"], errors="ignore") for k, v in D.items()}
        good = D["Close"].columns[D["Close"].notna().sum() > 300]
        D = {k: v[good] for k, v in D.items()}
        universe = len(good) - 1
        if "SPY" not in good or universe < 300:
            print(f"strategies: only {universe} stocks downloaded, keeping previous results", errors[:5])
            return
    global EARN
    if is_mock:
        rng = np.random.default_rng(2)
        ix = D["Close"].index
        EARN = {t: {"dates": sorted({ix[i].strftime("%Y-%m-%d") for i in range(5, len(ix), 63)})} for t in D["Close"].columns if t != "SPY"}
    else:
        EARN = fetch_earnings([t for t in D["Close"].columns if t != "SPY"], errors)
    res = run(D, irx, errors)
    tiers = {k: v["tier"] for k, v in res.items()}
    out = {"version": VERSION, "session": session, "updated_at": now.isoformat(timespec="seconds"), "note": NOTE, "split": SPLIT,
           "universe": universe, "costs": {"stock": STOCK_COST * 100, "etf": ETF_COST * 100},
           "need": round((1 - ALPHA / N_TESTS) * 100, 3), "start": str(D["Close"].index[260].date()),
           "end": str(D["Close"].index[-1].date()), "strategies": [res[c["id"]] for c in CANDIDATES if c["id"] in res], "untestable": UNTESTABLE,
           "n_tests": N_TESTS,
           "errors": errors[:20], "seconds": round(time.time() - t0)}
    if not is_mock:
        OUT.write_text(json.dumps(clean(out), separators=(",", ":"), allow_nan=False) + "\n")
    else:
        json.dumps(clean(out), allow_nan=False)
    print(f"strategies: {universe} stocks, {out['start']}..{out['end']}, tiers {tiers}, {out['seconds']}s")
    for e in errors[:6]:
        print("  !", e)


if __name__ == "__main__":
    main()
