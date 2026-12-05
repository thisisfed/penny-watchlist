"""Sudden-reversal scanner and its backtest.

Question it answers: when a crushed stock suddenly turns (big up day on heavy volume, near its lows),
does buying it and managing the trade with a trailing stop beat buying similar crushed stocks at random?

The rules are fixed below and were written before any results were seen. Do not tune them to the
backtest: change them only with a dated note in RULES_NOTE, and the old results stop counting.

Fills are realistic for someone checking the page after the US close: every decision is taken on a
daily close and filled at the NEXT session's open (so overnight gaps, good and bad, are included).

Writes data/reversals.json. Runs once per finished US session (skips otherwise), or with --force.
Run offline with --mock.
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "reversals.json"
WATCHLIST = ROOT / "data" / "watchlist.json"
STATE = ROOT / "data" / "state.json"
US_EXCHANGES = ["NMS", "NGM", "NCM", "NYQ", "ASE", "PCX"]
ALWAYS = ["BYND"]                      # case studies, always in the universe

RULES = {
    "drawdown": 0.65,        # yesterday's close at least 65% below its 1-year high
    "low_window": 10,        # ...and its 60-day low was made in the last 10 sessions
    "day_gain": 0.10,        # trigger day: close up 10%+
    "vol_mult": 3.0,         # on 3x+ its 50-day average volume
    "close_pos": 0.6,        # closing in the top 40% of the day's range
    "breakout": 5,           # above the highest close of the previous 5 sessions
    "min_price": 0.50,
    "min_dollar_vol": 1_000_000,
    "atr_n": 14,
    "atr_mult": 3.0,         # stop: highest close since entry minus 3x the 14-day average range (only moves up)
    "trim_gain": 0.30,       # sell a third the first time it closes 30%+ above entry
    "trim_frac": 1 / 3,
    "max_hold": 30,          # sessions; then sell the rest
    "cost_pct": 1.0,         # round-trip spread + slippage, in %
}
RULES_NOTE = "Rules fixed 05 12 2026, before the first backtest ran."
BASELINE_N = 4000
SEED = 7


# ---------------------------------------------------------------- indicators
def _roll_max(a, n, minp=None):
    import pandas as pd
    return pd.Series(a).rolling(n, min_periods=minp or n).max().to_numpy()


def _roll_min(a, n):
    import pandas as pd
    return pd.Series(a).rolling(n, min_periods=n).min().to_numpy()


def _roll_mean(a, n, minp=None):
    import pandas as pd
    return pd.Series(a).rolling(n, min_periods=minp or n).mean().to_numpy()


def prepare(o, h, l, c, v, rules=RULES):
    """Per-day arrays: ATR, setup flag (crushed + near lows, as of yesterday), trigger flag (today)."""
    o, h, l, c, v = (np.asarray(x, dtype=float) for x in (o, h, l, c, v))
    n = len(c)
    prev = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - prev), np.abs(l - prev)]), axis=0)
    atr = _roll_mean(tr, rules["atr_n"])
    hi252 = _roll_max(h, 252, 200)
    low60, lowk = _roll_min(l, 60), _roll_min(l, rules["low_window"])
    with np.errstate(invalid="ignore", divide="ignore"):
        crushed = c <= hi252 * (1 - rules["drawdown"])
        near_low = lowk <= low60 * 1.0001
        avgv = np.r_[np.nan, _roll_mean(v, 50, 30)[:-1]]          # 50-day average, excluding today
        ret = c / prev - 1
        rng = h - l
        pos = np.where(rng > 0, (c - l) / np.where(rng > 0, rng, 1), 1.0)
        prevmax = np.r_[np.nan, _roll_max(c, rules["breakout"])[:-1]]
        setup_today = crushed & near_low
        setup = np.r_[False, setup_today[:-1]]                       # judged on yesterday's close
        liquid = (c >= rules["min_price"]) & (avgv * c >= 300_000)
        trigger = (setup & liquid & (ret >= rules["day_gain"]) & (ret < 3.0)   # >300% in a day is usually a data glitch
                   & (v >= rules["vol_mult"] * avgv) & (pos >= rules["close_pos"]) & (c > prevmax)
                   & (c * v >= rules["min_dollar_vol"]))
    trigger = np.nan_to_num(trigger, nan=0).astype(bool)
    base = np.nan_to_num(setup & liquid & ~trigger & np.isfinite(atr), nan=0).astype(bool)
    return {"o": o, "h": h, "l": l, "c": c, "v": v, "atr": atr, "trigger": trigger, "base": base, "n": n}


def simulate(P: dict, d: int, rules=RULES) -> dict:
    """One trade decided on the close of day d, filled at the next open. Returns its path and result.

    exit_idx/trim_idx are the days the fills happen (decision day + 1). 'open' means still running at the
    last bar; 'pending' lists an action decided on the last close that fills at the next open."""
    o, c, atr, n = P["o"], P["c"], P["atr"], P["n"]
    t = {"decide": d, "entry_idx": None, "entry": None, "trim_idx": None, "trim": None,
         "exit_idx": None, "exit": None, "why": None, "status": "open", "pending": None}
    if d + 1 >= n:
        t["status"], t["pending"] = "pending", "buy"
        return t
    e = d + 1
    entry = o[e] if np.isfinite(o[e]) and o[e] > 0 else c[d]
    a0 = atr[d] if np.isfinite(atr[d]) else 0.1 * c[d]
    stop = entry - rules["atr_mult"] * a0
    hi = entry
    t.update(entry_idx=e, entry=float(entry))
    for i in range(e, n):
        held = i - e + 1
        action = None
        if c[i] < stop:
            action = "stop"
        elif held >= rules["max_hold"]:
            action = "time"
        if action:
            t["why"] = action
            if i + 1 < n:
                t.update(exit_idx=i + 1, exit=float(o[i + 1] if np.isfinite(o[i + 1]) and o[i + 1] > 0 else c[i]), status="closed")
            else:
                t["pending"] = "sell"
            break
        if t["trim_idx"] is None and t["pending"] is None and c[i] >= entry * (1 + rules["trim_gain"]):
            if i + 1 < n:
                t.update(trim_idx=i + 1, trim=float(o[i + 1] if np.isfinite(o[i + 1]) and o[i + 1] > 0 else c[i]))
            else:
                t["pending"] = "trim"
        hi = max(hi, c[i])
        a = atr[i] if np.isfinite(atr[i]) else a0
        stop = max(stop, hi - rules["atr_mult"] * a)
    t["stop"] = float(stop)
    t["high_close"] = float(hi)
    return t


def trade_return(t: dict, last_close: float | None = None, rules=RULES) -> float | None:
    """% result after costs. Open trades are marked at the last close."""
    if t["entry"] is None:
        return None
    px = t["exit"] if t["exit"] is not None else last_close
    if px is None:
        return None
    f = rules["trim_frac"] if t["trim"] is not None else 0.0
    gross = f * (t["trim"] / t["entry"] - 1) + (1 - f) * (px / t["entry"] - 1) if f else px / t["entry"] - 1
    return round(gross * 100 - rules["cost_pct"], 2)


def signals(P: dict, variant: str) -> list[int]:
    """Decision days. 'day1': the trigger close. 'confirmed': the next close, if it closes higher again."""
    trig = np.flatnonzero(P["trigger"])
    if variant == "day1":
        return trig.tolist()
    c = P["c"]
    return [int(t + 1) for t in trig if t + 1 < P["n"] and c[t + 1] > c[t]]


def run_ticker(P: dict, variant: str, rules=RULES) -> list[dict]:
    """Non-overlapping trades: a new signal is ignored while the previous trade is still on."""
    out, busy_until = [], -1
    for d in signals(P, variant):
        if d <= busy_until:
            continue
        t = simulate(P, d, rules)
        out.append(t)
        busy_until = t["exit_idx"] if t["exit_idx"] is not None else P["n"]
    return out


def fwd(P: dict, t: dict, k: int):
    e = t["entry_idx"]
    if e is None or e + k >= P["n"]:
        return None
    return P["c"][e + k] / t["entry"] - 1


# ---------------------------------------------------------------- statistics
def stats(rets: list[float], holds: list[int] | None = None) -> dict:
    r = np.array([x for x in rets if x is not None], dtype=float)
    if not len(r):
        return {"n": 0}
    w, lo = r[r > 0], r[r <= 0]
    s = {"n": int(len(r)), "win": round(float((r > 0).mean() * 100), 1), "mean": round(float(r.mean()), 2),
         "median": round(float(np.median(r)), 2), "avg_win": round(float(w.mean()), 2) if len(w) else None,
         "avg_loss": round(float(lo.mean()), 2) if len(lo) else None,
         "pf": round(float(w.sum() / -lo.sum()), 2) if len(lo) and lo.sum() < 0 else None,
         "best": round(float(r.max()), 1), "worst": round(float(r.min()), 1),
         "big": round(float((r >= 50).mean() * 100), 1)}
    if holds:
        s["hold"] = round(float(np.mean(holds)), 1)
    return s


def boot_diff(a: list[float], b: list[float], n: int = 3000) -> tuple[float, float] | None:
    """90% bootstrap interval for mean(a) - mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or len(b) < 5:
        return None
    rng = np.random.default_rng(SEED)
    d = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return round(float(np.percentile(d, 5)), 2), round(float(np.percentile(d, 95)), 2)


def verdict(sig: dict, base: dict, ci) -> dict:
    if sig.get("n", 0) < 30:
        return {"label": "Too few trades", "tone": "mute",
                "text": f"Only {sig.get('n', 0)} finished trades. A verdict needs at least 30; until then treat every signal as unproven."}
    if ci and ci[0] > 0 and sig["mean"] > 0:
        return {"label": "Edge so far", "tone": "up",
                "text": f"Signals averaged {sig['mean']:+.1f}% a trade after costs vs {base['mean']:+.1f}% for random crushed stocks managed "
                        f"the same way; the gap stays above zero across resamples ({ci[0]:+.1f} to {ci[1]:+.1f} points). "
                        "Past data, survivors only: size small anyway."}
    if sig["mean"] > base.get("mean", 0):
        return {"label": "Not proven", "tone": "c",
                "text": f"Signals averaged {sig['mean']:+.1f}% a trade vs {base['mean']:+.1f}% for random crushed stocks, but the gap "
                        f"could be luck ({ci[0]:+.1f} to {ci[1]:+.1f} points across resamples). Not a reason to trade it."}
    return {"label": "No edge", "tone": "down",
            "text": f"Signals averaged {sig['mean']:+.1f}% a trade after costs, no better than random crushed stocks "
                    f"({base.get('mean', 0):+.1f}%). On this evidence the pattern is noise."}


# ---------------------------------------------------------------- whole run
def last_session(now: datetime) -> str:
    from zoneinfo import ZoneInfo
    ny = now.astimezone(ZoneInfo("America/New_York"))
    d = ny.date()
    if not (d.weekday() < 5 and (ny.hour, ny.minute) >= (16, 20)):
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.isoformat()


def analyse(bars: dict, dates_of: dict, names: dict | None = None, rules=RULES) -> dict:
    """bars: ticker -> (o,h,l,c,v) arrays; dates_of: ticker -> list of ISO dates."""
    names = names or {}
    rng = np.random.default_rng(SEED)
    res = {v: {"closed": [], "rets": [], "holds": [], "f5": [], "f10": [], "f20": []} for v in ("confirmed", "day1")}
    base_pool, live, recent, case = [], [], [], {}
    preps = {}
    for tk, arr in bars.items():
        P = prepare(*arr, rules=rules)
        if P["n"] < 260:
            continue
        preps[tk] = P
        ds = dates_of[tk]
        for variant in ("confirmed", "day1"):
            R = res[variant]
            for t in run_ticker(P, variant, rules):
                row = {"t": tk, "sig": ds[t["decide"] - (1 if variant == "confirmed" else 0)], "decide": ds[t["decide"]],
                       "in": ds[t["entry_idx"]] if t["entry_idx"] is not None else None, "px": t["entry"],
                       "out": ds[t["exit_idx"]] if t["exit_idx"] is not None else None, "exit": t["exit"],
                       "trim": t["trim"] is not None, "why": t["why"]}
                if t["status"] == "closed":
                    r = trade_return(t, rules=rules)
                    row["ret"] = r
                    R["closed"].append(row)
                    R["rets"].append(r)
                    R["holds"].append(t["exit_idx"] - t["entry_idx"])
                    for k in (5, 10, 20):
                        f = fwd(P, t, k)
                        if f is not None:
                            R[f"f{k}"].append(f * 100)
                elif variant == "confirmed":
                    live.append(live_row(tk, P, t, ds, names, rules))
                if variant == "confirmed" and tk in ALWAYS:
                    row["ret"] = row.get("ret", trade_return(t, P["c"][-1], rules))
                    case.setdefault(tk, []).append(row)
        # baseline: random crushed-and-near-lows days with no trigger, same management
        for d in np.flatnonzero(P["base"]):
            if d + 1 < P["n"]:
                base_pool.append((tk, int(d)))
        # day-1 triggers on the last bar: waiting for confirmation
        if P["trigger"][-1]:
            live.append({"t": tk, "name": names.get(tk, ""), "status": "watch", "sig": ds[-1], "price": round(float(P["c"][-1]), 4),
                         "day": round(float((P["c"][-1] / P["c"][-2] - 1) * 100), 1),
                         "rv": round(float(P["v"][-1] / np.nanmean(P["v"][-51:-1])), 1) if P["n"] > 51 else None})

    # baseline sample
    if len(base_pool) > BASELINE_N:
        idx = rng.choice(len(base_pool), BASELINE_N, replace=False)
        base_pool = [base_pool[i] for i in idx]
    b_rets, b_holds, bf = [], [], {5: [], 10: [], 20: []}
    for tk, d in base_pool:
        P = preps[tk]
        t = simulate(P, d, rules)
        if t["status"] == "closed":
            b_rets.append(trade_return(t, rules=rules))
            b_holds.append(t["exit_idx"] - t["entry_idx"])
            for k in bf:
                f = fwd(P, t, k)
                if f is not None:
                    bf[k].append(f * 100)

    base_stats = stats(b_rets, b_holds)
    med = lambda a: round(float(np.median(a)), 2) if len(a) else None
    base_stats["fwd"] = {k: med(v) for k, v in bf.items()}
    out = {"variants": {}, "baseline": base_stats}
    for variant, R in res.items():
        s = stats(R["rets"], R["holds"])
        s["fwd"] = {k: med(R[f"f{k}"]) for k in (5, 10, 20)}
        ci = boot_diff(R["rets"], b_rets)
        s["ci"] = ci
        closed = sorted(R["closed"], key=lambda r: r["decide"])
        half = len(closed) // 2
        s["halves"] = [dict(stats([r["ret"] for r in part]), frm=part[0]["sig"], to=part[-1]["sig"])
                       for part in (closed[:half], closed[half:]) if part] if len(closed) >= 20 else []
        s["verdict"] = verdict(s, base_stats, ci)
        out["variants"][variant] = s
        if variant == "confirmed":
            out["recent"] = closed[-40:][::-1]
            byret = sorted(closed, key=lambda r: r["ret"])
            out["best"], out["worst"] = byret[-8:][::-1], byret[:8]
    order = {"buy": 0, "sell": 1, "trim": 2, "watch": 3, "hold": 4}
    out["live"] = sorted(live, key=lambda r: (order.get(r["status"], 9), -(r.get("gain") or 0)))
    out["case"] = {k: v[-6:] for k, v in case.items()}
    out["universe"] = len(preps)
    if preps:
        any_ds = max((dates_of[t] for t in preps), key=len)
        out["span"] = [any_ds[252] if len(any_ds) > 252 else any_ds[0], any_ds[-1]]
    return out


def live_row(tk, P, t, ds, names, rules) -> dict:
    c = P["c"]
    row = {"t": tk, "name": names.get(tk, ""), "price": round(float(c[-1]), 4), "sig": ds[t["decide"] - 1], "decide": ds[t["decide"]]}
    if t["status"] == "pending":       # confirmed on the last close: buy at the next open
        row.update(status="buy", stop=round(float(c[-1] - rules["atr_mult"] * P["atr"][-1]), 4),
                   day=round(float((c[-1] / c[-2] - 1) * 100), 1))
        return row
    gain = (c[-1] / t["entry"] - 1) * 100
    status = {"sell": "sell", "trim": "trim"}.get(t["pending"], "hold")
    row.update(status=status, why=t["why"], entry=round(t["entry"], 4), entered=ds[t["entry_idx"]], gain=round(float(gain), 1),
               held=P["n"] - t["entry_idx"], stop=round(t["stop"], 4), trimmed=t["trim"] is not None,
               result=trade_return(t, c[-1], rules), spark=[round(float(x), 4) for x in c[max(t["decide"] - 10, 0):]][-60:])
    return row


def clean(x):
    """JSON-safe: NaN/inf -> None, numpy scalars -> Python, tuples -> lists."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ---------------------------------------------------------------- data
def universe(errors: list[str]) -> dict:
    """Liquid US small caps of any price (not just today's losers, which would bias the test), plus the squeeze list."""
    names: dict[str, str] = {}
    try:
        import yfinance as yf
        from yfinance import EquityQuery as Q
        q = Q("and", [Q("gt", ["intradaymarketcap", 2e7]), Q("lt", ["intradaymarketcap", 3e9]),
                      Q("gt", ["avgdailyvol3m", 300_000]), Q("gt", ["intradayprice", 0.3]),
                      Q("eq", ["region", "us"]), Q("is-in", ["exchange", *US_EXCHANGES])])
        for off in range(0, 1000, 250):
            got = yf.screen(q, offset=off, size=250, sortField="avgdailyvol3m", sortAsc=False).get("quotes", [])
            for g in got:
                s = g.get("symbol")
                if s and "." not in s and "^" not in s and "-" not in s:
                    names[s] = g.get("shortName") or g.get("longName") or ""
            if len(got) < 250:
                break
    except Exception as e:  # noqa: BLE001
        errors.append(f"universe screen failed: {e}")
    try:
        st = json.loads(STATE.read_text())
        for t, m in st.get("scan", {}).get("meta", {}).items():
            names.setdefault(t, m.get("name") or "")
        for s in json.loads(WATCHLIST.read_text())["stocks"]:
            names.setdefault(s["ticker"], s.get("name", ""))
    except Exception as e:  # noqa: BLE001
        errors.append(f"squeeze list not read: {e}")
    for t in ALWAYS:
        names.setdefault(t, "")
    return names


def download(tickers: list[str], errors: list[str]):
    import yfinance as yf
    bars, dates = {}, {}
    for i in range(0, len(tickers), 150):
        chunk = tickers[i:i + 150]
        hist = None
        for attempt in range(2):
            try:
                hist = yf.download(chunk, period="3y", interval="1d", group_by="ticker", auto_adjust=True,
                                   actions=False, progress=False, threads=True)
                if hist is not None and len(hist):
                    break
            except Exception as e:  # noqa: BLE001
                if attempt:
                    errors.append(f"download chunk {i}: {e}")
            time.sleep(5)
        if hist is None or not len(hist):
            continue
        for t in chunk:
            try:
                df = hist[t] if len(chunk) > 1 else hist
                df = df.dropna(subset=["Open", "High", "Low", "Close"])
                df = df[(df["Close"] > 0) & (df["Volume"].fillna(0) >= 0)]
                if len(df) < 260:
                    continue
                bars[t] = tuple(df[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close", "Volume"))
                dates[t] = [x.strftime("%Y-%m-%d") for x in df.index]
            except Exception:  # noqa: BLE001
                continue
        time.sleep(2)
    return bars, dates


def mock_bars():
    rng = np.random.default_rng(3)
    bars, dates = {}, {}
    start = datetime(2023, 12, 1)
    ds = []
    d = start
    while len(ds) < 760:
        if d.weekday() < 5:
            ds.append(d.strftime("%Y-%m-%d"))
        d += timedelta(days=1)
    for k in range(60):
        r = rng.normal(-0.002, 0.05, len(ds))
        # sprinkle some crash-then-squeeze episodes
        for _ in range(3):
            j = rng.integers(300, len(ds) - 40)
            r[j - 60:j] -= 0.02
            r[j] += 0.25
            r[j + 1] += 0.08
            r[j + 2:j + 12] += rng.normal(0.02, 0.06, 10)
        c = 20 * np.exp(np.cumsum(r))
        o = c * np.exp(rng.normal(0, 0.01, len(c)))
        h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.03, len(c))))
        lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.03, len(c))))
        v = rng.lognormal(14, 0.4, len(c))
        v[r > 0.2] *= 6
        tk = "BYND" if k == 0 else f"MK{k:02d}"
        bars[tk], dates[tk] = (o, h, lo, c, v), ds
    return bars, dates


def main():
    force, is_mock = "--force" in sys.argv, "--mock" in sys.argv
    now = datetime.now(timezone.utc)
    session = last_session(now)
    try:
        prev = json.loads(OUT.read_text())
    except (OSError, ValueError):
        prev = {}
    if not (force or is_mock) and prev.get("session") == session:
        print(f"reversals: already done for {session}, skipping")
        return
    errors: list[str] = []
    t0 = time.time()
    if is_mock:
        bars, dates = mock_bars()
        names = {t: "Mock" for t in bars}
    else:
        names = universe(errors)
        bars, dates = download(sorted(names), errors)
    if len(bars) < 50:
        print(f"reversals: only {len(bars)} tickers downloaded, keeping the previous results", errors[:5])
        return
    res = analyse(bars, dates, names)
    res.update(session=session, updated_at=now.isoformat(timespec="seconds"), rules=RULES, rules_note=RULES_NOTE,
               errors=errors[:20], seconds=round(time.time() - t0))
    OUT.write_text(json.dumps(clean(res), separators=(",", ":"), allow_nan=False) + "\n")
    v = res["variants"]["confirmed"]
    print(f"reversals: {res['universe']} tickers, {v.get('n')} confirmed trades, mean {v.get('mean')}% "
          f"vs baseline {res['baseline'].get('mean')}% ({res['baseline'].get('n')}), CI {v.get('ci')} -> {v['verdict']['label']}; "
          f"day1 n={res['variants']['day1'].get('n')} mean {res['variants']['day1'].get('mean')}%; live {len(res['live'])}; "
          f"{res['seconds']}s")
    for c in res.get("case", {}).get("BYND", []):
        print("  BYND", c)
    for e in errors[:5]:
        print("  !", e)


if __name__ == "__main__":
    main()
