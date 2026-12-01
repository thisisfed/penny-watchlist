"""Refresh live data for the penny watchlist.

Reads data/watchlist.json (hand-curated) and writes data/live.json with:
  - price, day / 5-day / 1-month change, relative volume, 30-day price + volume series (Yahoo Finance)
  - market cap, float, short interest, days to cover, next earnings date (Yahoo, where available)
  - recent SEC filings that usually mean new shares are coming (S-1, S-3, F-1, F-3, 424B, EFFECT)
  - FINRA daily short-sale volume (free Reg SHO files)
  - a 0-10 squeeze meter with a confidence grade and its breakdown (model in scripts/squeeze.py)
  - a 0-10 "pop" score: how likely a +10% run is within five sessions
  - a self-audit: each day's scores are logged to data/state.json and graded against the next 5 sessions
  - a scan of today's big sub-$5 movers on US exchanges, with automatic red flags
Then renders og.png (social preview) from the result.

Free data only. Run: python scripts/update.py   (or --mock to test offline)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WATCHLIST = ROOT / "data" / "watchlist.json"
OUT = ROOT / "data" / "live.json"
STATE = ROOT / "data" / "state.json"   # committed: last-good float/short data + the score log

sys.path.insert(0, str(Path(__file__).resolve().parent))
import squeeze  # noqa: E402

# SEC requires automated clients to send a contact email in the User-Agent.
# Set it as the repository secret SEC_CONTACT; without it, filings are skipped.
SEC_CONTACT = os.environ.get("SEC_CONTACT", "").strip()
SEC_UA = f"penny-watchlist {SEC_CONTACT}"
DILUTION_FORMS = ("S-1", "S-3", "F-1", "F-3", "424B", "EFFECT")
FILING_LOOKBACK_DAYS = 30
US_EXCHANGES = ["NMS", "NGM", "NCM", "NYQ", "ASE", "PCX"]

# The automatic screen: every sub-$5 US-listed stock with a crowded short side and enough trading to matter.
UNIVERSE_MAX = 300          # names kept from the screen, most-shorted first
SCAN_EVERY_MIN = 110        # the screen is priced every ~2 hours, not every run, to stay under Yahoo's limits
INFO_BUDGET = 45            # slow per-name float/short lookups per scan run (rotated; cached in state.json)
INFO_REFRESH_DAYS = 3
PAPER = {"k": 5, "stake": 100, "cost_pct": 1.0}   # pretend money: £100 in each of the top 5, 1% spread per trip


def clean(v):
    """Make numbers JSON-safe (no NaN/inf)."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def r4(v):
    v = clean(v)
    return None if v is None else round(v, 4)


# ---------------------------------------------------------------- prices
def history_row(df, now: datetime) -> dict:
    """Quote fields from one ticker's daily bars. Kept separate from the network code so it can be tested."""
    row: dict = {}
    df = df.dropna(subset=["Close"])
    if not len(df):
        return row
    closes, vols = df["Close"], df["Volume"]
    highs = df["High"] if "High" in df else closes
    bar_date = df.index[-1].date()
    row["close"] = clean(closes.iloc[-1])
    row["prev_close"] = clean(closes.iloc[-2]) if len(closes) > 1 else None
    row["volume"] = clean(vols.iloc[-1])
    row["avg_vol_20d"] = clean(vols.iloc[-21:-1].mean()) if len(vols) > 2 else None
    prev_avg = clean(vols.iloc[-22:-2].mean()) if len(vols) > 3 else None
    prev_rv = clean(vols.iloc[-2] / prev_avg) if prev_avg else None
    rv, basis = squeeze.live_rel_vol(row["volume"], row["avg_vol_20d"], bar_date, prev_rv, now)
    row["rel_vol"], row["rel_vol_basis"] = clean(rv), basis
    row["chg_5d"] = clean((closes.iloc[-1] / closes.iloc[-6] - 1) * 100) if len(closes) > 5 else None
    row["chg_1m"] = clean((closes.iloc[-1] / closes.iloc[-22] - 1) * 100) if len(closes) > 21 else None
    row["spark"] = [r4(c) for c in closes.iloc[-30:]]
    row["vspark"] = [clean(v) for v in vols.iloc[-30:]]
    row["as_of"] = bar_date.isoformat()
    row["_series"] = [(i.strftime("%Y-%m-%d"), clean(c), clean(h)) for i, c, h in zip(df.index, closes, highs)]
    if "Stock Splits" in df:
        sp = df["Stock Splits"].dropna()
        sp = sp[(sp > 0) & (sp != 1)]
        if len(sp):
            row["split"] = {"date": sp.index[-1].strftime("%Y-%m-%d"), "ratio": clean(sp.iloc[-1])}
    return row


def fetch_prices(tickers: list[str], errors: list[str]) -> dict:
    import yfinance as yf

    now = datetime.now(timezone.utc)
    out: dict[str, dict] = {}
    hist = None
    for attempt in range(2):  # Yahoo drops the odd request; one retry removes most blank runs
        try:
            hist = yf.download(
                tickers, period="3mo", interval="1d", group_by="ticker",
                auto_adjust=False, actions=True, progress=False, threads=False,
            )
            if hist is not None and len(hist):
                break
        except Exception as e:  # noqa: BLE001
            if attempt:
                errors.append(f"history download failed: {e}")
            time.sleep(3)

    for t in tickers:
        row: dict = {}
        try:
            df = hist[t] if hist is not None and len(tickers) > 1 else hist
            if df is not None:
                row = history_row(df, now)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{t}: history parse failed: {e}")

        tk = yf.Ticker(t)
        try:
            fi = tk.fast_info

            def grab(attr):
                try:
                    return getattr(fi, attr)
                except Exception:  # noqa: BLE001
                    return None

            row["price"] = clean(grab("last_price"))
            row["prev_close"] = row.get("prev_close") or clean(grab("previous_close"))
            row["market_cap"] = clean(grab("market_cap"))
            row["year_high"] = clean(grab("year_high"))
            row["year_low"] = clean(grab("year_low"))
            row["shares"] = clean(grab("shares"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{t}: quote failed: {e}")

        # Float, short interest, earnings date: slower endpoint, best effort.
        # When it fails, main() falls back to the last good values in data/state.json.
        try:
            info = tk.info or {}
            row["float_shares"] = clean(info.get("floatShares"))
            row["shares_short"] = clean(info.get("sharesShort"))
            si = clean(info.get("shortPercentOfFloat"))  # Yahoo sends a fraction (0.18 = 18%)
            row["short_pct"] = si * 100 if si is not None and si < 3 else si
            sid = info.get("dateShortInterest")
            row["short_as_of"] = datetime.fromtimestamp(sid, timezone.utc).strftime("%Y-%m-%d") if sid else None
            ets = info.get("earningsTimestampStart") or info.get("earningsTimestamp")
            if ets:
                ed = datetime.fromtimestamp(ets, timezone.utc).date()
                if ed >= date.today() - timedelta(days=1):
                    row["earnings_date"] = ed.isoformat()
            row["year_high"] = row.get("year_high") or clean(info.get("fiftyTwoWeekHigh"))
            row["market_cap"] = row.get("market_cap") or clean(info.get("marketCap"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{t}: info failed: {e}")
        time.sleep(0.2)

        price = row.get("price") or row.get("close")
        row["price"] = price
        if price and row.get("prev_close"):
            row["chg_pct"] = clean((price / row["prev_close"] - 1) * 100)
        out[t] = row
    return out


def fetch_bulk(tickers: list[str], errors: list[str]) -> dict:
    """Daily bars only (one batched download), for the automatic screen. No per-name quote calls."""
    import yfinance as yf

    now = datetime.now(timezone.utc)
    out: dict[str, dict] = {}
    if not tickers:
        return out
    hist = None
    for attempt in range(2):
        try:
            hist = yf.download(tickers, period="3mo", interval="1d", group_by="ticker",
                               auto_adjust=False, actions=True, progress=False, threads=True)
            if hist is not None and len(hist):
                break
        except Exception as e:  # noqa: BLE001
            if attempt:
                errors.append(f"screen history download failed: {e}")
            time.sleep(5)
    for t in tickers:
        try:
            df = hist[t] if hist is not None and len(tickers) > 1 else hist
            row = history_row(df, now) if df is not None else {}
        except Exception:  # noqa: BLE001
            row = {}
        if row.get("close"):
            row["price"] = row["close"]
            if row.get("prev_close"):
                row["chg_pct"] = clean((row["price"] / row["prev_close"] - 1) * 100)
        out[t] = row
    return out


def fetch_info(t: str) -> dict:
    """Float, short interest and earnings date for one name (Yahoo's slow endpoint)."""
    import yfinance as yf

    info = yf.Ticker(t).info or {}
    row = {"float_shares": clean(info.get("floatShares")), "shares_short": clean(info.get("sharesShort"))}
    si = clean(info.get("shortPercentOfFloat"))
    row["short_pct"] = si * 100 if si is not None and si < 3 else si
    sid = info.get("dateShortInterest")
    row["short_as_of"] = datetime.fromtimestamp(sid, timezone.utc).strftime("%Y-%m-%d") if sid else None
    ets = info.get("earningsTimestampStart") or info.get("earningsTimestamp")
    if ets:
        ed = datetime.fromtimestamp(ets, timezone.utc).date()
        if ed >= date.today() - timedelta(days=1):
            row["earnings_date"] = ed.isoformat()
    return row


def screen_universe(errors: list[str]) -> list[dict]:
    """Every sub-$5 US-exchange stock with 10%+ of its float sold short and 300k+ shares a day, most-shorted first."""
    import yfinance as yf
    from yfinance import EquityQuery as Q

    base = [Q("gt", ["intradayprice", 0.2]), Q("lt", ["intradayprice", 5]),
            Q("gt", ["avgdailyvol3m", 300_000]), Q("eq", ["region", "us"]), Q("is-in", ["exchange", *US_EXCHANGES])]
    tries = [(base + [Q("gt", ["short_percentage_of_float.value", 10])], "short_percentage_of_float.value"),
             (base, "avgdailyvol3m")]  # if Yahoo rejects the short-interest field, fall back to the most traded
    for i, (conds, sort) in enumerate(tries):
        quotes: list = []
        try:
            for offset in range(0, UNIVERSE_MAX, 250):
                got = yf.screen(Q("and", conds), offset=offset, size=min(250, UNIVERSE_MAX - offset),
                                sortField=sort, sortAsc=False).get("quotes", [])
                quotes += got
                if len(got) < 250:
                    break
        except Exception as e:  # noqa: BLE001
            errors.append(f"automatic screen ({'short interest' if i == 0 else 'volume'}) failed: {e}")
            continue
        out, seen = [], set()
        for q in quotes:
            sym = q.get("symbol")
            if not sym or sym in seen or "." in sym or "^" in sym:
                continue
            if q.get("exchange") and q["exchange"] not in US_EXCHANGES:
                continue
            seen.add(sym)
            out.append({"ticker": sym, "name": q.get("shortName") or q.get("longName") or sym,
                        "market_cap": clean(q.get("marketCap")), "year_high": clean(q.get("fiftyTwoWeekHigh")),
                        "year_low": clean(q.get("fiftyTwoWeekLow")), "shares": clean(q.get("sharesOutstanding")),
                        "short_pct": None, "by": "short interest" if i == 0 else "volume"})
        if out:
            if i:
                errors.append("automatic screen fell back to the most-traded names (short-interest filter unavailable)")
            return out
    return []


# ---------------------------------------------------------------- SEC filings
def fetch_filings(tickers: list[str], errors: list[str]) -> dict:
    import requests

    if not SEC_CONTACT:
        errors.append("SEC filings skipped: add a SEC_CONTACT repository secret (an email) to enable them")
        return {}
    s = requests.Session()
    s.headers.update({"User-Agent": SEC_UA, "Accept-Encoding": "gzip, deflate"})
    try:
        r0 = s.get("https://www.sec.gov/files/company_tickers.json", timeout=30)
        r0.raise_for_status()
        cik_by_ticker = {v["ticker"].upper(): int(v["cik_str"]) for v in r0.json().values()}
    except Exception as e:  # noqa: BLE001
        errors.append(f"SEC ticker map failed: {e}")
        return {}

    cutoff = (datetime.now(timezone.utc) - timedelta(days=FILING_LOOKBACK_DAYS)).date().isoformat()
    out: dict[str, dict] = {}
    for t in tickers:
        cik = cik_by_ticker.get(t.upper())
        if not cik:
            continue
        try:
            time.sleep(0.15)  # stay well under SEC's 10 requests/second
            j = s.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", timeout=30).json()
            r = j["filings"]["recent"]
            hits = []
            for form, fdate, acc, doc in zip(r["form"], r["filingDate"], r["accessionNumber"], r["primaryDocument"]):
                if fdate < cutoff:
                    break
                if form.startswith(DILUTION_FORMS):
                    url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"
                    hits.append({"form": form, "date": fdate, "url": url, "id": acc})
            out[t] = {"cik": cik, "items": hits[:8]}
        except Exception as e:  # noqa: BLE001
            errors.append(f"{t}: SEC filings failed: {e}")
    return out


# ---------------------------------------------------------------- FINRA short-sale volume
def fetch_short_volume(errors: list[str], want: int = 5) -> list[dict]:
    """Last few FINRA Reg SHO daily short-sale volume files (off-exchange trades, all US-listed symbols)."""
    import requests

    days, day, tried = [], datetime.now(squeeze.NY).date(), 0
    s = requests.Session()
    s.headers.update({"User-Agent": "penny-watchlist (github.com/thisisfed/penny-watchlist)"})
    while len(days) < want and tried < 12:
        tried += 1
        if day.weekday() < 5:
            try:
                r = s.get(f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{day:%Y%m%d}.txt", timeout=30)
                if r.status_code == 200:
                    parsed = squeeze.parse_regsho(r.text)
                    if len(parsed) > 1000:  # a real file lists thousands of symbols
                        days.append(parsed)
            except Exception as e:  # noqa: BLE001
                errors.append(f"FINRA short volume {day}: {e}")
        day -= timedelta(days=1)
    if not days:
        errors.append("FINRA short-sale volume unavailable this run")
    return days


# ---------------------------------------------------------------- movers scan
def red_flags(q: dict) -> list[str]:
    flags = []
    price, hi, cap = q.get("price") or 0, q.get("year_high") or 0, q.get("market_cap") or 0
    if price and hi and hi / price > 50:
        flags.append("52w high >50× price")
    if cap and cap < 5_000_000:
        flags.append("cap under $5M")
    if price and price < 0.10:
        flags.append("under $0.10")
    return flags


def scan_movers(errors: list[str]) -> list[dict]:
    import yfinance as yf

    quotes = []
    try:
        from yfinance import EquityQuery as Q

        query = Q("and", [
            Q("lt", ["intradayprice", 5]),
            Q("gt", ["intradayprice", 0.01]),
            Q("gt", ["percentchange", 15]),
            Q("gt", ["dayvolume", 1_000_000]),
            Q("eq", ["region", "us"]),
            Q("is-in", ["exchange", *US_EXCHANGES]),
        ])
        quotes = yf.screen(query, sortField="percentchange", sortAsc=False, size=40).get("quotes", [])
    except Exception as e:  # noqa: BLE001
        errors.append(f"custom screen failed, falling back: {e}")
        for name in ("day_gainers", "small_cap_gainers", "most_actives"):
            try:
                quotes += yf.screen(name, count=100).get("quotes", [])
            except Exception as e2:  # noqa: BLE001
                errors.append(f"screen {name} failed: {e2}")

    seen, movers = set(), []
    for q in quotes:
        sym = q.get("symbol")
        price = clean(q.get("regularMarketPrice"))
        chg = clean(q.get("regularMarketChangePercent"))
        if not sym or sym in seen or price is None or price >= 5 or (chg or 0) < 10:
            continue
        if q.get("exchange") and q["exchange"] not in US_EXCHANGES:
            continue
        seen.add(sym)
        vol, avg = clean(q.get("regularMarketVolume")), clean(q.get("averageDailyVolume3Month"))
        m = {
            "ticker": sym, "name": q.get("shortName") or q.get("longName") or "",
            "price": price, "chg_pct": chg, "volume": vol,
            "rel_vol": clean(vol / avg) if vol and avg else None,
            "market_cap": clean(q.get("marketCap")), "year_high": clean(q.get("fiftyTwoWeekHigh")),
            "exchange": q.get("exchange"),
        }
        m["flags"] = red_flags(m)
        movers.append(m)
    movers.sort(key=lambda x: x["chg_pct"] or 0, reverse=True)
    return movers[:30]


# ---------------------------------------------------------------- mock (offline test)
def mock(tickers):
    import random
    random.seed(7)
    today = datetime.now(timezone.utc).date()
    bdays = []
    d = today
    while len(bdays) < 64:
        d -= timedelta(days=1)
        if d.weekday() < 5:
            bdays.append(d.isoformat())
    bdays.reverse()
    si_date = bdays[-12]
    prices, shortvol = {}, {}
    for t in tickers:
        p = round(random.uniform(0.03, 4.5), 4)
        path = [p * (1 + random.uniform(-.35, .35)) for _ in bdays[:-1]] + [p]
        fl = random.choice([1.1e6, 8e6, 4e7, None])
        sp = random.choice([None, 4.0, 18.0, 44.0])
        prices[t] = {"price": p, "prev_close": p / (1 + random.uniform(-.3, .4)), "volume": 3e6, "avg_vol_20d": 1e6,
                     "rel_vol": random.choice([0.4, 1.1, 2.5, 8.9]), "rel_vol_basis": "full day", "chg_5d": random.uniform(-35, 80),
                     "chg_1m": 12.0, "market_cap": random.choice([3e6, 2.4e7, 1.1e8]), "year_high": p * random.choice([2, 8, 60]),
                     "year_low": p * 0.7, "float_shares": fl, "shares": 5e7,
                     "short_pct": sp, "shares_short": fl * sp / 100 if fl and sp else None,
                     "short_as_of": si_date if sp is not None else None,
                     "spark": [r4(c) for c in path[-30:]], "vspark": [random.uniform(1e5, 9e6) for _ in range(30)],
                     "as_of": bdays[-1], "_series": [(d, r4(c), r4(c * 1.08)) for d, c in zip(bdays, path)]}
        prices[t]["chg_pct"] = (p / prices[t]["prev_close"] - 1) * 100
        if random.random() > 0.2:
            shortvol[t] = (random.uniform(3e5, 7e5), 1e6)
    prices[tickers[0]]["split"] = {"date": bdays[-1], "ratio": 0.05}
    filings = {"RCT": {"cik": 2027360, "items": [{"form": "424B3", "date": "2026-10-19", "url": "https://www.sec.gov/", "id": "a1"},
                                                 {"form": "EFFECT", "date": "2026-10-29", "url": "https://www.sec.gov/", "id": "a2"}]},
               "INO": {"cik": 1055726, "items": [{"form": "424B5", "date": "2026-11-03", "url": "https://www.sec.gov/", "id": "a3"}]}}
    movers = [{"ticker": "ABCD", "name": "Mock Mover Inc", "price": 0.42, "chg_pct": 88.0, "volume": 9e7,
               "rel_vol": 40.0, "market_cap": 3e6, "year_high": 120.0, "exchange": "NCM"},
              {"ticker": "RCT", "name": "RedCloud Holdings", "price": 0.044, "chg_pct": 46.0, "volume": 9e7,
               "rel_vol": 9.0, "market_cap": 4.7e6, "year_high": 2.6, "exchange": "NCM"}]
    for m in movers:
        m["flags"] = red_flags(m)
    # a fake score log so the self-audit panel has something to show
    state = squeeze.new_state()
    for d in bdays[-30:-6]:
        squeeze.record_day(state, d, {t: [round(random.uniform(0, 9), 1), random.choice([45, 70, 90]), round(random.uniform(0, 9), 1)] for t in tickers})
    return prices, filings, movers, [shortvol] * 5, state


# ---------------------------------------------------------------- OG image
def render_og(wl: dict, live: dict, path: Path) -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return
    W, H = 1200, 630
    bg, ink, mute, up, down, line = (18, 18, 20), (236, 236, 240), (150, 150, 160), (74, 222, 128), (248, 113, 113), (44, 44, 51)
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)

    def font(size, bold=False, mono=False):
        names = (["DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"] if mono else
                 ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"])
        for base in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/", ""):
            try:
                return ImageFont.truetype(base + names[0], size)
            except OSError:
                continue
        return ImageFont.load_default(size=size)

    d.text((60, 48), "squeeze.thisisfed.xyz", font=font(24, mono=True), fill=mute)
    d.text((60, 84), "Penny Stock Watchlist", font=font(54, bold=True), fill=ink)
    d.text((60, 152), "Sub-$5 short-squeeze setups, scored 0–10 — with the dilution filings shown.", font=font(24), fill=mute)

    stocks = live["stocks"]
    names = {s["ticker"]: s for s in wl["stocks"]}
    ranked = sorted([t for t in stocks if names.get(t, {}).get("tier") != "X" and stocks[t].get("score") is not None],
                    key=lambda t: stocks[t]["score"], reverse=True)[:6]
    y = 212
    d.line((60, y - 14, W - 60, y - 14), fill=line, width=2)
    hdr = font(18, bold=True)
    for x, label in ((60, "TICKER"), (300, "PRICE"), (480, "DAY"), (640, "SQUEEZE"), (800, "NEXT")):
        d.text((x, y), label, font=hdr, fill=mute)
    y += 40
    for t in ranked:
        q = stocks[t]
        d.text((60, y), t, font=font(34, bold=True, mono=True), fill=ink)
        p = q.get("price")
        d.text((300, y + 4), (f"${p:.4f}".rstrip("0").rstrip(".") if p and p < 1 else f"${p:.2f}") if p else "—", font=font(28), fill=ink)
        c = q.get("chg_pct")
        d.text((480, y + 4), f"{c:+.1f}%" if c is not None else "—", font=font(28, bold=True), fill=up if (c or 0) >= 0 else down)
        sc = q["score"]
        d.rounded_rectangle((640, y + 6, 640 + int(sc * 12), y + 30), radius=6, fill=up if sc >= 6 else (245, 158, 11) if sc >= 4 else mute)
        d.text((640 + int(sc * 12) + 10, y + 4), f"{sc:.1f}", font=font(24, bold=True), fill=ink)
        dn = q.get("days_to_next")
        d.text((800, y + 6), (f"in {dn}d · " if dn is not None and dn >= 0 else "") + (q.get("next_label") or "")[:26],
               font=font(22), fill=mute)
        y += 50
    upd = datetime.fromisoformat(live["updated_at"])
    d.text((60, H - 52), f"Updated {upd:%d %m %Y %H:%M} UTC · Yahoo (delayed) + SEC EDGAR · not investment advice",
           font=font(20), fill=mute)
    img.save(path, optimize=True)


def load_state() -> dict:
    try:
        st = json.loads(STATE.read_text())
        st.setdefault("fundamentals", {})
        st.setdefault("days", [])
        return st
    except (OSError, ValueError):
        return squeeze.new_state()


def score_one(s: dict, q: dict, items: list, shortvol: list, state: dict, today: date, screened: bool = False):
    """Data hygiene + both scores for one name, in place. Returns its price series (for the self-audit)."""
    t = s["ticker"]
    ser = q.pop("_series", [])
    flags = []
    note = squeeze.use_cache(q, state["fundamentals"].get(t), today)
    if note and not screened:  # the screen always reads float/short from the rotating cache; no need to say so
        flags.append(note)
    elif not note and (q.get("float_shares") or q.get("short_pct") is not None):
        state["fundamentals"][t] = {k: q.get(k) for k in ("float_shares", "shares_short", "short_pct", "short_as_of")}
        state["fundamentals"][t]["saved"] = today.isoformat()
    q.update(squeeze.short_volume_summary(shortvol, t))
    flags += squeeze.normalise_short(q, today)
    q["ret_since_si"] = clean(squeeze.return_since(ser, q.get("short_as_of"), q.get("price")))
    if q.get("rel_vol_basis") == "previous session":
        flags.append("Relative volume is from the previous session (too early in the day)")
    q["flags"] = flags
    q.update(squeeze.squeeze_score(s, q, items, today))
    q.update(squeeze.pop_score(s, q, items, ser, today))
    return ser


def screened_note(q: dict) -> str:
    bits = []
    if q.get("short_pct") is not None:
        bits.append(f"{q['short_pct']:.0f}% of its float is sold short")
    if q.get("days_to_cover") is not None:
        bits.append(f"{q['days_to_cover']:.1f} days to cover")
    if q.get("float_shares"):
        bits.append(f"{q['float_shares'] / 1e6:.1f}M shares float")
    return ("Found by the automatic screen: " + ", ".join(bits) + ".") if bits else "Found by the automatic screen."


def previous_live() -> dict:
    """The last published live.json (the runner starts from a clean checkout, so it isn't on disk)."""
    try:
        return json.loads(OUT.read_text())
    except (OSError, ValueError):
        pass
    import requests
    cname = (ROOT / "CNAME").read_text().strip() if (ROOT / "CNAME").exists() else "squeeze.thisisfed.xyz"
    r = requests.get(f"https://{cname}/data/live.json", params={"v": int(time.time())}, timeout=30)
    r.raise_for_status()
    return r.json()


def scan_due(state: dict, now: datetime, force: bool) -> bool:
    last = state.get("scan", {}).get("at")
    if force or not last:
        return True
    last = datetime.fromisoformat(last)
    if now - last >= timedelta(minutes=SCAN_EVERY_MIN):
        return True
    ny = now.astimezone(squeeze.NY)
    close = ny.replace(hour=16, minute=20, second=0, microsecond=0)
    return ny.weekday() < 5 and ny >= close and last < close  # always once after the close, so every name is logged


def run_screen(state, curated, shortvol, today, errors):
    """Price, check and score the automatic screen. Also prices names logged earlier that have since dropped out of
    the screen, so the audit grades them too (otherwise the collapses would quietly vanish from the record)."""
    universe = screen_universe(errors)
    if universe:
        state["scan"]["meta"] = {u["ticker"]: {k: u[k] for k in ("name", "market_cap", "year_high", "year_low", "shares")} for u in universe}
    else:
        errors.append("automatic screen returned nothing: re-using the last list")
    meta = state["scan"].get("meta", {})
    names = [t for t in meta if t not in curated][:UNIVERSE_MAX]
    pending = sorted({t for d in state["days"][-12:] for t in d["s"] if t not in d["o"] and t not in curated and t not in names})
    prices = fetch_bulk(names + pending, errors)

    # rotate the slow float/short lookups: never-fetched first, then the oldest
    fund = state["fundamentals"]
    def age(t):
        d = squeeze._iso((fund.get(t) or {}).get("saved"))
        return (today - d).days if d else 10_000
    todo = sorted((t for t in names if age(t) >= INFO_REFRESH_DAYS), key=age, reverse=True)[:INFO_BUDGET]
    for t in todo:
        try:
            got = fetch_info(t)
            if got.get("float_shares") or got.get("short_pct") is not None:
                fund[t] = {k: got.get(k) for k in ("float_shares", "shares_short", "short_pct", "short_as_of")}
                fund[t]["saved"] = today.isoformat()
                if got.get("earnings_date"):
                    fund[t]["earnings_date"] = got["earnings_date"]
        except Exception as e:  # noqa: BLE001
            errors.append(f"{t}: info failed: {str(e)[:60]}")
        time.sleep(0.3)

    filings = fetch_filings(names, errors)
    rows, series = [], {}
    for t in names + pending:
        q = prices.get(t) or {}
        m = meta.get(t, {})
        for k in ("market_cap", "year_high", "year_low", "shares"):
            q[k] = q.get(k) or m.get(k)
        if (fund.get(t) or {}).get("earnings_date"):
            q["earnings_date"] = fund[t]["earnings_date"]
        s = {"ticker": t, "name": m.get("name") or t, "tier": "S", "rh": "check",
             "risk": "Picked by an automatic screen, not checked by hand. Read the filings and the news before trusting the score."}
        series[t] = score_one(s, q, (filings.get(t) or {}).get("items", []), shortvol, state, today, screened=True)
        prices[t] = q
        if t in names:
            s["why"] = screened_note(q)
            rows.append(s)
    state["scan"]["at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return rows, {t: prices[t] for t in names}, {t: prices[t] for t in pending}, filings, series


def main():
    wl = json.loads(WATCHLIST.read_text())
    tickers = [s["ticker"] for s in wl["stocks"]]
    errors: list[str] = []
    is_mock = "--mock" in sys.argv
    now = datetime.now(timezone.utc)
    today, frac = squeeze.session_fraction(now)
    if is_mock:
        prices, filings, movers, shortvol, state = mock(tickers)
    else:
        state = load_state()
        prices = fetch_prices(tickers, errors)
        filings = fetch_filings(tickers, errors)
        shortvol = fetch_short_volume(errors)
        movers = scan_movers(errors)

    series, splits = {}, {}
    for s in wl["stocks"]:
        t = s["ticker"]
        q = prices.setdefault(t, {})
        splits[t] = q.get("split")
        series[t] = score_one(s, q, (filings.get(t) or {}).get("items", []), shortvol, state, today)

    ok = sum(1 for v in prices.values() if v.get("price"))
    if ok == 0 and not is_mock:
        sys.exit("no prices fetched — keeping previous deploy")

    # The automatic screen: re-priced every ~2 hours; in between, the last results are carried over as they were.
    state.setdefault("scan", {})
    curated = set(tickers)
    screened, scan_prices, pend_prices, scan_at = [], {}, {}, state["scan"].get("at")
    fresh_scan = False
    if is_mock:
        fake = ["MOCKA", "MOCKB", "MOCKC"]
        mp = mock(fake)[0]
        for t in fake:
            s = {"ticker": t, "name": f"{t} Screened Inc", "tier": "S", "rh": "check", "risk": "Mock."}
            score_one(s, mp[t], [], shortvol, state, today, screened=True)
            s["why"] = screened_note(mp[t])
            screened.append(s)
            scan_prices[t] = mp[t]
        scan_at = now.isoformat(timespec="seconds")
    elif scan_due(state, now, "--scan" in sys.argv):
        try:
            screened, scan_prices, pend_prices, sfil, sser = run_screen(state, curated, shortvol, today, errors)
            filings.update(sfil)
            series.update(sser)
            for t, q in {**scan_prices, **pend_prices}.items():
                splits[t] = q.get("split")
            scan_at, fresh_scan = state["scan"]["at"], True
        except Exception as e:  # noqa: BLE001
            errors.append(f"automatic screen failed: {e}")
    if not screened and not is_mock:
        try:
            prev = previous_live()
            screened = [r for r in prev.get("screened", []) if r["ticker"] not in curated]
            scan_prices = {r["ticker"]: prev["stocks"][r["ticker"]] for r in screened if r["ticker"] in prev.get("stocks", {})}
            filings.update({t: prev["filings"][t] for t in scan_prices if t in prev.get("filings", {})})
            scan_at = prev.get("scan_at") or scan_at
        except Exception as e:  # noqa: BLE001
            errors.append(f"could not carry over the last screen: {e}")

    # Self-audit: log each finished session once, then grade older logs against what happened next.
    dates = [v["as_of"] for v in prices.values() if v.get("as_of")]
    bar = max(set(dates), key=dates.count) if dates else None
    finished = bar and (bar < today.isoformat() or frac >= 1 and now.astimezone(squeeze.NY).hour * 60 + now.astimezone(squeeze.NY).minute >= 980)
    logged = False
    to_log = dict(prices)
    if fresh_scan:
        to_log.update(scan_prices)
    if finished and not is_mock:
        logged = squeeze.record_day(state, bar, {t: [v["score"], v["conf"], v.get("pop") if v.get("pop_known") else None] for t, v in to_log.items()
                                        if v.get("as_of") == bar and v.get("score") is not None})
    graded = squeeze.settle(state, series, splits)
    unpriced = [t for t in tickers if not prices[t].get("as_of")]
    if unpriced:
        errors.append("No price history (delisted, halted or renamed?): " + ", ".join(unpriced))
    print(f"score log: last bar {bar}, session finished {bool(finished)}, logged today {logged}, "
          f"newly graded {graded}, days on file {len(state['days'])}")
    if not is_mock:
        STATE.write_text(json.dumps(state, separators=(",", ":"), allow_nan=False) + "\n")

    avoid = {x["ticker"] for x in wl["stocks"] if x.get("tier") == "X"}
    live = {
        "updated_at": now.isoformat(timespec="seconds"),
        "source": "Yahoo Finance (delayed) · FINRA · SEC EDGAR",
        "stocks": {**prices, **scan_prices}, "filings": filings, "movers": movers,
        "screened": screened, "scan_at": scan_at,
        "calibration": squeeze.calibration(state),
        "pop_calibration": squeeze.calibration(state, col=2, hit=squeeze.POP_HIT),
        "paper": {**PAPER, "squeeze": squeeze.paper(state, 0, PAPER["k"], PAPER["stake"], PAPER["cost_pct"], avoid),
                  "pop": squeeze.paper(state, 2, PAPER["k"], PAPER["stake"], PAPER["cost_pct"], avoid),
                  "pop_v2": squeeze.paper(state, 2, PAPER["k"], PAPER["stake"], PAPER["cost_pct"], avoid, pop_model=2),
                  "all": squeeze.paper(state, None, PAPER["k"], PAPER["stake"], PAPER["cost_pct"], avoid)},
        "errors": errors[:50],
    }
    OUT.write_text(json.dumps(live, indent=1, allow_nan=False))
    try:
        render_og(wl, live, ROOT / "og.png")
    except Exception as e:  # noqa: BLE001
        print("  ! og image failed:", e)

    print(f"wrote {OUT.name}: {ok}/{len(tickers)} priced, {len(screened)} screened (scan {scan_at}), "
          f"{len(movers)} movers, {len(errors)} errors")
    print("  paper:", {k: (v.get("trades"), v.get("pnl")) for k, v in live["paper"].items() if isinstance(v, dict)})
    for e in errors[:10]:
        print("  !", e)
    top = sorted(prices.items(), key=lambda kv: kv[1].get("score") or 0, reverse=True)[:8]
    for t, v in top:
        print(f"  {t:6} squeeze {v.get('score')} ({v.get('conf_label')})  ${v.get('price')}  "
              f"pop {v.get('pop')} ({v.get('pop_rate')}% habit)  SI {v.get('short_pct') and round(v['short_pct'], 1)}  float {v.get('float_shares')}  flags {v.get('flags')}")
    print("  filings:", {k: [f["form"] for f in v["items"]] for k, v in filings.items() if v.get("items")})
    print("  movers:", [(m["ticker"], m["price"], round(m["chg_pct"] or 0)) for m in movers[:8]])
    print("  audit:", live["calibration"])


if __name__ == "__main__":
    main()
