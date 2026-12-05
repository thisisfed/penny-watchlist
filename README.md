# Squeeze — penny stock watchlist

Live at https://squeeze.thisisfed.xyz

An auto-updating watchlist of sub-$5 US exchange-listed stocks (the kind tradable on Robinhood UK), each with a catalyst, the key risk, the next dated trigger and the SEC filings that signal dilution.

- **Automatic screen** (tier S): every sub-$5 US-exchange stock with 10%+ of its float sold short and 300k+ shares a day, up to 300 names, most-shorted first. Priced in one batch about every two hours (and always once after the close, so all of them are logged); float/short details come from a rotating per-name lookup cached in `data/state.json`. Names that drop out of the screen are still priced until their logged scores are graded, so collapses can't vanish from the record. Unvetted: leads, not picks.
- **Hand-curated:** `data/watchlist.json` — tickers, tiers, notes, `next` catalyst dates, the calendar and the post-catalyst track record.
- **Automatic** (`scripts/update.py` → `data/live.json`, `og.png`):
  - delayed price, day / 5-day change, relative volume, 30-day price + volume series (Yahoo via `yfinance`)
  - market cap, float, short interest, days to cover, next earnings date where Yahoo has them
  - dilution-type SEC filings in the last 30 days (S-1, S-3, F-1, F-3, 424B, EFFECT), linked to EDGAR
  - FINRA daily short-sale volume (Reg SHO files, off-exchange trades)
  - the **squeeze meter** (`scripts/squeeze.py`, tested in `tests/`): 0–10 with a confidence grade
    - fuel: short interest (3), days to cover (1.5), float (1.5)
    - spark: shorts under water on rising volume (2), short-sale volume (1), dated catalyst (1) — scaled down when few shares are short
    - brakes: dilution filings (to −3), collapse signs (to −1.5); avoid-tier names are capped at 2
    - hygiene: stale short data earns half credit, reverse splits after the short-interest date are adjusted for, disagreeing sources use the lower figure, intraday volume is projected to a full day, and a failed Yahoo fetch falls back to the last good values
  - the **pop score** (v3, 01 12 2026): 0–10 for the chance of a +10% run within five sessions, net of sinking — up habit (4), daily swings (1), volume on a rising price (2.5), catalyst within days (2), small float (0.5); minus how often it fell 15%+ in five sessions (to −3), a steep downtrend (−1) and fresh offering prospectuses. v2 rewarded swings alone and its top picks lost ~25% in five sessions; its audit restarts with v3
  - **pretend money**: each session £100 into each of the top 5 by each score (and into every name, as the benchmark), sold five sessions later, minus 1% spread — the running profit or loss is on the page
  - a self-audit (both scores): each session's scores are logged once to `data/state.json` (committed by the workflow) and graded against the next 5 sessions; the page shows the result, good or bad
  - a scan of the day's sub-$5 movers on US exchanges with red flags
  - a social preview image of the top setups
- **Reversals tab** (`scripts/reversals.py` → `data/reversals.json`, tested in `tests/test_reversals.py`): once per finished US session, ~1,000 liquid US small caps (3 years of daily bars) are checked for sudden reversals — a crushed stock (65%+ off its 1-year high, at fresh 60-day lows) that closes up 10%+ on 3× volume near the top of its range, then closes higher again. Trades are managed with fixed rules (buy at the next open, trailing stop at highest close − 3× ATR(14), sell a third at +30%, 30-session limit, 1% costs) and the backtest is compared against random crushed stocks managed the same way, with a bootstrap interval and a verdict. The page shows the verdict above today's signals and open positions (buy / hold / trim / sell at the next open). Rules were fixed on 05 12 2026 before any results; survivors only (no delisted names).
- **Personal layer:** stars, notes and filing alerts live in the visitor's browser (localStorage). No accounts.
- **Schedule:** GitHub Actions, every 30 minutes 09:00–23:30 UTC on weekdays plus a daily weekend pass, deployed to GitHub Pages.

Run locally: `pip install -r requirements.txt && python scripts/update.py` (or `--mock` offline), then `python -m http.server`. Tests: `python -m unittest discover tests`.

Not investment advice.
