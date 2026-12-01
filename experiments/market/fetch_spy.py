"""Snapshot of the SPY call chain (Yahoo Finance via yfinance) for the real-data test.
Keeps calls with 1-91 calendar days to expiry; writes spy_calls_<date>.csv."""
import datetime as dt, pandas as pd, yfinance as yf
t = yf.Ticker("SPY")
spot = float(t.fast_info["last_price"])
now = pd.Timestamp.now(tz="America/New_York")
rows = []
for e in t.options:
    days = (pd.Timestamp(e, tz="America/New_York") + pd.Timedelta(hours=16) - now).total_seconds() / 86400
    if days <= 0 or days > 91: continue
    c = t.option_chain(e).calls
    c = c.assign(expiry=e, tau=days / 365.0, spot=spot)
    rows.append(c)
df = pd.concat(rows)
df["snap_time"] = now.isoformat()
fn = f"spy_calls_{now.date()}.csv"
df.to_csv(fn, index=False)
print(fn, len(df), "rows, spot", spot, "expiries", df.expiry.nunique(), "time", now)
