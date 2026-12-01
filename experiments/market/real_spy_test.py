"""Real-data test of the 16-bit PA-PINN pricing pipeline on a SPY call-chain snapshot.

Yahoo Finance returns no bid/ask outside trading hours, so the test uses each call's last trade
price, keeping calls that traded on 30 Nov 2026. The Black-Scholes implied volatility of that price is computed with the paper's model (r = 4.25%, no dividend), and the contract is kept if
its inputs lie inside the training domain (m = S/K in [0.85, 1.15], tau in [0.002, 0.25] years,
sigma in [0.10, 0.50]). The hardware pricer (bit-accurate C++ build of the HLS source for each of
5 seeds) prices every kept contract. Because the implied volatility reproduces the trade price exactly,
the error against the trade price is the pricer's error on real market inputs (real strikes, expiries and
volatility smile), not a test of the Black-Scholes model. Writes ../results/real_spy.json.
"""
import csv, glob, json, math, subprocess, sys, os
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

R = 0.0425
snap = sorted(glob.glob("spy_calls_*.csv"))[-1]
rows = list(csv.DictReader(open(snap)))
S = 732.919983                       # SPY close, 30 Nov 2026 (Yahoo Finance)
QUOTE_T = np.datetime64("2026-11-30T16:00")

def bs(S, K, t, s):
    sq = s * math.sqrt(t); d1 = (math.log(S / K) + (R + 0.5 * s * s) * t) / sq
    return S * norm.cdf(d1) - K * math.exp(-R * t) * norm.cdf(d1 - sq)

keep, why = [], dict(no_quote=0, outside_m=0, outside_tau=0, below_bound=0, outside_sigma=0)
for r in rows:
    K, last = float(r["strike"]), float(r["lastPrice"] or 0)
    bid, ask = float(r["bid"] or 0), float(r["ask"] or 0)
    if last <= 0 or not r["lastTradeDate"].startswith("2026-11-30"): why["no_quote"] += 1; continue
    t = float((np.datetime64(r["expiry"] + "T16:00") - QUOTE_T) / np.timedelta64(1, "m")) / (365 * 1440)
    m = S / K
    if not 0.85 <= m <= 1.15: why["outside_m"] += 1; continue
    if not 0.002 <= t <= 0.25: why["outside_tau"] += 1; continue
    mid = last
    lo = max(S - K * math.exp(-R * t), 0.0)
    if mid <= lo + 1e-6 or mid >= S: why["below_bound"] += 1; continue
    iv = brentq(lambda s: bs(S, K, t, s) - mid, 1e-4, 5.0, xtol=1e-12)
    if not 0.10 <= iv <= 0.50: why["outside_sigma"] += 1; continue
    keep.append((r["expiry"], K, t, iv, bid, ask, mid))
n = len(keep)
inp = "real_in.txt"
with open(inp, "w") as f:
    for e, K, t, iv, *_ in keep: f.write(f"{S:.6f} {K:.4f} {t:.10f} {iv:.10f}\n")
mid = np.array([k[6] for k in keep]); bid = np.array([k[4] for k in keep]); ask = np.array([k[5] for k in keep])
exp_ = np.array([k[0] for k in keep]); Ks = np.array([k[1] for k in keep])

def arb(p):
    mono = conv = checks_m = checks_c = 0
    for e in np.unique(exp_):
        i = np.where(exp_ == e)[0]; i = i[np.argsort(Ks[i])]
        k, c = Ks[i], p[i]
        for j in range(len(i) - 1):
            checks_m += 1; mono += c[j + 1] > c[j] + 0.01
        for j in range(1, len(i) - 1):
            checks_c += 1
            wl = (k[j + 1] - k[j]) / (k[j + 1] - k[j - 1])   # works for uneven strike steps
            conv += c[j] > wl * c[j - 1] + (1 - wl) * c[j + 1] + 0.01
    return dict(monotone=int(mono), monotone_checks=checks_m, convex=int(conv), convex_checks=checks_c)

out = dict(snapshot=snap, price_type="last trade on 30 Nov 2026; tau measured from 16:00 ET", spot=S, listed_calls=len(rows), kept=n,
           excluded=why, expiries=int(len(np.unique(exp_))),
           tau_days=[float(min(k[2] for k in keep) * 365), float(max(k[2] for k in keep) * 365)],
           iv_range=[float(min(k[3] for k in keep)), float(max(k[3] for k in keep))],
           trade_price_arb=arb(mid), seeds={})
for s in range(5):
    o = f"real_out_s{s}.txt"
    subprocess.run([f"bin/pricer_bs16_s{s}", inp, o], check=True, capture_output=True)
    p = np.loadtxt(o); e = np.abs(p - mid)
    big = mid >= 0.10
    out["seeds"][s] = dict(mae=float(e.mean()), p99=float(np.percentile(e, 99)), max=float(e.max()),
        within_001=float((e <= 0.01).mean()), within_005=float((e <= 0.05).mean()), within_010=float((e <= 0.10).mean()),
        median_rel_ge010=float(np.median(e[big] / mid[big])), within_1pct_ge010=float((e[big] / mid[big] <= 0.01).mean()),
        arb=arb(p))
keys = ["mae", "p99", "max", "within_001", "within_005", "within_010", "median_rel_ge010", "within_1pct_ge010"]
out["mean"] = {k: float(np.mean([out["seeds"][s][k] for s in range(5)])) for k in keys}
out["sd"] = {k: float(np.std([out["seeds"][s][k] for s in range(5)], ddof=1)) for k in keys}
out["arb_mean"] = {k: float(np.mean([out["seeds"][s]["arb"][k] for s in range(5)])) for k in ("monotone", "convex")}
json.dump(out, open("../results/real_spy.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "seeds"}, indent=1))
