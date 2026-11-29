"""Evaluate Fix 1 (payoff-aware PINN) and Fix 2 (range-matched interpolated tanh LUT).

Writes results/results_fix.json. Hardware rows use bit-accurate hls4ml C-simulation of the
MLP; for the payoff-aware model the output stage (softplus LUT, scale by sigma*sqrt(tau),
add intrinsic) is emulated in fixed point as described in the paper.
"""
import glob, json, os
import numpy as np
import torch
os.environ.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
os.environ.setdefault("SDKROOT", "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
from evaluate_lib import hls_model_build
from common import (PINN, PayoffPINN, R_FIXED, SPOT, REGIMES, bs_call, eval_chain, pinn_price_greeks,
                    payoff_features_np, SHIFT, SCALE)

torch.set_num_threads(4)
ROWS = eval_chain()
RM = np.array([r["m"] for r in ROWS]); RT = np.array([r["tau"] for r in ROWS])
RS = np.array([r["sigma"] for r in ROWS]); KS = np.array([r["K"] for r in ROWS])
REF_P = np.array([r["price"] for r in ROWS]); REF_D = np.array([r["delta"] for r in ROWS])
REF_G = np.array([r["gamma"] for r in ROWS])
DK = np.arange(540.0, 650.0 + 1e-9, 0.25)
a = lambda W, I: f"ap_fixed<{W},{I}>"


def load_any(path):
    m = PayoffPINN() if "payoff" in os.path.basename(path) else PINN()
    m.load_state_dict(torch.load(path, map_location="cpu")); m.eval(); return m


def metrics(price, delta=None, gamma=None, mask=None):
    mask = np.ones(len(ROWS), bool) if mask is None else mask
    ae = np.abs(price - REF_P)[mask]; big = mask & (REF_P >= 0.10)
    out = dict(price_mae=float(ae.mean()), price_max_ae=float(ae.max()),
               med_rel_err_pct=float(np.median(np.abs(price - REF_P)[big] / REF_P[big]) * 100) if big.any() else float("nan"))
    if delta is not None:
        out["delta_mae"] = float(np.abs(delta - REF_D)[mask].mean())
        out["gamma_mae"] = float(np.abs(gamma - REF_G)[mask].mean())
    return out


def arbitrage(fn):
    res = {}
    for reg, (tau, sig) in REGIMES.items():
        m = SPOT / DK
        c = fn(m, np.full_like(m, tau), np.full_like(m, sig)) * DK
        lb = np.maximum(SPOT - DK * np.exp(-R_FIXED * tau), 0.0)
        d1 = np.diff(c); d2 = c[2:] - 2 * c[1:-1] + c[:-2]
        res[reg] = dict(negative_price=float(np.mean(c < 0)), lower_bound_1c=float(np.mean(c < lb - 0.01)),
                        monotone_1c=float(np.mean(d1 > 0.01)), convex_1c=float(np.mean(d2 < -0.01)))
    return res


def torch_fn(model):
    def f(m, tau, sig):
        x = torch.tensor(np.stack([m, tau, np.full_like(m, R_FIXED), sig], 1), dtype=torch.float32)
        with torch.no_grad():
            return model(x).squeeze(1).numpy().astype(np.float64)
    return f


# ---- fixed-point helpers ---------------------------------------------------------------------
def q(v, frac_bits):
    return np.round(np.asarray(v, np.float64) * 2.0 ** frac_bits) / 2.0 ** frac_bits

SP_R, SP_T = 8.0, 256
SP_GRID = -SP_R + 2 * SP_R * np.arange(SP_T) / (SP_T - 1)
SP_TABLE = q(np.logaddexp(0.0, SP_GRID), 18)            # ap_fixed<24,6>-class table entries

def softplus_lut(y):
    """Interpolated softplus LUT on [-8, 8], 256 entries; linear extension above +8."""
    y = np.asarray(y, np.float64)
    pos = (np.clip(y, -SP_R, SP_R) + SP_R) * (SP_T - 1) / (2 * SP_R)
    i = np.minimum(np.floor(pos).astype(int), SP_T - 2)
    f = q(pos - i, 16)
    out = q(SP_TABLE[i] + (SP_TABLE[i + 1] - SP_TABLE[i]) * f, 18)
    return np.where(y > SP_R, q(y, 18), out)

def payoff_output_fixed(y, m, tau, sig):
    intrinsic = q(np.maximum(m - np.exp(-R_FIXED * tau), 0.0), 22)    # from feed handler
    scale = q(sig * np.sqrt(tau), 20)                                 # from feed handler
    return q(intrinsic + q(scale * softplus_lut(y), 22), 22)


def features(model, m, tau, sig):
    if isinstance(model, PayoffPINN):
        return payoff_features_np(m, tau, R_FIXED, sig).astype(np.float32)
    x = np.stack([m, tau, np.full_like(m, R_FIXED), sig], 1)
    return ((x - SHIFT) / SCALE).astype(np.float32)


def preact_ranges(model, margin=1.1, n=200000):
    rng = np.random.default_rng(123)
    f = features(model, rng.uniform(.85, 1.15, n), rng.uniform(.002, .25, n), rng.uniform(.1, .5, n))
    out = []
    with torch.no_grad():
        h = torch.tensor(f)
        for L in model.net:
            h = L(h)
            if isinstance(L, torch.nn.Linear) and len(out) < 3:
                out.append(float(h.abs().max()) * margin)
    return out


def hw_fn(model, hm):
    def f(m, tau, sig):
        y = np.asarray(hm.predict(np.ascontiguousarray(features(model, m, tau, sig)))).reshape(-1).astype(np.float64)
        return payoff_output_fixed(y, m, tau, sig) if isinstance(model, PayoffPINN) else y
    return f


MIXED16 = dict(weight=a(16, 4), bias=a(16, 4), accum=a(24, 8), act=a(16, 2), preact=a(18, 4), out=a(20, 1),
               out_accum=a(28, 6), inp=a(16, 2), table=a(18, 2), table_size=1024)
FIX2 = dict(act=a(24, 2), preact=a(26, 4), table=a(24, 2), accum=a(32, 8), out=a(24, 4), out_accum=a(32, 8),
            table_size=128, tanh_mode=2)
HW = {
    "mixed16_default_lut": MIXED16,
    "mixed16_fix2": dict(MIXED16, **FIX2),
    "mixed12_fix2": dict(MIXED16, **FIX2, weight=a(12, 2), bias=a(12, 2)),
}
# payoff model's output y is not bounded by 1: widen the output type
PAYOFF_OUT = dict(out=a(24, 6), out_accum=a(32, 8))

GROUPS = {
    "baseline": "runs/lam0.005_seed[0-4].pt",
    "fix1_uniform": "runs/payoff_uniform_lam0.005_seed[0-4].pt",
    "fix1": "runs/payoff_log_lam0.005_seed[0-4].pt",
    "fix1_nopde": "runs/payoff_log_lam0_seed[0-4].pt",
}

def agg(rs, k):
    v = np.array([r[k] for r in rs], dtype=float); return [float(np.nanmean(v)), float(np.nanstd(v))]

ARB_KEYS = ["negative_price", "lower_bound_1c", "monotone_1c", "convex_1c"]
results = {"fp32": {}, "breakdown": {}, "hardware": {}, "ranges": {}}
for gname, pat in GROUPS.items():
    paths = sorted(glob.glob(pat))
    if not paths:
        continue
    rows, arbs, hw = [], [], {}
    for path in paths:
        model = load_any(path)
        p, d, g = pinn_price_greeks(model, ROWS)
        rows.append(dict(**metrics(p, d, g), gamma_negative_frac=float(np.mean(g < 0))))
        arbs.append(arbitrage(torch_fn(model)))
        if gname in ("baseline", "fix1"):
            rng_ = preact_ranges(model)
            results["ranges"][os.path.basename(path)] = rng_
            for hname, prec in HW.items():
                prec = dict(prec, tanh_ranges=rng_)
                if isinstance(model, PayoffPINN):
                    prec.update(PAYOFF_OUT)
                hm = hls_model_build(model, prec, f"hls_prj/fix_{gname}_{hname}_{os.path.basename(path)[:-3]}")
                fn = hw_fn(model, hm)
                ph = fn(RM, RT, RS) * KS
                hw.setdefault(hname, []).append(dict(**metrics(ph), arb=arbitrage(fn)))
        if gname == "fix1":
            for reg in REGIMES:
                for b in ["ITM", "ATM", "OTM"]:
                    mask = np.array([r["regime"] == reg and r["bucket"] == b for r in ROWS])
                    results["breakdown"].setdefault(f"{reg}_{b}", []).append(metrics(p, d, g, mask))
    summ = {k: agg(rows, k) for k in rows[0]}
    for reg in REGIMES:
        for k in ARB_KEYS:
            summ[f"{k}_{reg}"] = agg([x[reg] for x in arbs], k)
    summ["n_seeds"] = len(rows)
    results["fp32"][gname] = summ
    for hname, rs in hw.items():
        s = {k: agg(rs, k) for k in ["price_mae", "price_max_ae", "med_rel_err_pct"]}
        for reg in REGIMES:
            for k in ARB_KEYS:
                s[f"{k}_{reg}"] = agg([x["arb"][reg] for x in rs], k)
        results["hardware"][f"{gname}/{hname}"] = s

results["breakdown"] = {k: {kk: agg(v, kk) for kk in v[0]} | {"n": None} for k, v in results["breakdown"].items()}
json.dump(results, open("results/results_fix.json", "w"), indent=1)
print("done")
