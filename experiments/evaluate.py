"""Evaluate trained PINNs: accuracy, ablation, no-arbitrage, and bit-accurate fixed point.

Fixed-point results use hls4ml's C-simulation (bit-accurate ap_fixed arithmetic, including
accumulators and the 1,024-entry tanh lookup table), i.e. exactly what the synthesized RTL
computes. Requires DEVELOPER_DIR/SDKROOT pointing at the Command Line Tools on macOS.
"""
import glob, json, os, re, sys
import numpy as np
import torch
import hls4ml
from evaluate_lib import load, hls_model_build
from common import PINN, R_FIXED, SPOT, REGIMES, bs_call, eval_chain, pinn_price_greeks

os.environ.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
os.environ.setdefault("SDKROOT", "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
torch.set_num_threads(4)
os.makedirs("results", exist_ok=True)
PART, CLOCK_NS = "xcu200-fsgd2104-2-e", 5.0       # Alveo U200, 200 MHz target

ROWS = eval_chain()
REF_P = np.array([r["price"] for r in ROWS]); REF_D = np.array([r["delta"] for r in ROWS])
REF_G = np.array([r["gamma"] for r in ROWS]); KS = np.array([r["K"] for r in ROWS])
SCALED = np.array([[(r["m"] - 1) / .15, (r["tau"] - .125) / .125, (R_FIXED - .04) / .04,
                    (r["sigma"] - .30) / .20] for r in ROWS], dtype=np.float32)

# dense strike grid for no-arbitrage checks
DK = np.arange(540.0, 650.0 + 1e-9, 0.25)
DENSE = [(reg, tau, sig) for reg, (tau, sig) in REGIMES.items()]


def metrics(price, delta=None, gamma=None, mask=None):
    mask = np.ones(len(ROWS), bool) if mask is None else mask
    ae = np.abs(price - REF_P)[mask]
    big = mask & (REF_P >= 0.10)
    out = dict(price_mae=float(ae.mean()), price_mae_pct_spot=float(ae.mean() / SPOT * 100),
               price_max_ae=float(ae.max()),
               med_rel_err_pct=float(np.median(np.abs(price - REF_P)[big] / REF_P[big]) * 100),
               n_rel=int(big.sum()))
    if delta is not None:
        out["delta_mae"] = float(np.abs(delta - REF_D)[mask].mean())
        out["gamma_mae"] = float(np.abs(gamma - REF_G)[mask].mean())
        out["gamma_rel_mae_pct"] = float(np.abs(gamma - REF_G)[mask].mean() / REF_G[mask].mean() * 100)
    return out


def arbitrage(price_fn):
    """price_fn(m, tau, sigma) -> V~ array. Returns violation fractions on dense strike grid."""
    res = {}
    for reg, tau, sig in DENSE:
        m = SPOT / DK
        c = price_fn(m, np.full_like(m, tau), np.full_like(m, sig)) * DK
        lb = np.maximum(SPOT - DK * np.exp(-R_FIXED * tau), 0.0)
        d1 = np.diff(c); d2 = c[2:] - 2 * c[1:-1] + c[:-2]
        res[reg] = dict(
            lower_bound=float(np.mean(c < lb)), lower_bound_1c=float(np.mean(c < lb - 0.01)),
            negative_price=float(np.mean(c < 0)),
            monotone=float(np.mean(d1 > 0)), monotone_1c=float(np.mean(d1 > 0.01)),
            convex=float(np.mean(d2 < 0)), convex_1c=float(np.mean(d2 < -0.01)))
    return res


def torch_fn(model):
    def f(m, tau, sig):
        x = torch.tensor(np.stack([m, tau, np.full_like(m, R_FIXED), sig], 1), dtype=torch.float32)
        with torch.no_grad():
            return model(x).squeeze(1).numpy().astype(np.float64)
    return f


# ---------------------------------------------------------------- 1. FP32 + ablation
runs = sorted(glob.glob("runs/*.json"))
fp32 = {}
for j in runs:
    s = json.load(open(j)); tag = os.path.basename(j)[:-5]
    model = load(f"runs/{tag}.pt")
    p, d, g = pinn_price_greeks(model, ROWS)
    gamma_neg = float(np.mean(g < 0))
    fp32[tag] = dict(lam_pde=s["lam_pde"], seed=s["seed"], train_seconds=s["train_seconds"],
                     final_pde_mse=s["final_pde_mse"], final_data_mse=s["final_data_mse"],
                     **metrics(p, d, g), gamma_negative_frac=gamma_neg,
                     arbitrage=arbitrage(torch_fn(model)))

def agg(rows, key):
    v = np.array([r[key] for r in rows]); return [float(v.mean()), float(v.std())]

ablation = {}
for lam in sorted({v["lam_pde"] for v in fp32.values()}):
    rs = [v for v in fp32.values() if v["lam_pde"] == lam]
    ablation[str(lam)] = {k: agg(rs, k) for k in
                          ["price_mae", "med_rel_err_pct", "delta_mae", "gamma_mae", "final_pde_mse",
                           "gamma_negative_frac"]}
    ablation[str(lam)]["convex_viol_1DTE"] = agg([r["arbitrage"]["1DTE"] for r in rs], "convex")
    ablation[str(lam)]["convex_viol_30DTE"] = agg([r["arbitrage"]["30DTE"] for r in rs], "convex")
    ablation[str(lam)]["lower_bound_viol_1DTE"] = agg([r["arbitrage"]["1DTE"] for r in rs], "lower_bound")
    ablation[str(lam)]["n_seeds"] = len(rs)

# ---------------------------------------------------------------- 2. breakdown (paper config)
PAPER = sorted(t for t in fp32 if fp32[t]["lam_pde"] == 0.005)
breakdown = {}
for reg in REGIMES:
    for b in ["ITM", "ATM", "OTM"]:
        mask = np.array([r["regime"] == reg and r["bucket"] == b for r in ROWS])
        vals = []
        for tag in PAPER:
            p, d, g = pinn_price_greeks(load(f"runs/{tag}.pt"), ROWS)
            vals.append(metrics(p, d, g, mask))
        breakdown[f"{reg}_{b}"] = dict(n=int(mask.sum()), **{k: agg(vals, k) for k in
                                       ["price_mae", "delta_mae", "gamma_mae", "med_rel_err_pct"]})

# ---------------------------------------------------------------- 3. fixed point
def weight_only(model, W, I):
    q = PINN(); q.load_state_dict(model.state_dict())
    f = 2.0 ** (W - I); lo, hi = -2.0 ** (I - 1), 2.0 ** (I - 1) - 1 / f
    with torch.no_grad():
        for p_ in q.net.parameters():
            p_.copy_(torch.clamp(torch.round(p_ * f) / f, lo, hi))
    return q


def hls_model(model, cfgname, prec, outdir):
    return hls_model_build(model, prec, outdir, part=PART, clock_ns=CLOCK_NS)


def hls_fn(hm):
    def f(m, tau, sig):
        x = np.stack([(m - 1) / .15, (tau - .125) / .125, np.full_like(m, (R_FIXED - .04) / .04),
                      (sig - .30) / .20], 1).astype(np.float32)
        return np.asarray(hm.predict(np.ascontiguousarray(x))).reshape(-1).astype(np.float64)
    return f


def apf(W, I): return f"ap_fixed<{W},{I}>"

FIXED_CFGS = {
    # The manuscript's configuration: every signal in one format
    "uniform_16_6": dict(weight=apf(16, 6), bias=apf(16, 6), accum=apf(16, 6), act=apf(16, 6),
                         out=apf(16, 6), inp=apf(16, 6)),
    "uniform_12_4": dict(weight=apf(12, 4), bias=apf(12, 4), accum=apf(12, 4), act=apf(12, 4),
                         out=apf(12, 4), inp=apf(12, 4)),
}
FIXED_CFGS.update(json.load(open("mixed_configs.json")) if os.path.exists("mixed_configs.json") else {})

fixed = {}
for tag in PAPER:
    model = load(f"runs/{tag}.pt")
    for W, I in [(16, 6), (12, 4)]:
        q = weight_only(model, W, I)
        fn = torch_fn(q)
        p = fn(np.array([r["m"] for r in ROWS]), np.array([r["tau"] for r in ROWS]),
               np.array([r["sigma"] for r in ROWS])) * KS
        fixed.setdefault(f"weightonly_{W}_{I}", []).append(dict(**metrics(p), arbitrage=arbitrage(fn)))
    for name, prec in FIXED_CFGS.items():
        hm = hls_model(model, name, prec, f"hls_prj/{tag}_{name}")
        fn = hls_fn(hm)
        p = fn(np.array([r["m"] for r in ROWS]), np.array([r["tau"] for r in ROWS]),
               np.array([r["sigma"] for r in ROWS])) * KS
        fixed.setdefault(name, []).append(dict(**metrics(p), arbitrage=arbitrage(fn)))

fixed_summary = {}
for name, rs in fixed.items():
    fixed_summary[name] = {k: agg(rs, k) for k in ["price_mae", "price_mae_pct_spot", "med_rel_err_pct",
                                                   "price_max_ae"]}
    for reg in REGIMES:
        for chk in ["negative_price", "lower_bound_1c", "monotone_1c", "convex_1c", "convex"]:
            fixed_summary[name][f"{chk}_{reg}"] = agg([r["arbitrage"][reg] for r in rs], chk)
    fixed_summary[name]["n_seeds"] = len(rs)
fixed_summary["fp32"] = {k: agg([fp32[t] for t in PAPER], k)
                         for k in ["price_mae", "price_mae_pct_spot", "med_rel_err_pct", "price_max_ae",
                                   "delta_mae", "gamma_mae"]}
for reg in REGIMES:
    for chk in ["negative_price", "lower_bound_1c", "monotone_1c", "convex_1c", "convex"]:
        fixed_summary["fp32"][f"{chk}_{reg}"] = agg([fp32[t]["arbitrage"][reg] for t in PAPER], chk)

# weight ranges (to size integer bits)
wr = {}
model = load(f"runs/{PAPER[0]}.pt")
for n, p_ in model.net.named_parameters():
    wr[n] = float(p_.abs().max())

json.dump(dict(fp32_runs=fp32, ablation=ablation, breakdown=breakdown, fixed=fixed_summary,
               weight_abs_max=wr), open("results/results.json", "w"), indent=1)
print(json.dumps(dict(ablation=ablation, fixed=fixed_summary, weight_abs_max=wr), indent=1))
