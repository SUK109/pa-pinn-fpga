"""LUT design study over both models and five seeds (revision of lut_study.py).

D-PINN rows use the datapath of lut_study.py (range estimates use a different sample draw, so
seed 0 differs slightly from the original single-seed table);
PA-PINN rows use the PA-PINN mixed-16 datapath of evaluate_fix.py, with its fixed-point
output stage. Metrics: chain price MAE and 30DTE / 1DTE strike-grid monotonicity and
convexity violations ($0.01 tolerance). Writes results/lut_study2.json.
"""
import json, os, sys, numpy as np, torch
os.environ.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
os.environ.setdefault("SDKROOT", "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
from evaluate_lib import hls_model_build
from evaluate_fix_models import load_any
from evaluate_fix_hw import payoff_output_fixed
from common import eval_chain, R_FIXED, SPOT, SHIFT, SCALE, REGIMES, PayoffPINN, payoff_features_np

a = lambda W, I: f"ap_fixed<{W},{I}>"
rows = eval_chain(); K = np.array([r["K"] for r in rows]); ref = np.array([r["price"] for r in rows])
CM = np.array([r["m"] for r in rows]); CT = np.array([r["tau"] for r in rows]); CS = np.array([r["sigma"] for r in rows])
DK = np.arange(540, 650.001, 0.25)


def feats(model, m, tau, sig):
    if isinstance(model, PayoffPINN):
        return payoff_features_np(m, tau, R_FIXED, sig).astype(np.float32)
    return ((np.stack([m, tau, np.full_like(m, R_FIXED), sig], 1) - SHIFT) / SCALE).astype(np.float32)


def ranges_for(model):
    rng = np.random.default_rng(1); n = 200000
    tau = (np.exp(rng.uniform(np.log(.002), np.log(.25), n)) if isinstance(model, PayoffPINN)
           else rng.uniform(.002, .25, n))
    D = feats(model, rng.uniform(.85, 1.15, n), tau, rng.uniform(.1, .5, n))
    out = []
    with torch.no_grad():
        h = torch.tensor(D)
        for L in model.net:
            h = L(h)
            if isinstance(L, torch.nn.Linear) and len(out) < 3:
                out.append(float(h.abs().max()) * 1.1)
    return out


def price(model, hm, m, tau, sig, Kv):
    y = np.asarray(hm.predict(np.ascontiguousarray(feats(model, m, tau, sig)))).ravel().astype(np.float64)
    v = payoff_output_fixed(y, m, tau, sig) if isinstance(model, PayoffPINN) else y
    return v * Kv


VARIANTS = [
    ("default", 1024, 16, {}),
    ("centred", 1024, 16, dict(tanh_mode=1)),
    ("interp", 1024, 16, dict(tanh_mode=2)),
    ("interp", 256, 16, dict(tanh_mode=2, table_size=256)),
    ("interp", 128, 16, dict(tanh_mode=2, table_size=128)),
    ("interp", 128, 20, dict(tanh_mode=2, table_size=128, act=a(20, 2), table=a(20, 2))),
    ("interp", 128, 24, dict(tanh_mode=2, table_size=128, W24=1)),
    ("interp", 256, 24, dict(tanh_mode=2, table_size=256, W24=1)),
    ("interp", 1024, 24, dict(tanh_mode=2, table_size=1024, W24=1)),
]
MODELS = {"dpinn": "runs/lam0.005_seed{}.pt", "papinn": "runs/payoff_log_lam0.005_seed{}.pt"}
seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2, 3, 4]
out = json.load(open("results/lut_study2.json")) if os.path.exists("results/lut_study2.json") else []
done = {(r["model"], r["seed"], r["mode"], r["T"], r["act_bits"]) for r in out}
for mname, pat in MODELS.items():
    for seed in seeds:
        model = load_any(pat.format(seed)); rr = ranges_for(model)
        if mname == "dpinn":
            base = dict(weight=a(16, 4), bias=a(16, 4), accum=a(24, 8), act=a(16, 2), out=a(20, 1),
                        out_accum=a(28, 6), inp=a(16, 2), table=a(18, 2), table_size=1024)
            w24 = dict(act=a(24, 2), table=a(24, 2), accum=a(32, 8))
        else:
            base = dict(weight=a(16, 4), bias=a(16, 4), accum=a(24, 8), act=a(16, 2), preact=a(18, 4),
                        out=a(24, 6), out_accum=a(32, 8), inp=a(16, 2), table=a(18, 2), table_size=1024)
            w24 = dict(act=a(24, 2), table=a(24, 2), accum=a(32, 8), preact=a(26, 4))
        for mode, T, actw, extra in VARIANTS:
            key = (mname, seed, mode, T, actw)
            if key in done:
                continue
            extra = dict(extra); W = extra.pop("W24", 0)
            prec = dict(base, **extra, tanh_ranges=rr, **(w24 if W else {}))
            hm = hls_model_build(model, prec, f"hls_prj/lut2_{mname}_s{seed}_{mode}_{T}_{actw}")
            rec = dict(model=mname, seed=seed, mode=mode, T=T, act_bits=actw,
                       price_mae=float(np.abs(price(model, hm, CM, CT, CS, K) - ref).mean()))
            for reg, (tau, sig) in REGIMES.items():
                mm = SPOT / DK
                c = price(model, hm, mm, np.full_like(mm, tau), np.full_like(mm, sig), DK)
                rec[f"nonmono_{reg}"] = float(np.mean(np.diff(c) > 0.01))
                rec[f"nonconvex_{reg}"] = float(np.mean((c[2:] - 2 * c[1:-1] + c[:-2]) < -0.01))
            out.append(rec); print(rec, flush=True)
            json.dump(out, open("results/lut_study2.json", "w"), indent=1)
