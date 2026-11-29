"""LUT design study (Table: tanh LUT variants) on the original model, seed 0.

Metrics: price MAE on the 90-contract chain, and 30DTE adjacent-strike monotonicity and
convexity violations (dense 441-strike grid, $0.01 tolerance). Bit-accurate hls4ml C-sim.
"""
import json, os, numpy as np
os.environ.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
os.environ.setdefault("SDKROOT", "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
from evaluate_lib import hls_model_build
from evaluate_fix_models import load_any
from common import eval_chain, R_FIXED, SPOT, SHIFT, SCALE
import torch

a = lambda W, I: f"ap_fixed<{W},{I}>"
rows = eval_chain(); K = np.array([r["K"] for r in rows]); ref = np.array([r["price"] for r in rows])
X = ((np.array([[r["m"], r["tau"], R_FIXED, r["sigma"]] for r in rows]) - SHIFT) / SCALE).astype(np.float32)
DK = np.arange(540, 650.001, 0.25); mm = SPOT / DK; tau, sig = 30 / 365, 0.18
Xd = ((np.stack([mm, np.full_like(mm, tau), np.full_like(mm, R_FIXED), np.full_like(mm, sig)], 1) - SHIFT) / SCALE).astype(np.float32)
model = load_any("runs/lam0.005_seed0.pt")
rng = np.random.default_rng(1); n = 200000
D = ((np.stack([rng.uniform(.85, 1.15, n), rng.uniform(.002, .25, n), np.full(n, R_FIXED), rng.uniform(.1, .5, n)], 1) - SHIFT) / SCALE).astype(np.float32)
ranges = []
with torch.no_grad():
    h = torch.tensor(D)
    for L in model.net:
        h = L(h)
        if isinstance(L, torch.nn.Linear) and len(ranges) < 3:
            ranges.append(float(h.abs().max()) * 1.1)
base = dict(weight=a(16, 4), bias=a(16, 4), accum=a(24, 8), act=a(16, 2), out=a(20, 1), out_accum=a(28, 6),
            inp=a(16, 2), table=a(18, 2), table_size=1024, tanh_ranges=ranges)
w24 = dict(act=a(24, 2), table=a(24, 2), accum=a(32, 8))
variants = [
    ("hls4ml default, 16-bit act", "default", 1024, 16, {}),
    ("centred, range-matched", "centred", 1024, 16, dict(tanh_mode=1)),
    ("interpolated", "interp", 1024, 16, dict(tanh_mode=2)),
    ("interpolated", "interp", 256, 16, dict(tanh_mode=2, table_size=256)),
    ("interpolated", "interp", 128, 16, dict(tanh_mode=2, table_size=128)),
    ("interpolated", "interp", 128, 20, dict(tanh_mode=2, table_size=128, act=a(20, 2), table=a(20, 2))),
    ("interpolated", "interp", 128, 24, dict(tanh_mode=2, table_size=128, **w24)),
    ("interpolated", "interp", 256, 24, dict(tanh_mode=2, table_size=256, **w24)),
    ("interpolated", "interp", 1024, 24, dict(tanh_mode=2, table_size=1024, **w24)),
]
out = []
for label, mode, T, actw, extra in variants:
    hm = hls_model_build(model, dict(base, **extra), f"hls_prj/lut_{mode}_{T}_{actw}")
    p = np.asarray(hm.predict(np.ascontiguousarray(X))).ravel() * K
    c = np.asarray(hm.predict(np.ascontiguousarray(Xd))).ravel() * DK
    d2 = c[2:] - 2 * c[1:-1] + c[:-2]
    out.append(dict(mode=mode, T=T, act_bits=actw, price_mae=float(np.abs(p - ref).mean()),
                    nonmono_30DTE=float(np.mean(np.diff(c) > 0.01)), convex_30DTE=float(np.mean(d2 < -0.01))))
    print(out[-1])
json.dump(dict(ranges=ranges, variants=out), open("results/lut_study.json", "w"), indent=1)
