"""FP32 evaluation of the revision experiments. Writes results/results_rev_fp32.json.

  label_budget : BS PA-PINN trained with L labelled points, with and without the PDE term
  physics_only : BS PA-PINN with labels only on the moneyness edges
  heston       : Heston PA-PINN (full labels / 300 labels; with and without the PDE term)
  domain       : D-PINN and PA-PINN from the paper on the 20,000-point domain test set
Metrics: chain price MAE (BS chain or Heston analogue), domain MAE / P99 / max (dollars),
and static no-arbitrage violations over the 13 grid slices of gen_aws.py.
"""
import glob, json, os, re
import numpy as np, torch
from common import PINN, PayoffPINN, R_FIXED, eval_chain, bs_call
import heston as H
from eval2_lib import domain_test, fp32_price, err_stats, SPOT
from gen_aws import grid_slices, DK

ROWS = eval_chain()
CK = np.array([r["K"] for r in ROWS]); CT = np.array([r["tau"] for r in ROWS]); CS = np.array([r["sigma"] for r in ROWS])
CHAIN_REF = {False: np.array([r["price"] for r in ROWS]),
             True: H.heston_call(SPOT, CK, CT, R_FIXED, CS ** 2)}
DOM = {h: domain_test(h) for h in (False, True)}


def load(path):
    b = os.path.basename(path)
    m = H.HestonPayoffPINN() if b.startswith("heston") else (PayoffPINN() if ("payoff" in b or b.startswith("bs_")) else PINN())
    m.load_state_dict(torch.load(path, map_location="cpu")); m.eval(); return m


def arb_counts(price_fn, heston):
    """price_fn(K, tau, vol) -> dollars. Returns violation fractions pooled over all slices."""
    tot = dict(negative=0, lower_bound=0, monotone=0, convex=0); n = dict(p=0, d1=0, d2=0)
    for t, v in grid_slices(heston):
        c = price_fn(DK, np.full_like(DK, t), np.full_like(DK, v))
        lb = np.maximum(SPOT - DK * np.exp(-R_FIXED * t), 0.0)
        d1 = np.diff(c); d2 = c[2:] - 2 * c[1:-1] + c[:-2]
        tot["negative"] += int(np.sum(c < 0)); tot["lower_bound"] += int(np.sum(c < lb - 0.01))
        tot["monotone"] += int(np.sum(d1 > 0.01)); tot["convex"] += int(np.sum(d2 < -0.01))
        n["p"] += len(c); n["d1"] += len(d1); n["d2"] += len(d2)
    return dict(negative=tot["negative"] / n["p"], lower_bound=tot["lower_bound"] / n["p"],
                monotone=tot["monotone"] / n["d1"], convex=tot["convex"] / n["d2"])


def evaluate(path):
    model = load(path); heston = isinstance(model, H.HestonPayoffPINN)
    f = lambda K, t, v: fp32_price(model, SPOT / K, t, v) * K
    d = DOM[heston]
    rec = dict(chain_mae=float(np.abs(f(CK, CT, CS ** 2 if heston else CS) - CHAIN_REF[heston]).mean()))
    rec.update({"domain_" + k: v for k, v in err_stats(f(d["K"], d["tau"], d["vol"]), d["ref"]).items()})
    rec.update({"arb_" + k: v for k, v in arb_counts(f, heston).items()})
    return rec


def agg(recs):
    return {k: [float(np.mean([r[k] for r in recs])), float(np.std([r[k] for r in recs]))] for k in recs[0]} | {"n": len(recs)}


GROUPS = {
    "dpinn_paper": "runs/lam0.005_seed[0-4].pt",
    "papinn_paper": "runs/payoff_log_lam0.005_seed[0-4].pt",
    "papinn_paper_nopde": "runs/payoff_log_lam0_seed[0-4].pt",
}
for L in (30, 100, 300, 1000):
    for lam in ("0", "0.05"):
        GROUPS[f"bs_L{L}_lam{lam}"] = f"runs2/bs_L{L}_B0_lam{lam}_seed[0-4].pt"
for lam in ("5", "50"):
    GROUPS[f"bs_boundary_lam{lam}"] = f"runs2/bs_L0_B1000_lam{lam}_seed0.pt"
for L, lams in ((-1, ("0", "0.005")), (300, ("0", "0.05"))):
    for lam in lams:
        GROUPS[f"heston_L{L}_lam{lam}"] = f"runs2/heston_L{L}_B0_lam{lam}_seed[0-4].pt"

if __name__ == "__main__":
    out = {}
    for g, pat in GROUPS.items():
        paths = sorted(glob.glob(pat))
        if not paths:
            print("missing", g); continue
        out[g] = agg([evaluate(p) for p in paths])
        print(g, {k: (round(v[0], 4) if isinstance(v, list) else v) for k, v in out[g].items()}, flush=True)
    json.dump(out, open("results/results_rev_fp32.json", "w"), indent=1)
