"""Hardware accuracy for the revision. Writes results/results_rev_hw.json.

  full pipeline (PA-PINN BS and Heston; feature stage + MLP + output stage): Vitis HLS 2025.2
      C simulation outputs from AWS (hls_aws_results/<project>/full_out.txt)
  D-PINN uniform <16,6> and mixed-16 T=8192: hls4ml C simulation of the MLP (this machine)
Same test inputs for every design: chain, 20,000-point domain test, 13 strike-grid slices.
"""
import glob, json, os
import numpy as np
os.environ.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
os.environ.setdefault("SDKROOT", "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
from common import R_FIXED, SHIFT, SCALE
import heston as H
from eval2_lib import domain_test, err_stats, SPOT
from gen_aws import input_blocks

LAYOUT = json.load(open("hls_aws/layout.json"))
REF = {}
for he in (False, True):
    bl = input_blocks(he)
    K = np.concatenate([b[1] for b in bl]); T = np.concatenate([b[2] for b in bl]); V = np.concatenate([b[3] for b in bl])
    REF[he] = dict(blocks=[(b[0], len(b[1])) for b in bl], K=K, T=T, V=V)
REF[False]["chain_ref"] = None


def chain_ref(he):
    k, t, v = (REF[he][x][:90] for x in ("K", "T", "V"))
    if he:
        return H.heston_call(SPOT, k, t, R_FIXED, v)
    from common import bs_call
    return bs_call(SPOT, k, t, R_FIXED, v)[0]


DOM = {he: domain_test(he) for he in (False, True)}
CREF = {he: chain_ref(he) for he in (False, True)}


def metrics(prices, he):
    blocks = REF[he]["blocks"]; out = {}; i = 0; arb = dict(negative=[0, 0], lower_bound=[0, 0], monotone=[0, 0], convex=[0, 0])
    for name, n in blocks:
        p = prices[i:i + n]; K = REF[he]["K"][i:i + n]; T = REF[he]["T"][i:i + n]; i += n
        if name == "chain":
            out["chain_mae"] = float(np.abs(p - CREF[he]).mean())
        elif name == "domain":
            out.update({"domain_" + k: v for k, v in err_stats(p, DOM[he]["ref"]).items()})
        else:
            lb = np.maximum(SPOT - K * np.exp(-R_FIXED * T), 0.0)
            d1 = np.diff(p); d2 = p[2:] - 2 * p[1:-1] + p[:-2]
            for k, bad, tot in (("negative", np.sum(p < 0), len(p)), ("lower_bound", np.sum(p < lb - 0.01), len(p)),
                                ("monotone", np.sum(d1 > 0.01), len(d1)), ("convex", np.sum(d2 < -0.01), len(d2))):
                arb[k][0] += int(bad); arb[k][1] += tot
    out.update({"arb_" + k: v[0] / v[1] for k, v in arb.items()})
    return out


def agg(recs):
    return {k: [float(np.mean([r[k] for r in recs])), float(np.std([r[k] for r in recs]))] for k in recs[0]} | {"n": len(recs)}


res = {}
# ---- full pipeline (AWS Vitis C simulation) --------------------------------------------------
groups = {}
for p in sorted(glob.glob("hls_aws_results/full_*/full_out.txt")):
    name = p.split("/")[1]; he = "heston" in name
    prices = np.loadtxt(p)
    assert len(prices) == len(REF[he]["K"]), (name, len(prices))
    groups.setdefault(name.rsplit("_s", 1)[0], []).append(metrics(prices, he))
for g, recs in groups.items():
    res[g] = agg(recs); print(g, {k: round(v[0], 4) for k, v in res[g].items() if k != "n"}, res[g]["n"])

# ---- D-PINN hardware (hls4ml C simulation of the MLP) ----------------------------------------
if "--dpinn" in os.sys.argv:
    from evaluate_lib import hls_model_build
    from evaluate_fix_models import load_any
    cfg = json.load(open("synth_kit/configs.json"))
    Kc, Tc, Vc = REF[False]["K"], REF[False]["T"], REF[False]["V"]
    X = ((np.stack([SPOT / Kc, Tc, np.full_like(Kc, R_FIXED), Vc], 1) - SHIFT) / SCALE).astype(np.float32)
    for name in ("orig_uniform_16_6", "orig_mixed16_lut8192"):
        recs = []
        for seed in range(5):
            hm = hls_model_build(load_any(f"runs/lam0.005_seed{seed}.pt"), cfg[name]["prec"], f"hls_prj/rev_{name}_s{seed}")
            v = np.asarray(hm.predict(np.ascontiguousarray(X))).ravel().astype(np.float64)
            recs.append(metrics(v * Kc, False))
        res["dpinn_" + name] = agg(recs); print(name, {k: round(v[0], 4) for k, v in res["dpinn_" + name].items() if k != "n"})
old = json.load(open("results/results_rev_hw.json")) if os.path.exists("results/results_rev_hw.json") else {}
old.update(res)
json.dump(old, open("results/results_rev_hw.json", "w"), indent=1)
