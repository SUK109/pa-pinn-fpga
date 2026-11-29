"""Generate the full-pipeline HLS projects and test inputs for the AWS run (hls_aws/).

Per project, full_in.txt holds (in this order, see input_blocks()):
  chain   : the 90-contract evaluation chain (BS) or its Heston analogue (v = sigma^2)
  domain  : 20,000 random contracts over the full input domain (eval2_lib.domain_test)
  grids   : 441-strike no-arbitrage grids ($0.25 steps, K = 540..650, S = 595) at
            tau in {1, 7, 30, 90} days x three volatility levels, plus the paper's 30DTE grid
"""
import json, os, sys
import numpy as np
os.environ.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
os.environ.setdefault("SDKROOT", "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
import build_full as B
from common import eval_chain
from eval2_lib import domain_test, SPOT

DK = np.arange(540.0, 650.0 + 1e-9, 0.25)
TAUS = [1 / 365, 7 / 365, 30 / 365, 90 / 365]
VOLS = {False: [0.15, 0.30, 0.45], True: [0.0225, 0.09, 0.20]}
EXTRA = {False: (30 / 365, 0.18), True: (30 / 365, 0.0324)}


def grid_slices(heston):
    sl = [(t, v) for t in TAUS for v in VOLS[heston]]
    sl.append(EXTRA[heston])
    return sl


def input_blocks(heston):
    rows = eval_chain()
    cK = np.array([r["K"] for r in rows]); cT = np.array([r["tau"] for r in rows])
    cV = np.array([r["sigma"] for r in rows]) ** (2 if heston else 1)
    d = domain_test(heston)
    blocks = [("chain", cK, cT, cV), ("domain", d["K"], d["tau"], d["vol"])]
    for t, v in grid_slices(heston):
        blocks.append((f"grid_{t*365:.0f}d_{v:g}", DK, np.full_like(DK, t), np.full_like(DK, v)))
    return blocks


def write_all_inputs(outdir, heston):
    blocks = input_blocks(heston)
    K = np.concatenate([b[1] for b in blocks]); T = np.concatenate([b[2] for b in blocks])
    V = np.concatenate([b[3] for b in blocks])
    B.write_inputs(os.path.join(outdir, "full_in.txt"), np.full(len(K), SPOT), K, T, V)
    return [(b[0], len(b[1])) for b in blocks]


if __name__ == "__main__":
    os.makedirs("hls_aws", exist_ok=True)
    models = {"bs": "runs/payoff_log_lam0.005_seed{}.pt", "heston": "runs2/heston_L-1_B0_lam0.005_seed{}.pt"}
    csim, layout = [], {}
    for mk, pat in models.items():
        for seed in range(5):
            for prec in ("mixed16_rilut", "mixed12_rilut"):
                name = f"full_{mk}_{prec}_s{seed}"
                out = os.path.join("hls_aws", name)
                if not os.path.exists(os.path.join(out, "build_pricer_top.tcl")):
                    _, he = B.build(pat.format(seed), out, prec)
                layout[name] = write_all_inputs(out, mk == "heston")
                csim.append(name)
    open("hls_aws/csim.list", "w").write("\n".join(csim) + "\n")
    impl = ["full_bs_mixed16_rilut_s0 pricer_top", "full_bs_mixed12_rilut_s0 pricer_top",
            "full_heston_mixed16_rilut_s0 pricer_top"] + \
           [f"mlp_{n} pinn_pricer" for n in ("orig_uniform_16_6", "orig_mixed16_lut8192",
                                             "fix1_mixed16_default_lut", "fix12_mixed16", "fix12_mixed12")]
    open("hls_aws/impl.list", "w").write("\n".join(impl) + "\n")
    json.dump(layout, open("hls_aws/layout.json", "w"), indent=1)
    print(len(csim), "csim projects;", len(impl), "impl runs")
