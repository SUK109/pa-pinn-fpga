"""Fig. 3: D-PINN vs. PA-PINN + RI-LUT, FP32 and bit-accurate hardware, prices and errors."""
import json, os, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.environ.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
os.environ.setdefault("SDKROOT", "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
from evaluate_lib import hls_model_build
from evaluate_fix_models import load_any
from common import R_FIXED, SPOT, REGIMES, bs_call, payoff_features_np, SHIFT, SCALE
import evaluate_fix_hw as hw
plt.rcParams.update({"font.size": 8, "font.family": "serif", "lines.linewidth": 1.1, "legend.frameon": False})
cfg = json.load(open("synth_kit/configs.json"))
orig = load_any("runs/lam0.005_seed0.pt"); fix = load_any("runs/payoff_log_lam0.005_seed0.pt")
hm_o = hls_model_build(orig, cfg["orig_uniform_16_6"]["prec"], "hls_prj/fig3_orig")
hm_f = hls_model_build(fix, cfg["fix12_mixed16"]["prec"], "hls_prj/fig3_fix")
K = np.linspace(540, 650, 441)
fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.2), sharex=True)
for j, (reg, (tau, sig)) in enumerate(REGIMES.items()):
    m = SPOT / K; tt = np.full_like(m, tau); ss = np.full_like(m, sig)
    ref = bs_call(SPOT, K, tau, R_FIXED, sig)[0]
    x = torch.tensor(np.stack([m, tt, np.full_like(m, R_FIXED), ss], 1), dtype=torch.float32)
    with torch.no_grad():
        po = orig(x).numpy().ravel() * K; pf = fix(x).numpy().ravel() * K
    ho = np.asarray(hm_o.predict(np.ascontiguousarray(((x.numpy() - SHIFT) / SCALE).astype(np.float32)))).ravel() * K
    yf = np.asarray(hm_f.predict(np.ascontiguousarray(payoff_features_np(m, tt, R_FIXED, ss).astype(np.float32)))).ravel()
    hf = hw.payoff_output_fixed(yf, m, tt, ss) * K
    a0 = ax[0, j]
    a0.plot(K, ref, "k", lw=1.8, label="Closed-form Black–Scholes")
    a0.plot(K, ho, color="#c45a1a", lw=0.8, label="D-PINN, HW ap_fixed<16,6>")
    a0.plot(K, po, color="#1f4e8c", ls="--", label="D-PINN, FP32")
    a0.plot(K, hf, color="#3a7d44", ls="-.", label="PA-PINN + RI-LUT, HW 16-bit")
    a0.set_title(f"{reg} ($\\sigma$={sig})"); a0.grid(alpha=.25, lw=.4)
    a1 = ax[1, j]
    for y, c, ls, lab in [(ho, "#c45a1a", "-", "D-PINN HW"), (po, "#1f4e8c", "--", "D-PINN FP32"),
                          (pf, "#7a4fa0", ":", "PA-PINN FP32"), (hf, "#3a7d44", "-.", "PA-PINN + RI-LUT HW")]:
        a1.semilogy(K, np.maximum(np.abs(y - ref), 1e-4), color=c, ls=ls, lw=0.9, label=lab)
    a1.set_xlabel("Strike K ($)"); a1.grid(alpha=.25, lw=.4); a1.set_ylim(1e-4, 50)
ax[0, 0].set_ylabel("Call price ($)"); ax[1, 0].set_ylabel("|Error| ($, log)")
ax[0, 0].legend(fontsize=6.3); ax[1, 1].legend(fontsize=6.3, ncol=2)
fig.tight_layout(); fig.savefig("../figures/fig3_fixes.pdf"); print("fig3 written")
