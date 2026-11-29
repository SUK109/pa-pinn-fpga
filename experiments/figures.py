"""Generate fig1_training_loss.pdf and fig2_validation.pdf for the manuscript."""
import json, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.environ.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
os.environ.setdefault("SDKROOT", "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
from evaluate_lib import load, hls_model_build
from common import R_FIXED, SPOT, REGIMES, bs_call

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "lines.linewidth": 1.1, "legend.frameon": False})
os.makedirs("../figures", exist_ok=True)
TAG = "lam0.005_seed0"

# ---- Fig. 1: training curves -------------------------------------------------------------
h = np.load(f"runs/{os.environ.get('FIG1_TAG', TAG)}_hist.npy")
fig, ax = plt.subplots(figsize=(3.4, 2.2))
ax.semilogy(h[:, 0], h[:, 1], color="#1f4e8c", label="Total loss")
ax.semilogy(h[:, 0], 100 * h[:, 2], color="#c45a1a", ls="--", label=r"$\lambda_{\rm data}\mathcal{L}_{\rm data}$")
ax.semilogy(h[:, 0], 0.005 * h[:, 3], color="#3a7d44", ls=":", label=r"$\lambda_{\rm PDE}\mathcal{L}_{\rm PDE}$")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (log scale)"); ax.legend(fontsize=7)
ax.grid(alpha=0.25, lw=0.4)
fig.tight_layout(); fig.savefig("../figures/fig1_training_loss.pdf"); plt.close(fig)

# ---- Fig. 2: prices vs strike, FP32 and fixed point -----------------------------------------
cfgs = json.load(open("synth_kit/configs.json"))
model = load(f"runs/{TAG}.pt")
hm_u16 = hls_model_build(model, cfgs["orig_uniform_16_6"]["prec"], "hls_prj/fig_u16")
hm_m16 = hls_model_build(model, cfgs["orig_mixed16_lut8192"]["prec"], "hls_prj/fig_m16")
K = np.linspace(540, 650, 221)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
for ax, (reg, (tau, sig)) in zip(axes, REGIMES.items()):
    m = SPOT / K
    ref = bs_call(SPOT, K, tau, R_FIXED, sig)[0]
    xr = np.stack([m, np.full_like(m, tau), np.full_like(m, R_FIXED), np.full_like(m, sig)], 1)
    with torch.no_grad():
        fp = model(torch.tensor(xr, dtype=torch.float32)).numpy().ravel() * K
    xs = np.ascontiguousarray(((xr - [1, .125, .04, .30]) / [.15, .125, .04, .20]).astype(np.float32))
    u16 = np.asarray(hm_u16.predict(xs)).ravel() * K
    m16 = np.asarray(hm_m16.predict(xs)).ravel() * K
    ax.plot(K, ref, color="black", lw=1.6, label="Closed-form Black–Scholes")
    ax.plot(K, fp, color="#1f4e8c", ls="--", label="D-PINN FP32")
    ax.plot(K, m16, color="#3a7d44", ls="-.", label="Mixed 16-bit, 8192-LUT")
    ax.plot(K, u16, color="#c45a1a", lw=0.8, label="Uniform ap_fixed<16,6>")
    ax.set_title(f"{reg} ($\\sigma$={sig})"); ax.set_xlabel("Strike K ($)"); ax.grid(alpha=0.25, lw=0.4)
axes[0].set_ylabel("Call price ($)"); axes[0].legend(fontsize=6.5)
fig.tight_layout(); fig.savefig("../figures/fig2_validation.pdf"); plt.close(fig)
print("figures written")
