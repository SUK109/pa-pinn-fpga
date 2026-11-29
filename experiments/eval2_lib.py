"""Shared evaluation for the revision: domain-wide random test set and chain metrics."""
import numpy as np, torch
from common import R_FIXED, bs_call
import heston as H

SPOT = 595.0

def domain_test(heston, n=20000, seed=2026):
    """Random contracts over the full training domain (independent seed); S fixed at $595."""
    rng = np.random.default_rng(seed)
    m = rng.uniform(0.85, 1.15, n)
    tau = np.exp(rng.uniform(np.log(0.002), np.log(0.25), n))
    vol = rng.uniform(H.V_LO, H.V_HI, n) if heston else rng.uniform(0.10, 0.50, n)
    K = SPOT / m
    ref = H.heston_call(SPOT, K, tau, R_FIXED, vol) if heston else bs_call(SPOT, K, tau, R_FIXED, vol)[0]
    return dict(m=m, tau=tau, vol=vol, K=K, S=np.full(n, SPOT), ref=ref)

def fp32_price(model, m, tau, vol):
    x = torch.tensor(np.stack([m, tau, np.full_like(m, R_FIXED), vol], 1), dtype=torch.float32)
    with torch.no_grad():
        return model(x).squeeze(1).numpy().astype(np.float64)

def err_stats(p, ref):
    e = np.abs(p - ref)
    return dict(mae=float(e.mean()), p99=float(np.quantile(e, 0.99)), max=float(e.max()),
                rmse=float(np.sqrt(np.mean(e ** 2))))
