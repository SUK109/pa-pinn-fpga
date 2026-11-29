"""Shared definitions: closed-form Black-Scholes, PINN model, evaluation chain.

Faithful to the manuscript specification:
  inputs x = [m, tau, r, sigma], m = S/K, output V~ = V/K
  affine scaling: [(m-1)/0.15, (tau-0.125)/0.125, (r-0.04)/0.04, (sigma-0.30)/0.20]
  MLP 4 -> 32 -> 32 -> 16 -> 1, tanh hidden activations (1,761 parameters)
"""
import math
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm

R_FIXED = 0.0425
SHIFT = np.array([1.0, 0.125, 0.04, 0.30])
SCALE = np.array([0.15, 0.125, 0.04, 0.20])

# Evaluation chain: synthetic SPY-like calls, 45 strikes x 2 maturities = 90 contracts
SPOT = 595.0
STRIKES = np.linspace(540.0, 650.0, 45)            # $2.50 spacing
REGIMES = {"1DTE": (1.0 / 365.0, 0.15), "30DTE": (30.0 / 365.0, 0.18)}


def bs_call(S, K, tau, r, sigma):
    """Closed-form Black-Scholes call price, delta, gamma (float64)."""
    S, K, tau, sigma = map(np.asarray, (S, K, tau, sigma))
    sq = sigma * np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / sq
    d2 = d1 - sq
    price = S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)
    delta = norm.cdf(d1)
    gamma = norm.pdf(d1) / (S * sq)
    return price, delta, gamma


class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("shift", torch.tensor(SHIFT, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(SCALE, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(4, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 16), nn.Tanh(),
            nn.Linear(16, 1),
        )

    def forward(self, x):                      # x: raw [m, tau, r, sigma]
        return self.net((x - self.shift) / self.scale)


def n_params(model):
    return sum(p.numel() for p in model.net.parameters())


def eval_chain():
    """Return list of dicts describing the 90 evaluation contracts."""
    rows = []
    for regime, (tau, sig) in REGIMES.items():
        p, d, g = bs_call(SPOT, STRIKES, tau, R_FIXED, sig)
        for K, pi, di, gi in zip(STRIKES, p, d, g):
            m = SPOT / K
            bucket = "ITM" if m > 1.02 else ("OTM" if m < 0.98 else "ATM")
            rows.append(dict(regime=regime, K=K, tau=tau, sigma=sig, m=m,
                             bucket=bucket, price=pi, delta=di, gamma=gi))
    return rows


def pinn_price_greeks(model, rows):
    """FP32 PINN price, delta, gamma via nested autograd."""
    x = torch.tensor([[r["m"], r["tau"], R_FIXED, r["sigma"]] for r in rows],
                     dtype=torch.float32, requires_grad=True)
    v = model(x)
    dv = torch.autograd.grad(v.sum(), x, create_graph=True)[0]
    dvm = dv[:, 0]
    d2v = torch.autograd.grad(dvm.sum(), x)[0][:, 0]
    K = torch.tensor([r["K"] for r in rows], dtype=torch.float32)
    price = (v.squeeze(1) * K).detach().numpy().astype(np.float64)
    delta = dvm.detach().numpy().astype(np.float64)
    gamma = (d2v / K).detach().numpy().astype(np.float64)
    return price, delta, gamma


# ---------------------------------------------------------------------------------------------
# Fix 1: payoff-aware PINN.  V~ = max(m - e^{-r tau}, 0) + sigma*sqrt(tau) * softplus(NN(f))
# Features f (all in [-1,1]): s = clip(k/(sigma sqrt tau), -6, 6) with k = ln m + r tau (log
# forward moneyness), |s|, tau, sigma.  Same 4-32-32-16-1 MLP (1,761 parameters) as PINN.
# Guarantees V~ >= intrinsic (hence >= 0) by construction.
# ---------------------------------------------------------------------------------------------
S_CLIP = 6.0


def payoff_features_np(m, tau, r, sig):
    k = np.log(m) + r * tau
    s = np.clip(k / (sig * np.sqrt(tau)), -S_CLIP, S_CLIP)
    return np.stack([s / S_CLIP, np.abs(s) / (S_CLIP / 2) - 1.0, (tau - 0.125) / 0.125,
                     (sig - 0.30) / 0.20], -1)


def payoff_output_np(y, m, tau, r, sig):
    """Map network output y to V~ (float reference of the output stage)."""
    return np.maximum(m - np.exp(-r * tau), 0.0) + sig * np.sqrt(tau) * np.logaddexp(0.0, y)


class PayoffPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 16), nn.Tanh(),
            nn.Linear(16, 1),
        )

    @staticmethod
    def features(x):
        m, tau, r, sig = x[:, 0:1], x[:, 1:2], x[:, 2:3], x[:, 3:4]
        s = torch.clamp((torch.log(m) + r * tau) / (sig * torch.sqrt(tau)), -S_CLIP, S_CLIP)
        return torch.cat([s / S_CLIP, torch.abs(s) / (S_CLIP / 2) - 1.0, (tau - 0.125) / 0.125,
                          (sig - 0.30) / 0.20], 1)

    def forward(self, x):
        m, tau, r, sig = x[:, 0:1], x[:, 1:2], x[:, 2:3], x[:, 3:4]
        y = self.net(self.features(x))
        intrinsic = torch.relu(m - torch.exp(-r * tau))
        return intrinsic + sig * torch.sqrt(tau) * nn.functional.softplus(y)
