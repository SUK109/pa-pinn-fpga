"""Heston (1993) model: semi-analytic reference prices and the payoff-aware PINN for it.

Reference: P1/P2 characteristic-function integrals in the "little trap" form of
Albrecher et al. (2007), integrated with composite Gauss-Legendre quadrature on [0, phi_max],
phi_max chosen from the variance-time scale so that the integrand has decayed below 1e-14.
This is the iterative (numerical-integration) solver the surrogate replaces.

Network: same 4-32-32-16-1 tanh MLP (1,761 parameters) as the Black-Scholes models. Inputs
x = [m, tau, r, v] with v the instantaneous variance; features use the instantaneous
volatility sqrt(v) in place of sigma.
"""
import numpy as np
import torch
import torch.nn as nn

R_FIXED = 0.0425
KAPPA, THETA, XI, RHO = 1.5, 0.04, 0.5, -0.7
V_LO, V_HI = 0.01, 0.25
S_CLIP = 6.0
V_SHIFT, V_SCALE = 0.13, 0.12

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def heston_call(S, K, tau, r, v, kappa=KAPPA, theta=THETA, xi=XI, rho=RHO, n_seg=48):
    """Vectorised Heston call price. All array arguments broadcast to a 1-D batch."""
    S, K, tau, v = [np.atleast_1d(np.asarray(a, np.float64)) for a in (S, K, tau, v)]
    S, K, tau, v = np.broadcast_arrays(S, K, tau, v)
    out = np.empty(S.shape)
    for i0 in range(0, S.size, 2000):
        sl = slice(i0, i0 + 2000)
        out[sl] = _heston_chunk(S[sl], K[sl], tau[sl], r, v[sl], kappa, theta, xi, rho, n_seg)
    return out


def _heston_chunk(S, K, tau, r, v, kappa, theta, xi, rho, n_seg):
    # integration range from the diffusive decay exp(-0.5 * vbar * tau * phi^2)
    vbar = np.minimum(v, theta) * 0.5 + 1e-4
    phi_max = np.sqrt(2.0 * 34.0 / (vbar * tau)) + 20.0                # (n,)
    edges = np.linspace(0.0, 1.0, n_seg + 1)
    a, b = edges[:-1], edges[1:]
    t = (0.5 * (b - a)[:, None] * _GL_X[None, :] + 0.5 * (a + b)[:, None]).ravel()   # (n_seg*64,)
    w = (0.5 * (b - a)[:, None] * _GL_W[None, :]).ravel()
    phi = phi_max[:, None] * t[None, :] + 1e-10                          # (n, q)
    wq = phi_max[:, None] * w[None, :]
    x = np.log(S)[:, None]; lk = np.log(K)[:, None]
    T = tau[:, None]; V = v[:, None]
    P = []
    for u, bj in ((0.5, kappa - rho * xi), (-0.5, kappa)):
        iphi = 1j * phi
        beta = bj - rho * xi * iphi
        d = np.sqrt(beta ** 2 - xi ** 2 * (2 * u * iphi - phi ** 2))
        g = (beta - d) / (beta + d)
        e = np.exp(-d * T)
        C = r * iphi * T + kappa * theta / xi ** 2 * ((beta - d) * T - 2.0 * np.log((1 - g * e) / (1 - g)))
        D = (beta - d) / xi ** 2 * (1 - e) / (1 - g * e)
        f = np.exp(C + D * V + iphi * (x - lk))
        integrand = np.real(f / iphi)
        P.append(0.5 + np.sum(integrand * wq, axis=1) / np.pi)
    return S * P[0] - K * np.exp(-r * tau) * P[1]


def heston_mc(S, K, tau, r, v0, n_paths=400000, n_steps=400, seed=0):
    """Full-truncation Euler Monte Carlo (validation only). Returns (price, std. error)."""
    rng = np.random.default_rng(seed)
    dt = tau / n_steps
    lnS = np.full(n_paths, np.log(S)); v = np.full(n_paths, v0)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = RHO * z1 + np.sqrt(1 - RHO ** 2) * rng.standard_normal(n_paths)
        vp = np.maximum(v, 0.0)
        lnS += (r - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        v += KAPPA * (THETA - vp) * dt + XI * np.sqrt(vp * dt) * z2
    pay = np.exp(-r * tau) * np.maximum(np.exp(lnS) - K, 0.0)
    return pay.mean(), pay.std() / np.sqrt(n_paths)


def heston_features_np(m, tau, r, v):
    vol = np.sqrt(v)
    s = np.clip((np.log(m) + r * tau) / (vol * np.sqrt(tau)), -S_CLIP, S_CLIP)
    return np.stack([s / S_CLIP, np.abs(s) / (S_CLIP / 2) - 1.0, (tau - 0.125) / 0.125,
                     (v - V_SHIFT) / V_SCALE], -1)


class HestonPayoffPINN(nn.Module):
    """V~ = max(m - e^{-r tau}, 0) + sqrt(v tau) * softplus(MLP(f))."""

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
        m, tau, r, v = x[:, 0:1], x[:, 1:2], x[:, 2:3], x[:, 3:4]
        vol = torch.sqrt(v)
        s = torch.clamp((torch.log(m) + r * tau) / (vol * torch.sqrt(tau)), -S_CLIP, S_CLIP)
        return torch.cat([s / S_CLIP, torch.abs(s) / (S_CLIP / 2) - 1.0, (tau - 0.125) / 0.125,
                          (v - V_SHIFT) / V_SCALE], 1)

    def forward(self, x):
        m, tau, r, v = x[:, 0:1], x[:, 1:2], x[:, 2:3], x[:, 3:4]
        y = self.net(self.features(x))
        intrinsic = torch.relu(m - torch.exp(-r * tau))
        return intrinsic + torch.sqrt(v * tau) * nn.functional.softplus(y)


def heston_residual(model, X):
    """Dimensionless Heston PDE residual in (m, tau, v) for V~ = V/K."""
    V = model(X)
    g = torch.autograd.grad(V.sum(), X, create_graph=True)[0]
    Vm, Vt, Vv = g[:, 0:1], g[:, 1:2], g[:, 3:4]
    gm = torch.autograd.grad(Vm.sum(), X, create_graph=True)[0]
    Vmm, Vmv = gm[:, 0:1], gm[:, 3:4]
    Vvv = torch.autograd.grad(Vv.sum(), X, create_graph=True)[0][:, 3:4]
    m, r, v = X[:, 0:1], X[:, 2:3], X[:, 3:4]
    res = (-Vt + 0.5 * v * m ** 2 * Vmm + RHO * XI * v * m * Vmv + 0.5 * XI ** 2 * v * Vvv
           + r * m * Vm + KAPPA * (THETA - v) * Vv - r * V)
    return V, res
