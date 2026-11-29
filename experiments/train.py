"""Train one PINN configuration.

Usage: python train.py --seed 0 --lam_pde 0.005 --out runs/

Manuscript settings: N=10,000 uniform collocation points, m in [0.85,1.15],
tau in [0.002,0.25], r=0.0425, sigma in [0.10,0.50]; loss = 100*L_data +
lam_pde*L_PDE; Adam lr=5e-3, cosine annealing to 1e-5 over 3,500 epochs,
full batch. ASSUMPTION (not stated in the manuscript): V~_ref is the
closed-form Black-Scholes price / K at every collocation point.
"""
import argparse, json, os, time
import numpy as np
import torch
from common import PINN, PayoffPINN, R_FIXED, bs_call, eval_chain, pinn_price_greeks, n_params

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lam_pde", type=float, default=0.005)
ap.add_argument("--lam_data", type=float, default=100.0)
ap.add_argument("--epochs", type=int, default=3500)
ap.add_argument("--n", type=int, default=10000)
ap.add_argument("--out", default="runs")
ap.add_argument("--arch", default="base", choices=["base", "payoff"])
ap.add_argument("--tau_sampling", default="uniform", choices=["uniform", "log"])
a = ap.parse_args()

torch.set_num_threads(1)
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)

m = rng.uniform(0.85, 1.15, a.n)
tau = (rng.uniform(0.002, 0.25, a.n) if a.tau_sampling == "uniform"
       else np.exp(rng.uniform(np.log(0.002), np.log(0.25), a.n)))
sig = rng.uniform(0.10, 0.50, a.n)
vref = bs_call(m, 1.0, tau, R_FIXED, sig)[0]            # K=1 => V/K directly

X = torch.tensor(np.stack([m, tau, np.full(a.n, R_FIXED), sig], 1), dtype=torch.float32,
                 requires_grad=True)
Y = torch.tensor(vref, dtype=torch.float32).unsqueeze(1)

model = PINN() if a.arch == "base" else PayoffPINN()
assert n_params(model) == 1761
opt = torch.optim.Adam(model.parameters(), lr=5e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-5)

hist = []
t0 = time.time()
for ep in range(a.epochs):
    opt.zero_grad()
    v = model(X)
    g = torch.autograd.grad(v.sum(), X, create_graph=True)[0]
    v_m, v_tau = g[:, 0:1], g[:, 1:2]
    v_mm = torch.autograd.grad(v_m.sum(), X, create_graph=True)[0][:, 0:1]
    mm, ss, rr = X[:, 0:1], X[:, 3:4], X[:, 2:3]
    res = -v_tau + 0.5 * ss**2 * mm**2 * v_mm + rr * mm * v_m - rr * v
    l_data = torch.mean((v - Y) ** 2)
    l_pde = torch.mean(res ** 2)
    loss = a.lam_data * l_data + a.lam_pde * l_pde
    loss.backward()
    opt.step(); sched.step()
    if ep % 10 == 0 or ep == a.epochs - 1:
        hist.append([ep, loss.item(), l_data.item(), l_pde.item()])
train_s = time.time() - t0

model.eval()
rows = eval_chain()
p, d, gm = pinn_price_greeks(model, rows)
ref_p = np.array([r["price"] for r in rows])
summary = dict(arch=a.arch, tau_sampling=a.tau_sampling, seed=a.seed, lam_pde=a.lam_pde, train_seconds=train_s,
               final_loss=hist[-1][1], final_data_mse=hist[-1][2], final_pde_mse=hist[-1][3],
               price_mae=float(np.mean(np.abs(p - ref_p))))

tag = f"lam{a.lam_pde:g}_seed{a.seed}" if a.arch == "base" and a.tau_sampling == "uniform" \
    else f"{a.arch}_{a.tau_sampling}_lam{a.lam_pde:g}_seed{a.seed}"
os.makedirs(a.out, exist_ok=True)
torch.save(model.state_dict(), os.path.join(a.out, tag + ".pt"))
np.save(os.path.join(a.out, tag + "_hist.npy"), np.array(hist))
json.dump(summary, open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
print(json.dumps(summary))
