"""Training for the revision experiments (label budget, physics-only, Heston).

Same optimiser, schedule, network and collocation set as train.py (N=10,000 points, Adam 5e-3,
cosine annealing to 1e-5, 3,500 full-batch epochs). New options:
  --model bs|heston         Black-Scholes payoff-aware PINN or Heston payoff-aware PINN
  --labels L                number of collocation points that carry a reference price
                            (-1 = all, as in the paper's main results; 0 = none)
  --boundary B              add B labelled points on the moneyness edges m=0.85 and m=1.15
                            (physics-only interior: PDE residual + exact terminal condition
                            from the architecture + Dirichlet data on the two edges)
The PDE residual is always evaluated on all N collocation points.
"""
import argparse, json, os, time
import numpy as np
import torch
from common import PayoffPINN, R_FIXED, bs_call
import heston as H

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="bs", choices=["bs", "heston"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lam_pde", type=float, default=0.005)
ap.add_argument("--lam_data", type=float, default=100.0)
ap.add_argument("--labels", type=int, default=-1)
ap.add_argument("--boundary", type=int, default=0)
ap.add_argument("--epochs", type=int, default=3500)
ap.add_argument("--n", type=int, default=10000)
ap.add_argument("--out", default="runs2")
a = ap.parse_args()

torch.set_num_threads(1)
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)


def sample(n):
    m = rng.uniform(0.85, 1.15, n)
    tau = np.exp(rng.uniform(np.log(0.002), np.log(0.25), n))
    vol = rng.uniform(0.10, 0.50, n) if a.model == "bs" else rng.uniform(H.V_LO, H.V_HI, n)
    return m, tau, vol


def ref(m, tau, vol):
    if a.model == "bs":
        return bs_call(m, 1.0, tau, R_FIXED, vol)[0]
    return H.heston_call(m, 1.0, tau, R_FIXED, vol)


m, tau, vol = sample(a.n)
X = torch.tensor(np.stack([m, tau, np.full(a.n, R_FIXED), vol], 1), dtype=torch.float32,
                 requires_grad=True)
L = a.n if a.labels < 0 else a.labels
lab_idx = np.arange(L)                          # collocation points are i.i.d., so the first L
Xl = [X.detach()[lab_idx]]                      # are a random subset
Yl = [ref(m[:L], tau[:L], vol[:L])] if L else []
if a.boundary:
    bm = np.where(np.arange(a.boundary) % 2 == 0, 0.85, 1.15)
    _, bt, bv = sample(a.boundary)
    Xl.append(torch.tensor(np.stack([bm, bt, np.full(a.boundary, R_FIXED), bv], 1), dtype=torch.float32))
    Yl.append(ref(bm, bt, bv))
Xl = torch.cat(Xl, 0)
Yl = torch.tensor(np.concatenate(Yl), dtype=torch.float32).unsqueeze(1) if Yl else None

model = PayoffPINN() if a.model == "bs" else H.HestonPayoffPINN()
opt = torch.optim.Adam(model.parameters(), lr=5e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-5)


def bs_residual(model, X):
    v = model(X)
    g = torch.autograd.grad(v.sum(), X, create_graph=True)[0]
    v_m, v_tau = g[:, 0:1], g[:, 1:2]
    v_mm = torch.autograd.grad(v_m.sum(), X, create_graph=True)[0][:, 0:1]
    mm, rr, ss = X[:, 0:1], X[:, 2:3], X[:, 3:4]
    return v, -v_tau + 0.5 * ss ** 2 * mm ** 2 * v_mm + rr * mm * v_m - rr * v


residual = bs_residual if a.model == "bs" else H.heston_residual
hist = []
t0 = time.time()
for ep in range(a.epochs):
    opt.zero_grad()
    loss = torch.zeros(())
    l_pde = torch.zeros(())
    if a.lam_pde > 0:
        _, res = residual(model, X)
        l_pde = torch.mean(res ** 2)
        loss = loss + a.lam_pde * l_pde
    l_data = torch.mean((model(Xl) - Yl) ** 2) if Yl is not None else torch.zeros(())
    loss = loss + a.lam_data * l_data
    loss.backward()
    opt.step(); sched.step()
    if ep % 10 == 0 or ep == a.epochs - 1:
        hist.append([ep, loss.item(), l_data.item(), l_pde.item()])
train_s = time.time() - t0

tag = f"{a.model}_L{a.labels}_B{a.boundary}_lam{a.lam_pde:g}_seed{a.seed}"
os.makedirs(a.out, exist_ok=True)
torch.save(model.state_dict(), os.path.join(a.out, tag + ".pt"))
np.save(os.path.join(a.out, tag + "_hist.npy"), np.array(hist))
summary = dict(vars(a), train_seconds=train_s, final_loss=hist[-1][1], final_data_mse=hist[-1][2],
               final_pde_mse=hist[-1][3], n_labelled=int(len(Xl)) if Yl is not None else 0)
json.dump(summary, open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
print(json.dumps(summary))
