"""CPU latency: PyTorch (batch=1, single thread) and compiled C++ (closed-form BS, PINN).

Usage: python latency.py runs/lam0.005_seed0.pt
"""
import json, os, platform, subprocess, sys, time
import numpy as np
import torch
from common import PINN, PayoffPINN, SHIFT, SCALE, R_FIXED

torch.set_num_threads(1)
path = sys.argv[1]
model = (PayoffPINN() if "payoff" in os.path.basename(path) else PINN()); model.load_state_dict(torch.load(path)); model.eval()

# ---- PyTorch, one option per call -------------------------------------------
rng = np.random.default_rng(0)
xs = [torch.tensor([[rng.uniform(.85, 1.15), rng.uniform(.002, .25), R_FIXED, rng.uniform(.1, .5)]],
                   dtype=torch.float32) for _ in range(20000)]

def med_us(fn, warm=1000):
    for x in xs[:warm]: fn(x)
    t = []
    for x in xs[warm:]:
        t0 = time.perf_counter_ns(); fn(x); t.append(time.perf_counter_ns() - t0)
    return float(np.median(t)) / 1000

with torch.no_grad():
    pt_price = med_us(lambda x: model(x))

def price_greeks(x):
    x = x.clone().requires_grad_(True)
    v = model(x)
    d = torch.autograd.grad(v.sum(), x, create_graph=True)[0][:, 0]
    torch.autograd.grad(d.sum(), x)
pt_greeks = med_us(price_greeks)

# ---- Compiled C++ --------------------------------------------------------------
sd = {k: v.numpy() for k, v in model.net.state_dict().items()}
def arr(name, a):
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 1:
        return f"static const float {name}[{a.shape[0]}] = {{{', '.join(f'{v:.9e}f' for v in a)}}};\n"
    rows = ',\n  '.join('{' + ', '.join(f'{v:.9e}f' for v in r) + '}' for r in a)
    return f"static const float {name}[{a.shape[0]}][{a.shape[1]}] = {{\n  {rows}}};\n"
hdr = arr("SHIFT", SHIFT) + arr("SCALE", SCALE)
for i, idx in enumerate([0, 2, 4, 6], 1):
    hdr += arr(f"W{i}", sd[f"{idx}.weight"]) + arr(f"B{i}", sd[f"{idx}.bias"])
open("weights.h", "w").write(hdr)

env = dict(os.environ, DEVELOPER_DIR="/Library/Developer/CommandLineTools",
           SDKROOT="/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
PAY = "payoff" in os.path.basename(path)
subprocess.run(["clang++", "-O3", "-mcpu=native", "-std=c++17"] + (["-DPAYOFF"] if PAY else []) + ["bench_template.cpp", "-o", "bench"],
               check=True, env=env)
cpp = json.loads(subprocess.run(["./bench"], capture_output=True, text=True, check=True).stdout)

cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
out = dict(cpu=cpu, os=platform.platform(), torch=torch.__version__,
           pytorch_price_us=pt_price, pytorch_price_greeks_us=pt_greeks, **cpp)
json.dump(out, open("results/latency_payoff.json" if PAY else "results/latency.json", "w"), indent=1)
print(json.dumps(out, indent=1))
