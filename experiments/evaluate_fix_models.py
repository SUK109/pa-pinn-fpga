"""Model loader used by the synthesis kit (no evaluation side effects)."""
import os, torch
from common import PINN, PayoffPINN


def load_any(path):
    m = PayoffPINN() if "payoff" in os.path.basename(path) else PINN()
    m.load_state_dict(torch.load(path, map_location="cpu")); m.eval(); return m
