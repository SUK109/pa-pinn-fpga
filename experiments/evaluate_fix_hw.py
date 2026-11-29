"""Fixed-point output stage for the payoff-aware PINN (shared by evaluate_fix.py and figures)."""
import numpy as np
from common import R_FIXED

# ---- fixed-point helpers ---------------------------------------------------------------------
def q(v, frac_bits):
    return np.round(np.asarray(v, np.float64) * 2.0 ** frac_bits) / 2.0 ** frac_bits

SP_R, SP_T = 8.0, 256
SP_GRID = -SP_R + 2 * SP_R * np.arange(SP_T) / (SP_T - 1)
SP_TABLE = q(np.logaddexp(0.0, SP_GRID), 18)            # ap_fixed<24,6>-class table entries

def softplus_lut(y):
    """Interpolated softplus LUT on [-8, 8], 256 entries; linear extension above +8."""
    y = np.asarray(y, np.float64)
    pos = (np.clip(y, -SP_R, SP_R) + SP_R) * (SP_T - 1) / (2 * SP_R)
    i = np.minimum(np.floor(pos).astype(int), SP_T - 2)
    f = q(pos - i, 16)
    out = q(SP_TABLE[i] + (SP_TABLE[i + 1] - SP_TABLE[i]) * f, 18)
    return np.where(y > SP_R, q(y, 18), out)

def payoff_output_fixed(y, m, tau, sig):
    intrinsic = q(np.maximum(m - np.exp(-R_FIXED * tau), 0.0), 22)    # from feed handler
    scale = q(sig * np.sqrt(tau), 20)                                 # from feed handler
    return q(intrinsic + q(scale * softplus_lut(y), 22), 22)


