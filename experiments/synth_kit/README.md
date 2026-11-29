# FPGA synthesis kit

Runs real AMD Vitis HLS synthesis for the five FPGA designs in the paper's latency/resource table and
writes `results/synthesis.json`. This could not be run on the authors' Mac (Vitis HLS
supports only x86-64 Linux and Windows).

## 1. Requirements
- x86-64 Linux (Ubuntu 20.04/22.04 or RHEL 8 recommended) or Windows
- AMD Vitis 2024.1+ (`vitis-run` on `PATH`) or an older Vitis HLS (`vitis_hls`); the script detects which.
  The Alveo U200 part `xcu200-fsgd2104-2-e` is in the free Standard edition; if it
  is missing in your install, pass another part with `--part` (e.g. `xcvu9p-flga2104-2L-e`).
- Python 3.10–3.12

## 2. Setup (from the `experiments/` folder)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy scipy hls4ml==1.3.0 "quantizers<1.3"
```
Copy the whole `experiments/` folder, including `runs/`, so the trained weights are present.

## 3. Run
```bash
python synth_kit/run_synthesis.py              # HLS synthesis, ~5–20 min per config
python synth_kit/run_synthesis.py --vsynth     # also Vivado logic synthesis (more accurate
                                               # utilization and timing; ~1 h per config)
```
Optional: `--clock 3.33` to target 300 MHz.

## 4. Send back
- `results/synthesis.json`
- `hls_synth/*/pinn_pricer_prj/solution1/syn/report/pinn_pricer_csynth.rpt`

Fields used in the paper: latency (cycles, ns), initiation interval, achieved clock
period, and DSP / LUT / FF / BRAM utilization for each configuration.

## Designs (synth_kit/configs.json)
| Name | Model | Datapath |
|---|---|---|
| orig_uniform_16_6 | baseline | everything ap_fixed<16,6>, default 1024-entry tanh LUT |
| orig_mixed16_lut8192 | baseline | mixed precision, default 8192-entry LUT |
| fix1_mixed16_default_lut | payoff-aware | mixed precision, default 1024-entry LUT |
| fix12_mixed16 | payoff-aware | mixed + Fix 2 (range-matched interpolated 128-entry LUT, tanh_patch.py) |
| fix12_mixed12 | payoff-aware | same, 12-bit weights |

Run a single design with `--only fix12_mixed16`. Results are saved after each design, so an
interrupted run keeps what finished.

## Notes
- The FPGA input is the affine-scaled feature vector x̃ ∈ [-1, 1]^4; the output is V/K.
- The fixed-point accuracy numbers in the paper come from hls4ml's bit-accurate C
  simulation of these same projects, so they match what this synthesized RTL computes.
- The 8,192-entry tanh lookup tables are replicated for parallel access under full
  unrolling, so expect BRAM/LUTRAM usage to grow sharply relative to the 1,024-entry
  design. This is the accuracy-versus-resource trade-off the paper reports.
