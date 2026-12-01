# Experiments: reproduce every number in main.tex

All results come from these scripts (Apple M1, macOS, Python 3.12, PyTorch 2.15, hls4ml 1.3.0).

| Step | Command | Output |
|---|---|---|
| Train 4 PDE weights x 5 seeds | `python train.py --lam_pde 0.005 --seed 0` (looped; see below) | `runs/` |
| Accuracy, ablation, no-arbitrage, bit-accurate fixed point | `python evaluate.py` | `results/results.json` |
| CPU latency | `python latency.py runs/lam0.005_seed0.pt` | `results/latency.json` |
| Figures | `python figures.py` | `../figures/*.pdf` |
| FPGA synthesis (x86 Linux + Vitis HLS only) | see `synth_kit/README.md` | `results/synthesis.json` |

```bash
for lam in 0 0.005 0.05 0.5; do for s in 0 1 2 3 4; do
  python train.py --lam_pde $lam --seed $s --out runs; done; done
```

On macOS without an accepted Xcode license, set
`DEVELOPER_DIR=/Library/Developer/CommandLineTools` and
`SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk` (the scripts do this automatically).

Assumption not stated in the original draft: training labels are closed-form
Black-Scholes prices (divided by K) at every collocation point.

## Fixes (v3 paper)
| Step | Command | Output |
|---|---|---|
| Fix 1 training (payoff-aware PINN) | `python train.py --arch payoff --tau_sampling log --lam_pde 0.005 --seed S` (also `--tau_sampling uniform`, `--lam_pde 0`) | `runs/payoff_*` |
| Fix 1 + Fix 2 evaluation (FP32, hardware, no-arbitrage) | `python evaluate_fix.py` | `results/results_fix.json` |
| LUT design study | `python lut_study.py` | `results/lut_study.json` |
| Payoff-aware CPU latency | `python latency.py runs/payoff_log_lam0.005_seed0.pt` | `results/latency_payoff.json` |
| Figures 1–3 | `FIG1_TAG=payoff_log_lam0.005_seed0 python figures.py && python figures_fix.py` | `../figures/` |

Fix 2 (range-matched, interpolated tanh LUT) is `tanh_patch.py`, applied automatically by
`evaluate_lib.hls_model_build` when a config sets `tanh_mode`.

## FPGA synthesis (done)
Run on AWS (m5.2xlarge, FPGA Developer AMI Ubuntu 1.19.2, Vitis HLS 2025.2), target
`xcu200-fsgd2104-2-e` (Alveo U200) at 200 MHz, with
`python synth_kit/run_synthesis.py --part xcu200-fsgd2104-2-e --only <design>`.
Reports: `results/synthesis/*_csynth.rpt` and `results/synthesis/synthesis_*.json`.

## Revision experiments (v4 paper)
Environment: Python 3.12, `pip install torch==2.15 numpy scipy matplotlib hls4ml==1.3.0 "quantizers<1.3"`
(Python 3.15 does not work: h5py has no wheel). Hardware steps need x86-64 Linux with
AMD Vitis/Vivado 2025.2 (we used the AWS FPGA Developer AMI 1.19.2, Ubuntu).

| Step | Command | Output | Paper |
|---|---|---|---|
| Heston reference pricer (+ checks vs. Black-Scholes limit and Monte Carlo) | `heston.py` (library) | — | Sec. IV-B |
| Train label-budget, physics-only and Heston models (62 runs) | `python train2.py --model bs\|heston --labels L --boundary B --lam_pde X --seed S` (job list: see below) | `runs2/` | Tables (labels, domain) |
| FP32 evaluation: chain, 20,000-option full-range set, 13 no-arbitrage strike sets | `python eval2.py` | `results/results_rev_fp32.json` | Tables (labels, domain) |
| tanh table study, both models, 5 seeds | `python lut_study2.py` | `results/lut_study2.json` | Table (tanh table) |
| Build complete-pipeline HLS projects + test inputs | `python gen_aws.py` | `hls_aws/` | Sec. V-B |
| Full-pipeline C simulation, synthesis, place-and-route (on Linux) | `hls_aws/run_all.sh` (C sim), then `DO_SYN=1 DO_IMPL=1 vitis-run --mode hls --tcl build_pricer_top.tcl` per project | `full_out.txt`, impl reports | Tables (domain, latency) |
| C/RTL co-simulation check (2,000 inputs) | `cosim.sh` in `aws_tmp/` | `cos_csim.txt`, `cos_rtl.txt` | Sec. VII (latency) |
| Hardware accuracy from C-sim outputs (+ D-PINN hardware with `--dpinn`) | `python eval_hw.py --dpinn` | `results/results_rev_hw.json` | Table (domain) |
| Heston CPU latency (reference pricer and network) | `cd bench_heston && clang++ -O3 -mcpu=native -std=c++17 bench_heston.cpp -o b && ./b` (same for `bench_heston_net.cpp`) | `results/latency_heston.json` | Sec. VII (Heston) |

Training job list used for `runs2/` (5 seeds each, `--out runs2`):
- BS: `--labels {30,100,300,1000} --lam_pde {0,0.05}`
- BS physics-only: `--labels 0 --boundary 1000 --lam_pde {5,50} --seed 0`
- Heston: `--labels -1 --lam_pde {0,0.005}` and `--labels 300 --lam_pde {0,0.05}`

Full-pipeline source: `full_pipeline/pricer_top.cpp` (feature stage + hls4ml MLP + softplus output
stage, II=1), `full_pipeline/tb_full.cpp` (testbench), assembled per model by `build_full.py`.
Complete-pipeline designs use a 24-bit network input (`ap_fixed<24,2>`); Heston 12-bit weights use
`ap_fixed<12,3>`. `full_pipeline/pricer_top_v1_float_out.cpp` is the earlier, slower version
(float output stage), kept for reference only.

## Final hardware results (place-and-route)
| Step | Command / files | Output | Paper |
|---|---|---|---|
| Exact Black-Scholes FPGA baseline (same flow and interface) | `bs_closed_form/bs_top.cpp`, `bs_tb.cpp`, `build_bs_top.tcl` (`DO_CSIM=1 DO_SYN=1 DO_IMPL=1 vitis-run --mode hls --tcl build_bs_top.tcl`) | `results/place_and_route/bs_closed_form/` | Table (FPGA) |
| Place-and-route of all 10 designs (Vivado 2025.2, out of context, 5 ns target) | `aws/run_impl.sh` | `results/place_and_route/<design>/*_export.rpt` | Table (FPGA) |
| C/RTL co-simulation, 2,000 inputs: all outputs bit-identical | `aws/cosim.sh` | `hls_aws_results/cosim/` | Sec. V-B |
| Accuracy against the $0.01 price step | inline analysis of the C-sim outputs | `results/tick_accuracy.json` | Sec. VII (price steps) |

## Review response (v5 paper)
| Step | Command | Output | Paper |
|---|---|---|---|
| Stronger Heston CPU baselines: COS method (one option, and a 50-strike chain), batched quadrature, accuracy against a 32-panel reference | `cd bench_heston && clang++ -O3 -mcpu=native -std=c++17 bench_cos.cpp -o bench_cos && ./bench_cos` | `results/latency_heston_cos.json` | Sec. IV-B, VII |
| SPY call-chain snapshot (Yahoo Finance, needs `yfinance`) | `cd market && python fetch_spy.py` | `market/spy_calls_<date>.csv` | Sec. VI (traded SPY) |
| Build the 16-bit pricer as C++ (5 seeds; after `python gen_aws.py`) | `market/build_pricers.sh` | `market/bin/` | Sec. VI (traded SPY) |
| Hardware pricer on traded SPY calls | `cd market && python real_spy_test.py` | `results/real_spy.json` | Sec. VI (traded SPY) |

The raw Yahoo Finance snapshot is not redistributed. `market/real_in.txt` holds the 1,457 test inputs
used in the paper (spot, strike, time to expiry in years, implied volatility); each trade price equals
the Black-Scholes price of its row (r = 4.25%, no dividend).
