# Payoff-Aware, Bit-Accurate PINNs for Low-Latency Option Pricing on FPGAs

Code, trained models, and results for the paper *"Payoff-Aware, Bit-Accurate
Physics-Informed Neural Networks for Low-Latency Option Pricing on FPGAs"*
(submitted to IEEE Access).

## Contents
| Folder | What it holds |
|---|---|
| `experiments/` | Training, evaluation, and benchmark scripts; see `experiments/README.md` for the command behind every table |
| `experiments/full_pipeline/` | HLS C++ source of the complete FPGA pricer (input stage, network, output stage) |
| `experiments/synth_kit/`, `experiments/aws/` | FPGA synthesis, place-and-route, and co-simulation scripts (AMD Vitis/Vivado 2025.2) |
| `experiments/runs/`, `experiments/runs2/` | Trained model weights (all seeds) |
| `experiments/results/`, `experiments/hls_aws_results/` | Result files and hardware simulation outputs |
| `figures/` | Paper figures |

## Quick start
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.15 numpy scipy matplotlib hls4ml==1.3.0 "quantizers<1.3"
cd experiments
python eval2.py          # floating-point results from the saved models
```
FPGA steps require x86-64 Linux with AMD Vitis/Vivado 2025.2.

## License
MIT; see `LICENSE`.
