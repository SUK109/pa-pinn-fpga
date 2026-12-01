#!/bin/bash
# Builds the 16-bit Black-Scholes pricing pipeline (5 seeds) as plain C++ for the traded-SPY test.
# Run `python gen_aws.py` first (from experiments/) to create hls_aws/. Uses standard single-precision
# math in the input stage (-DPRICER_STD_MATH) instead of Vitis hls_math; on the 25,823 C-simulation
# test inputs it differs from Vitis C simulation by at most $0.0017.
set -e
cd "$(dirname "$0")"
export DEVELOPER_DIR=${DEVELOPER_DIR:-/Library/Developer/CommandLineTools}
export SDKROOT=${SDKROOT:-/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk}
mkdir -p bin
for s in 0 1 2 3 4; do
  d=../hls_aws/full_bs_mixed16_rilut_s$s
  clang++ -O2 -std=c++14 -DPRICER_STD_MATH -I$d/firmware -I$d/firmware/ap_types \
    $d/firmware/pinn_pricer.cpp $d/firmware/pricer_top.cpp $d/tb_full.cpp -o bin/pricer_bs16_s$s
done
echo "built bin/pricer_bs16_s{0..4}"
