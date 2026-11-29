#!/bin/bash
# Runs on the AWS FPGA Developer AMI (Vivado/Vitis 2025.2).
#   csim.list : full-pipeline projects -> C simulation (bit-accurate, hls_math) of the test inputs
#   impl.list : "<project> <top>" -> C synthesis + export_design -flow impl (Vivado place-and-route)
# (no set -u: the Vitis settings script reads unset variables)
cd "$(dirname "$0")"
ROOT=$(pwd)
SET=$(ls /tools/Xilinx/*/Vitis/settings64.sh /tools/Xilinx/Vitis/*/settings64.sh /opt/Xilinx/*/Vitis/settings64.sh 2>/dev/null | head -1)
echo "settings: $SET"
source "$SET"
if command -v vitis-run >/dev/null; then RUN="vitis-run --mode hls --tcl"; else RUN="vitis_hls -f"; fi
echo "runner: $RUN"
# projects were generated on the Mac: point the C-simulation weights path at this machine
grep -rl "WEIGHTS_DIR_DEFAULT" --include=nnet_helpers.h . | while read f; do
  sed -i -E "s#define WEIGHTS_DIR \"[^\"]*/(hls_[a-z]+)/([^/]+)/firmware/weights\"#define WEIGHTS_DIR \"$ROOT/\2/firmware/weights\"#" "$f"
done
mkdir -p logs
echo "== csim $(date)"
while read p; do
  [ -z "$p" ] && continue
  ( cd "$p" && DO_CSIM=1 $RUN build_pricer_top.tcl > "$ROOT/logs/csim_$p.log" 2>&1; echo "csim $p exit=$? rows=$(wc -l < full_out.txt 2>/dev/null)" )
done < csim.list
echo "== cosim (background) $(date)"
(bash ~/cosim.sh > ~/cosim_run.log 2>&1 &)
echo "== impl $(date)"
cat impl.list | xargs -P 3 -L 1 bash -c 'cd "$0" && DO_SYN=1 DO_IMPL=1 '"$RUN"' build_$1.tcl > '"$ROOT"'/logs/impl_$0_$1.log 2>&1; echo "impl $0 $1 exit=$?"'
echo "== done $(date)"
touch ALL_DONE
