#!/bin/bash
# C/RTL co-simulation of the full BS pipeline (seed 0, mixed-16 + RI-LUT) on the first 2,000
# input rows (chain + start of the domain set); compares RTL outputs with C simulation.
cd ~/hls_aws
rm -rf cosim_bs && cp -r full_bs_mixed16_rilut_s0 cosim_bs && cd cosim_bs
rm -rf pricer_top_prj
sed -i "s#/hls_aws/full_bs_mixed16_rilut_s0/#/hls_aws/cosim_bs/#" firmware/nnet_utils/nnet_helpers.h
head -2000 full_in.txt > cos_in.txt
sed -e 's#csim_design -argv "$D/full_in.txt $D/full_out.txt"#csim_design -argv "$D/cos_in.txt $D/cos_csim.txt"#' \
    -e 's#^exit$#cosim_design -argv "$D/cos_in.txt $D/cos_rtl.txt" -trace_level none\nexit#' build_pricer_top.tcl > cosim.tcl
source /opt/Xilinx/2025.2/Vitis/settings64.sh
DO_CSIM=1 DO_SYN=1 vitis-run --mode hls --tcl cosim.tcl > cosim.log 2>&1
echo "cosim exit=$?"
python3 - <<'PY'
import numpy as np
a=np.loadtxt("cos_csim.txt"); b=np.loadtxt("cos_rtl.txt")
print("rows", len(a), len(b), "identical", int(np.sum(a==b)), "max|diff|", float(np.abs(a-b).max()))
PY
touch COSIM_DONE
