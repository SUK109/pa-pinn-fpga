#!/bin/bash
# Synthesis + place-and-route (4 in parallel) and the C/RTL co-simulation check.
cd ~/hls_aws
source /opt/Xilinx/2025.2/Vitis/settings64.sh
( while true; do echo "$(date +%H:%M) $(free -g | awk '/Mem/{print "used="$3"G avail="$7"G"}')"; sleep 300; done ) > mem.log &
MEMPID=$!
(bash ~/cosim.sh > ~/cosim_run.log 2>&1 &)
echo "== impl $(date)"
cat impl.list | xargs -P 4 -L 1 bash -c 'cd "$0" && rm -rf $1_prj && DO_SYN=1 DO_IMPL=1 vitis-run --mode hls --tcl build_$1.tcl > ~/hls_aws/logs/impl_$0_$1.log 2>&1; echo "impl $0 $1 exit=$? $(date +%H:%M)"'
echo "== done $(date)"
kill $MEMPID
touch IMPL_DONE
