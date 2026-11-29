# Exact Black-Scholes baseline; same settings as the PA-PINN pipeline (build_full.py)
set D [file normalize [file dirname [info script]]]
cd $D
open_project -reset bs_top_prj
set_top bs_top
add_files $D/bs_top.cpp -cflags "-std=c++14"
add_files -tb $D/bs_tb.cpp -cflags "-std=c++14"
open_solution -reset sol -flow_target vivado
config_compile -name_max_length 80
set_part xcu200-fsgd2104-2-e
config_schedule -enable_dsp_full_reg=false
create_clock -period 5 -name default
set_clock_uncertainty 27% default
if {[info exists ::env(DO_CSIM)] && $::env(DO_CSIM) == 1} { csim_design -argv "$D/full_in.txt $D/full_out.txt" }
if {[info exists ::env(DO_SYN)] && $::env(DO_SYN) == 1} { csynth_design }
if {[info exists ::env(DO_IMPL)] && $::env(DO_IMPL) == 1} { export_design -flow impl -format ip_catalog -rtl verilog }
exit
