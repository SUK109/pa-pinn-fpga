"""Run REAL FPGA synthesis for the PINN pricer designs and write results/synthesis.json.

Requirements: x86-64 Linux (or Windows) with AMD Vitis HLS on PATH, Python 3.10-3.12,
  pip install torch numpy scipy hls4ml==1.3.0 "quantizers<1.3"
Run from the experiments/ folder:
  python synth_kit/run_synthesis.py [--part xcu200-fsgd2104-2-e] [--clock 5.0] [--vsynth] [--only NAME]
"""
import argparse, json, os, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hls4ml
from evaluate_lib import hls_model_build
from evaluate_fix_models import load_any

ap = argparse.ArgumentParser()
ap.add_argument("--part", default="xcu200-fsgd2104-2-e")
ap.add_argument("--clock", type=float, default=5.0, help="clock period (ns)")
ap.add_argument("--vsynth", action="store_true", help="also run Vivado logic synthesis")
ap.add_argument("--only", default=None, help="run a single configuration by name")
a = ap.parse_args()

configs = json.load(open("synth_kit/configs.json"))
if a.only:
    configs = {a.only: configs[a.only]}
have_vrun = shutil.which("vitis-run") is not None
have_vhls = shutil.which("vitis_hls") is not None
if not (have_vrun or have_vhls):
    sys.exit("Neither vitis-run (Vitis >= 2024.1) nor vitis_hls found on PATH. Source settings64.sh first.")

os.makedirs("results", exist_ok=True)
out_json = f"results/synthesis_{a.only}.json" if a.only else "results/synthesis.json"
summary = json.load(open(out_json)) if os.path.exists(out_json) else {}
summary.update(part=a.part, clock_ns=a.clock, tool="vitis-run" if have_vrun else "vitis_hls")
summary.setdefault("results", {})
for name, c in configs.items():
    out = f"hls_synth/{name}"
    t0 = time.time()
    hm = hls_model_build(load_any(c["model"]), c["prec"], out, part=a.part, clock_ns=a.clock)
    if have_vrun:
        hm.build(csim=False, synth=True, cosim=False, export=False, vsynth=a.vsynth)
    else:  # Vitis HLS < 2024.1: run the generated TCL directly
        with open(os.path.join(out, "build_opt.tcl"), "w") as f:
            f.write("array set opt {\n reset 0\n csim 0\n synth 1\n cosim 0\n validation 0\n"
                    f" export 0\n vsynth {int(a.vsynth)}\n fifo_opt 0\n}}\n")
        subprocess.run(["vitis_hls", "-f", "build_prj.tcl"], cwd=out, check=True)
    rpt = hls4ml.report.parse_vivado_report(out)
    summary["results"][name] = dict(report=rpt, wall_seconds=time.time() - t0, model=c["model"])
    json.dump(summary, open(out_json, "w"), indent=1, default=str)   # save after each config
    print(f"== {name}: done in {time.time()-t0:.0f}s")
print("Wrote", out_json)
