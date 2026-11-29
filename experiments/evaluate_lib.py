"""Model loading and hls4ml project construction shared by evaluate.py and the synthesis kit."""
import torch
import hls4ml
from common import PINN


def load(path):
    m = PINN(); m.load_state_dict(torch.load(path, map_location="cpu")); m.eval(); return m


def hls_model_build(model, prec, outdir, part="xcu200-fsgd2104-2-e", clock_ns=5.0):
    """prec keys: weight, bias, accum, act, out, inp [, out_accum] (ap_fixed strings).

    The FPGA input is the affine-scaled feature vector x~ in [-1,1]^4 (scaling done by the
    feed handler / host in wider precision). Output is V~ = V/K.
    """
    net = model.net
    cfg = hls4ml.utils.config_from_pytorch_model(net, input_shape=(4,), granularity="name",
                                                 backend="Vitis", default_precision=prec["act"],
                                                 default_reuse_factor=1)
    names = list(cfg["LayerName"].keys())
    for n in names:
        L = cfg["LayerName"][n]
        if n.startswith("input"):
            L["Precision"]["result"] = prec["inp"]
        elif "weight" in L["Precision"]:
            L["Precision"].update(weight=prec["weight"], bias=prec["bias"], accum=prec["accum"],
                                  result=prec.get("preact", prec["act"]))   # pre-activation type
        else:                                   # tanh activation (lookup table)
            L["Precision"]["result"] = prec["act"]; L["TableSize"] = prec.get("table_size", 1024)
            if "table" in prec:
                L["Precision"]["table"] = prec["table"]
    cfg["LayerName"][names[-1]]["Precision"]["result"] = prec["out"]
    cfg["LayerName"][names[-1]]["Precision"]["accum"] = prec.get("out_accum", prec["accum"])
    cfg["Model"]["Strategy"] = "Latency"
    hm = hls4ml.converters.convert_from_pytorch_model(
        net, hls_config=cfg, output_dir=outdir, backend="Vitis", part=part,
        io_type="io_parallel", clock_period=clock_ns, project_name="pinn_pricer")
    if prec.get("tanh_mode", 0):
        import tanh_patch                        # Fix 2: range-matched / interpolated tanh LUT
        hm.write()
        tanh_patch.apply(outdir, prec["tanh_ranges"], prec["tanh_mode"])
        hm._compile()
    else:
        hm.compile()
    return hm
