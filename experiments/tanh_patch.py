"""Fix 2: drop-in replacement for hls4ml's tanh lookup table (Vitis/Vivado io_parallel).

hls4ml's default tanh LUT (i) spans a fixed [-4, 4) regardless of the layer's actual input
range, (ii) stores tanh at the LEFT edge of each bin and truncates the index, which biases the
output by up to one full step, and (iii) is piecewise constant.

Modes (per tanh layer, set via CONFIG_T::tanh_mode / CONFIG_T::tanh_range):
  0 = hls4ml default (unchanged)
  1 = range-matched, bin-centred LUT              (same cost as default)
  2 = range-matched LUT + linear interpolation    (+1 table read and +1 multiply per neuron)

The patch edits the generated firmware so that C-simulation (accuracy results) and HLS
synthesis (resource/latency results) use exactly the same code.
"""
import re
from pathlib import Path

NEW_IMPL = r'''
template <typename CONFIG_T, int N_TABLE> void init_tanh_table(typename CONFIG_T::table_t table_out[N_TABLE]) {
    // [tanh_patch] range-matched table; see tanh_patch.py
    const float R = CONFIG_T::tanh_range;
    for (int ii = 0; ii < N_TABLE; ii++) {
        float in_val;
        if (CONFIG_T::tanh_mode == 2)
            in_val = -R + 2.0f * R * float(ii) / float(N_TABLE - 1);          // grid points
        else if (CONFIG_T::tanh_mode == 1)
            in_val = -R + 2.0f * R * (float(ii) + 0.5f) / float(N_TABLE);     // bin centres
        else
            in_val = 2 * 4.0 * (ii - float(N_TABLE) / 2.0) / float(N_TABLE);  // hls4ml default
        table_out[ii] = tanh(in_val);
    }
}

template <class data_T, class res_T, typename CONFIG_T> void tanh(data_T data[CONFIG_T::n_in], res_T res[CONFIG_T::n_in]) {
    // Initialize the lookup table
#ifdef __HLS_SYN__
    bool initialized = false;
    typename CONFIG_T::table_t tanh_table[CONFIG_T::table_size];
#else
    static bool initialized = false;
    static typename CONFIG_T::table_t tanh_table[CONFIG_T::table_size];
#endif
    if (!initialized) {
        init_tanh_table<CONFIG_T, CONFIG_T::table_size>(tanh_table);
        initialized = true;
    }

    #pragma HLS PIPELINE

    typedef ap_fixed<32, 16> pos_t;
    typedef ap_ufixed<16, 0> frac_t;
    const int N = CONFIG_T::table_size;
    for (int ii = 0; ii < CONFIG_T::n_in; ii++) {
        if (CONFIG_T::tanh_mode == 0) {
            int data_round = data[ii] * CONFIG_T::table_size / 8;
            int index = data_round + 4 * CONFIG_T::table_size / 8;
            if (index < 0) index = 0;
            if (index > CONFIG_T::table_size - 1) index = CONFIG_T::table_size - 1;
            res[ii] = (res_T)tanh_table[index];
        } else {
            const pos_t scale = (CONFIG_T::tanh_mode == 2)
                                    ? pos_t(float(N - 1) / (2.0f * CONFIG_T::tanh_range))
                                    : pos_t(float(N) / (2.0f * CONFIG_T::tanh_range));
            pos_t pos = (pos_t(data[ii]) + pos_t(CONFIG_T::tanh_range)) * scale;
            if (pos <= 0) {
                res[ii] = (res_T)tanh_table[0];
            } else {
                int idx = pos.to_int();
                if (CONFIG_T::tanh_mode == 1) {
                    if (idx > N - 1) idx = N - 1;
                    res[ii] = (res_T)tanh_table[idx];
                } else if (idx >= N - 1) {
                    res[ii] = (res_T)tanh_table[N - 1];
                } else {
                    frac_t f = pos - pos_t(idx);
                    res[ii] = (res_T)(tanh_table[idx] + (tanh_table[idx + 1] - tanh_table[idx]) * f);
                }
            }
        }
    }
}
'''


def apply(project_dir, ranges, mode):
    """ranges: list of tanh input ranges R (one per tanh layer, in network order)."""
    fw = Path(project_dir) / "firmware"
    act = fw / "nnet_utils" / "nnet_activation.h"
    s = act.read_text()
    if "[tanh_patch]" not in s:
        start = s.index("template <typename CONFIG_T, int N_TABLE> void init_tanh_table")
        end = s.index("// *************************************************", s.index("void tanh(data_T data"))
        s = s[:start] + NEW_IMPL.lstrip() + "\n" + s[end:]
        # defaults in the base config so other activations still compile
        s = s.replace("    typedef ap_fixed<18, 8> table_t;",
                      "    typedef ap_fixed<18, 8> table_t;\n"
                      "    static constexpr float tanh_range = 4.0f;\n"
                      "    static const unsigned tanh_mode = 0;", 1)
        act.write_text(s)

    p = fw / "parameters.h"
    t = p.read_text()
    t = re.sub(r"    static constexpr float tanh_range = [^\n]*\n    static const unsigned tanh_mode = [^\n]*\n", "", t)
    heads = list(re.finditer(r"struct tanh_config\d+ : nnet::activ_config \{\n", t))
    assert len(heads) == len(ranges), (len(heads), len(ranges))
    for h, R in reversed(list(zip(heads, ranges))):
        ins = f"    static constexpr float tanh_range = {R:.6f}f;\n    static const unsigned tanh_mode = {mode};\n"
        t = t[:h.end()] + ins + t[h.end():]
    p.write_text(t)
