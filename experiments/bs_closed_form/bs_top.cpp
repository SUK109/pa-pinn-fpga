// Baseline: exact Black-Scholes call price in hardware, same interface and output type as the
// PA-PINN pricer (pricer_top.cpp): float S, K, tau, sigma in; fixed-point dollar price out.
//   d1 = (ln S - ln K + (r + sigma^2/2) tau) / (sigma sqrt(tau)),  d2 = d1 - sigma sqrt(tau)
//   C  = S N(d1) - K e^{-r tau} N(d2),  N(x) = erfc(-x / sqrt 2) / 2
#include "ap_fixed.h"
#ifdef PRICER_STD_MATH
#include <cmath>
namespace hls {
inline float logf(float x) { return std::log(x); }
inline float expf(float x) { return std::exp(x); }
inline float sqrtf(float x) { return std::sqrt(x); }
inline float erfcf(float x) { return std::erfc(x); }
}
#else
#include "hls_math.h"
#endif
typedef ap_fixed<32, 12, AP_RND, AP_SAT> usd_t;
static const float R_RATE = 0.0425f;

void bs_top(float S, float K, float tau, float sigma, usd_t &price) {
#pragma HLS INTERFACE ap_none port=S
#pragma HLS INTERFACE ap_none port=K
#pragma HLS INTERFACE ap_none port=tau
#pragma HLS INTERFACE ap_none port=sigma
#pragma HLS INTERFACE ap_vld port=price
#pragma HLS INTERFACE ap_ctrl_none port=return
#pragma HLS PIPELINE II=1
    float sst = sigma * hls::sqrtf(tau);
    float d1 = (hls::logf(S) - hls::logf(K) + (R_RATE + 0.5f * sigma * sigma) * tau) / sst;
    float d2 = d1 - sst;
    const float RS2 = 0.70710678f;
    float n1 = 0.5f * hls::erfcf(-d1 * RS2);
    float n2 = 0.5f * hls::erfcf(-d2 * RS2);
    float c = S * n1 - K * hls::expf(-R_RATE * tau) * n2;
    price = usd_t(c > 0.0f ? c : 0.0f);
}
