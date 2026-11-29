// CPU latency of the Heston PA-PINN (same network as the BS PA-PINN; features use sqrt(v)).
// One option per call, FP32, clang -O3; median of 25 repetitions over 200,000 contracts.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "heston_weights.h"
static inline float pinn_heston(float m, float tau, float v) {
    const float r = 0.0425f;
    float sst = std::sqrt(v * tau);
    float s = (std::log(m) + r * tau) / sst;
    s = std::fmin(6.0f, std::fmax(-6.0f, s));
    float f[4] = {s / 6.0f, std::fabs(s) / 3.0f - 1.0f, (tau - 0.125f) / 0.125f, (v - 0.13f) / 0.12f};
    float a1[32], a2[32], a3[16];
    for (int j = 0; j < 32; ++j) { float z = B1[j]; for (int i = 0; i < 4; ++i) z += W1[j][i] * f[i]; a1[j] = std::tanh(z); }
    for (int j = 0; j < 32; ++j) { float z = B2[j]; for (int i = 0; i < 32; ++i) z += W2[j][i] * a1[i]; a2[j] = std::tanh(z); }
    for (int j = 0; j < 16; ++j) { float z = B3[j]; for (int i = 0; i < 32; ++i) z += W3[j][i] * a2[i]; a3[j] = std::tanh(z); }
    float y = B4[0]; for (int i = 0; i < 16; ++i) y += W4[0][i] * a3[i];
    float sp = y > 20.0f ? y : std::log1p(std::exp(y));
    return std::fmax(m - std::exp(-r * tau), 0.0f) + sst * sp;
}
int main() {
    const int N = 200000, REPS = 25;
    std::mt19937 g(0);
    std::uniform_real_distribution<float> um(0.85f, 1.15f), ul(std::log(0.002f), std::log(0.25f)), uv(0.01f, 0.25f);
    std::vector<float> M(N), T(N), V(N);
    for (int i = 0; i < N; i++) { M[i] = um(g); T[i] = std::exp(ul(g)); V[i] = uv(g); }
    std::vector<double> per; volatile double sink = 0;
    for (int r = 0; r < REPS; r++) {
        auto t0 = std::chrono::steady_clock::now(); double acc = 0;
        for (int i = 0; i < N; i++) acc += pinn_heston(M[i], T[i], V[i]);
        auto t1 = std::chrono::steady_clock::now(); sink = sink + acc;
        per.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / N);
    }
    std::sort(per.begin(), per.end());
    std::printf("{\"heston_pinn_price_ns\": %.1f}\n", per[REPS / 2]);
}
