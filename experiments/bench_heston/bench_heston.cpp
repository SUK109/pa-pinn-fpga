// CPU latency of the semi-analytic Heston reference (P1/P2 "little trap" integrals, 64-node
// Gauss-Legendre on [0, phi_max], as in heston.py with n_seg=1 and 64 nodes; max error
// $1.4e-4 on the domain test). One option per call, double precision. Prints JSON.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <vector>
#include "gl64.h"
typedef std::complex<double> cd;
static const double R = 0.0425, KAPPA = 1.5, THETA = 0.04, XI = 0.5, RHO = -0.7;

static double heston_call(double S, double K, double tau, double v) {
    double vbar = std::min(v, THETA) * 0.5 + 1e-4;
    double phi_max = std::sqrt(2.0 * 34.0 / (vbar * tau)) + 20.0;
    double lnSK = std::log(S / K), P[2];
    for (int j = 0; j < 2; j++) {
        double u = j == 0 ? 0.5 : -0.5, bj = j == 0 ? KAPPA - RHO * XI : KAPPA, acc = 0.0;
        for (int q = 0; q < 64; q++) {
            double phi = 0.5 * phi_max * (GLX[q] + 1.0) + 1e-10;
            cd iphi(0.0, phi);
            cd beta = bj - RHO * XI * iphi;
            cd d = std::sqrt(beta * beta - XI * XI * (2.0 * u * iphi - phi * phi));
            cd g = (beta - d) / (beta + d);
            cd e = std::exp(-d * tau);
            cd C = R * iphi * tau + KAPPA * THETA / (XI * XI) *
                   ((beta - d) * tau - 2.0 * std::log((1.0 - g * e) / (1.0 - g)));
            cd D = (beta - d) / (XI * XI) * (1.0 - e) / (1.0 - g * e);
            cd f = std::exp(C + D * v + iphi * lnSK);
            acc += GLW[q] * std::real(f / iphi);
        }
        P[j] = 0.5 + 0.5 * phi_max * acc / M_PI;
    }
    return S * P[0] - K * std::exp(-R * tau) * P[1];
}

int main() {
    const int N = 200000, REPS = 25;
    std::mt19937_64 rng(0);
    std::uniform_real_distribution<double> um(0.85, 1.15), ul(std::log(0.002), std::log(0.25)), uv(0.01, 0.25);
    std::vector<double> K(N), T(N), V(N);
    for (int i = 0; i < N; i++) { K[i] = 595.0 / um(rng); T[i] = std::exp(ul(rng)); V[i] = uv(rng); }
    std::vector<double> per;
    volatile double sink = 0;
    for (int r = 0; r < REPS; r++) {
        auto t0 = std::chrono::steady_clock::now();
        double s = 0;
        for (int i = 0; i < N; i++) s += heston_call(595.0, K[i], T[i], V[i]);
        auto t1 = std::chrono::steady_clock::now();
        sink = sink + s;
        per.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / N);
    }
    std::sort(per.begin(), per.end());
    printf("{\"heston_ref_64node_ns\": %.1f, \"check_price\": %.6f}\n", per[REPS / 2],
           heston_call(595.0, 595.0, 30.0 / 365, 0.04));
}
