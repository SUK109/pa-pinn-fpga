// Stronger Heston CPU baselines, added for review:
//  (1) COS method (Fang & Oosterlee 2008), one option per call, N cosine terms;
//  (2) COS for a whole chain: the characteristic function depends only on (tau, v), so it is
//      computed once per expiry and reused for every strike;
//  (3) the 64-node quadrature reference batched the same way (strike-independent parts reused).
// Accuracy is measured against a high-accuracy quadrature (32 x 64-node composite Gauss-Legendre).
// Same domain and contracts as bench_heston.cpp. clang++ -O3 -mcpu=native. Prints JSON.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "gl64.h"
typedef std::complex<double> cd;
static const double R = 0.0425, KAPPA = 1.5, THETA = 0.04, XI = 0.5, RHO = -0.7, S0 = 595.0;

// ---------- high-accuracy reference: composite GL quadrature ("little trap" form) ----------
static double heston_quad(double S, double K, double tau, double v, int nseg) {
    double vbar = std::min(v, THETA) * 0.5 + 1e-4;
    double phi_max = std::sqrt(2.0 * 34.0 / (vbar * tau)) + 20.0;
    double lnSK = std::log(S / K), P[2];
    for (int j = 0; j < 2; j++) {
        double u = j == 0 ? 0.5 : -0.5, bj = j == 0 ? KAPPA - RHO * XI : KAPPA, acc = 0.0;
        double h = phi_max / nseg;
        for (int sgm = 0; sgm < nseg; sgm++)
            for (int q = 0; q < 64; q++) {
                double phi = sgm * h + 0.5 * h * (GLX[q] + 1.0) + 1e-10;
                cd iphi(0.0, phi);
                cd beta = bj - RHO * XI * iphi;
                cd d = std::sqrt(beta * beta - XI * XI * (2.0 * u * iphi - phi * phi));
                cd g = (beta - d) / (beta + d);
                cd e = std::exp(-d * tau);
                cd C = R * iphi * tau + KAPPA * THETA / (XI * XI) *
                       ((beta - d) * tau - 2.0 * std::log((1.0 - g * e) / (1.0 - g)));
                cd D = (beta - d) / (XI * XI) * (1.0 - e) / (1.0 - g * e);
                acc += 0.5 * h * GLW[q] * std::real(std::exp(C + D * v + iphi * lnSK) / iphi);
            }
        P[j] = 0.5 + acc / M_PI;
    }
    return S * P[0] - K * std::exp(-R * tau) * P[1];
}

// ---------- COS method ----------
// Characteristic function of ln(S_T/S_0) (Fang & Oosterlee 2008, eq. for Heston).
static inline cd heston_cf(double w, double tau, double v) {
    cd iw(0.0, w);
    cd a = KAPPA - RHO * XI * iw;
    cd D = std::sqrt(a * a + (w * w + iw) * XI * XI);
    cd G = (a - D) / (a + D);
    cd e = std::exp(-D * tau);
    return std::exp(iw * R * tau + v / (XI * XI) * (1.0 - e) / (1.0 - G * e) * (a - D) +
                    KAPPA * THETA / (XI * XI) * (tau * (a - D) - 2.0 * std::log((1.0 - G * e) / (1.0 - G))));
}
static inline void cos_range(double tau, double v, double L, double& a, double& b) {
    double l = KAPPA, t = tau, et = std::exp(-l * t);
    double c1 = R * t + (1.0 - et) * (THETA - v) / (2.0 * l) - 0.5 * THETA * t;
    double c2 = 1.0 / (8.0 * l * l * l) *
                (XI * t * l * et * (v - THETA) * (8.0 * l * RHO - 4.0 * XI) +
                 l * RHO * XI * (1.0 - et) * (16.0 * THETA - 8.0 * v) +
                 2.0 * THETA * l * t * (-4.0 * l * RHO * XI + XI * XI + 4.0 * l * l) +
                 XI * XI * ((THETA - 2.0 * v) * std::exp(-2.0 * l * t) + THETA * (6.0 * et - 7.0) + 2.0 * v) +
                 8.0 * l * l * (v - THETA) * (1.0 - et));
    double sd = std::sqrt(std::fabs(c2));
    a = c1 - L * sd; b = c1 + L * sd;
}
// Chain pricing: one (tau, v), many strikes. The window [x+a, x+b] for y = ln(S_T/K) moves with
// the strike but keeps its width, so cf(w_k) e^{-i w_k a} is computed once per expiry; per strike only
// the put payoff coefficients U_k (by a rotation recurrence) and the sum remain.
static void heston_cos_chain(double tau, double v, const double* K, int nk, int N, double L, double* out) {
    double a, b; cos_range(tau, v, L, a, b);
    double ba = b - a;
    static thread_local std::vector<cd> F; F.resize(N);
    for (int k = 0; k < N; k++) {
        double w = k * M_PI / ba;
        F[k] = heston_cf(w, tau, v) * std::exp(cd(0.0, -w * a));
    }
    F[0] *= 0.5;
    double disc = std::exp(-R * tau);
    for (int j = 0; j < nk; j++) {
        double x = std::log(S0 / K[j]), as = x + a, bs = x + b, put;
        if (as >= 0.0) put = 0.0;
        else {
            double d = std::min(0.0, bs), ed = std::exp(d), ea = std::exp(as);
            // U_k = 2/ba * (psi_k(as,d) - chi_k(as,d)); angles w_k (d - as) via recurrence
            double th = M_PI * (d - as) / ba;
            cd rot(std::cos(th), std::sin(th)), z(1.0, 0.0);
            double s = F[0].real() * 2.0 / ba * ((d - as) - (ed - ea));
            z *= rot;
            for (int k = 1; k < N; k++) {
                double w = k * M_PI / ba, c = z.real(), sn = z.imag();
                double chi = (c * ed - ea + w * sn * ed) / (1.0 + w * w);
                double psi = sn / w;
                s += F[k].real() * 2.0 / ba * (psi - chi);
                z *= rot;
            }
            put = K[j] * disc * s;
        }
        out[j] = put + S0 - K[j] * disc;  // put-call parity
    }
}
static double heston_cos(double K, double tau, double v, int N, double L) {
    double out; heston_cos_chain(tau, v, &K, 1, N, L, &out); return out;
}

// ---------- 64-node quadrature batched over strikes (strike-independent factors reused) ----------
static void heston_quad_chain(double tau, double v, const double* K, int nk, double* out) {
    double vbar = std::min(v, THETA) * 0.5 + 1e-4;
    double phi_max = std::sqrt(2.0 * 34.0 / (vbar * tau)) + 20.0;
    cd W[2][64]; double PH[64];
    for (int j = 0; j < 2; j++) {
        double u = j == 0 ? 0.5 : -0.5, bj = j == 0 ? KAPPA - RHO * XI : KAPPA;
        for (int q = 0; q < 64; q++) {
            double phi = 0.5 * phi_max * (GLX[q] + 1.0) + 1e-10; PH[q] = phi;
            cd iphi(0.0, phi);
            cd beta = bj - RHO * XI * iphi;
            cd d = std::sqrt(beta * beta - XI * XI * (2.0 * u * iphi - phi * phi));
            cd g = (beta - d) / (beta + d);
            cd e = std::exp(-d * tau);
            cd C = R * iphi * tau + KAPPA * THETA / (XI * XI) *
                   ((beta - d) * tau - 2.0 * std::log((1.0 - g * e) / (1.0 - g)));
            cd D = (beta - d) / (XI * XI) * (1.0 - e) / (1.0 - g * e);
            W[j][q] = GLW[q] * std::exp(C + D * v) / iphi;
        }
    }
    double disc = std::exp(-R * tau);
    for (int i = 0; i < nk; i++) {
        double lnSK = std::log(S0 / K[i]), acc0 = 0, acc1 = 0;
        for (int q = 0; q < 64; q++) {
            double ang = PH[q] * lnSK, c = std::cos(ang), s = std::sin(ang);
            acc0 += W[0][q].real() * c - W[0][q].imag() * s;
            acc1 += W[1][q].real() * c - W[1][q].imag() * s;
        }
        double P0 = 0.5 + 0.5 * phi_max * acc0 / M_PI, P1 = 0.5 + 0.5 * phi_max * acc1 / M_PI;
        out[i] = S0 * P0 - K[i] * disc * P1;
    }
}

template <class F> static double median_ns(F f, int reps, int n) {
    std::vector<double> per; volatile double sink = 0;
    for (int r = 0; r < reps; r++) {
        auto t0 = std::chrono::steady_clock::now();
        double s = f();
        auto t1 = std::chrono::steady_clock::now();
        sink = sink + s;
        per.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / n);
    }
    std::sort(per.begin(), per.end());
    return per[reps / 2];
}

int main(int argc, char** argv) {
    // --- accuracy: choose N, L so that max error vs the high-accuracy reference < $0.001 ---
    const int NA = 20000;
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> um(0.85, 1.15), ul(std::log(0.002), std::log(0.25)), uv(0.01, 0.25);
    std::vector<double> AK(NA), AT(NA), AV(NA), REF(NA);
    for (int i = 0; i < NA; i++) {
        AK[i] = S0 / um(rng); AT[i] = std::exp(ul(rng)); AV[i] = uv(rng);
        REF[i] = heston_quad(S0, AK[i], AT[i], AV[i], 32);
    }
    const double L = 12.0;
    int Nsel = -1; double sel_err = 0;
    printf("{\"cos_accuracy\": [");
    int Ns[] = {32, 48, 64, 96, 128, 160, 192, 256, 384, 512};
    bool first = true;
    for (int N : Ns) {
        double mx = 0;
        for (int i = 0; i < NA; i++) mx = std::max(mx, std::fabs(heston_cos(AK[i], AT[i], AV[i], N, L) - REF[i]));
        printf("%s{\"N\": %d, \"max_err\": %.3e}", first ? "" : ", ", N, mx); first = false;
        if (Nsel < 0 && mx < 1e-3) { Nsel = N; sel_err = mx; }
    }
    printf("], \"L\": %.0f, \"N_selected\": %d, \"N_selected_max_err\": %.3e", L, Nsel, sel_err);
    // quadrature-chain accuracy (same nodes as the per-option reference, so same error)
    double mxq = 0;
    for (int i = 0; i < 2000; i++) { double o; heston_quad_chain(AT[i], AV[i], &AK[i], 1, &o); mxq = std::max(mxq, std::fabs(o - REF[i])); }
    printf(", \"quad64_max_err\": %.3e", mxq);

    // --- latency, one option per call (same contracts as bench_heston.cpp) ---
    const int N = 200000, REPS = 25;
    std::mt19937_64 g(0);
    std::vector<double> K(N), T(N), V(N);
    for (int i = 0; i < N; i++) { K[i] = 595.0 / um(g); T[i] = std::exp(ul(g)); V[i] = uv(g); }
    double t_cos = median_ns([&] { double s = 0; for (int i = 0; i < N; i++) s += heston_cos(K[i], T[i], V[i], Nsel, L); return s; }, REPS, N);
    printf(", \"cos_single_ns\": %.1f", t_cos);

    // --- chain pricing: NE expiries/variances x NK strikes each ---
    const int NK = 50, NE = 4000;
    std::vector<double> CK(NK), CT(NE), CV(NE), out(NK);
    for (int j = 0; j < NK; j++) CK[j] = S0 / (0.85 + 0.3 * j / (NK - 1));
    for (int e = 0; e < NE; e++) { CT[e] = std::exp(ul(g)); CV[e] = uv(g); }
    double t_cos_chain = median_ns([&] { double s = 0; for (int e = 0; e < NE; e++) { heston_cos_chain(CT[e], CV[e], CK.data(), NK, Nsel, L, out.data()); s += out[NK / 2]; } return s; }, 15, NE * NK);
    double t_quad_chain = median_ns([&] { double s = 0; for (int e = 0; e < NE; e++) { heston_quad_chain(CT[e], CV[e], CK.data(), NK, out.data()); s += out[NK / 2]; } return s; }, 15, NE * NK);
    printf(", \"chain_strikes\": %d, \"cos_chain_ns_per_option\": %.1f, \"quad64_chain_ns_per_option\": %.1f", NK, t_cos_chain, t_quad_chain);
    printf(", \"check_cos\": %.6f, \"check_ref\": %.6f}\n", heston_cos(595.0, 30.0 / 365, 0.04, Nsel, L),
           heston_quad(S0, 595.0, 30.0 / 365, 0.04, 32));
    return 0;
}
