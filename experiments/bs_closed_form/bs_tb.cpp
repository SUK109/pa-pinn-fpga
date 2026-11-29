#include <cstdio>
#include <fstream>
#include <iostream>
#include "ap_fixed.h"
typedef ap_fixed<32, 12, AP_RND, AP_SAT> usd_t;
void bs_top(float S, float K, float tau, float sigma, usd_t &price);
int main(int argc, char **argv) {
    std::ifstream fin(argc > 1 ? argv[1] : "full_in.txt");
    FILE *fo = fopen(argc > 2 ? argv[2] : "full_out.txt", "w");
    float S, K, t, v; long n = 0;
    while (fin >> S >> K >> t >> v) { usd_t p; bs_top(S, K, t, v, p); fprintf(fo, "%.9g\n", p.to_double()); n++; }
    fclose(fo); std::cout << "priced " << n << " rows" << std::endl; return 0;
}
