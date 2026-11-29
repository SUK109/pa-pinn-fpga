// C-simulation testbench for pricer_top: reads "S K tau vol" rows, writes one price per row.
#include <cstdio>
#include <fstream>
#include <iostream>
#include "pricer_top.h"
int main(int argc, char **argv) {
    const char *in = argc > 1 ? argv[1] : "full_in.txt";
    const char *out = argc > 2 ? argv[2] : "full_out.txt";
    std::ifstream fin(in);
    FILE *fo = fopen(out, "w");
    float S, K, tau, vol; long n = 0;
    while (fin >> S >> K >> tau >> vol) {
        usd_t p; pricer_top(S, K, tau, vol, p);
        fprintf(fo, "%.9g\n", p.to_double()); n++;
    }
    fclose(fo);
    std::cout << "priced " << n << " rows" << std::endl;
    return 0;
}
