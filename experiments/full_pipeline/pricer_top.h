// Full PA-PINN pricing pipeline: raw quote in, dollar price out (see pricer_top.cpp).
#ifndef PRICER_TOP_H_
#define PRICER_TOP_H_
#include "pinn_pricer.h"
typedef ap_fixed<32, 12, AP_RND, AP_SAT> usd_t;   // price in dollars, 20 fractional bits
void pricer_top(float S, float K, float tau, float vol_in, usd_t &price);
#endif
