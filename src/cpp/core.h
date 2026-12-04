// One-path ITM computation. No Python dependency.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace topohat {

struct RadioParams {
  double freq_mhz;
  int polarization;
  int climate;
  double eps;
  double sgm;
  double ens0;
  int mdvar;
  double confidence_pct;
  double reliability_pct;
};

struct PathResult {
  double loss_db;
  std::uint32_t warnings;
  std::uint8_t mode;
  std::int32_t error;
  double d_hzn_tx_m, d_hzn_rx_m, theta_hzn_tx, theta_hzn_rx, delta_h_m, free_space_loss_db;
};

// Checks the path, then calls ITM_P2P_CR_Ex. On any error: loss_db is NaN, error is set, and mode and
// the six intermediate values are 0. When the error is NTIA's own return code, warnings keeps NTIA's
// warnings mask; for errors the core raises itself (2001, 2003, 1000, 1001, 2002, 2004) warnings is 0.
// pfl_scratch is reused between calls. Does not touch Python.
// Throws nothing but std::bad_alloc. Shared radio parameters are not validated here.
PathResult p2p_cr_path(const double *elev, std::ptrdiff_t n, double distance_km, double tx_height_m,
                       double rx_height_m, const RadioParams &rp, std::vector<double> &pfl_scratch);

struct BatchInput {
  const double *profiles;
  const std::int64_t *offsets;
  std::int64_t n;
  const double *distances_km;
  const double *tx_heights;
  double tx_height_scalar; // tx_heights == nullptr means "use the scalar"
  const double *rx_heights;
  double rx_height_scalar;
};

struct BatchOutput {
  double *loss_db;
  std::uint32_t *warnings;
  std::uint8_t *mode;
  std::int32_t *errors;
};

// 0 -> min(8, max(1, hardware_concurrency())); N >= 1 -> min(N, 64).
int resolve_threads(int requested);

// threads is an already-resolved count (pass the result of resolve_threads); 1 or less runs on the calling thread
// only. Every thread this starts is joined before it returns. An exception from a worker is rethrown on the
// calling thread.
// Path i is profiles[offsets[i] .. offsets[i+1]) at distances_km[i]. Every path gets a result: a failed path
// has loss NaN, warnings 0, mode 0 and its code in errors. The caller has validated offsets. Does not touch Python.
void p2p_cr_batch(const BatchInput &in, const RadioParams &rp, int threads, const BatchOutput &out);

} // namespace topohat
