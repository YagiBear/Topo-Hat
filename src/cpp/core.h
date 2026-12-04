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

// Checks the path, then calls ITM_P2P_CR_Ex. On any error: loss_db is NaN, error is set and every
// other field is 0. pfl_scratch is reused between calls. Does not touch Python.
// Throws nothing but std::bad_alloc. Shared radio parameters are not validated here.
PathResult p2p_cr_path(const double *elev, std::ptrdiff_t n, double distance_km, double tx_height_m,
                       double rx_height_m, const RadioParams &rp, std::vector<double> &pfl_scratch);

} // namespace topohat
