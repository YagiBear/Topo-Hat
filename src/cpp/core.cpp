#include "core.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>

#include "Errors.h"
#include "codes.h"
#include "itm.h"

namespace topohat {

namespace {

PathResult failure(int error) {
  PathResult r{};
  r.loss_db = std::numeric_limits<double>::quiet_NaN();
  r.error = error;
  return r;
}

bool height_ok(double h) { return std::isfinite(h) && h >= 0.5 && h <= 3000.0; }

} // namespace

PathResult p2p_cr_path(const double *elev, std::ptrdiff_t n, double distance_km, double tx_height_m,
                       double rx_height_m, const RadioParams &rp, std::vector<double> &pfl_scratch) {
  if (!(std::isfinite(distance_km) && distance_km > 0.0)) return failure(kErrPathTooShort);
  if (n < 2) return failure(kErrProfileTooShort);
  if (!height_ok(tx_height_m)) return failure(ERROR__TX_TERMINAL_HEIGHT);
  if (!height_ok(rx_height_m)) return failure(ERROR__RX_TERMINAL_HEIGHT);
  for (std::ptrdiff_t i = 0; i < n; ++i) {
    if (!std::isfinite(elev[i])) return failure(kErrNonFiniteElevation);
  }

  const std::ptrdiff_t intervals = n - 1;
  pfl_scratch.resize(static_cast<std::size_t>(n + 2));
  pfl_scratch[0] = static_cast<double>(intervals);
  pfl_scratch[1] = (distance_km * 1000.0) / static_cast<double>(intervals);
  for (std::ptrdiff_t i = 0; i < n; ++i) pfl_scratch[static_cast<std::size_t>(2 + i)] = elev[i];

  double loss = 0.0;
  long warnings = 0;
  IntermediateValues iv{};
  const int rc = ITM_P2P_CR_Ex(tx_height_m, rx_height_m, pfl_scratch.data(), rp.climate, rp.ens0, rp.freq_mhz,
                               rp.polarization, rp.eps, rp.sgm, rp.mdvar, rp.confidence_pct, rp.reliability_pct,
                               &loss, &warnings, &iv);
  if (rc != SUCCESS && rc != SUCCESS_WITH_WARNINGS) {
    PathResult r = failure(rc);
    r.warnings = static_cast<std::uint32_t>(warnings);
    return r;
  }
  if (!std::isfinite(loss)) return failure(kErrNonFiniteResult);

  PathResult r{};
  r.loss_db = loss;
  r.warnings = static_cast<std::uint32_t>(warnings);
  r.mode = static_cast<std::uint8_t>(iv.mode);
  r.error = 0;
  r.d_hzn_tx_m = iv.d_hzn__meter[0];
  r.d_hzn_rx_m = iv.d_hzn__meter[1];
  r.theta_hzn_tx = iv.theta_hzn[0];
  r.theta_hzn_rx = iv.theta_hzn[1];
  r.delta_h_m = iv.delta_h__meter;
  r.free_space_loss_db = iv.A_fs__db;
  return r;
}

int resolve_threads(int requested) {
  if (requested <= 0) {
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    return std::min(8, std::max(1, hw));
  }
  return std::min(requested, 64);
}

void p2p_cr_batch(const BatchInput &in, const RadioParams &rp, int /*threads*/, const BatchOutput &out) {
  std::vector<double> scratch;
  for (std::int64_t i = 0; i < in.n; ++i) {
    const std::int64_t start = in.offsets[i];
    const std::int64_t len = in.offsets[i + 1] - start;
    const double *elev = len > 0 ? in.profiles + start : nullptr;
    const double tx = in.tx_heights ? in.tx_heights[i] : in.tx_height_scalar;
    const double rx = in.rx_heights ? in.rx_heights[i] : in.rx_height_scalar;
    const PathResult r = p2p_cr_path(elev, static_cast<std::ptrdiff_t>(len), in.distances_km[i], tx, rx, rp, scratch);
    if (r.error != 0) {
      out.loss_db[i] = std::numeric_limits<double>::quiet_NaN();
      out.warnings[i] = 0;
      out.mode[i] = 0;
      out.errors[i] = r.error;
    } else {
      out.loss_db[i] = r.loss_db;
      out.warnings[i] = r.warnings;
      out.mode[i] = r.mode;
      out.errors[i] = 0;
    }
  }
}

} // namespace topohat
