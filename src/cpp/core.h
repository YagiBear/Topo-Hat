// One-path ITM computation. No Python dependency.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "p1812.h"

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

struct Grid {
  const float *elev; // rows x cols, row-major
  std::int64_t rows, cols; // both >= 2
  double origin_x, origin_y; // centre of pixel [0, 0]
  double pixel_dx, pixel_dy; // pixel_dx > 0; pixel_dy != 0, negative when north-up
};

// Bilinear height in metres at (x, y). Returns false when the point is outside the rectangle spanned by the
// outer pixel centres (or not finite), or when any of the four corner pixels is NaN, even with zero weight.
bool sample_height(const Grid &g, double x, double y, double &z);

struct SweepInput {
  Grid grid;
  const double *tx_x, *tx_y;
  std::int64_t n_tx;
  const double *rx_x, *rx_y;
  std::int64_t n_rx;
  bool pairs; // false: every transmitter to every receiver; true: transmitter i to receiver i
  double step_m;
  const double *tx_heights; // one per transmitter ("all") or per path ("pairs"); nullptr means "use the scalar"
  double tx_height_scalar;
  const double *rx_heights; // one per receiver ("all") or per path ("pairs"); nullptr means "use the scalar"
  double rx_height_scalar;
};

// n = pairs ? n_tx : n_tx * n_rx paths; the output arrays have n entries in C order (path t * n_rx + r for "all").
// Per path, first failure wins: 2001 (plane distance under 1 m), 1000, 1001, 2000 (an end point outside the grid,
// then any sample outside it or on a NaN corner), then p2p_cr_path. A failed path has loss NaN, warnings 0, mode 0.
// threads is an already-resolved count. Does not touch Python.
void p2p_cr_sweep(const SweepInput &in, const RadioParams &rp, int threads, const BatchOutput &out);

struct P1812SweepInput {
  SweepInput geo;                // the grid, end points, pairing, step and terminal heights, as for p2p_cr_sweep
  const float *clutter;          // nullable (all zero), rows x cols, metres
  const std::uint8_t *zone;      // nullable (all inland), rows x cols: 1, 3 or 4; kZoneMissing and anything else are bad
};

// Zone buffer values with a meaning of their own: the binding writes kZoneMissing for NaN and kZoneInvalid for every
// value that is not 1, 3 or 4.
constexpr std::uint8_t kZoneMissing = 255;
constexpr std::uint8_t kZoneInvalid = 0;

// P.1812-8 over the same grid. Per path, first failure wins: 2001 (plane distance under 1 m), 1000, 1001 (outside
// [1, 3000] m), 2000 (an end point outside the grid), then for each sample in order: elevation (2000), clutter
// height (NaN 2000; negative or above 100 m 2006), zone (kZoneMissing 2000; not 1, 3 or 4 2005); then p1812_path
// (its error is written as is). Samples are k / intervals of the way, intervals = max(nearbyint(distance / step), 2);
// elevation is bilinear, clutter and zone come from the nearest pixel (halves round away from zero). loss_db is Lb
// and mode is the path type; warnings is 0. threads is an already-resolved count. Does not touch Python.
void p1812_sweep(const P1812SweepInput &in, const P1812Params &prm, int threads, const BatchOutput &out);

} // namespace topohat
