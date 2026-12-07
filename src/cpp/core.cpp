#include "core.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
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

// ITM terminals are 0.5 m to 3000 m; P.1812 passes 1.0 as the lower bound.
bool height_ok(double h, double lo = 0.5) { return std::isfinite(h) && h >= lo && h <= 3000.0; }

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

namespace {

// Position in pixel units; true when inside the rectangle spanned by the outer pixel centres.
bool locate(const Grid &g, double x, double y, double &fx, double &fy) {
  fx = (x - g.origin_x) / g.pixel_dx;
  fy = (y - g.origin_y) / g.pixel_dy;
  return std::isfinite(fx) && std::isfinite(fy) && fx >= 0.0 && fx <= static_cast<double>(g.cols - 1) && fy >= 0.0 &&
         fy <= static_cast<double>(g.rows - 1);
}

} // namespace

bool sample_height(const Grid &g, double x, double y, double &z) {
  double fx, fy;
  if (!locate(g, x, y, fx, fy)) return false;
  const std::int64_t j0 = std::min(static_cast<std::int64_t>(std::floor(fx)), g.cols - 2);
  const std::int64_t i0 = std::min(static_cast<std::int64_t>(std::floor(fy)), g.rows - 2);
  const std::int64_t j1 = j0 + 1;
  const std::int64_t i1 = i0 + 1;
  const double tx = fx - static_cast<double>(j0);
  const double ty = fy - static_cast<double>(i0);
  const float *row0 = g.elev + i0 * g.cols;
  const float *row1 = g.elev + i1 * g.cols;
  const double e00 = row0[j0], e01 = row0[j1], e10 = row1[j0], e11 = row1[j1];
  if (std::isnan(e00) || std::isnan(e01) || std::isnan(e10) || std::isnan(e11)) return false;
  const double top = e00 * (1.0 - tx) + e01 * tx;
  const double bot = e10 * (1.0 - tx) + e11 * tx;
  z = top * (1.0 - ty) + bot * ty;
  return true;
}

int resolve_threads(int requested) {
  if (requested <= 0) {
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    return std::min(8, std::max(1, hw));
  }
  return std::min(requested, 64);
}

namespace {

// Paths handed to a worker at a time. One path costs a few microseconds, so a chunk is long enough to
// make the shared counter cheap and short enough to balance paths of very different length.
constexpr std::int64_t kChunkPaths = 32;

// Per-thread working vectors, created once by each thread and reused for every path it handles.
struct Scratch {
  std::vector<double> elev, pfl;
  P1812Scratch p1812;
  std::vector<double> d_km, clutter;
  std::vector<std::uint8_t> zone;
};

void write_result(const BatchOutput &out, std::int64_t i, const PathResult &r) {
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

void run_path(const BatchInput &in, const RadioParams &rp, const BatchOutput &out, std::int64_t i,
              Scratch &scratch) {
  const std::int64_t start = in.offsets[i];
  const std::int64_t len = in.offsets[i + 1] - start;
  const double *elev = len > 0 ? in.profiles + start : nullptr;
  const double tx = in.tx_heights ? in.tx_heights[i] : in.tx_height_scalar;
  const double rx = in.rx_heights ? in.rx_heights[i] : in.rx_height_scalar;
  const PathResult r = p2p_cr_path(elev, static_cast<std::ptrdiff_t>(len), in.distances_km[i], tx, rx, rp, scratch.pfl);
  write_result(out, i, r);
}

// What a sweep path needs before any sample is taken: its end points and terminal heights.
struct SweepEnds {
  std::int64_t t, r;
  double x0, y0, dx, dy, distance_m, tx_h, rx_h;
};

// Resolves path i and runs the checks both sweeps share, in this order: 2001 (plane distance under 1 m), 1000, 1001
// (terminal height outside [height_min, 3000] m), 2000 (an end point outside the grid). On a failure it writes the
// result for path i and returns false.
bool resolve_sweep_ends(const SweepInput &in, const BatchOutput &out, std::int64_t i, double height_min,
                        SweepEnds &e) {
  if (in.pairs) {
    e.t = e.r = i;
  } else {
    e.t = i / in.n_rx;
    e.r = i % in.n_rx;
  }
  e.x0 = in.tx_x[e.t];
  e.y0 = in.tx_y[e.t];
  e.dx = in.rx_x[e.r] - e.x0;
  e.dy = in.rx_y[e.r] - e.y0;
  e.distance_m = std::hypot(e.dx, e.dy);
  if (e.distance_m < 1.0) return write_result(out, i, failure(kErrPathTooShort)), false;
  e.tx_h = in.tx_heights ? in.tx_heights[e.t] : in.tx_height_scalar;
  e.rx_h = in.rx_heights ? in.rx_heights[e.r] : in.rx_height_scalar;
  if (!height_ok(e.tx_h, height_min)) return write_result(out, i, failure(ERROR__TX_TERMINAL_HEIGHT)), false;
  if (!height_ok(e.rx_h, height_min)) return write_result(out, i, failure(ERROR__RX_TERMINAL_HEIGHT)), false;
  double fx, fy;
  if (!locate(in.grid, e.x0, e.y0, fx, fy) || !locate(in.grid, in.rx_x[e.r], in.rx_y[e.r], fx, fy)) {
    return write_result(out, i, failure(kErrTerrainMissing)), false;
  }
  return true;
}

void run_sweep_path(const SweepInput &in, const RadioParams &rp, const BatchOutput &out, std::int64_t i,
                    Scratch &scratch) {
  SweepEnds e;
  if (!resolve_sweep_ends(in, out, i, 0.5, e)) return;
  const double x0 = e.x0, y0 = e.y0, dx = e.dx, dy = e.dy, distance_m = e.distance_m, tx_h = e.tx_h, rx_h = e.rx_h;
  const double rounded = std::nearbyint(distance_m / in.step_m);
  const std::int64_t intervals = rounded < 1.0 ? 1 : static_cast<std::int64_t>(rounded);
  scratch.elev.resize(static_cast<std::size_t>(intervals + 1));
  for (std::int64_t k = 0; k <= intervals; ++k) {
    const double frac = static_cast<double>(k) / static_cast<double>(intervals);
    double z;
    if (!sample_height(in.grid, x0 + frac * dx, y0 + frac * dy, z)) {
      return write_result(out, i, failure(kErrTerrainMissing));
    }
    scratch.elev[static_cast<std::size_t>(k)] = z;
  }
  write_result(out, i,
               p2p_cr_path(scratch.elev.data(), static_cast<std::ptrdiff_t>(intervals + 1), distance_m / 1000.0, tx_h,
                           rx_h, rp, scratch.pfl));
}

constexpr double kP1812HeightMin = 1.0;
constexpr double kClutterMax = 100.0;
constexpr std::uint8_t kZoneSea = 1, kZoneCoastal = 3, kZoneInland = 4;

void run_p1812_sweep_path(const P1812SweepInput &pin, const P1812Params &prm, const BatchOutput &out, std::int64_t i,
                          Scratch &scratch) {
  const SweepInput &in = pin.geo;
  SweepEnds e;
  if (!resolve_sweep_ends(in, out, i, kP1812HeightMin, e)) return;
  const double x0 = e.x0, y0 = e.y0, dx = e.dx, dy = e.dy, distance_m = e.distance_m, tx_h = e.tx_h, rx_h = e.rx_h;
  double fx, fy;
  const double rounded = std::nearbyint(distance_m / in.step_m);
  const std::int64_t intervals = rounded < 2.0 ? 2 : static_cast<std::int64_t>(rounded);
  const std::size_t n = static_cast<std::size_t>(intervals + 1);
  scratch.elev.resize(n);
  scratch.d_km.resize(n);
  if (pin.clutter) scratch.clutter.resize(n);
  if (pin.zone) scratch.zone.resize(n);
  for (std::int64_t k = 0; k <= intervals; ++k) {
    const std::size_t ks = static_cast<std::size_t>(k);
    const double frac = static_cast<double>(k) / static_cast<double>(intervals);
    double z;
    if (!sample_height(in.grid, x0 + frac * dx, y0 + frac * dy, z)) {
      return write_result(out, i, failure(kErrTerrainMissing));
    }
    scratch.elev[ks] = z;
    scratch.d_km[ks] = (frac * distance_m) / 1000.0;
    if (pin.clutter || pin.zone) {
      // locate succeeded for this position above, so both pixel indices are inside the grid.
      locate(in.grid, x0 + frac * dx, y0 + frac * dy, fx, fy);
      const std::int64_t px = static_cast<std::int64_t>(std::lround(fx)) + static_cast<std::int64_t>(std::lround(fy)) * in.grid.cols;
      if (pin.clutter) {
        const double c = pin.clutter[px];
        if (std::isnan(c)) return write_result(out, i, failure(kErrTerrainMissing));
        if (!(c >= 0.0 && c <= kClutterMax)) return write_result(out, i, failure(kErrInvalidClutterHeight));
        scratch.clutter[ks] = c;
      }
      if (pin.zone) {
        const std::uint8_t zv = pin.zone[px];
        if (zv == kZoneMissing) return write_result(out, i, failure(kErrTerrainMissing));
        if (zv != kZoneSea && zv != kZoneCoastal && zv != kZoneInland) {
          return write_result(out, i, failure(kErrInvalidZone));
        }
        scratch.zone[ks] = zv;
      }
    }
  }
  const P1812Out res = p1812_path(scratch.d_km.data(), scratch.elev.data(), pin.clutter ? scratch.clutter.data() : nullptr,
                                  pin.zone ? scratch.zone.data() : nullptr, static_cast<std::ptrdiff_t>(n), tx_h, rx_h,
                                  prm, scratch.p1812);
  PathResult pr{};
  pr.error = res.error;
  pr.loss_db = res.lb;
  pr.mode = res.path_type;
  write_result(out, i, pr);
}

// State shared by the workers of one call. Lives on the calling thread's stack and outlives every worker.
struct Shared {
  std::atomic<std::int64_t> next_chunk{0};
  std::atomic<bool> failed{false};
  std::mutex error_mutex;
  std::exception_ptr first_error;
};

// Takes chunks until none are left. Never throws: the first exception is kept for the calling thread.
void worker(std::int64_t n, std::int64_t chunks, const std::function<void(std::int64_t, Scratch &)> &do_path,
            Shared &sh) noexcept {
  try {
    Scratch scratch;
    while (!sh.failed.load(std::memory_order_relaxed)) {
      const std::int64_t c = sh.next_chunk.fetch_add(1, std::memory_order_relaxed);
      if (c >= chunks) break;
      const std::int64_t end = std::min(n, (c + 1) * kChunkPaths);
      for (std::int64_t i = c * kChunkPaths; i < end; ++i) do_path(i, scratch);
    }
  } catch (...) {
    sh.failed.store(true, std::memory_order_relaxed);
    try {
      std::lock_guard<std::mutex> lock(sh.error_mutex);
      if (!sh.first_error) sh.first_error = std::current_exception();
    } catch (...) {
      // Locking failed: the flag is set, so the calling thread still reports a failure below.
    }
  }
}

// Joins every started thread when it goes out of scope, on every exit path.
struct Joiner {
  std::vector<std::thread> threads;
  ~Joiner() {
    for (std::thread &t : threads) {
      try {
        if (t.joinable()) t.join();
      } catch (...) {
      }
    }
  }
};

// Calls do_path(i, scratch) once for every i in [0, n), in chunks, on up to `threads` threads (the calling thread
// is one of them). Every thread started is joined before this returns. The first exception thrown by do_path is
// rethrown here after the join. do_path must write only to storage owned by index i.
void run_indexed(std::int64_t n, int threads, const std::function<void(std::int64_t, Scratch &)> &do_path) {
  if (n <= 0) return;
  const std::int64_t chunks = (n + kChunkPaths - 1) / kChunkPaths;
  const std::int64_t want = std::min<std::int64_t>(std::max(threads, 1), chunks);

  Shared sh;
  {
    Joiner joiner;
    if (want > 1) {
      try {
        joiner.threads.reserve(static_cast<std::size_t>(want - 1));
        for (std::int64_t t = 1; t < want; ++t) {
          joiner.threads.emplace_back(worker, n, chunks, std::cref(do_path), std::ref(sh));
        }
      } catch (...) {
        // A thread could not be started: carry on with the threads that did start and this one.
      }
    }
    worker(n, chunks, do_path, sh);
  } // every started thread is joined here
  if (sh.first_error) std::rethrow_exception(sh.first_error);
  if (sh.failed.load()) throw std::runtime_error("batch worker failed");
}

} // namespace

void p2p_cr_batch(const BatchInput &in, const RadioParams &rp, int threads, const BatchOutput &out) {
  run_indexed(in.n, threads, [&](std::int64_t i, Scratch &scratch) { run_path(in, rp, out, i, scratch); });
}

void p2p_cr_sweep(const SweepInput &in, const RadioParams &rp, int threads, const BatchOutput &out) {
  const std::int64_t n = in.pairs ? in.n_tx : in.n_tx * in.n_rx;
  run_indexed(n, threads, [&](std::int64_t i, Scratch &scratch) { run_sweep_path(in, rp, out, i, scratch); });
}

void p1812_sweep(const P1812SweepInput &in, const P1812Params &prm, int threads, const BatchOutput &out) {
  const std::int64_t n = in.geo.pairs ? in.geo.n_tx : in.geo.n_tx * in.geo.n_rx;
  run_indexed(n, threads, [&](std::int64_t i, Scratch &scratch) { run_p1812_sweep_path(in, prm, out, i, scratch); });
}

} // namespace topohat
