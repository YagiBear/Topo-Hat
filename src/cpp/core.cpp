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

namespace {

// Paths handed to a worker at a time. One path costs a few microseconds, so a chunk is long enough to
// make the shared counter cheap and short enough to balance paths of very different length.
constexpr std::int64_t kChunkPaths = 32;

// Per-thread working vectors, created once by each thread and reused for every path it handles.
struct Scratch {
  std::vector<double> elev, pfl;
};

void run_path(const BatchInput &in, const RadioParams &rp, const BatchOutput &out, std::int64_t i,
              Scratch &scratch) {
  const std::int64_t start = in.offsets[i];
  const std::int64_t len = in.offsets[i + 1] - start;
  const double *elev = len > 0 ? in.profiles + start : nullptr;
  const double tx = in.tx_heights ? in.tx_heights[i] : in.tx_height_scalar;
  const double rx = in.rx_heights ? in.rx_heights[i] : in.rx_height_scalar;
  const PathResult r = p2p_cr_path(elev, static_cast<std::ptrdiff_t>(len), in.distances_km[i], tx, rx, rp, scratch.pfl);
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

} // namespace topohat
