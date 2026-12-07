#include <cmath>
#include <cstddef>
#include <limits>
#include <exception>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "Errors.h"
#include "codes.h"
#include "core.h"
#include "itm.h"
#include "p1812.h"

namespace py = pybind11;

namespace {

// Thrown by the glue when NTIA returns an error code; turned into itm_pybind.ItmError.
struct ItmFailure {
  int code;
  long warnings;
  std::string context;
};

using ProfileArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Checks shared by build_pfl and itm_p2p_ex: distance, 1-D, length >= 2, finite samples.
void validate_profile(const ProfileArray &terrain_profile_m, double distance_km) {
  if (!(std::isfinite(distance_km) && distance_km > 0.0)) {
    throw py::value_error("distance_km must be finite and > 0");
  }

  if (terrain_profile_m.ndim() != 1) {
    throw py::value_error("terrain_profile_m must be 1-D");
  }

  const py::ssize_t N = terrain_profile_m.shape(0);
  if (N < 2) {
    throw py::value_error("terrain_profile_m must have length >= 2");
  }

  const double *src = terrain_profile_m.data();
  for (py::ssize_t i = 0; i < N; ++i) {
    if (!std::isfinite(src[i])) {
      throw py::value_error("terrain_profile_m contains non-finite values");
    }
  }
}

std::vector<double> build_pfl(const ProfileArray &terrain_profile_m, double distance_km) {
  validate_profile(terrain_profile_m, distance_km);

  const py::ssize_t N = terrain_profile_m.shape(0);
  const py::ssize_t np = N - 1;
  const double dx = (distance_km * 1000.0) / static_cast<double>(np);

  // NTIA PFL layout: [0]=np, [1]=delta meters, [2 .. np+2] = np+1 elevation samples (size np+3).
  std::vector<double> pfl(static_cast<std::size_t>(np + 3));
  pfl[0] = static_cast<double>(np);
  pfl[1] = dx;

  const double *src = terrain_profile_m.data();
  for (py::ssize_t i = 0; i < N; ++i) {
    pfl[static_cast<std::size_t>(2 + i)] = src[i];
  }

  return pfl;
}

void validate_terminal_heights(double tx_h, double rx_h) {
  constexpr double lo = 0.5;
  constexpr double hi = 3000.0;
  if (!(std::isfinite(tx_h) && tx_h >= lo && tx_h <= hi)) {
    throw py::value_error("tx_height_m must be in [0.5, 3000] meters");
  }
  if (!(std::isfinite(rx_h) && rx_h >= lo && rx_h <= hi)) {
    throw py::value_error("rx_height_m must be in [0.5, 3000] meters");
  }
}

void validate_mdvar(int mdvar) {
  const int mode = mdvar % 10;
  const int tens = mdvar / 10;
  if (mdvar < 0 || mdvar > 33 || mode > 3 || tens > 3) {
    throw py::value_error("mdvar must be 0-3, 10-13, 20-23 or 30-33");
  }
}

void validate_radio_common(double freq_mhz, int polarization, int climate, double eps, double sgm, double ens0, int mdvar) {
  if (!(std::isfinite(freq_mhz) && freq_mhz >= 20.0 && freq_mhz <= 20000.0)) {
    throw py::value_error("freq_mhz must be in [20, 20000]");
  }
  if (polarization != 0 && polarization != 1) {
    throw py::value_error("polarization must be 0 (horizontal) or 1 (vertical)");
  }
  if (climate < 1 || climate > 7) {
    throw py::value_error("climate must be in [1, 7]");
  }
  if (!(std::isfinite(eps) && eps > 1.0)) {
    throw py::value_error("eps must be finite and > 1");
  }
  if (!(std::isfinite(sgm) && sgm > 0.0)) {
    throw py::value_error("sgm must be finite and > 0");
  }
  if (!(std::isfinite(ens0) && ens0 >= 250.0 && ens0 <= 400.0)) {
    throw py::value_error("ens0 (N_0) must be in [250, 400]");
  }
  validate_mdvar(mdvar);
}

void validate_tls_percentages(double time_pct, double location_pct, double situation_pct) {
  auto check_one = [](const char *name, double x) {
    if (!(std::isfinite(x) && x > 0.0 && x < 100.0)) {
      throw py::value_error(std::string(name) + " must be in (0, 100)");
    }
  };
  check_one("time_pct", time_pct);
  check_one("location_pct", location_pct);
  check_one("situation_pct", situation_pct);
}

void validate_cr_percentages(double confidence_pct, double reliability_pct) {
  auto check_one = [](const char *name, double x) {
    if (!(std::isfinite(x) && x > 0.0 && x < 100.0)) {
      throw py::value_error(std::string(name) + " must be in (0, 100)");
    }
  };
  check_one("confidence_pct", confidence_pct);
  check_one("reliability_pct", reliability_pct);
}

void throw_if_bad_rc(int rc, long warnings, const char *ctx) {
  if (rc == SUCCESS || rc == SUCCESS_WITH_WARNINGS) {
    return;
  }
  throw ItmFailure{rc, warnings, ctx};
}

double itm_p2p_loss_db_impl(ProfileArray terrain_profile_m, double distance_km, double freq_mhz, double tx_height_m,
                            double rx_height_m, int polarization, int climate, double eps, double sgm, double ens0,
                            int mdvar, double confidence, double reliability) {
  validate_terminal_heights(tx_height_m, rx_height_m);
  validate_radio_common(freq_mhz, polarization, climate, eps, sgm, ens0, mdvar);
  validate_cr_percentages(confidence, reliability);

  std::vector<double> pfl = build_pfl(terrain_profile_m, distance_km);

  double A_db = 0.0;
  long warnings = 0;

  int rc = 0;
  {
    py::gil_scoped_release release;
    rc = ITM_P2P_CR(tx_height_m, rx_height_m, pfl.data(), climate, ens0, freq_mhz, polarization, eps, sgm, mdvar,
                    confidence, reliability, &A_db, &warnings);
  }

  throw_if_bad_rc(rc, warnings, "ITM_P2P_CR");
  return A_db;
}

double itm_p2p_tls_loss_db_impl(ProfileArray terrain_profile_m, double distance_km, double freq_mhz, double tx_height_m,
                                double rx_height_m, int polarization, int climate, double eps, double sgm, double ens0,
                                int mdvar, double time_pct, double location_pct, double situation_pct) {
  validate_terminal_heights(tx_height_m, rx_height_m);
  validate_radio_common(freq_mhz, polarization, climate, eps, sgm, ens0, mdvar);
  validate_tls_percentages(time_pct, location_pct, situation_pct);

  std::vector<double> pfl = build_pfl(terrain_profile_m, distance_km);

  double A_db = 0.0;
  long warnings = 0;

  int rc = 0;
  {
    py::gil_scoped_release release;
    rc = ITM_P2P_TLS(tx_height_m, rx_height_m, pfl.data(), climate, ens0, freq_mhz, polarization, eps, sgm, mdvar,
                     time_pct, location_pct, situation_pct, &A_db, &warnings);
  }

  throw_if_bad_rc(rc, warnings, "ITM_P2P_TLS");
  return A_db;
}

double itm_area_loss_db_impl(double distance_km, double delta_h_m, int tx_siting_criteria, int rx_siting_criteria,
                             double freq_mhz, double tx_height_m, double rx_height_m, int polarization, int climate,
                             double eps, double sgm, double ens0, int mdvar, double confidence, double reliability) {
  validate_terminal_heights(tx_height_m, rx_height_m);
  validate_radio_common(freq_mhz, polarization, climate, eps, sgm, ens0, mdvar);
  validate_cr_percentages(confidence, reliability);

  if (!(std::isfinite(distance_km) && distance_km > 0.0)) {
    throw py::value_error("distance_km must be finite and > 0");
  }
  if (!(std::isfinite(delta_h_m) && delta_h_m >= 0.0)) {
    throw py::value_error("delta_h_m must be finite and >= 0");
  }
  if (tx_siting_criteria < 0 || tx_siting_criteria > 2) {
    throw py::value_error("tx_siting_criteria must be 0..2");
  }
  if (rx_siting_criteria < 0 || rx_siting_criteria > 2) {
    throw py::value_error("rx_siting_criteria must be 0..2");
  }

  double A_db = 0.0;
  long warnings = 0;

  int rc = 0;
  {
    py::gil_scoped_release release;
    rc = ITM_AREA_CR(tx_height_m, rx_height_m, tx_siting_criteria, rx_siting_criteria, distance_km, delta_h_m, climate,
                     ens0, freq_mhz, polarization, eps, sgm, mdvar, confidence, reliability, &A_db, &warnings);
  }

  throw_if_bad_rc(rc, warnings, "ITM_AREA_CR");
  return A_db;
}

double itm_area_tls_loss_db_impl(double distance_km, double delta_h_m, int tx_siting_criteria, int rx_siting_criteria,
                                 double freq_mhz, double tx_height_m, double rx_height_m, int polarization, int climate,
                                 double eps, double sgm, double ens0, int mdvar, double time_pct, double location_pct,
                                 double situation_pct) {
  validate_terminal_heights(tx_height_m, rx_height_m);
  validate_radio_common(freq_mhz, polarization, climate, eps, sgm, ens0, mdvar);
  validate_tls_percentages(time_pct, location_pct, situation_pct);

  if (!(std::isfinite(distance_km) && distance_km > 0.0)) {
    throw py::value_error("distance_km must be finite and > 0");
  }
  if (!(std::isfinite(delta_h_m) && delta_h_m >= 0.0)) {
    throw py::value_error("delta_h_m must be finite and >= 0");
  }
  if (tx_siting_criteria < 0 || tx_siting_criteria > 2) {
    throw py::value_error("tx_siting_criteria must be 0..2");
  }
  if (rx_siting_criteria < 0 || rx_siting_criteria > 2) {
    throw py::value_error("rx_siting_criteria must be 0..2");
  }

  double A_db = 0.0;
  long warnings = 0;

  int rc = 0;
  {
    py::gil_scoped_release release;
    rc = ITM_AREA_TLS(tx_height_m, rx_height_m, tx_siting_criteria, rx_siting_criteria, distance_km, delta_h_m, climate,
                      ens0, freq_mhz, polarization, eps, sgm, mdvar, time_pct, location_pct, situation_pct, &A_db,
                      &warnings);
  }

  throw_if_bad_rc(rc, warnings, "ITM_AREA_TLS");
  return A_db;
}

topohat::PathResult itm_p2p_ex_impl(ProfileArray terrain_profile_m, double distance_km, double freq_mhz,
                                    double tx_height_m, double rx_height_m, int polarization, int climate, double eps,
                                    double sgm, double ens0, int mdvar, double confidence, double reliability) {
  validate_terminal_heights(tx_height_m, rx_height_m);
  validate_radio_common(freq_mhz, polarization, climate, eps, sgm, ens0, mdvar);
  validate_cr_percentages(confidence, reliability);

  validate_profile(terrain_profile_m, distance_km);
  const py::ssize_t N = terrain_profile_m.shape(0);
  const double *src = terrain_profile_m.data();

  const topohat::RadioParams rp{freq_mhz, polarization, climate, eps, sgm, ens0, mdvar, confidence, reliability};
  std::vector<double> scratch;
  topohat::PathResult res;
  {
    // terrain_profile_m (and so src) stays referenced for the whole call; the core re-checks the samples itself.
    py::gil_scoped_release release;
    res = topohat::p2p_cr_path(src, static_cast<std::ptrdiff_t>(N), distance_km, tx_height_m, rx_height_m, rp, scratch);
  }
  if (res.error != 0) {
    throw ItmFailure{res.error, static_cast<long>(res.warnings), "ITM_P2P_CR_Ex"};
  }
  return res;
}

using HeightArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

// A height argument: 0-D is one value for every path (checked here), 1-D of length n is one per path.
struct HeightArg {
  HeightArray arr;
  bool per_path = false;
  double scalar = 0.0;
};

// Text, bytes, None, other objects, complex numbers, dates, time spans and void records are not numbers, even where numpy could convert them.
void reject_non_numeric(const py::object &obj, const char *name) {
  py::array raw = py::array::ensure(obj);
  if (raw) {
    const char k = raw.dtype().kind();
    if (k == 'U' || k == 'S' || k == 'O' || k == 'c' || k == 'm' || k == 'M' || k == 'V') {
      throw py::type_error(std::string(name) + " must be a number or an array of numbers");
    }
  }
}

// lo and range_text are the lower bound and its message text: ITM terminals start at 0.5 m, P.1812's at 1 m.
HeightArg parse_height(const py::object &obj, py::ssize_t n, const char *name, const char *per = "path",
                       double lo = 0.5, const char *range_text = "[0.5, 3000] meters") {
  reject_non_numeric(obj, name);
  HeightArray a = HeightArray::ensure(obj);
  if (!a) throw py::type_error(std::string(name) + " must be a number or an array of numbers");
  HeightArg h;
  if (a.ndim() == 0) {
    h.scalar = *a.data();
    if (!(std::isfinite(h.scalar) && h.scalar >= lo && h.scalar <= 3000.0)) {
      throw py::value_error(std::string(name) + " must be in " + range_text);
    }
  } else if (a.ndim() == 1 && a.shape(0) == n) {
    h.per_path = true;
  } else {
    throw py::value_error(std::string(name) + " must be a single number or a 1-D array with one value per " + per);
  }
  h.arr = a;
  return h;
}

// A NaN fails the range test, so it gets the same message.
void require_in_range(double v, double lo, double hi, const char *name, const char *text) {
  if (!(v >= lo && v <= hi)) throw py::value_error(std::string(name) + " must be in " + text);
}

void require_coastal_distance(double v, const char *name) {
  if (!(std::isfinite(v) && v >= 0.0)) throw py::value_error(std::string(name) + " must be finite and >= 0");
}

// The P.1812 scalar ranges shared by p1812_bt_loss and p1812_sweep. Terminal heights are checked by the callers.
void require_p1812_scalars(double freq_ghz, double p_pct, double pl_pct, double sigma_l_db, double dn, double n0,
                           double phi_path_deg, double dct_km, double dcr_km) {
  require_in_range(freq_ghz, 0.03, 6.0, "freq_ghz", "[0.03, 6]");
  require_in_range(p_pct, 1.0, 50.0, "p_pct", "[1, 50]");
  require_in_range(pl_pct, 1.0, 99.0, "pl_pct", "[1, 99]");
  require_in_range(sigma_l_db, 0.0, 30.0, "sigma_l_db", "[0, 30]");
  require_in_range(dn, 0.0, 156.9, "dn", "[0, 156.9]");
  require_in_range(n0, 200.0, 450.0, "n0", "[200, 450]");
  require_in_range(phi_path_deg, -90.0, 90.0, "phi_path_deg", "[-90, 90]");
  require_coastal_distance(dct_km, "dct_km");
  require_coastal_distance(dcr_km, "dcr_km");
}

// One P.1812-8 profile: scalar ranges, numeric 1-D arrays of one length (>= 3), distances from 0 and increasing,
// clutter heights in [0, 100], zones 1/3/4.
topohat::P1812Out p1812_bt_loss_impl(const py::object &d_obj, const py::object &h_obj, const py::object &r_obj,
                                     const py::object &zone_obj, double freq_ghz, double p_pct, double tx_height_m,
                                     double rx_height_m, int polarization, double dn, double n0, double phi_path_deg,
                                     double pl_pct, double sigma_l_db, double dct_km, double dcr_km) {
  require_p1812_scalars(freq_ghz, p_pct, pl_pct, sigma_l_db, dn, n0, phi_path_deg, dct_km, dcr_km);
  require_in_range(tx_height_m, 1.0, 3000.0, "tx_height_m", "[1, 3000] meters");
  require_in_range(rx_height_m, 1.0, 3000.0, "rx_height_m", "[1, 3000] meters");
  auto as_array = [](const py::object &obj, const char *name) {
    reject_non_numeric(obj, name);
    ProfileArray a = ProfileArray::ensure(obj);
    if (!a) throw py::type_error(std::string(name) + " must be an array of numbers");
    if (a.ndim() != 1) throw py::value_error(std::string(name) + " must be 1-D");
    return a;
  };
  const ProfileArray d = as_array(d_obj, "d_km");
  const ProfileArray h = as_array(h_obj, "h_m");
  const py::ssize_t n = d.shape(0);
  if (h.shape(0) != n) throw py::value_error("d_km and h_m must have the same length");
  if (n < 3) throw py::value_error("d_km must have at least 3 points");
  ProfileArray r;
  if (!r_obj.is_none()) {
    r = as_array(r_obj, "r_m");
    if (r.shape(0) != n) throw py::value_error("r_m must have the same length as d_km");
  }
  ProfileArray z;
  if (!zone_obj.is_none()) {
    z = as_array(zone_obj, "zone");
    if (z.shape(0) != n) throw py::value_error("zone must have the same length as d_km");
  }
  if (polarization != 0 && polarization != 1) {
    throw py::value_error("polarization must be 0 (horizontal) or 1 (vertical)");
  }
  for (py::ssize_t i = 0; i < n; ++i) {
    if (!std::isfinite(d.data()[i])) throw py::value_error("d_km contains non-finite values");
    if (!std::isfinite(h.data()[i])) throw py::value_error("h_m contains non-finite values");
    if (r.size() > 0 && !(r.data()[i] >= 0.0 && r.data()[i] <= 100.0)) {
      throw py::value_error("r_m values must be in [0, 100]");
    }
  }
  if (d.data()[0] != 0.0) throw py::value_error("d_km must start at 0 and increase");
  for (py::ssize_t i = 1; i < n; ++i) {
    if (!(d.data()[i] > d.data()[i - 1])) throw py::value_error("d_km must start at 0 and increase");
  }
  std::vector<std::uint8_t> zone_buf;
  if (z.size() > 0) {
    zone_buf.resize(static_cast<std::size_t>(n));
    for (py::ssize_t i = 0; i < n; ++i) {
      const double v = z.data()[i];
      if (!(v == 1.0 || v == 3.0 || v == 4.0)) throw py::value_error("zone values must be 1, 3 or 4");
      zone_buf[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(v);
    }
  }

  const topohat::P1812Params prm{freq_ghz, p_pct, dn, n0, phi_path_deg, dct_km, dcr_km, pl_pct, sigma_l_db, polarization};
  topohat::P1812Scratch scratch;
  topohat::P1812Out res;
  {
    // The arrays stay referenced for the whole call.
    py::gil_scoped_release release;
    res = topohat::p1812_path(d.data(), h.data(), r.size() > 0 ? r.data() : nullptr,
                              zone_buf.empty() ? nullptr : zone_buf.data(), static_cast<std::ptrdiff_t>(n), tx_height_m,
                              rx_height_m, prm, scratch);
  }
  if (res.error != 0) throw ItmFailure{res.error, 0, "p1812_path"};
  return res;
}

py::object itm_p2p_batch_impl(ProfileArray profiles, const py::object &offsets_obj, const py::object &distances_obj,
                              const py::object &tx_obj, const py::object &rx_obj, double freq_mhz, int polarization,
                              int climate, double eps, double sgm, double ens0, int mdvar, double confidence,
                              double reliability, int threads) {
  if (profiles.ndim() != 1) throw py::value_error("profiles must be 1-D");

  py::array off = py::array::ensure(offsets_obj);
  if (!off) throw py::value_error("offsets must be an array of integers");
  const char kind = off.dtype().kind();
  if (kind != 'i' && kind != 'u') throw py::value_error("offsets must have an integer dtype");
  if (off.ndim() != 1) throw py::value_error("offsets must be 1-D");
  if (off.shape(0) < 1) throw py::value_error("offsets must have at least one value");
  py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> offsets =
      py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>::ensure(off);
  if (!offsets) throw py::value_error("offsets must be an array of integers");

  const py::ssize_t count = offsets.shape(0);
  const py::ssize_t n = count - 1;
  const std::int64_t *op = offsets.data();
  const py::ssize_t total = profiles.shape(0);
  if (op[0] < 0) throw py::value_error("offsets must not be negative");
  for (py::ssize_t i = 1; i < count; ++i) {
    if (op[i] < op[i - 1]) throw py::value_error("offsets must not decrease");
  }
  if (op[count - 1] > static_cast<std::int64_t>(total)) throw py::value_error("offsets run past the end of profiles");

  reject_non_numeric(distances_obj, "distances_km");
  ProfileArray distances_km = ProfileArray::ensure(distances_obj);
  if (!distances_km) throw py::type_error("distances_km must be an array of numbers");
  if (distances_km.ndim() != 1 || distances_km.shape(0) != n) {
    throw py::value_error("distances_km must be 1-D with one value per path");
  }
  HeightArg tx = parse_height(tx_obj, n, "tx_height_m");
  HeightArg rx = parse_height(rx_obj, n, "rx_height_m");
  validate_radio_common(freq_mhz, polarization, climate, eps, sgm, ens0, mdvar);
  validate_cr_percentages(confidence, reliability);
  if (threads < 0) throw py::value_error("threads must be >= 0");
  const int nthreads = topohat::resolve_threads(threads);

  py::array_t<double> loss_db(n);
  py::array_t<std::uint32_t> warnings(n);
  py::array_t<std::uint8_t> mode(n);
  py::array_t<std::int32_t> errors(n);

  topohat::BatchInput in{};
  in.profiles = total > 0 ? profiles.data() : nullptr;
  in.offsets = op;
  in.n = static_cast<std::int64_t>(n);
  in.distances_km = n > 0 ? distances_km.data() : nullptr;
  in.tx_heights = tx.per_path ? tx.arr.data() : nullptr;
  in.tx_height_scalar = tx.scalar;
  in.rx_heights = rx.per_path ? rx.arr.data() : nullptr;
  in.rx_height_scalar = rx.scalar;
  const topohat::BatchOutput out{n > 0 ? loss_db.mutable_data() : nullptr, n > 0 ? warnings.mutable_data() : nullptr,
                                 n > 0 ? mode.mutable_data() : nullptr, n > 0 ? errors.mutable_data() : nullptr};
  const topohat::RadioParams rp{freq_mhz, polarization, climate, eps, sgm, ens0, mdvar, confidence, reliability};
  {
    // Every input array stays referenced (by the arguments and locals above) until after the release ends.
    py::gil_scoped_release release;
    topohat::p2p_cr_batch(in, rp, nthreads, out);
  }
  py::object cls = py::module_::import("itm_pybind._types").attr("BatchResult");
  return cls(loss_db, warnings, mode, errors);
}

constexpr std::int64_t kMaxSweepPaths = 50000000;
constexpr double kMaxSweepSamples = 10000000.0;

using FloatGrid = py::array_t<float, py::array::c_style | py::array::forcecast>;

// A 1-D array of finite numbers, for the sweep's coordinates.
ProfileArray parse_coords(const py::object &obj, const char *name) {
  reject_non_numeric(obj, name);
  ProfileArray a = ProfileArray::ensure(obj);
  if (!a) throw py::type_error(std::string(name) + " must be an array of numbers");
  if (a.ndim() != 1) throw py::value_error(std::string(name) + " must be 1-D");
  const double *p = a.data();
  for (py::ssize_t i = 0; i < a.shape(0); ++i) {
    if (!std::isfinite(p[i])) throw py::value_error(std::string(name) + " must hold only finite numbers");
  }
  return a;
}

void require_finite(double v, const char *name) {
  if (!std::isfinite(v)) throw py::value_error(std::string(name) + " must be finite");
}

// The grid, coordinates, step and pairing of a sweep, checked. Shared by itm_sweep and p1812_sweep, which check
// these first and in this order.
struct SweepGeometry {
  FloatGrid elevation;
  ProfileArray tx_x, tx_y, rx_x, rx_y;
  std::int64_t rows = 0, cols = 0, n_tx = 0, n_rx = 0, n = 0;
  bool pairs = false;
};

SweepGeometry parse_sweep_geometry(const py::object &elevation_obj, double origin_x, double origin_y, double pixel_dx,
                                   double pixel_dy, const py::object &tx_x_obj, const py::object &tx_y_obj,
                                   const py::object &rx_x_obj, const py::object &rx_y_obj, double step_m,
                                   const std::string &pairing) {
  SweepGeometry g;
  reject_non_numeric(elevation_obj, "elevation");
  g.elevation = FloatGrid::ensure(elevation_obj);
  if (!g.elevation) throw py::type_error("elevation must be a 2-D array of numbers");
  if (g.elevation.ndim() != 2) throw py::value_error("elevation must be 2-D");
  g.rows = g.elevation.shape(0);
  g.cols = g.elevation.shape(1);
  if (g.rows < 2 || g.cols < 2) throw py::value_error("elevation must be at least 2 x 2");
  {
    const float *e = g.elevation.data();
    const std::int64_t total = g.rows * g.cols;
    for (std::int64_t i = 0; i < total; ++i) {
      if (std::isinf(e[i])) {
        throw py::value_error(
            "elevation holds an infinite value (or one too large for float32); use NaN for missing terrain");
      }
    }
  }
  require_finite(origin_x, "origin_x");
  require_finite(origin_y, "origin_y");
  if (!(std::isfinite(pixel_dx) && pixel_dx > 0.0)) throw py::value_error("pixel_dx must be finite and > 0");
  if (!(std::isfinite(pixel_dy) && pixel_dy != 0.0)) throw py::value_error("pixel_dy must be finite and not 0");

  g.tx_x = parse_coords(tx_x_obj, "tx_x");
  g.tx_y = parse_coords(tx_y_obj, "tx_y");
  g.rx_x = parse_coords(rx_x_obj, "rx_x");
  g.rx_y = parse_coords(rx_y_obj, "rx_y");
  if (g.tx_x.shape(0) != g.tx_y.shape(0)) throw py::value_error("tx_x and tx_y must have the same length");
  if (g.rx_x.shape(0) != g.rx_y.shape(0)) throw py::value_error("rx_x and rx_y must have the same length");
  g.n_tx = g.tx_x.shape(0);
  g.n_rx = g.rx_x.shape(0);

  if (!(std::isfinite(step_m) && step_m > 0.0)) throw py::value_error("step_m must be finite and > 0");
  const double diagonal = std::hypot(static_cast<double>(g.cols - 1) * pixel_dx,
                                     static_cast<double>(g.rows - 1) * std::fabs(pixel_dy));
  if (diagonal / step_m > kMaxSweepSamples) {
    throw py::value_error("step_m is too small: the array's diagonal would need more than 10000000 samples per path");
  }

  if (pairing == "pairs") {
    g.pairs = true;
  } else if (pairing != "all") {
    throw py::value_error("pairing must be \"all\" or \"pairs\"");
  }
  if (g.pairs && g.n_tx != g.n_rx) {
    throw py::value_error("pairing=\"pairs\" needs as many transmitters as receivers");
  }
  if (!g.pairs && g.n_rx > 0 && g.n_tx > kMaxSweepPaths / g.n_rx) {
    std::ostringstream oss;
    oss << "too many paths: " << g.n_tx << " x " << g.n_rx << " = " << std::fixed << std::setprecision(0)
        << static_cast<double>(g.n_tx) * static_cast<double>(g.n_rx)
        << " is more than the limit of 50000000 per call";
    throw py::value_error(oss.str());
  }
  if (g.pairs && g.n_tx > kMaxSweepPaths) {
    throw py::value_error("too many paths: " + std::to_string(g.n_tx) + " is more than the limit of 50000000 per call");
  }
  g.n = g.pairs ? g.n_tx : g.n_tx * g.n_rx;
  return g;
}

// Fills the geometry part of a sweep input. The arrays in g and in the height arguments must outlive the sweep.
topohat::SweepInput make_sweep_input(const SweepGeometry &g, double origin_x, double origin_y, double pixel_dx,
                                     double pixel_dy, double step_m, const HeightArg &tx, const HeightArg &rx) {
  topohat::SweepInput in{};
  in.grid = topohat::Grid{g.elevation.data(), g.rows, g.cols, origin_x, origin_y, pixel_dx, pixel_dy};
  in.tx_x = g.n_tx > 0 ? g.tx_x.data() : nullptr;
  in.tx_y = g.n_tx > 0 ? g.tx_y.data() : nullptr;
  in.n_tx = g.n_tx;
  in.rx_x = g.n_rx > 0 ? g.rx_x.data() : nullptr;
  in.rx_y = g.n_rx > 0 ? g.rx_y.data() : nullptr;
  in.n_rx = g.n_rx;
  in.pairs = g.pairs;
  in.step_m = step_m;
  in.tx_heights = tx.per_path ? tx.arr.data() : nullptr;
  in.tx_height_scalar = tx.scalar;
  in.rx_heights = rx.per_path ? rx.arr.data() : nullptr;
  in.rx_height_scalar = rx.scalar;
  return in;
}

// The four result arrays of a sweep: shape (n_tx, n_rx) for "all", (n,) for "pairs".
struct SweepResultArrays {
  py::array_t<double> loss_db;
  py::array_t<std::uint32_t> warnings;
  py::array_t<std::uint8_t> mode;
  py::array_t<std::int32_t> errors;

  explicit SweepResultArrays(const SweepGeometry &g) {
    std::vector<py::ssize_t> shape;
    if (g.pairs) {
      shape = {static_cast<py::ssize_t>(g.n)};
    } else {
      shape = {static_cast<py::ssize_t>(g.n_tx), static_cast<py::ssize_t>(g.n_rx)};
    }
    loss_db = py::array_t<double>(shape);
    warnings = py::array_t<std::uint32_t>(shape);
    mode = py::array_t<std::uint8_t>(shape);
    errors = py::array_t<std::int32_t>(shape);
  }
  topohat::BatchOutput output(std::int64_t n) {
    return topohat::BatchOutput{n > 0 ? loss_db.mutable_data() : nullptr, n > 0 ? warnings.mutable_data() : nullptr,
                                n > 0 ? mode.mutable_data() : nullptr, n > 0 ? errors.mutable_data() : nullptr};
  }
  py::object to_batch_result() {
    py::object cls = py::module_::import("itm_pybind._types").attr("BatchResult");
    return cls(loss_db, warnings, mode, errors);
  }
};

py::object itm_sweep_impl(const py::object &elevation_obj, double origin_x, double origin_y, double pixel_dx,
                          double pixel_dy, const py::object &tx_x_obj, const py::object &tx_y_obj,
                          const py::object &rx_x_obj, const py::object &rx_y_obj, double step_m,
                          const py::object &tx_obj, const py::object &rx_obj, double freq_mhz, int polarization,
                          int climate, double eps, double sgm, double ens0, int mdvar, double confidence,
                          double reliability, const std::string &pairing, int threads) {
  const SweepGeometry g = parse_sweep_geometry(elevation_obj, origin_x, origin_y, pixel_dx, pixel_dy, tx_x_obj, tx_y_obj,
                                               rx_x_obj, rx_y_obj, step_m, pairing);
  HeightArg tx = parse_height(tx_obj, static_cast<py::ssize_t>(g.n_tx), "tx_height_m", g.pairs ? "path" : "transmitter");
  HeightArg rx = parse_height(rx_obj, static_cast<py::ssize_t>(g.n_rx), "rx_height_m", g.pairs ? "path" : "receiver");
  validate_radio_common(freq_mhz, polarization, climate, eps, sgm, ens0, mdvar);
  validate_cr_percentages(confidence, reliability);
  if (threads < 0) throw py::value_error("threads must be >= 0");
  const int nthreads = topohat::resolve_threads(threads);

  SweepResultArrays res(g);
  const topohat::SweepInput in = make_sweep_input(g, origin_x, origin_y, pixel_dx, pixel_dy, step_m, tx, rx);
  const topohat::BatchOutput out = res.output(g.n);
  const topohat::RadioParams rp{freq_mhz, polarization, climate, eps, sgm, ens0, mdvar, confidence, reliability};
  {
    // elevation, the coordinate arrays and the height arrays stay referenced by the locals above until this ends.
    py::gil_scoped_release release;
    topohat::p2p_cr_sweep(in, rp, nthreads, out);
  }
  return res.to_batch_result();
}

// A clutter or zone argument: None, or a numeric array of the elevation's shape.
template <typename Array>
Array parse_grid_layer(const py::object &obj, const char *name, const SweepGeometry &g) {
  Array a;
  if (obj.is_none()) return a;
  reject_non_numeric(obj, name);
  a = Array::ensure(obj);
  if (!a) throw py::type_error(std::string(name) + " must be a 2-D array of numbers");
  if (a.ndim() != 2 || a.shape(0) != g.rows || a.shape(1) != g.cols) {
    throw py::value_error(std::string(name) + " must have the same shape as elevation");
  }
  return a;
}

using DoubleGrid = py::array_t<double, py::array::c_style | py::array::forcecast>;
using UInt8Grid = py::array_t<std::uint8_t, py::array::c_style>;

// True when the object is a numpy array whose dtype is exactly uint8.
bool is_uint8_array(const py::object &obj) {
  return !obj.is_none() && py::isinstance<py::array>(obj) &&
         py::array::ensure(obj).dtype().is(py::dtype::of<std::uint8_t>());
}

py::object p1812_sweep_impl(const py::object &elevation_obj, double origin_x, double origin_y, double pixel_dx,
                            double pixel_dy, const py::object &tx_x_obj, const py::object &tx_y_obj,
                            const py::object &rx_x_obj, const py::object &rx_y_obj, double step_m,
                            const py::object &tx_obj, const py::object &rx_obj, double freq_ghz, double p_pct,
                            int polarization, double dn, double n0, double phi_path_deg,
                            const py::object &clutter_obj, const py::object &zone_obj, double pl_pct, double sigma_l_db,
                            double dct_km, double dcr_km, const std::string &pairing, int threads) {
  const SweepGeometry g = parse_sweep_geometry(elevation_obj, origin_x, origin_y, pixel_dx, pixel_dy, tx_x_obj, tx_y_obj,
                                               rx_x_obj, rx_y_obj, step_m, pairing);
  HeightArg tx = parse_height(tx_obj, static_cast<py::ssize_t>(g.n_tx), "tx_height_m", g.pairs ? "path" : "transmitter",
                              1.0, "[1, 3000] meters");
  HeightArg rx = parse_height(rx_obj, static_cast<py::ssize_t>(g.n_rx), "rx_height_m", g.pairs ? "path" : "receiver",
                              1.0, "[1, 3000] meters");
  // Unlike elevation, an infinite clutter height is not refused here: the paths that sample it get 2006.
  const FloatGrid clutter = parse_grid_layer<FloatGrid>(clutter_obj, "clutter_height", g);
  // A uint8 zone array is normalised straight from its own data; any other dtype goes through a float64 copy.
  const bool zone_is_u8 = is_uint8_array(zone_obj);
  const UInt8Grid zone_u8 = zone_is_u8 ? parse_grid_layer<UInt8Grid>(zone_obj, "zone", g) : UInt8Grid();
  const DoubleGrid zone_in = zone_is_u8 ? DoubleGrid() : parse_grid_layer<DoubleGrid>(zone_obj, "zone", g);
  require_p1812_scalars(freq_ghz, p_pct, pl_pct, sigma_l_db, dn, n0, phi_path_deg, dct_km, dcr_km);
  if (polarization != 0 && polarization != 1) {
    throw py::value_error("polarization must be 0 (horizontal) or 1 (vertical)");
  }
  if (threads < 0) throw py::value_error("threads must be >= 0");
  const int nthreads = topohat::resolve_threads(threads);

  // The zone buffer the core reads: 1, 3 and 4 stay, NaN is "missing", everything else is "invalid".
  std::vector<std::uint8_t> zone;
  if (zone_is_u8) {
    zone.resize(static_cast<std::size_t>(zone_u8.size()));
    const std::uint8_t *zp = zone_u8.data();
    for (std::size_t i = 0; i < zone.size(); ++i) {
      const std::uint8_t v = zp[i];
      zone[i] = (v == 1 || v == 3 || v == 4) ? v : topohat::kZoneInvalid;
    }
  } else if (zone_in.size() > 0) {
    zone.resize(static_cast<std::size_t>(zone_in.size()));
    const double *zp = zone_in.data();
    for (std::size_t i = 0; i < zone.size(); ++i) {
      const double v = zp[i];
      if (v == 1.0 || v == 3.0 || v == 4.0) {
        zone[i] = static_cast<std::uint8_t>(v);
      } else if (std::isnan(v)) {
        zone[i] = topohat::kZoneMissing;
      } else {
        zone[i] = topohat::kZoneInvalid;
      }
    }
  }

  SweepResultArrays res(g);
  topohat::P1812SweepInput in{};
  in.geo = make_sweep_input(g, origin_x, origin_y, pixel_dx, pixel_dy, step_m, tx, rx);
  in.clutter = clutter.size() > 0 ? clutter.data() : nullptr;
  in.zone = zone.empty() ? nullptr : zone.data();
  const topohat::BatchOutput out = res.output(g.n);
  const topohat::P1812Params prm{freq_ghz, p_pct, dn, n0, phi_path_deg, dct_km, dcr_km, pl_pct, sigma_l_db, polarization};
  {
    // elevation, clutter, the zone buffer, the coordinate arrays and the height arrays stay alive until this ends.
    py::gil_scoped_release release;
    topohat::p1812_sweep(in, prm, nthreads, out);
  }
  return res.to_batch_result();
}

py::tuple warning_names_tuple(long long mask) {
  std::vector<std::string> names;
  for (int bit = 0; bit < 63; ++bit) {
    const long long v = 1LL << bit;
    if (!(mask & v)) continue;
    const topohat::CodeInfo *hit = nullptr;
    for (const topohat::CodeInfo &c : topohat::kWarnings) {
      if (c.code == v) hit = &c;
    }
    if (hit) {
      names.emplace_back(hit->name);
    } else {
      std::ostringstream oss;
      oss << "WARN__UNKNOWN_0x" << std::hex << v;
      names.emplace_back(oss.str());
    }
  }
  py::tuple t(names.size());
  for (std::size_t i = 0; i < names.size(); ++i) t[i] = py::str(names[i]);
  return t;
}

} // namespace

PYBIND11_MODULE(_native, m) {
  m.doc() = "NTIA ITM C++ bindings";

  // The exception class lives in Python; look it up each time so no handle is kept.
  py::register_local_exception_translator([](std::exception_ptr p) {
    try {
      if (p) std::rethrow_exception(p);
    } catch (const ItmFailure &f) {
      const topohat::CodeInfo *info = topohat::find_error(f.code);
      const std::string name = info ? info->name : "ERROR__UNKNOWN_" + std::to_string(f.code);
      const std::string meaning = info ? info->meaning : "Unrecognised error code";
      py::object cls = py::module_::import("itm_pybind._types").attr("ItmError");
      py::object exc = cls(f.code, name, meaning, f.context, static_cast<long long>(f.warnings));
      PyErr_SetObject(cls.ptr(), exc.ptr());
    }
  });

  for (const topohat::CodeInfo &c : topohat::kErrors) m.attr(c.name) = c.code;
  for (const topohat::CodeInfo &c : topohat::kWarnings) m.attr(c.name) = c.code;
  m.attr("MODE__NOT_SET") = topohat::kModeNotSet;
  m.attr("MODE__LINE_OF_SIGHT") = topohat::kModeLineOfSight;
  m.attr("MODE__DIFFRACTION") = topohat::kModeDiffraction;
  m.attr("MODE__TROPOSCATTER") = topohat::kModeTroposcatter;

  m.def("error_name", [](int code) -> std::string {
    if (code == 0) return "SUCCESS";
    const topohat::CodeInfo *info = topohat::find_error(code);
    if (!info) throw py::value_error("unknown error code " + std::to_string(code));
    return info->name;
  }, "Return the name of an error code, for example error_name(1021). Code 0 gives \"SUCCESS\".\n"
     "Raises ValueError for a code that is not known.", py::arg("code"));

  m.def("error_meaning", [](int code) -> std::string {
    if (code == 0) return "Successful execution";
    const topohat::CodeInfo *info = topohat::find_error(code);
    if (!info) throw py::value_error("unknown error code " + std::to_string(code));
    return info->meaning;
  }, "Return a one-line description of an error code, as a string. Code 0 gives a success message.\n"
     "Raises ValueError for a code that is not known.", py::arg("code"));

  m.def("warning_names", [](long long mask) { return warning_names_tuple(mask); },
        "Return a tuple with the name of each warning flag that is set in the bit mask.\n"
        "An empty mask gives an empty tuple.", py::arg("mask"));

  m.def("mode_name", [](int mode) -> std::string {
    const char *n = topohat::find_mode_name(mode);
    if (!n) throw py::value_error("unknown mode " + std::to_string(mode));
    return n;
  }, "Return the name of a propagation mode number (0 to 3), for example \"line_of_sight\".\n"
     "Raises ValueError for a number that is not a mode.", py::arg("mode"));

  m.def(
      "itm_p2p_loss_db",
      [](ProfileArray terrain_profile_m, double distance_km, double freq_mhz, double tx_height_m, double rx_height_m,
         int polarization, int climate, double eps, double sgm, double ens0, double confidence_pct, double reliability_pct,
         int mdvar) {
        return itm_p2p_loss_db_impl(terrain_profile_m, distance_km, freq_mhz, tx_height_m, rx_height_m,
                                    polarization, climate, eps, sgm, ens0, mdvar,
                                    confidence_pct, reliability_pct);
      },
      "Point-to-point basic transmission loss in dB for a terrain profile, using confidence and reliability.\n"
      "terrain_profile_m holds evenly spaced elevations in metres along a path of distance_km kilometres.\n"
      "Heights are in metres and freq_mhz is in MHz. Returns the loss as a float, in dB.\n"
      "Raises ValueError or TypeError for a bad argument and ItmError when NTIA reports an error.",
      py::kw_only(), py::arg("terrain_profile_m"), py::arg("distance_km"), py::arg("freq_mhz"), py::arg("tx_height_m"),
      py::arg("rx_height_m"), py::arg("polarization"), py::arg("climate"), py::arg("eps") = 15.0, py::arg("sgm") = 0.005,
      py::arg("ens0") = 301.0, py::arg("confidence_pct") = 50.0, py::arg("reliability_pct") = 50.0, py::arg("mdvar") = 12);

  m.def(
      "itm_p2p_tls_loss_db",
      [](ProfileArray terrain_profile_m, double distance_km, double freq_mhz, double tx_height_m, double rx_height_m,
         int polarization, int climate, double eps, double sgm, double ens0, int mdvar, double time_pct,
         double location_pct, double situation_pct) {
        return itm_p2p_tls_loss_db_impl(terrain_profile_m, distance_km, freq_mhz, tx_height_m, rx_height_m,
                                        polarization, climate, eps, sgm, ens0, mdvar, time_pct, location_pct,
                                        situation_pct);
      },
      "Point-to-point basic transmission loss in dB for a terrain profile, using time, location and situation\n"
      "percentages.\n"
      "terrain_profile_m holds evenly spaced elevations in metres along a path of distance_km kilometres.\n"
      "Heights are in metres and freq_mhz is in MHz. Returns the loss as a float, in dB.\n"
      "Raises ValueError or TypeError for a bad argument and ItmError when NTIA reports an error.",
      py::kw_only(), py::arg("terrain_profile_m"), py::arg("distance_km"), py::arg("freq_mhz"), py::arg("tx_height_m"),
      py::arg("rx_height_m"), py::arg("polarization"), py::arg("climate"), py::arg("eps") = 15.0, py::arg("sgm") = 0.005,
      py::arg("ens0") = 301.0, py::arg("mdvar") = 12, py::arg("time_pct"), py::arg("location_pct"),
      py::arg("situation_pct"));

  m.def(
      "itm_area_loss_db",
      [](double distance_km, double delta_h_m, int tx_siting_criteria, int rx_siting_criteria, double freq_mhz,
         double tx_height_m, double rx_height_m, int polarization, int climate, double eps, double sgm, double ens0,
         int mdvar, double confidence_pct, double reliability_pct) {
        return itm_area_loss_db_impl(distance_km, delta_h_m, tx_siting_criteria, rx_siting_criteria, freq_mhz,
                                     tx_height_m, rx_height_m, polarization, climate, eps, sgm, ens0, mdvar,
                                     confidence_pct, reliability_pct);
      },
      "Area-mode basic transmission loss in dB, using confidence and reliability.\n"
      "There is no profile: delta_h_m (metres) describes the terrain irregularity, and the siting criteria are\n"
      "0 to 2.\n"
      "Distance is in km, heights in metres, freq_mhz in MHz. Returns the loss as a float, in dB.\n"
      "Raises ValueError or TypeError for a bad argument and ItmError when NTIA reports an error.",
      py::kw_only(), py::arg("distance_km"), py::arg("delta_h_m"), py::arg("tx_siting_criteria"),
      py::arg("rx_siting_criteria"), py::arg("freq_mhz"), py::arg("tx_height_m"), py::arg("rx_height_m"),
      py::arg("polarization"), py::arg("climate"), py::arg("eps") = 15.0, py::arg("sgm") = 0.005, py::arg("ens0") = 301.0,
      py::arg("mdvar") = 12, py::arg("confidence_pct") = 50.0, py::arg("reliability_pct") = 50.0);

  m.def(
      "itm_area_tls_loss_db",
      [](double distance_km, double delta_h_m, int tx_siting_criteria, int rx_siting_criteria, double freq_mhz,
         double tx_height_m, double rx_height_m, int polarization, int climate, double eps, double sgm, double ens0,
         int mdvar, double time_pct, double location_pct, double situation_pct) {
        return itm_area_tls_loss_db_impl(distance_km, delta_h_m, tx_siting_criteria, rx_siting_criteria, freq_mhz,
                                         tx_height_m, rx_height_m, polarization, climate, eps, sgm, ens0, mdvar,
                                         time_pct, location_pct, situation_pct);
      },
      "Area-mode basic transmission loss in dB, using time, location and situation percentages.\n"
      "There is no profile: delta_h_m (metres) describes the terrain irregularity, and the siting criteria are\n"
      "0 to 2.\n"
      "Distance is in km, heights in metres, freq_mhz in MHz. Returns the loss as a float, in dB.\n"
      "Raises ValueError or TypeError for a bad argument and ItmError when NTIA reports an error.",
      py::kw_only(), py::arg("distance_km"), py::arg("delta_h_m"), py::arg("tx_siting_criteria"),
      py::arg("rx_siting_criteria"), py::arg("freq_mhz"), py::arg("tx_height_m"), py::arg("rx_height_m"),
      py::arg("polarization"), py::arg("climate"), py::arg("eps") = 15.0, py::arg("sgm") = 0.005, py::arg("ens0") = 301.0,
      py::arg("mdvar") = 12, py::arg("time_pct"), py::arg("location_pct"), py::arg("situation_pct"));

  py::class_<topohat::PathResult>(m, "P2PResult",
                                 "Result of itm_p2p_ex. Read-only attributes: loss_db, warnings, warning_names, mode,\n"
                                 "d_hzn_tx_m, d_hzn_rx_m, theta_hzn_tx, theta_hzn_rx, delta_h_m and\n"
                                 "free_space_loss_db. Instances can be pickled.")
      .def_property_readonly("loss_db", [](const topohat::PathResult &r) { return r.loss_db; })
      .def_property_readonly("warnings", [](const topohat::PathResult &r) { return static_cast<unsigned int>(r.warnings); })
      .def_property_readonly("warning_names",
                             [](const topohat::PathResult &r) { return warning_names_tuple(r.warnings); })
      .def_property_readonly("mode", [](const topohat::PathResult &r) { return static_cast<int>(r.mode); })
      .def_property_readonly("d_hzn_tx_m", [](const topohat::PathResult &r) { return r.d_hzn_tx_m; })
      .def_property_readonly("d_hzn_rx_m", [](const topohat::PathResult &r) { return r.d_hzn_rx_m; })
      .def_property_readonly("theta_hzn_tx", [](const topohat::PathResult &r) { return r.theta_hzn_tx; })
      .def_property_readonly("theta_hzn_rx", [](const topohat::PathResult &r) { return r.theta_hzn_rx; })
      .def_property_readonly("delta_h_m", [](const topohat::PathResult &r) { return r.delta_h_m; })
      .def_property_readonly("free_space_loss_db", [](const topohat::PathResult &r) { return r.free_space_loss_db; })
      .def(py::pickle(
          [](const topohat::PathResult &r) {
            return py::make_tuple(r.loss_db, r.warnings, static_cast<unsigned int>(r.mode), r.error, r.d_hzn_tx_m,
                                  r.d_hzn_rx_m, r.theta_hzn_tx, r.theta_hzn_rx, r.delta_h_m, r.free_space_loss_db);
          },
          [](py::tuple t) {
            if (t.size() != 10) throw py::value_error("P2PResult state must be a tuple of 10 items");
            topohat::PathResult r;
            try {
              r.loss_db = t[0].cast<double>();
              r.warnings = t[1].cast<std::uint32_t>();
              const unsigned int mode = t[2].cast<unsigned int>();
              if (mode > 3u) throw py::value_error("P2PResult state has a mode outside 0 to 3");
              r.mode = static_cast<std::uint8_t>(mode);
              r.error = t[3].cast<std::int32_t>();
              r.d_hzn_tx_m = t[4].cast<double>();
              r.d_hzn_rx_m = t[5].cast<double>();
              r.theta_hzn_tx = t[6].cast<double>();
              r.theta_hzn_rx = t[7].cast<double>();
              r.delta_h_m = t[8].cast<double>();
              r.free_space_loss_db = t[9].cast<double>();
            } catch (const py::cast_error &) {
              throw py::type_error("P2PResult state has an item of the wrong type or out of range");
            }
            return r;
          }))
      .def("__repr__", [](const topohat::PathResult &r) {
        const char *mode = topohat::find_mode_name(r.mode);
        std::ostringstream oss;
        oss << "P2PResult(loss_db=" << std::fixed << std::setprecision(3) << r.loss_db << ", warning_names=(";
        py::tuple names = warning_names_tuple(r.warnings);
        for (std::size_t i = 0; i < names.size(); ++i) {
          if (i) oss << ", ";
          oss << py::str(names[i]).cast<std::string>();
        }
        if (names.size() == 1) oss << ",";
        oss << "), mode=" << (mode ? mode : "unknown") << ")";
        return oss.str();
      });

  m.def(
      "itm_p2p_ex",
      [](ProfileArray terrain_profile_m, double distance_km, double freq_mhz, double tx_height_m, double rx_height_m,
         int polarization, int climate, double eps, double sgm, double ens0, double confidence_pct, double reliability_pct,
         int mdvar) {
        return itm_p2p_ex_impl(terrain_profile_m, distance_km, freq_mhz, tx_height_m, rx_height_m, polarization, climate,
                               eps, sgm, ens0, mdvar, confidence_pct, reliability_pct);
      },
      "Point-to-point loss like itm_p2p_loss_db, with more detail.\n"
      "Returns a P2PResult with the loss in dB, the warning flags, the propagation mode, the horizon distances\n"
      "(m) and angles (radians), the terrain irregularity (m) and the free-space loss (dB).\n"
      "Raises ValueError or TypeError for a bad argument and ItmError when NTIA reports an error.\n"
      "A reported success with a loss that is not finite also raises ItmError, with code 2004.",
      py::kw_only(), py::arg("terrain_profile_m"), py::arg("distance_km"), py::arg("freq_mhz"), py::arg("tx_height_m"),
      py::arg("rx_height_m"), py::arg("polarization"), py::arg("climate"), py::arg("eps") = 15.0, py::arg("sgm") = 0.005,
      py::arg("ens0") = 301.0, py::arg("confidence_pct") = 50.0, py::arg("reliability_pct") = 50.0, py::arg("mdvar") = 12);

  m.def(
      "itm_p2p_batch",
      [](ProfileArray profiles, py::object offsets, py::object distances_km, py::object tx_height_m,
         py::object rx_height_m, double freq_mhz, int polarization, int climate, double eps, double sgm, double ens0,
         int mdvar, double confidence_pct, double reliability_pct, int threads) {
        return itm_p2p_batch_impl(profiles, offsets, distances_km, tx_height_m, rx_height_m, freq_mhz, polarization,
                                  climate, eps, sgm, ens0, mdvar, confidence_pct, reliability_pct, threads);
      },
      "Predict many point-to-point paths in one call, on several threads, with the GIL released.\n"
      "profiles is one 1-D array of elevations (m) with the paths packed end to end; path i is\n"
      "profiles[offsets[i]:offsets[i + 1]], so n paths need n + 1 integer offsets. distances_km has one length\n"
      "(km) per path.\n"
      "Returns BatchResult(loss_db, warnings, mode, errors), one value per path. A bad path does not raise:\n"
      "its loss_db is NaN and its code is in errors (0 means good). Errors in the shared arguments raise\n"
      "ValueError or TypeError.",
      py::arg("profiles"), py::arg("offsets"), py::arg("distances_km"), py::kw_only(),
      py::arg("tx_height_m"), py::arg("rx_height_m"), py::arg("freq_mhz"), py::arg("polarization"), py::arg("climate"),
      py::arg("eps") = 15.0, py::arg("sgm") = 0.005, py::arg("ens0") = 301.0, py::arg("mdvar") = 12,
      py::arg("confidence_pct") = 50.0, py::arg("reliability_pct") = 50.0, py::arg("threads") = 0);

  m.def(
      "itm_sweep",
      [](py::object elevation, double origin_x, double origin_y, double pixel_dx, double pixel_dy, py::object tx_x,
         py::object tx_y, py::object rx_x, py::object rx_y, double step_m, py::object tx_height_m,
         py::object rx_height_m, double freq_mhz, int polarization, int climate, double eps, double sgm, double ens0,
         int mdvar, double confidence_pct, double reliability_pct, const std::string &pairing, int threads) {
        return itm_sweep_impl(elevation, origin_x, origin_y, pixel_dx, pixel_dy, tx_x, tx_y, rx_x, rx_y, step_m,
                              tx_height_m, rx_height_m, freq_mhz, polarization, climate, eps, sgm, ens0, mdvar,
                              confidence_pct, reliability_pct, pairing, threads);
      },
      "Predict every path between transmitters and receivers over an elevation array, on several threads.\n"
      "The terrain profile of each path is sampled inside the call, then the model runs on it, with the GIL released.\n"
      "elevation is a 2-D array of metres (rounded to float32; NaN means missing terrain, infinity is refused).\n"
      "Grid: elevation[row, col]; (origin_x, origin_y) is the centre of pixel [0, 0]; pixel_dx > 0 and pixel_dy != 0\n"
      "(negative when row 0 is north) are the pixel sizes in metres. Heights are bilinear between pixel centres.\n"
      "A point outside the rectangle of outer pixel centres has no terrain. A sample has no terrain when one of\n"
      "the four pixel centres around it is NaN, even one with zero weight.\n"
      "tx_x, tx_y, rx_x, rx_y are 1-D coordinates in metres in the same plane. A path is sampled every step_m\n"
      "metres (nearest whole number of steps, at least one, halves round to even), end points included.\n"
      "pairing=\"all\" predicts every transmitter to every receiver: results have shape (n_tx, n_rx), path\n"
      "t * n_rx + r. pairing=\"pairs\" predicts transmitter i to receiver i: shape (n,). At most 50000000 paths.\n"
      "tx_height_m and rx_height_m are one number, or one value per transmitter or receiver (per path for \"pairs\").\n"
      "Returns BatchResult(loss_db, warnings, mode, errors). A bad path does not raise: its loss_db is NaN and its\n"
      "code is in errors (0 means good). The codes are NTIA's, plus 2000 (no terrain along the path), 2001 (path\n"
      "under 1 m) and 2004. Errors in the shared arguments raise ValueError or TypeError.",
      py::arg("elevation"), py::arg("origin_x"), py::arg("origin_y"), py::arg("pixel_dx"), py::arg("pixel_dy"),
      py::arg("tx_x"), py::arg("tx_y"), py::arg("rx_x"), py::arg("rx_y"), py::kw_only(), py::arg("step_m"),
      py::arg("tx_height_m"), py::arg("rx_height_m"), py::arg("freq_mhz"), py::arg("polarization"),
      py::arg("climate"), py::arg("eps") = 15.0, py::arg("sgm") = 0.005, py::arg("ens0") = 301.0,
      py::arg("mdvar") = 12, py::arg("confidence_pct") = 50.0, py::arg("reliability_pct") = 50.0,
      py::arg("pairing") = "all", py::arg("threads") = 0);

  py::class_<topohat::P1812Out>(m, "P1812Result",
                               "Result of p1812_bt_loss. Read-only attributes, all in dB unless noted: lb_db (basic transmission loss),\n"
                               "lbfs_db (free-space loss), ld50_db (delta-Bullington diffraction loss, median), lbulla_db (Bullington\n"
                               "loss of the actual profile), lbulls_db (Bullington loss of the smooth profile), ldsph_db (spherical-earth\n"
                               "diffraction loss), lba_db (ducting and layer-reflection loss), lbs_db (troposcatter loss), path_type\n"
                               "(1 line of sight, 2 transhorizon) and theta_mrad (path angular distance, mrad). Instances can be pickled.")
      .def_property_readonly("lb_db", [](const topohat::P1812Out &r) { return r.lb; })
      .def_property_readonly("lbfs_db", [](const topohat::P1812Out &r) { return r.lbfs; })
      .def_property_readonly("ld50_db", [](const topohat::P1812Out &r) { return r.ld50; })
      .def_property_readonly("lbulla_db", [](const topohat::P1812Out &r) { return r.lbulla; })
      .def_property_readonly("lbulls_db", [](const topohat::P1812Out &r) { return r.lbulls; })
      .def_property_readonly("ldsph_db", [](const topohat::P1812Out &r) { return r.ldsph; })
      .def_property_readonly("lba_db", [](const topohat::P1812Out &r) { return r.lba; })
      .def_property_readonly("lbs_db", [](const topohat::P1812Out &r) { return r.lbs; })
      .def_property_readonly("path_type", [](const topohat::P1812Out &r) { return static_cast<int>(r.path_type); })
      .def_property_readonly("theta_mrad", [](const topohat::P1812Out &r) { return r.theta_mrad; })
      .def(py::pickle(
          [](const topohat::P1812Out &r) {
            return py::make_tuple(r.lb, r.lbfs, r.ld50, r.lbulla, r.lbulls, r.ldsph, r.lba, r.lbs,
                                  static_cast<unsigned int>(r.path_type), r.theta_mrad);
          },
          [](py::tuple t) {
            if (t.size() != 10) throw py::value_error("P1812Result state must be a tuple of 10 items");
            topohat::P1812Out r{};
            try {
              r.lb = t[0].cast<double>();
              r.lbfs = t[1].cast<double>();
              r.ld50 = t[2].cast<double>();
              r.lbulla = t[3].cast<double>();
              r.lbulls = t[4].cast<double>();
              r.ldsph = t[5].cast<double>();
              r.lba = t[6].cast<double>();
              r.lbs = t[7].cast<double>();
              const unsigned int pt = t[8].cast<unsigned int>();
              if (pt != 1u && pt != 2u) throw py::value_error("P1812Result state has a path_type that is not 1 or 2");
              r.path_type = static_cast<std::uint8_t>(pt);
              r.theta_mrad = t[9].cast<double>();
            } catch (const py::cast_error &) {
              throw py::type_error("P1812Result state has an item of the wrong type or out of range");
            }
            r.error = 0;
            return r;
          }))
      .def("__repr__", [](const topohat::P1812Out &r) {
        std::ostringstream oss;
        oss << "P1812Result(lb_db=" << std::fixed << std::setprecision(3) << r.lb << ", path_type=" << static_cast<int>(r.path_type)
            << ", theta_mrad=" << r.theta_mrad << ")";
        return oss.str();
      });

  m.def(
      "p1812_bt_loss",
      [](py::object d_km, py::object h_m, py::object r_m, py::object zone, double freq_ghz, double p_pct,
         double tx_height_m, double rx_height_m, int polarization, double dn, double n0, double phi_path_deg,
         double pl_pct, double sigma_l_db, double dct_km, double dcr_km) {
        return p1812_bt_loss_impl(d_km, h_m, r_m, zone, freq_ghz, p_pct, tx_height_m, rx_height_m, polarization, dn,
                                  n0, phi_path_deg, pl_pct, sigma_l_db, dct_km, dcr_km);
      },
      "Basic transmission loss Lb of one path by ITU-R P.1812-8 (Section 4), in dB, not exceeded for p_pct percent\n"
      "of the time and pl_pct percent of the locations. For terrestrial point-to-area paths, 30 MHz to 6 GHz.\n"
      "d_km (km from the transmitter; starts at 0 and strictly increases) and h_m (terrain height above sea level,\n"
      "m) are 1-D arrays of one length, 3 points or more. r_m (representative clutter height, m, each in [0, 100];\n"
      "see Table 2 of the Recommendation) and zone (1 sea, 3 coastal land, 4 inland) have the same length; None\n"
      "means no clutter and all inland. freq_ghz is in GHz, p_pct in [1, 50]. tx_height_m and rx_height_m are\n"
      "antenna heights above ground, m, in [1, 3000]. polarization is 0 (horizontal) or 1 (vertical).\n"
      "dn is the average radio-refractivity lapse rate through the lowest 1 km (N-units/km, 0 to 156.9), n0 the\n"
      "sea-level surface refractivity (N-units, 200 to 450) and phi_path_deg the latitude of the path centre\n"
      "(degrees). The caller reads them at the path centre from the digital maps that come with the\n"
      "Recommendation; the maps are not shipped here. sigma_l_db is the location standard deviation in dB, in [0, 30], set by the caller (including any\n"
      "height factor); no location term is added when sigma_l_db is 0, when pl_pct is 50, or when the receiver is\n"
      "over sea. pl_pct is in [1, 99]. dct_km and dcr_km are the distances over land from the transmitter and from\n"
      "the receiver to the coast along the path, in km (default 500; a terminal over sea counts as 0).\n"
      "Returns a P1812Result. Raises ValueError or TypeError for a bad argument and ItmError (code 2004) when the\n"
      "loss is not a finite number. Not included: building entry loss and the alternative method of Attachment 3.\n"
      "The surface-height method needs no extra argument: pass surface height minus terrain height as r_m.",
      py::kw_only(), py::arg("d_km"), py::arg("h_m"), py::arg("r_m") = py::none(), py::arg("zone") = py::none(),
      py::arg("freq_ghz"), py::arg("p_pct"), py::arg("tx_height_m"), py::arg("rx_height_m"), py::arg("polarization"),
      py::arg("dn"), py::arg("n0"), py::arg("phi_path_deg"), py::arg("pl_pct") = 50.0, py::arg("sigma_l_db") = 0.0,
      py::arg("dct_km") = 500.0, py::arg("dcr_km") = 500.0);

  m.def(
      "p1812_sweep",
      [](py::object elevation, double origin_x, double origin_y, double pixel_dx, double pixel_dy, py::object tx_x,
         py::object tx_y, py::object rx_x, py::object rx_y, double step_m, py::object tx_height_m,
         py::object rx_height_m, double freq_ghz, double p_pct, int polarization, double dn, double n0,
         double phi_path_deg, py::object clutter_height, py::object zone, double pl_pct, double sigma_l_db,
         double dct_km, double dcr_km, const std::string &pairing, int threads) {
        return p1812_sweep_impl(elevation, origin_x, origin_y, pixel_dx, pixel_dy, tx_x, tx_y, rx_x, rx_y, step_m,
                                tx_height_m, rx_height_m, freq_ghz, p_pct, polarization, dn, n0, phi_path_deg,
                                clutter_height, zone, pl_pct, sigma_l_db, dct_km, dcr_km, pairing, threads);
      },
      "Basic transmission loss Lb (ITU-R P.1812-8, Section 4) of every path between transmitters and receivers over\n"
      "an elevation array, on several threads, with the GIL released.\n"
      "The grid, coordinates, step_m, pairing, path limit and threads work as in itm_sweep, with one difference:\n"
      "a path always has at least 2 steps (3 samples). Elevation is bilinear between pixel centres.\n"
      "clutter_height (representative clutter height, m, rounded to float32) and zone must have the shape of\n"
      "elevation; None means no clutter and all inland. Zone holds 1 (sea), 3 (coastal land) or 4 (inland); NaN\n"
      "means missing and any other value is invalid. Any numeric zone array is accepted; a uint8 array is read\n"
      "as it is, any other dtype is converted through a temporary float64 copy (8 bytes per pixel). Clutter height and zone are read from the pixel nearest to each\n"
      "sample (halves round away from zero); a clutter height must be in [0, 100] m.\n"
      "tx_height_m and rx_height_m (m above ground, in [1, 3000]) are one number, or one value per transmitter or\n"
      "receiver (per path for \"pairs\"). freq_ghz is in GHz, p_pct in [1, 50]; polarization is 0 (horizontal) or 1\n"
      "(vertical). dn (N-units/km), n0 (N-units) and phi_path_deg (degrees) are single values for the whole call,\n"
      "as in p1812_bt_loss, and so are pl_pct, sigma_l_db, dct_km and dcr_km.\n"
      "Returns BatchResult(loss_db, warnings, mode, errors): loss_db is Lb, mode is the path type (1 line of sight,\n"
      "2 transhorizon) and warnings is 0. A bad path does not raise: its loss_db is NaN and its code is in errors\n"
      "(0 means good): 2000 (no terrain, clutter height or zone along the path), 2001 (path under 1 m), 1000 and\n"
      "1001 (terminal height out of range), 2004 (loss not finite), 2005 ERROR__INVALID_ZONE (a zone value is not\n"
      "1, 3 or 4) and 2006 ERROR__INVALID_CLUTTER_HEIGHT (a clutter height is negative or above 100 m). Errors in\n"
      "the shared arguments raise ValueError or TypeError.",
      py::arg("elevation"), py::arg("origin_x"), py::arg("origin_y"), py::arg("pixel_dx"), py::arg("pixel_dy"),
      py::arg("tx_x"), py::arg("tx_y"), py::arg("rx_x"), py::arg("rx_y"), py::kw_only(), py::arg("step_m"),
      py::arg("tx_height_m"), py::arg("rx_height_m"), py::arg("freq_ghz"), py::arg("p_pct"), py::arg("polarization"),
      py::arg("dn"), py::arg("n0"), py::arg("phi_path_deg"), py::arg("clutter_height") = py::none(),
      py::arg("zone") = py::none(), py::arg("pl_pct") = 50.0, py::arg("sigma_l_db") = 0.0,
      py::arg("dct_km") = 500.0, py::arg("dcr_km") = 500.0, py::arg("pairing") = "all", py::arg("threads") = 0);
}
