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

HeightArg parse_height(const py::object &obj, py::ssize_t n, const char *name) {
  reject_non_numeric(obj, name);
  HeightArray a = HeightArray::ensure(obj);
  if (!a) throw py::type_error(std::string(name) + " must be a number or an array of numbers");
  HeightArg h;
  if (a.ndim() == 0) {
    h.scalar = *a.data();
    if (!(std::isfinite(h.scalar) && h.scalar >= 0.5 && h.scalar <= 3000.0)) {
      throw py::value_error(std::string(name) + " must be in [0.5, 3000] meters");
    }
  } else if (a.ndim() == 1 && a.shape(0) == n) {
    h.per_path = true;
  } else {
    throw py::value_error(std::string(name) + " must be a single number or a 1-D array with one value per path");
  }
  h.arr = a;
  return h;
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
      "Raises ValueError for a bad argument and ItmError when NTIA reports an error.",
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
      "Point-to-point basic transmission loss in dB for a terrain profile, using time, location and situation percentages.\n"
      "terrain_profile_m holds evenly spaced elevations in metres along a path of distance_km kilometres.\n"
      "Heights are in metres and freq_mhz is in MHz. Returns the loss as a float, in dB.\n"
      "Raises ValueError for a bad argument and ItmError when NTIA reports an error.",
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
      "There is no profile: delta_h_m (metres) describes the terrain irregularity, and the siting criteria are 0 to 2.\n"
      "Distance is in km, heights in metres, freq_mhz in MHz. Returns the loss as a float, in dB.\n"
      "Raises ValueError for a bad argument and ItmError when NTIA reports an error.",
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
      "There is no profile: delta_h_m (metres) describes the terrain irregularity, and the siting criteria are 0 to 2.\n"
      "Distance is in km, heights in metres, freq_mhz in MHz. Returns the loss as a float, in dB.\n"
      "Raises ValueError for a bad argument and ItmError when NTIA reports an error.",
      py::kw_only(), py::arg("distance_km"), py::arg("delta_h_m"), py::arg("tx_siting_criteria"),
      py::arg("rx_siting_criteria"), py::arg("freq_mhz"), py::arg("tx_height_m"), py::arg("rx_height_m"),
      py::arg("polarization"), py::arg("climate"), py::arg("eps") = 15.0, py::arg("sgm") = 0.005, py::arg("ens0") = 301.0,
      py::arg("mdvar") = 12, py::arg("time_pct"), py::arg("location_pct"), py::arg("situation_pct"));

  py::class_<topohat::PathResult>(m, "P2PResult",
                                 "Result of itm_p2p_ex. Read-only attributes: loss_db, warnings, warning_names, mode,\n"
                                 "d_hzn_tx_m, d_hzn_rx_m, theta_hzn_tx, theta_hzn_rx, delta_h_m and free_space_loss_db.")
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
      "Returns a P2PResult with the loss in dB, the warning flags, the propagation mode, the horizon distances (m)\n"
      "and angles (radians), the terrain irregularity (m) and the free-space loss (dB).\n"
      "Raises ValueError for a bad argument and ItmError when NTIA reports an error.",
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
      "profiles[offsets[i]:offsets[i + 1]], so n paths need n + 1 integer offsets. distances_km has one length (km) per path.\n"
      "Returns BatchResult(loss_db, warnings, mode, errors), one value per path. A bad path does not raise:\n"
      "its loss_db is NaN and its code is in errors (0 means good). Errors in the shared arguments raise ValueError or TypeError.",
      py::arg("profiles"), py::arg("offsets"), py::arg("distances_km"), py::kw_only(),
      py::arg("tx_height_m"), py::arg("rx_height_m"), py::arg("freq_mhz"), py::arg("polarization"), py::arg("climate"),
      py::arg("eps") = 15.0, py::arg("sgm") = 0.005, py::arg("ens0") = 301.0, py::arg("mdvar") = 12,
      py::arg("confidence_pct") = 50.0, py::arg("reliability_pct") = 50.0, py::arg("threads") = 0);
}
