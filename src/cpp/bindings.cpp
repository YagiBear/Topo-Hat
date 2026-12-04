#include <cmath>
#include <cstddef>
#include <limits>
#include <exception>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "Errors.h"
#include "codes.h"
#include "itm.h"

namespace py = pybind11;

// Thrown by the glue when NTIA returns an error code; turned into itm_pybind.ItmError.
struct ItmFailure {
  int code;
  long warnings;
  std::string context;
};

namespace {

std::once_flag g_numpy_once;
py::object g_numpy_asarray;

py::object numpy_asarray_float64(py::object obj) {
  std::call_once(g_numpy_once, []() {
    py::module_ np_mod = py::module_::import("numpy");
    g_numpy_asarray = np_mod.attr("asarray");
  });
  return g_numpy_asarray(obj, py::dtype("float64"));
}

std::vector<double> build_pfl(py::object terrain_profile_m, double distance_km) {
  if (!(std::isfinite(distance_km) && distance_km > 0.0)) {
    throw py::value_error("distance_km must be finite and > 0");
  }

  py::object arr_any = numpy_asarray_float64(std::move(terrain_profile_m));
  py::array_t<double> arr = arr_any.cast<py::array_t<double>>();

  py::buffer_info buf = arr.request();
  if (buf.ndim != 1) {
    throw py::value_error("terrain_profile_m must be 1-D");
  }

  const ssize_t N = buf.shape[0];
  if (N < 2) {
    throw py::value_error("terrain_profile_m must have length >= 2");
  }

  const ssize_t np = N - 1;
  const double dx = (distance_km * 1000.0) / static_cast<double>(np);

  // NTIA PFL layout: [0]=np, [1]=delta meters, [2 .. np+2] = np+1 elevation samples (size np+3).
  std::vector<double> pfl(static_cast<std::size_t>(np + 3));
  pfl[0] = static_cast<double>(np);
  pfl[1] = dx;

  const auto *base = static_cast<const char *>(buf.ptr);
  const ssize_t stride = buf.strides[0];
  for (ssize_t i = 0; i < N; ++i) {
    const auto *slot = reinterpret_cast<const double *>(base + i * stride);
    const double v = *slot;
    if (!std::isfinite(v)) {
      throw py::value_error("terrain_profile_m contains non-finite values");
    }
    pfl[static_cast<std::size_t>(2 + i)] = v;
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
  if (mdvar < 0) {
    throw py::value_error("mdvar must be non-negative");
  }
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

double itm_p2p_loss_db_impl(py::object terrain_profile_m, double distance_km, double freq_mhz, double tx_height_m,
                            double rx_height_m, int polarization, int climate, double eps, double sgm, double ens0,
                            int mdvar, double confidence, double reliability) {
  validate_terminal_heights(tx_height_m, rx_height_m);
  validate_radio_common(freq_mhz, polarization, climate, eps, sgm, ens0, mdvar);
  validate_cr_percentages(confidence, reliability);

  std::vector<double> pfl = build_pfl(std::move(terrain_profile_m), distance_km);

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

double itm_p2p_tls_loss_db_impl(py::object terrain_profile_m, double distance_km, double freq_mhz, double tx_height_m,
                                double rx_height_m, int polarization, int climate, double eps, double sgm, double ens0,
                                int mdvar, double time_pct, double location_pct, double situation_pct) {
  validate_terminal_heights(tx_height_m, rx_height_m);
  validate_radio_common(freq_mhz, polarization, climate, eps, sgm, ens0, mdvar);
  validate_tls_percentages(time_pct, location_pct, situation_pct);

  std::vector<double> pfl = build_pfl(std::move(terrain_profile_m), distance_km);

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

} // namespace

PYBIND11_MODULE(_native, m) {
  m.doc() = "NTIA ITM C++ bindings";

  // The exception class lives in Python; look it up each time so no handle is kept.
  py::register_exception_translator([](std::exception_ptr p) {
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
  }, py::arg("code"));

  m.def("error_meaning", [](int code) -> std::string {
    if (code == 0) return "Successful execution";
    const topohat::CodeInfo *info = topohat::find_error(code);
    if (!info) throw py::value_error("unknown error code " + std::to_string(code));
    return info->meaning;
  }, py::arg("code"));

  m.def("warning_names", [](long long mask) {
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
  }, py::arg("mask"));

  m.def("mode_name", [](int mode) -> std::string {
    const char *n = topohat::find_mode_name(mode);
    if (!n) throw py::value_error("unknown mode " + std::to_string(mode));
    return n;
  }, py::arg("mode"));

  m.def(
      "itm_p2p_loss_db",
      [](py::object terrain_profile_m, double distance_km, double freq_mhz, double tx_height_m, double rx_height_m,
         int polarization, int climate, double eps, double sgm, double ens0, int confidence_pct, int reliability_pct,
         int mdvar) {
        return itm_p2p_loss_db_impl(std::move(terrain_profile_m), distance_km, freq_mhz, tx_height_m, rx_height_m,
                                    polarization, climate, eps, sgm, ens0, mdvar,
                                    static_cast<double>(confidence_pct), static_cast<double>(reliability_pct));
      },
      py::kw_only(), py::arg("terrain_profile_m"), py::arg("distance_km"), py::arg("freq_mhz"), py::arg("tx_height_m"),
      py::arg("rx_height_m"), py::arg("polarization"), py::arg("climate"), py::arg("eps") = 15.0, py::arg("sgm") = 0.005,
      py::arg("ens0") = 301.0, py::arg("confidence_pct") = 50, py::arg("reliability_pct") = 50, py::arg("mdvar") = 12);

  m.def(
      "itm_p2p_tls_loss_db",
      [](py::object terrain_profile_m, double distance_km, double freq_mhz, double tx_height_m, double rx_height_m,
         int polarization, int climate, double eps, double sgm, double ens0, int mdvar, double time_pct,
         double location_pct, double situation_pct) {
        return itm_p2p_tls_loss_db_impl(std::move(terrain_profile_m), distance_km, freq_mhz, tx_height_m, rx_height_m,
                                        polarization, climate, eps, sgm, ens0, mdvar, time_pct, location_pct,
                                        situation_pct);
      },
      py::kw_only(), py::arg("terrain_profile_m"), py::arg("distance_km"), py::arg("freq_mhz"), py::arg("tx_height_m"),
      py::arg("rx_height_m"), py::arg("polarization"), py::arg("climate"), py::arg("eps") = 15.0, py::arg("sgm") = 0.005,
      py::arg("ens0") = 301.0, py::arg("mdvar") = 12, py::arg("time_pct"), py::arg("location_pct"),
      py::arg("situation_pct"));

  m.def(
      "itm_area_loss_db",
      [](double distance_km, double delta_h_m, int tx_siting_criteria, int rx_siting_criteria, double freq_mhz,
         double tx_height_m, double rx_height_m, int polarization, int climate, double eps, double sgm, double ens0,
         int mdvar, int confidence_pct, int reliability_pct) {
        return itm_area_loss_db_impl(distance_km, delta_h_m, tx_siting_criteria, rx_siting_criteria, freq_mhz,
                                     tx_height_m, rx_height_m, polarization, climate, eps, sgm, ens0, mdvar,
                                     static_cast<double>(confidence_pct), static_cast<double>(reliability_pct));
      },
      py::kw_only(), py::arg("distance_km"), py::arg("delta_h_m"), py::arg("tx_siting_criteria"),
      py::arg("rx_siting_criteria"), py::arg("freq_mhz"), py::arg("tx_height_m"), py::arg("rx_height_m"),
      py::arg("polarization"), py::arg("climate"), py::arg("eps") = 15.0, py::arg("sgm") = 0.005, py::arg("ens0") = 301.0,
      py::arg("mdvar") = 12, py::arg("confidence_pct") = 50, py::arg("reliability_pct") = 50);

  m.def(
      "itm_area_tls_loss_db",
      [](double distance_km, double delta_h_m, int tx_siting_criteria, int rx_siting_criteria, double freq_mhz,
         double tx_height_m, double rx_height_m, int polarization, int climate, double eps, double sgm, double ens0,
         int mdvar, double time_pct, double location_pct, double situation_pct) {
        return itm_area_tls_loss_db_impl(distance_km, delta_h_m, tx_siting_criteria, rx_siting_criteria, freq_mhz,
                                         tx_height_m, rx_height_m, polarization, climate, eps, sgm, ens0, mdvar,
                                         time_pct, location_pct, situation_pct);
      },
      py::kw_only(), py::arg("distance_km"), py::arg("delta_h_m"), py::arg("tx_siting_criteria"),
      py::arg("rx_siting_criteria"), py::arg("freq_mhz"), py::arg("tx_height_m"), py::arg("rx_height_m"),
      py::arg("polarization"), py::arg("climate"), py::arg("eps") = 15.0, py::arg("sgm") = 0.005, py::arg("ens0") = 301.0,
      py::arg("mdvar") = 12, py::arg("time_pct"), py::arg("location_pct"), py::arg("situation_pct"));
}
