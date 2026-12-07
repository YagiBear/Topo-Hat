// One-path ITU-R P.1812-8 basic transmission loss (Section 4 of the Annex). No Python dependency.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace topohat {

struct P1812Params {
  double f_ghz;    // frequency, GHz
  double p;        // time percentage, %
  double dn;       // radio-refractivity lapse rate, N-units/km
  double n0;       // sea-level surface refractivity, N-units
  double phi_deg;  // path-centre latitude, degrees
  double dct_km;   // distance from the transmitter to the coast, km
  double dcr_km;   // distance from the receiver to the coast, km
  double pl;       // location percentage, %
  double sigma_l;  // location variability standard deviation, dB
  int pol;         // 0 horizontal, 1 vertical
};

struct P1812Scratch {
  std::vector<double> g, buf;
};

struct P1812Out {
  double lb, lbfs, ld50, lbulla, lbulls, ldsph, lba, lbs, theta_mrad;
  std::uint8_t path_type;  // 1 line of sight, 2 transhorizon
  std::int32_t error;      // 0, or 2003 (fewer than 3 points) or 2004 (a non-finite loss)
};

// d_km (strictly increasing, starting at 0), h_m (ground height, m), r_m (clutter height, m, nullable: all zero)
// and zone (1 sea, 3 coastal land, 4 inland; nullable: all inland) have n >= 3 samples. htg and hrg are the
// antenna heights above ground, m. The caller has validated the arguments. On a non-finite loss: error is 2004
// and lb is NaN. With n < 3: error is 2003 and every value is NaN. Once the scratch vectors are sized, nothing is
// allocated. Throws nothing but std::bad_alloc. Does not touch Python.
P1812Out p1812_path(const double *d_km, const double *h_m, const double *r_m, const std::uint8_t *zone,
                    std::ptrdiff_t n, double htg, double hrg, const P1812Params &prm, P1812Scratch &scratch);

}  // namespace topohat
