// ITU-R P.1812-8, Section 4 of the Annex. Equation numbers in the comments are those of the Recommendation.
#include "p1812.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "codes.h"

namespace topohat {

namespace {

constexpr double kCLambda = 0.2998;  // wavelength in metres is kCLambda / f for f in GHz
constexpr double kPi = 3.14159265358979323846;

// I(x), inverse complementary cumulative normal distribution (Attachment 2, eq. 94-95).
double inv_cum_norm(double x) {
  if (x == 0.5) return 0.0;  // the median of the distribution is exactly zero
  x = std::min(std::max(x, 1e-6), 0.999999);
  auto t = [](double y) { return std::sqrt(-2.0 * std::log(y)); };
  auto c = [&](double z) {
    const double tz = t(z);
    return ((0.010328 * tz + 0.802853) * tz + 2.515516698) /
           (((0.001308 * tz + 0.189269) * tz + 1.432788) * tz + 1.0);
  };
  return x <= 0.5 ? t(x) - c(x) : -(t(1 - x) - c(1 - x));
}

// Length of the sub-paths whose zone is selected (zone 1: sea; 3 and 4: land; 4: inland), longest or total.
// Each sub-path is extended by half a sample at either end (Table 1 of the zone definitions).
template <typename Select>
double length_of(const double *d, std::ptrdiff_t n, Select sel, bool longest) {
  double total = 0.0;
  std::ptrdiff_t i = 0;
  while (i < n) {
    if (!sel(i)) {
      ++i;
      continue;
    }
    const std::ptrdiff_t a = i;
    while (i < n && sel(i)) ++i;
    const std::ptrdiff_t b = i - 1;
    double delta = 0.0;
    if (d[b] < d[n - 1]) delta += (d[b + 1] - d[b]) / 2;
    if (d[a] > 0) delta += (d[a] - d[a - 1]) / 2;
    const double seg = d[b] - d[a] + delta;
    total = longest ? std::max(total, seg) : total + seg;
  }
  return total;
}

// Time percentage beta0 for which anomalous propagation is present (eq. 2-4).
double beta0(double phi, double dtm, double dlm) {
  const double tau = 1 - std::exp(-(4.12e-4 * std::pow(dlm, 2.41)));
  const double mu1 = std::min(
      std::pow(std::pow(10.0, -dtm / (16 - 6.6 * tau)) + std::pow(10.0, -5 * (0.496 + 0.354 * tau)), 0.2), 1.0);
  const double ap = std::fabs(phi);
  if (ap <= 70) {
    const double mu4 = std::pow(mu1, -0.935 + 0.0176 * ap);
    return std::pow(10.0, -0.015 * ap + 1.67) * mu1 * mu4;
  }
  return 4.17 * mu1 * std::pow(mu1, 0.3);
}

// Knife-edge diffraction loss function (eq. 12).
double jfun(double v) {
  return v <= -0.78 ? 0.0 : 6.9 + 20 * std::log10(std::sqrt((v - 0.1) * (v - 0.1) + 1) + v - 0.1);
}

// Bullington diffraction loss (eq. 13-21). g == nullptr means a profile of zeros.
double bull(const double *d, const double *g, std::ptrdiff_t n, double hts, double hrs, double ap, double f) {
  const double ce = 1.0 / ap;
  const double lam = kCLambda / f;
  const double dt = d[n - 1] - d[0];
  double stim = -std::numeric_limits<double>::infinity();
  for (std::ptrdiff_t i = 1; i < n - 1; ++i) {
    const double gi = g ? g[i] : 0.0;
    stim = std::max(stim, (gi + 500 * ce * d[i] * (dt - d[i]) - hts) / d[i]);
  }
  const double s_tr = (hrs - hts) / dt;
  double luc;
  if (stim < s_tr) {
    double nu = -std::numeric_limits<double>::infinity();
    for (std::ptrdiff_t i = 1; i < n - 1; ++i) {
      const double gi = g ? g[i] : 0.0;
      const double di = d[i];
      nu = std::max(nu, (gi + 500 * ce * di * (dt - di) - (hts * (dt - di) + hrs * di) / dt) *
                            std::sqrt(0.002 * dt / (lam * di * (dt - di))));
    }
    luc = jfun(nu);
  } else {
    double srim = -std::numeric_limits<double>::infinity();
    for (std::ptrdiff_t i = 1; i < n - 1; ++i) {
      const double gi = g ? g[i] : 0.0;
      srim = std::max(srim, (gi + 500 * ce * d[i] * (dt - d[i]) - hrs) / (dt - d[i]));
    }
    const double dbp = (hrs - hts + srim * dt) / (stim + srim);
    const double nub =
        (hts + stim * dbp - (hts * (dt - dbp) + hrs * dbp) / dt) * std::sqrt(0.002 * dt / (lam * dbp * (dt - dbp)));
    luc = jfun(nub);
  }
  return luc + (1 - std::exp(-luc / 6.0)) * (10 + 0.02 * dt);
}

// First-term spherical-Earth diffraction loss for one polarisation (eq. 29-36).
double se_ft(double epsr, double sigma, double d, double hte, double hre, double adft, double f, int pol) {
  const double kh = 0.036 * std::pow(adft * f, -1.0 / 3) *
                    std::pow((epsr - 1) * (epsr - 1) + (18 * sigma / f) * (18 * sigma / f), -0.25);
  const double k = pol == 0 ? kh : kh * std::pow(epsr * epsr + (18 * sigma / f) * (18 * sigma / f), 0.5);
  const double k2 = k * k;
  const double b = (1 + 1.6 * k2 + 0.67 * (k2 * k2)) / (1 + 4.5 * k2 + 1.53 * (k2 * k2));
  const double x = 21.88 * b * std::pow(f / (adft * adft), 1.0 / 3) * d;
  const double yt = 0.9575 * b * std::pow(f * f / adft, 1.0 / 3) * hte;
  const double yr = 0.9575 * b * std::pow(f * f / adft, 1.0 / 3) * hre;
  double fx;
  if (x >= 1.6) {
    fx = 11 + 10 * std::log10(x) - 17.6 * x;
  } else {
    fx = -20 * std::log10(x) - 5.6488 * std::pow(x, 1.425);
  }
  auto gain = [&](double y) {
    const double bb = b * y;
    double gv;
    if (bb > 2) {
      gv = 17.6 * std::pow(bb - 1.1, 0.5) - 5 * std::log10(bb - 1.1) - 8;
    } else {
      gv = 20 * std::log10(bb + 0.1 * (bb * bb * bb));
    }
    return std::max(gv, 2 + 20 * std::log10(k));
  };
  return -fx - gain(yt) - gain(yr);
}

// First-term loss for the sea fraction omega (eq. 26-28).
double se_ft_mixed(double d, double hte, double hre, double adft, double f, double omega, int pol) {
  return omega * se_ft(80, 5, d, hte, hre, adft, f, pol) + (1 - omega) * se_ft(22, 0.003, d, hte, hre, adft, f, pol);
}

// Spherical-Earth diffraction loss Ldsph for one polarisation (eq. 22-36).
double se(double d, double hte, double hre, double ap, double f, double omega, int pol) {
  const double lam = kCLambda / f;
  const double dlos = std::sqrt(2 * ap) * (std::sqrt(0.001 * hte) + std::sqrt(0.001 * hre));
  if (d >= dlos) return se_ft_mixed(d, hte, hre, ap, f, omega, pol);
  const double c = (hte - hre) / (hte + hre);
  const double m = 250 * d * d / (ap * (hte + hre));
  const double arg = std::min(std::max(1.5 * c * std::sqrt(3 * m / ((m + 1) * (m + 1) * (m + 1))), -1.0), 1.0);  // eq. 24c
  const double b = 2 * std::sqrt((m + 1) / (3 * m)) * std::cos(kPi / 3 + std::acos(arg) / 3);
  const double d1 = d / 2 * (1 + b);
  const double d2 = d - d1;
  const double hse = ((hte - 500 * d1 * d1 / ap) * d2 + (hre - 500 * d2 * d2 / ap) * d1) / d;
  const double hreq = 17.456 * std::sqrt(d1 * d2 * lam / d);
  if (hse > hreq) return 0.0;
  const double sq = std::sqrt(hte) + std::sqrt(hre);
  const double aem = 500 * ((d / sq) * (d / sq));
  const double ldft = std::max(se_ft_mixed(d, hte, hre, aem, f, omega, pol), 0.0);
  return (1 - hse / hreq) * ldft;
}

struct DeltaBull {
  double ld, lbulla, lbulls, ldsph;
};

// Delta-Bullington diffraction loss (eq. 37-39).
DeltaBull delta_bull(const double *d, const double *g, std::ptrdiff_t n, double hts, double hrs, double hstd,
                     double hsrd, double ap, double f, double omega, int pol) {
  DeltaBull r;
  r.lbulla = bull(d, g, n, hts, hrs, ap, f);
  const double h1 = hts - hstd;
  const double h2 = hrs - hsrd;
  r.lbulls = bull(d, nullptr, n, h1, h2, ap, f);
  r.ldsph = se(d[n - 1] - d[0], h1, h2, ap, f, omega, pol);
  r.ld = r.lbulla + std::max(r.ldsph - r.lbulls, 0.0);
  return r;
}

struct Smooth {
  double hstd, hsrd, hte, hre, hm, dlt, dlr, theta_t, theta_r, theta;
  bool transhorizon;
};

// Smooth-Earth surface, effective heights and path angles (eq. 73-91). Uses buf (n values) for the clearance.
Smooth smooth_earth(const double *d, const double *h, std::ptrdiff_t n, double htg, double hrg, double ae, double f,
                    double *hh) {
  Smooth s;
  const double dt = d[n - 1];
  const double hts = h[0] + htg;
  const double hrs = h[n - 1] + hrg;
  double v1 = 0.0, v2 = 0.0;
  for (std::ptrdiff_t i = 0; i + 1 < n; ++i) {
    const double dd = d[i + 1] - d[i];
    v1 += dd * (h[i + 1] + h[i]);  // eq. 83
    v2 += dd * (h[i + 1] * (2 * d[i + 1] + d[i]) + h[i] * (d[i + 1] + 2 * d[i]));  // eq. 84
  }
  double hst = (2 * v1 * dt - v2) / (dt * dt);  // eq. 85
  double hsr = (v2 - v1 * dt) / (dt * dt);  // eq. 86
  double hobs = -std::numeric_limits<double>::infinity();
  for (std::ptrdiff_t i = 0; i < n; ++i) {
    hh[i] = h[i] - (hts * (dt - d[i]) + hrs * d[i]) / dt;
    if (i > 0 && i < n - 1) hobs = std::max(hobs, hh[i]);  // eq. 87a
  }
  double hstp, hsrp;
  if (hobs <= 0) {
    hstp = hst;
    hsrp = hsr;
  } else {
    double aobt = -std::numeric_limits<double>::infinity();  // eq. 87b
    double aobr = -std::numeric_limits<double>::infinity();  // eq. 87c
    for (std::ptrdiff_t i = 1; i < n - 1; ++i) {
      aobt = std::max(aobt, hh[i] / d[i]);
      aobr = std::max(aobr, hh[i] / (dt - d[i]));
    }
    const double gt = aobt / (aobt + aobr);  // only here: both zero on perfectly flat ground
    const double gr = aobr / (aobt + aobr);
    hstp = hst - hobs * gt;  // eq. 88c
    hsrp = hsr - hobs * gr;  // eq. 88d
  }
  s.hstd = hstp >= h[0] ? h[0] : hstp;  // eq. 89a-89b
  s.hsrd = hsrp > h[n - 1] ? h[n - 1] : hsrp;  // eq. 89c-89d

  const double th_td = 1000 * std::atan((hrs - hts) / (1000 * dt) - dt / (2 * ae));
  const double th_rd = 1000 * std::atan((hts - hrs) / (1000 * dt) - dt / (2 * ae));
  double thmax = -std::numeric_limits<double>::infinity();
  std::ptrdiff_t lt = 1;
  for (std::ptrdiff_t i = 1; i < n - 1; ++i) {
    const double th = 1000 * std::atan((h[i] - hts) / (1000 * d[i]) - d[i] / (2 * ae));
    if (th > thmax) {  // first index of the maximum
      thmax = th;
      lt = i;
    }
  }
  s.transhorizon = thmax > th_td;
  s.theta_t = std::max(thmax, th_td);
  std::ptrdiff_t lr;
  if (s.transhorizon) {
    s.dlt = d[lt];
    double thr_max = -std::numeric_limits<double>::infinity();
    lr = 1;
    for (std::ptrdiff_t i = 1; i < n - 1; ++i) {
      const double thr = 1000 * std::atan((h[i] - hrs) / (1000 * (dt - d[i])) - (dt - d[i]) / (2 * ae));
      if (thr >= thr_max) {  // last index of the maximum
        thr_max = thr;
        lr = i;
      }
    }
    s.theta_r = thr_max;
    s.dlr = dt - d[lr];
  } else {
    s.theta_r = th_rd;
    const double lam = kCLambda / f;
    double numax = -std::numeric_limits<double>::infinity();
    lt = 1;
    for (std::ptrdiff_t i = 1; i < n - 1; ++i) {
      const double di = d[i];
      const double nu = (h[i] + 500 / ae * di * (dt - di) - (hts * (dt - di) + hrs * di) / dt) *
                        std::sqrt(0.002 * dt / (lam * di * (dt - di)));
      if (nu >= numax) {  // last index of the maximum
        numax = nu;
        lt = i;
      }
    }
    s.dlt = d[lt];
    s.dlr = dt - s.dlt;
    lr = lt;
  }
  s.theta = 1e3 * dt / ae + s.theta_t + s.theta_r;  // eq. 82

  hst = std::min(hst, h[0]);  // eq. 90a
  hsr = std::min(hsr, h[n - 1]);  // eq. 90b
  const double m = (hsr - hst) / dt;  // eq. 91
  s.hte = htg + h[0] - hst;
  s.hre = hrg + h[n - 1] - hsr;
  double hm = -std::numeric_limits<double>::infinity();
  for (std::ptrdiff_t i = lt; i <= lr; ++i) hm = std::max(hm, h[i] - (hst + m * d[i]));
  s.hm = hm;
  return s;
}

// Ducting and layer-reflection loss Lba (eq. 46-56a).
double anomalous(double dt, double dlt, double dlr, double dct, double dcr, double dlm, double hts, double hrs,
                 double hte, double hre, double hm, double tht, double thr, double f, double p, double omega,
                 double ae, double b0) {
  const double alf = f < 0.5 ? 45.375 - 137.0 * f + 92.5 * f * f : 0.0;
  const double t2 = tht - 0.1 * dlt;
  const double r2 = thr - 0.1 * dlr;
  const double f13 = std::pow(f, 1.0 / 3);
  const double ast = t2 > 0 ? 20 * std::log10(1 + 0.361 * t2 * std::sqrt(f * dlt)) + 0.264 * t2 * f13 : 0.0;
  const double asr = r2 > 0 ? 20 * std::log10(1 + 0.361 * r2 * std::sqrt(f * dlr)) + 0.264 * r2 * f13 : 0.0;
  const double act = (dct <= 5 && dct <= dlt && omega >= 0.75)
                         ? -3 * std::exp(-0.25 * dct * dct) * (1 + std::tanh(0.07 * (50 - hts)))
                         : 0.0;
  const double acr = (dcr <= 5 && dcr <= dlr && omega >= 0.75)
                         ? -3 * std::exp(-0.25 * dcr * dcr) * (1 + std::tanh(0.07 * (50 - hrs)))
                         : 0.0;
  const double gd = 5e-5 * ae * f13;
  const double th1 = 1e3 * dt / ae + std::min(tht, 0.1 * dlt) + std::min(thr, 0.1 * dlr);
  const double di = std::min(dt - dlt - dlr, 40.0);
  const double mu3 = hm > 10 ? std::exp(-4.6e-5 * (hm - 10) * (43 + 6 * di)) : 1.0;
  const double tau = 1 - std::exp(-(4.12e-4 * std::pow(dlm, 2.41)));
  const double alpha = std::max(-0.6 - 3.5e-9 * std::pow(dt, 3.1) * tau, -3.4);
  const double sq = std::sqrt(hte) + std::sqrt(hre);
  const double mu2 = std::min(std::pow(500 / ae * (dt * dt) / (sq * sq), alpha), 1.0);
  const double beta = b0 * mu2 * mu3;
  const double lb = std::log10(beta);
  const double gam = 1.076 / std::pow(2.0058 - lb, 1.012) *
                     std::exp(-(9.51 - 4.8 * lb + 0.198 * (lb * lb)) * 1e-6 * std::pow(dt, 1.13));
  const double ap_ = -12 + (1.2 + 3.7e-3 * dt) * std::log10(p / beta) + 12 * std::pow(p / beta, gam);
  const double af = 102.45 + 20 * std::log10(f) + 20 * std::log10(dlt + dlr) + alf + ast + asr + act + acr;
  return af + gd * th1 + ap_;
}

}  // namespace

P1812Out p1812_path(const double *d, const double *h, const double *r, const std::uint8_t *zone, std::ptrdiff_t n,
                    double htg, double hrg, const P1812Params &prm, P1812Scratch &scratch) {
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  P1812Out out{nan, nan, nan, nan, nan, nan, nan, nan, nan, 0, 0};
  if (n < 3) {
    out.error = kErrProfileTooShort;
    return out;
  }
  const std::size_t un = static_cast<std::size_t>(n);
  if (scratch.g.size() < un) scratch.g.resize(un);
  if (scratch.buf.size() < un) scratch.buf.resize(un);
  double *g = scratch.g.data();

  const double f = prm.f_ghz;
  const double p = prm.p;
  const int pol = prm.pol;
  const bool first_sea = zone != nullptr && zone[0] == 1;
  const bool last_sea = zone != nullptr && zone[n - 1] == 1;
  const double dct = first_sea ? 0.0 : prm.dct_km;
  const double dcr = last_sea ? 0.0 : prm.dcr_km;
  const double dt = d[n - 1] - d[0];
  const double hts = h[0] + htg;
  const double hrs = h[n - 1] + hrg;
  for (std::ptrdiff_t i = 0; i < n; ++i) g[i] = r ? h[i] + r[i] : h[i];  // clutter added; end points stay on the ground
  g[0] = h[0];
  g[n - 1] = h[n - 1];

  double dtm, dlm, omega;
  if (zone) {
    dtm = length_of(d, n, [&](std::ptrdiff_t i) { return zone[i] == 3 || zone[i] == 4; }, true);
    dlm = length_of(d, n, [&](std::ptrdiff_t i) { return zone[i] == 4; }, true);
    omega = length_of(d, n, [&](std::ptrdiff_t i) { return zone[i] == 1; }, false) / dt;
  } else {
    dtm = length_of(d, n, [](std::ptrdiff_t) { return true; }, true);
    dlm = dtm;
    omega = 0.0;
  }
  const double b0 = beta0(prm.phi_deg, dtm, dlm);
  const double ae = 6371 * 157 / (157 - prm.dn);  // eq. 6-7
  const double ab = 6371 * 3.0;  // eq. 7b
  const Smooth se_ = smooth_earth(d, h, n, htg, hrg, ae, f, scratch.buf.data());
  const double theta = se_.theta;
  const double fj = 1.0 - 0.5 * (1.0 + std::tanh(3.0 * 0.8 * (theta - 0.3) / 0.3));  // eq. 57
  const double fk = 1.0 - 0.5 * (1.0 + std::tanh(3.0 * 0.5 * (dt - 20) / 20));  // eq. 58
  const double lbfs = 92.4 + 20 * std::log10(f) + 10 * std::log10(dt * dt + ((hts - hrs) / 1000) * ((hts - hrs) / 1000));  // eq. 8
  const double k = 2.6 * (1 - std::exp(-0.1 * (se_.dlt + se_.dlr)));  // eq. 9
  const double lb0p = lbfs + k * std::log10(p / 50);  // eq. 10
  const double lb0b = lbfs + k * std::log10(b0 / 50);  // eq. 11
  const DeltaBull db50 = delta_bull(d, g, n, hts, hrs, se_.hstd, se_.hsrd, ae, f, omega, pol);
  const double ld50 = db50.ld;
  double ldp;
  if (p == 50) {
    ldp = ld50;  // the beta0-radius pass is not needed
  } else {
    const double ldb = delta_bull(d, g, n, hts, hrs, se_.hstd, se_.hsrd, ab, f, omega, pol).ld;
    const double fi40 = p > b0 ? inv_cum_norm(p / 100) / inv_cum_norm(b0 / 100) : 1.0;  // eq. 40
    ldp = ld50 + fi40 * (ldb - ld50);  // eq. 41
  }
  const double lbd50 = lbfs + ld50;  // eq. 42
  const double lbd = lb0p + ldp;  // eq. 43
  double lminb0p = lb0p + (1 - omega) * ldp;  // eq. 59
  if (p >= b0) {
    const double fi59 = inv_cum_norm(p / 100) / inv_cum_norm(b0 / 100);
    lminb0p = lbd50 + (lb0b + (1 - omega) * ldp - lbd50) * fi59;
  }
  const double lba = anomalous(dt, se_.dlt, se_.dlr, dct, dcr, dlm, hts, hrs, se_.hte, se_.hre, se_.hm, se_.theta_t,
                               se_.theta_r, f, p, omega, ae, b0);
  const double lminbap = 2.5 * std::log(std::exp(lba / 2.5) + std::exp(lb0p / 2.5));  // eq. 60
  const double lbda = lminbap <= lbd ? lminbap + (lbd - lminbap) * fk : lbd;  // eq. 61
  const double lbam = lbda + (lminb0p - lbda) * fj;  // eq. 62
  const double lf = 25 * std::log10(f) - 2.5 * (std::log10(f / 2) * std::log10(f / 2));  // eq. 45
  const double lbs = 190.1 + lf + 20 * std::log10(dt) + 0.573 * theta - 0.15 * prm.n0 -
                     10.125 * std::pow(std::log10(50 / p), 0.7);  // eq. 44
  const double lbc = -5 * std::log10(std::pow(10.0, -0.2 * lbs) + std::pow(10.0, -0.2 * lbam));  // eq. 63
  // eq. 67a-69: location variability, outdoors; none when the receiver is over sea
  const double lloc = last_sea ? 0.0 : -inv_cum_norm(prm.pl / 100) * prm.sigma_l;
  const double lb = std::max(lb0p, lbc + lloc);

  out.lb = lb;
  out.lbfs = lbfs;
  out.ld50 = ld50;
  out.lbulla = db50.lbulla;
  out.lbulls = db50.lbulls;
  out.ldsph = db50.ldsph;
  out.lba = lba;
  out.lbs = lbs;
  out.theta_mrad = theta;
  out.path_type = se_.transhorizon ? 2 : 1;
  if (!std::isfinite(lb)) {
    out.lb = nan;
    out.error = kErrNonFiniteResult;
  }
  return out;
}

}  // namespace topohat
