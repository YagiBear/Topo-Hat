"""Pure-Python reference for ITU-R P.1812-8 basic transmission loss (Section 4 of the Annex).

Written from the Recommendation. Equation numbers in the comments are those of
Recommendation ITU-R P.1812-8 (09/2025). The C++ implementation is tested against
this module, field by field.
"""

import math

import numpy as np

C_LAMBDA = 0.2998  # wavelength in metres is C_LAMBDA / f for f in GHz


def inv_cum_norm(x):
    """I(x), inverse complementary cumulative normal distribution (Attachment 2, eq. 94-95)."""
    if x == 0.5:
        return 0.0  # the median of the distribution is exactly zero
    x = min(max(x, 1e-6), 0.999999)

    def t(y):
        return math.sqrt(-2.0 * math.log(y))

    def c(z):
        tz = t(z)
        return ((0.010328 * tz + 0.802853) * tz + 2.515516698) / (
            ((0.001308 * tz + 0.189269) * tz + 1.432788) * tz + 1.0
        )

    return t(x) - c(x) if x <= 0.5 else -(t(1 - x) - c(1 - x))


def _intervals(mask):
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def _length_of(d, mask, longest):
    """Longest or total length of the sub-paths whose zone is selected by mask."""
    total = 0.0
    for a, b in _intervals(mask):
        delta = 0.0
        if d[b] < d[-1]:
            delta += (d[b + 1] - d[b]) / 2
        if d[a] > 0:
            delta += (d[a] - d[a - 1]) / 2
        seg = d[b] - d[a] + delta
        total = max(total, seg) if longest else total + seg
    return total


def beta0(phi, dtm, dlm):
    """Time percentage beta0 for which anomalous propagation is present (eq. 2-5)."""
    tau = 1 - math.exp(-(4.12e-4 * dlm**2.41))
    mu1 = min((10 ** (-dtm / (16 - 6.6 * tau)) + 10 ** (-5 * (0.496 + 0.354 * tau))) ** 0.2, 1.0)
    if abs(phi) <= 70:
        mu4 = mu1 ** (-0.935 + 0.0176 * abs(phi))
        return 10 ** (-0.015 * abs(phi) + 1.67) * mu1 * mu4
    return 4.17 * mu1 * mu1**0.3


def J(v):
    """Knife-edge diffraction loss function (eq. 12)."""
    return 0.0 if v <= -0.78 else 6.9 + 20 * math.log10(math.sqrt((v - 0.1) ** 2 + 1) + v - 0.1)


def bullington(d, g, hts, hrs, ap, f):
    """Bullington diffraction loss Lbull (eq. 13-21)."""
    ce = 1.0 / ap
    lam = C_LAMBDA / f
    dt = d[-1] - d[0]
    di, gi = d[1:-1], g[1:-1]
    stim = np.max((gi + 500 * ce * di * (dt - di) - hts) / di)
    s_tr = (hrs - hts) / dt
    if stim < s_tr:
        nu = np.max(
            (gi + 500 * ce * di * (dt - di) - (hts * (dt - di) + hrs * di) / dt)
            * np.sqrt(0.002 * dt / (lam * di * (dt - di)))
        )
        luc = J(nu)
    else:
        srim = np.max((gi + 500 * ce * di * (dt - di) - hrs) / (dt - di))
        dbp = (hrs - hts + srim * dt) / (stim + srim)
        nub = (hts + stim * dbp - (hts * (dt - dbp) + hrs * dbp) / dt) * math.sqrt(
            0.002 * dt / (lam * dbp * (dt - dbp))
        )
        luc = J(nub)
    return luc + (1 - math.exp(-luc / 6.0)) * (10 + 0.02 * dt)


def _first_term(epsr, sigma, d, hte, hre, adft, f):
    """First-term spherical-Earth diffraction loss, [horizontal, vertical] (eq. 29-36)."""
    out = []
    kh = 0.036 * (adft * f) ** (-1 / 3) * ((epsr - 1) ** 2 + (18 * sigma / f) ** 2) ** (-0.25)
    for k in (kh, kh * (epsr**2 + (18 * sigma / f) ** 2) ** 0.5):
        b = (1 + 1.6 * k**2 + 0.67 * k**4) / (1 + 4.5 * k**2 + 1.53 * k**4)
        x = 21.88 * b * (f / adft**2) ** (1 / 3) * d
        yt = 0.9575 * b * (f**2 / adft) ** (1 / 3) * hte
        yr = 0.9575 * b * (f**2 / adft) ** (1 / 3) * hre
        if x >= 1.6:
            fx = 11 + 10 * math.log10(x) - 17.6 * x
        else:
            fx = -20 * math.log10(x) - 5.6488 * x**1.425

        def gain(y):
            bb = b * y
            if bb > 2:
                gv = 17.6 * (bb - 1.1) ** 0.5 - 5 * math.log10(bb - 1.1) - 8
            else:
                gv = 20 * math.log10(bb + 0.1 * bb**3)
            return max(gv, 2 + 20 * math.log10(k))

        out.append(-fx - gain(yt) - gain(yr))
    return np.array(out)


def _first_term_mixed(d, hte, hre, adft, f, omega):
    """First-term loss for the sea fraction omega (eq. 28)."""
    return omega * _first_term(80, 5, d, hte, hre, adft, f) + (1 - omega) * _first_term(
        22, 0.003, d, hte, hre, adft, f
    )


def spherical_earth(d, hte, hre, ap, f, omega):
    """Spherical-Earth diffraction loss Ldsph, [horizontal, vertical] (eq. 22-36)."""
    lam = C_LAMBDA / f
    dlos = math.sqrt(2 * ap) * (math.sqrt(0.001 * hte) + math.sqrt(0.001 * hre))
    if d >= dlos:
        return _first_term_mixed(d, hte, hre, ap, f, omega)
    c = (hte - hre) / (hte + hre)
    m = 250 * d * d / (ap * (hte + hre))
    arg = float(np.clip(1.5 * c * math.sqrt(3 * m / (m + 1) ** 3), -1.0, 1.0))  # eq. 24c
    b = 2 * math.sqrt((m + 1) / (3 * m)) * math.cos(math.pi / 3 + math.acos(arg) / 3)
    d1 = d / 2 * (1 + b)
    d2 = d - d1
    hse = ((hte - 500 * d1 * d1 / ap) * d2 + (hre - 500 * d2 * d2 / ap) * d1) / d
    hreq = 17.456 * math.sqrt(d1 * d2 * lam / d)
    if hse > hreq:
        return np.zeros(2)
    aem = 500 * (d / (math.sqrt(hte) + math.sqrt(hre))) ** 2
    ldft = np.maximum(_first_term_mixed(d, hte, hre, aem, f, omega), 0.0)
    return (1 - hse / hreq) * ldft


def delta_bullington(d, g, hts, hrs, hstd, hsrd, ap, f, omega):
    """Delta-Bullington diffraction loss (eq. 37-39)."""
    lbulla = bullington(d, g, hts, hrs, ap, f)
    h1, h2 = hts - hstd, hrs - hsrd
    lbulls = bullington(d, np.zeros_like(g), h1, h2, ap, f)
    ldsph = spherical_earth(d[-1] - d[0], h1, h2, ap, f, omega)
    return lbulla + np.maximum(ldsph - lbulls, 0.0), lbulla, lbulls, ldsph


def smooth_earth(d, h, htg, hrg, ae, f):
    """Smooth-Earth surface, effective heights and path angles (eq. 73-91)."""
    dt = d[-1]
    hts = h[0] + htg
    hrs = h[-1] + hrg
    dd = d[1:] - d[:-1]
    v1 = np.sum(dd * (h[1:] + h[:-1]))  # eq. 83
    v2 = np.sum(dd * (h[1:] * (2 * d[1:] + d[:-1]) + h[:-1] * (d[1:] + 2 * d[:-1])))  # eq. 84
    hst = (2 * v1 * dt - v2) / dt**2  # eq. 85
    hsr = (v2 - v1 * dt) / dt**2  # eq. 86
    hh = h - (hts * (dt - d) + hrs * d) / dt
    hobs = np.max(hh[1:-1])  # eq. 87a
    if hobs <= 0:
        hstp, hsrp = hst, hsr
    else:
        aobt = np.max(hh[1:-1] / d[1:-1])  # eq. 87b
        aobr = np.max(hh[1:-1] / (dt - d[1:-1]))  # eq. 87c
        gt = aobt / (aobt + aobr)
        gr = aobr / (aobt + aobr)
        hstp = hst - hobs * gt  # eq. 88c
        hsrp = hsr - hobs * gr  # eq. 88d
    hstd = h[0] if hstp >= h[0] else hstp  # eq. 89a-89b
    hsrd = h[-1] if hsrp > h[-1] else hsrp  # eq. 89c-89d

    di = d[1:-1]
    hi = h[1:-1]
    th = 1000 * np.arctan((hi - hts) / (1000 * di) - di / (2 * ae))
    th_td = 1000 * math.atan((hrs - hts) / (1000 * dt) - dt / (2 * ae))
    th_rd = 1000 * math.atan((hts - hrs) / (1000 * dt) - dt / (2 * ae))
    thmax = np.max(th)
    transhorizon = bool(thmax > th_td)
    theta_t = max(thmax, th_td)
    if transhorizon:
        lt = int(np.where(th == thmax)[0][0]) + 1
        dlt = d[lt]
        thr = 1000 * np.arctan((hi - hrs) / (1000 * (dt - di)) - (dt - di) / (2 * ae))
        theta_r = np.max(thr)
        lr = int(np.where(thr == theta_r)[0][-1]) + 1
        dlr = dt - d[lr]
    else:
        theta_r = th_rd
        lam = C_LAMBDA / f
        nu = (hi + 500 / ae * di * (dt - di) - (hts * (dt - di) + hrs * di) / dt) * np.sqrt(
            0.002 * dt / (lam * di * (dt - di))
        )
        lt = int(np.where(nu == np.max(nu))[0][-1]) + 1
        dlt = d[lt]
        dlr = dt - dlt
        lr = lt
    theta = 1e3 * dt / ae + theta_t + theta_r  # eq. 82

    hst = min(hst, h[0])  # eq. 90a
    hsr = min(hsr, h[-1])  # eq. 90b
    m = (hsr - hst) / dt  # eq. 91
    hte = htg + h[0] - hst
    hre = hrg + h[-1] - hsr
    hm = np.max(h[lt : lr + 1] - (hst + m * d[lt : lr + 1]))
    return dict(
        hstd=hstd, hsrd=hsrd, hte=hte, hre=hre, hm=hm, dlt=dlt, dlr=dlr,
        theta_t=theta_t, theta_r=theta_r, theta=theta, transhorizon=transhorizon,
    )  # fmt: skip


def anomalous(dt, dlt, dlr, dct, dcr, dlm, hts, hrs, hte, hre, hm, tht, thr, f, p, omega, ae, b0):
    """Ducting and layer-reflection loss Lba (eq. 46-56a)."""
    alf = 45.375 - 137.0 * f + 92.5 * f * f if f < 0.5 else 0.0
    t2 = tht - 0.1 * dlt
    r2 = thr - 0.1 * dlr
    ast = 20 * math.log10(1 + 0.361 * t2 * math.sqrt(f * dlt)) + 0.264 * t2 * f ** (1 / 3) if t2 > 0 else 0.0
    asr = 20 * math.log10(1 + 0.361 * r2 * math.sqrt(f * dlr)) + 0.264 * r2 * f ** (1 / 3) if r2 > 0 else 0.0
    act = (
        -3 * math.exp(-0.25 * dct * dct) * (1 + math.tanh(0.07 * (50 - hts)))
        if (dct <= 5 and dct <= dlt and omega >= 0.75)
        else 0.0
    )
    acr = (
        -3 * math.exp(-0.25 * dcr * dcr) * (1 + math.tanh(0.07 * (50 - hrs)))
        if (dcr <= 5 and dcr <= dlr and omega >= 0.75)
        else 0.0
    )
    gd = 5e-5 * ae * f ** (1 / 3)
    th1 = 1e3 * dt / ae + min(tht, 0.1 * dlt) + min(thr, 0.1 * dlr)
    di = min(dt - dlt - dlr, 40)
    mu3 = math.exp(-4.6e-5 * (hm - 10) * (43 + 6 * di)) if hm > 10 else 1.0
    tau = 1 - math.exp(-(4.12e-4 * dlm**2.41))
    alpha = max(-0.6 - 3.5e-9 * dt**3.1 * tau, -3.4)
    mu2 = min((500 / ae * dt**2 / (math.sqrt(hte) + math.sqrt(hre)) ** 2) ** alpha, 1.0)
    beta = b0 * mu2 * mu3
    lb = math.log10(beta)
    gam = 1.076 / (2.0058 - lb) ** 1.012 * math.exp(-(9.51 - 4.8 * lb + 0.198 * lb**2) * 1e-6 * dt**1.13)
    ap_ = -12 + (1.2 + 3.7e-3 * dt) * math.log10(p / beta) + 12 * (p / beta) ** gam
    af = 102.45 + 20 * math.log10(f) + 20 * math.log10(dlt + dlr) + alf + ast + asr + act + acr
    return af + gd * th1 + ap_


def bt_loss(f_ghz, p, d, h, R, zone, htg, hrg, pol_1h_2v, dn, n0, phi_deg,
            dct=500.0, dcr=500.0, pl=50.0, sigma_l=0.0):  # fmt: skip
    """Basic transmission loss Lb not exceeded for p % of time and pl % of locations.

    f_ghz in GHz, p and pl in %, d in km, h and R (clutter height) in m, zone codes
    1 sea / 3 coastal land / 4 inland, pol_1h_2v 1 or 2, dn in N-units/km, n0 in N-units,
    phi_deg path-centre latitude, dct and dcr coastal distances in km, sigma_l in dB.

    Returns a dict with Lb, Lbfs, Ld50, Lbulla, Lbulls, Ldsph, Lba, Lbs, path_type
    (1 line of sight, 2 transhorizon) and theta (mrad). Ld50 and Ldsph are those of the
    requested polarisation.

    sigma_l is the location standard deviation supplied by the caller and is used as it is
    (no height factor is applied here).
    """
    f = f_ghz
    d = np.asarray(d, float)
    h = np.asarray(h, float)
    R = np.asarray(R, float)
    zone = np.asarray(zone)
    pol = int(pol_1h_2v) - 1
    if zone[0] == 1:
        dct = 0.0
    if zone[-1] == 1:
        dcr = 0.0
    dt = d[-1] - d[0]
    hts, hrs = h[0] + htg, h[-1] + hrg
    g = h + R  # profile with clutter added; end points stay on the ground
    g[0] = h[0]
    g[-1] = h[-1]
    dtm = _length_of(d, (zone == 3) | (zone == 4), True)
    dlm = _length_of(d, zone == 4, True)
    b0 = beta0(phi_deg, dtm, dlm)
    ae = 6371 * 157 / (157 - dn)  # eq. 6-7
    ab = 6371 * 3.0  # eq. 7b
    omega = _length_of(d, zone == 1, False) / dt
    se = smooth_earth(d, h, htg, hrg, ae, f)
    theta = se["theta"]
    fj = 1.0 - 0.5 * (1.0 + math.tanh(3.0 * 0.8 * (theta - 0.3) / 0.3))  # eq. 57
    fk = 1.0 - 0.5 * (1.0 + math.tanh(3.0 * 0.5 * (dt - 20) / 20))  # eq. 58
    lbfs = 92.4 + 20 * math.log10(f) + 10 * math.log10(dt**2 + ((hts - hrs) / 1000) ** 2)  # eq. 8
    k = 2.6 * (1 - math.exp(-0.1 * (se["dlt"] + se["dlr"])))  # eq. 9
    lb0p = lbfs + k * math.log10(p / 50)  # eq. 10
    lb0b = lbfs + k * math.log10(b0 / 50)  # eq. 11
    ld50, lbulla, lbulls, ldsph = delta_bullington(d, g, hts, hrs, se["hstd"], se["hsrd"], ae, f, omega)
    ldb = delta_bullington(d, g, hts, hrs, se["hstd"], se["hsrd"], ab, f, omega)[0]
    if p == 50:
        ldp = ld50
    else:
        fi40 = inv_cum_norm(p / 100) / inv_cum_norm(b0 / 100) if p > b0 else 1.0  # eq. 40
        ldp = ld50 + fi40 * (ldb - ld50)  # eq. 41
    lbd50 = lbfs + ld50  # eq. 42
    lbd = lb0p + ldp  # eq. 43
    lminb0p = lb0p + (1 - omega) * ldp  # eq. 59
    if p >= b0:
        fi59 = inv_cum_norm(p / 100) / inv_cum_norm(b0 / 100)
        lminb0p = lbd50 + (lb0b + (1 - omega) * ldp - lbd50) * fi59
    lba = anomalous(dt, se["dlt"], se["dlr"], dct, dcr, dlm, hts, hrs, se["hte"], se["hre"], se["hm"],
                    se["theta_t"], se["theta_r"], f, p, omega, ae, b0)  # fmt: skip
    lminbap = 2.5 * math.log(math.exp(lba / 2.5) + math.exp(lb0p / 2.5))  # eq. 60
    lbda = np.where(lminbap <= lbd, lminbap + (lbd - lminbap) * fk, lbd)  # eq. 61
    lbam = lbda + (lminb0p - lbda) * fj  # eq. 62
    lf = 25 * math.log10(f) - 2.5 * math.log10(f / 2) ** 2  # eq. 45
    lbs = 190.1 + lf + 20 * math.log10(dt) + 0.573 * theta - 0.15 * n0 - 10.125 * math.log10(50 / p) ** 0.7  # eq. 44
    lbc = -5 * np.log10(10 ** (-0.2 * lbs) + 10 ** (-0.2 * lbam))  # eq. 63
    # eq. 67a-69: location variability, outdoors; none when the receiver is over sea
    lloc = 0.0 if zone[-1] == 1 else -inv_cum_norm(pl / 100) * sigma_l
    lb = max(lb0p, float(lbc[pol]) + lloc)
    return dict(
        Lb=lb,
        Lbfs=float(lbfs),
        Ld50=float(ld50[pol]),
        Lbulla=float(lbulla),
        Lbulls=float(lbulls),
        Ldsph=float(ldsph[pol]),
        Lba=float(lba),
        Lbs=float(lbs),
        path_type=2 if se["transhorizon"] else 1,
        theta=float(theta),
    )
