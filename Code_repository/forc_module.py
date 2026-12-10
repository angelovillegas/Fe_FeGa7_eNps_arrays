"""
forc_module.py
==============

Functions to compute first-order reversal curve (FORC) distributions from a
set of measured FORCs, and to extract the main parameters of the distribution
(coercive-field position of the maxima, h_c^FORC, and the half-width at half
height of the distribution along the interaction-field axis, Delta h_u).

Method
------
The FORC distribution is defined as

    rho(H_r, H) = -1/2 * d^2 M(H_r, H) / (dH_r dH),

where H_r is the reversal field and H the applied field (H >= H_r).
At every measured point P = (H, H_r), the magnetization is fitted with a
second-order polynomial surface

    M(H_r, H) = a1 + a2 H_r + a3 H_r^2 + a4 H + a5 H^2 + a6 H_r H

using locally weighted regression ("LOESS") over the N nearest measured points
(Euclidean distance in the (H, H_r) plane), with tricube weights
w_i = (1 - (d_i / d_max)^3)^3 (Harrison & Feinberg, G-cubed 9, Q05016, 2008).
The number of points is set by the smoothing factor SF as

    N = 1 + floor(alpha * N_obs),   alpha = (2 SF + 1)^2 / N_obs,

i.e. N = (2 SF + 1)^2 + 1. The distribution at P is rho = -a6 / 2.

Rotated coordinates: h_c = (H - H_r)/2 and h_u = (H + H_r)/2.

Interaction-field width (Delta h_u)
-----------------------------------
For each maximum, the profile rho(h_u) at constant h_c is built directly from
the LOESS values, without 2D interpolation: on each FORC (constant H_r) rho is
linearly interpolated at H = H_r + 2 h_c, giving one point (h_u = H_r + h_c,
rho) per FORC. Delta h_u is the half-width at half height (HWHM) of this
profile (Beron et al., in "Electrodeposited Nanowires and their Applications",
InTech, 2010). The one-sided half-widths dh_u^- and dh_u^+ are also returned.
If the profile does not fall below half height before the edge of the measured
region, the corresponding side is flagged as truncated (lower bound).

Dependencies: numpy, scipy.
"""

import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "load_forc_matrix",
    "forc_points",
    "loess_forc_distribution",
    "rotate_coordinates",
    "hu_profile",
    "half_width",
    "ridge_maxima",
    "distribution_parameters",
]


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------
def load_forc_matrix(filename, field_max=None):
    """
    Load a FORC matrix file (format described in INPUT_FORMAT.txt).

    Parameters
    ----------
    filename : str
        Text file with pairs of columns (H_1, M_1, H_2, M_2, ...), one FORC per
        pair, NaN-padded.
    field_max : float or None
        If given, points with H > field_max are discarded (same units as H).

    Returns
    -------
    H_cols, M_cols : 2D arrays (n_points_max, n_forcs)
        Applied field and magnetization of each FORC (NaN-padded).
    """
    data = np.loadtxt(filename, comments="#", ndmin=2)
    if data.shape[1] % 2 != 0:
        raise ValueError("The input file must have an even number of columns "
                         "(H, M pairs). See INPUT_FORMAT.txt.")
    H_cols = data[:, 0::2].astype(float)
    M_cols = data[:, 1::2].astype(float)
    M_cols[np.isnan(H_cols)] = np.nan
    H_cols[np.isnan(M_cols)] = np.nan

    if field_max is not None:
        cut = H_cols > field_max
        H_cols[cut] = np.nan
        M_cols[cut] = np.nan

    # sort FORCs by increasing reversal field (first point of each FORC)
    Hr = np.array([col[~np.isnan(col)][0] for col in H_cols.T])
    order = np.argsort(Hr)
    return H_cols[:, order], M_cols[:, order]


def forc_points(H_cols, M_cols):
    """
    Flatten a FORC matrix into lists of measured points.

    Returns
    -------
    H, Hr, M : 1D arrays
        Applied field, reversal field (first field value of each FORC) and
        magnetization of every valid measured point.
    """
    H_list, Hr_list, M_list = [], [], []
    for j in range(H_cols.shape[1]):
        ok = ~np.isnan(H_cols[:, j])
        if not ok.any():
            continue
        h = H_cols[ok, j]
        H_list.append(h)
        Hr_list.append(np.full_like(h, h[0]))
        M_list.append(M_cols[ok, j])
    return np.concatenate(H_list), np.concatenate(Hr_list), np.concatenate(M_list)


# ---------------------------------------------------------------------------
# FORC distribution (LOESS)
# ---------------------------------------------------------------------------
def loess_forc_distribution(H, Hr, M, sf, clip_negative=True):
    """
    Compute rho(H_r, H) at every measured point with LOESS smoothing.

    Parameters
    ----------
    H, Hr, M : 1D arrays
        Measured points (see forc_points).
    sf : float
        Smoothing factor (non-integer values allowed).
    clip_negative : bool
        If True, negative values of rho are set to zero.

    Returns
    -------
    rho : 1D array
        FORC distribution at each measured point (rho = -a6/2).
    M_fit : 1D array
        LOESS-fitted magnetization at each point (useful to check residuals).
    """
    n_obs = H.size
    alpha = (2.0 * sf + 1.0) ** 2 / n_obs
    N = int(1 + np.floor(alpha * n_obs))
    if N > n_obs:
        raise ValueError(f"Smoothing factor too large: N = {N} > {n_obs} points.")

    pts = np.column_stack([H, Hr])
    tree = cKDTree(pts)
    dist, idx = tree.query(pts, k=N)

    rho = np.empty(n_obs)
    M_fit = np.empty(n_obs)
    for p in range(n_obs):
        d, i = dist[p], idx[p]
        dmax = d[-1] if d[-1] > 0 else 1.0
        w = (1.0 - (d / dmax) ** 3) ** 3
        x, y = H[i], Hr[i]
        X = np.column_stack([np.ones(N), y, y ** 2, x, x ** 2, x * y])
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(X * sw[:, None], M[i] * sw, rcond=None)
        rho[p] = -0.5 * coef[5]
        xp, yp = H[p], Hr[p]
        M_fit[p] = coef @ np.array([1.0, yp, yp ** 2, xp, xp ** 2, xp * yp])

    if clip_negative:
        rho = np.where(rho < 0, 0.0, rho)
    return rho, M_fit


def rotate_coordinates(H, Hr):
    """Return (h_c, h_u) = ((H - H_r)/2, (H + H_r)/2)."""
    return (H - Hr) / 2.0, (H + Hr) / 2.0


# ---------------------------------------------------------------------------
# Profiles and parameters
# ---------------------------------------------------------------------------
def hu_profile(H, Hr, rho, hc):
    """
    Profile rho(h_u) at constant h_c, one point per FORC.

    On each FORC (constant H_r), rho is linearly interpolated at
    H = H_r + 2 h_c; FORCs that do not reach that field are skipped.

    Returns
    -------
    hu, rho_profile : 1D arrays sorted by h_u.
    """
    hu_list, r_list = [], []
    for a in np.unique(Hr):
        s = Hr == a
        Hs, rs = H[s], rho[s]
        o = np.argsort(Hs)
        Hs, rs = Hs[o], rs[o]
        Ht = a + 2.0 * hc
        if Hs[0] - 1e-12 <= Ht <= Hs[-1]:
            hu_list.append(a + hc)
            r_list.append(np.interp(Ht, Hs, rs))
    hu = np.array(hu_list)
    r = np.array(r_list)
    o = np.argsort(hu)
    return hu[o], r[o]


def half_width(x, y, i_peak):
    """
    Half-maximum crossings around y[i_peak] (linear interpolation).

    Returns
    -------
    x_left, x_right : float
        Positions where y falls to y[i_peak]/2 on each side.
    trunc_left, trunc_right : bool
        True if the profile does not fall below half height before the end of
        the data on that side (the returned position is then the last point,
        and the width is a lower bound).
    """
    half = y[i_peak] / 2.0

    def crossing(step):
        i = i_peak
        while 0 <= i + step < len(y):
            j = i + step
            if y[j] <= half:
                return x[j] + (half - y[j]) * (x[i] - x[j]) / (y[i] - y[j]), False
            i = j
        return x[i], True

    xl, tl = crossing(-1)
    xr, tr = crossing(+1)
    return xl, xr, tl, tr


def ridge_maxima(H, Hr, rho, hc_step=0.005, hc_max=None, hc_min_secondary=0.03,
                 rel_height=0.3):
    """
    Locate the maxima of the distribution along h_c.

    For h_c = 0, hc_step, 2 hc_step, ... the maximum of the profile rho(h_u)
    is computed ("ridge" curve rho_max(h_c)). The global maximum is always
    returned; secondary maxima are local maxima of the ridge curve with
    h_c >= hc_min_secondary and rho_max >= rel_height * global maximum.

    Returns
    -------
    hc_peaks : list of float (global maximum first)
    """
    hc_all = (H - Hr) / 2.0
    if hc_max is None:
        hc_max = hc_all.max()
    hcs = np.arange(0.0, hc_max, hc_step)
    ridge = np.full(hcs.size, np.nan)
    for k, h in enumerate(hcs):
        _, r = hu_profile(H, Hr, rho, h)
        if r.size:
            ridge[k] = r.max()
    if np.all(np.isnan(ridge)):
        raise ValueError("Empty distribution.")
    i_glob = int(np.nanargmax(ridge))
    top = ridge[i_glob]
    peaks = [i_glob]
    for k in range(1, hcs.size - 1):
        if k == i_glob or hcs[k] < hc_min_secondary:
            continue
        if (ridge[k] > ridge[k - 1] and ridge[k] >= ridge[k + 1]
                and ridge[k] >= rel_height * top):
            peaks.append(k)
    return [float(hcs[k]) for k in peaks]


def distribution_parameters(H, Hr, rho, hc_step=0.005, hc_min_secondary=0.03,
                            rel_height=0.3):
    """
    Parameters of every maximum of the FORC distribution.

    Returns
    -------
    list of dict, one per maximum (global maximum first), with keys:
        hc_FORC     : h_c of the maximum (position of the profile)
        hu_peak     : h_u of the maximum of the profile
        rho_rel     : profile maximum / global maximum
        hu_left, hu_right : half-height crossings
        DeltaHu     : HWHM = (hu_right - hu_left)/2
        dHu_minus, dHu_plus : one-sided half-widths
        FWHM        : hu_right - hu_left
        truncated   : '', 'L', 'R' or 'LR' (side(s) limited by the data range)
        n_forcs     : number of FORCs contributing to the profile
    """
    hc_list = ridge_maxima(H, Hr, rho, hc_step=hc_step,
                           hc_min_secondary=hc_min_secondary,
                           rel_height=rel_height)
    out = []
    glob_max = None
    for hc in hc_list:
        hu, r = hu_profile(H, Hr, rho, hc)
        i_pk = int(np.argmax(r))
        if glob_max is None:
            glob_max = r[i_pk]
        xl, xr, tl, tr = half_width(hu, r, i_pk)
        out.append(dict(
            hc_FORC=hc,
            hu_peak=float(hu[i_pk]),
            rho_rel=float(r[i_pk] / glob_max),
            hu_left=float(xl),
            hu_right=float(xr),
            DeltaHu=float((xr - xl) / 2.0),
            dHu_minus=float(hu[i_pk] - xl),
            dHu_plus=float(xr - hu[i_pk]),
            FWHM=float(xr - xl),
            truncated=("L" if tl else "") + ("R" if tr else ""),
            n_forcs=int(hu.size),
        ))
    return out
