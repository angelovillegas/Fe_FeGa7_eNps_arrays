"""
compute_forc_distribution.py
============================

Compute the FORC distribution rho(H_r, H) from a FORC matrix file and extract
the distribution parameters (h_c^FORC and Delta h_u).

Usage
-----
    python compute_forc_distribution.py 

---------------------------------------------------------------
    <prefix>_rho.txt         columns: H, H_r, rho
    <prefix>_parameters.txt  one row per maximum of the distribution:
                             hc_FORC, hu_peak, DeltaHu (HWHM), dHu_minus,
                             dHu_plus, FWHM, rho_rel, truncated, n_forcs


Requires forc_module.py in the same folder.
"""

import argparse
import os
import sys

import numpy as np

import forc_module as fm


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Compute a FORC distribution with LOESS smoothing.")
    p.add_argument("input", help="FORC matrix file (see INPUT_FORMAT.txt)")
    p.add_argument("--sf", type=float, default=4.0,
                   help="smoothing factor SF (default: 4)")
    p.add_argument("--field-max", type=float, default=None,
                   help="discard points with H above this value (e.g. 0.8)")
    p.add_argument("--keep-negative", action="store_true",
                   help="keep negative values of rho (default: set to zero)")
    p.add_argument("--hc-step", type=float, default=0.005,
                   help="h_c step used to locate maxima (default: 0.005)")
    p.add_argument("--hc-min-secondary", type=float, default=0.03,
                   help="minimum h_c of a secondary maximum (default: 0.03)")
    p.add_argument("--rel-height", type=float, default=0.3,
                   help="minimum relative height of a secondary maximum "
                        "(default: 0.3)")
    p.add_argument("--output-prefix", default=None,
                   help="prefix of the output files (default: input name)")
    a = p.parse_args(argv)

    prefix = a.output_prefix or os.path.splitext(a.input)[0]

    # --- load data ---------------------------------------------------------
    H_cols, M_cols = fm.load_forc_matrix(a.input, field_max=a.field_max)
    H, Hr, M = fm.forc_points(H_cols, M_cols)
    n_forcs = np.unique(Hr).size
    print(f"Input file      : {a.input}")
    print(f"FORCs           : {n_forcs}")
    print(f"Measured points : {H.size}")
    print(f"Smoothing factor: {a.sf}  ->  {int((2 * a.sf + 1) ** 2) + 1} "
          f"points per local fit")

    # --- FORC distribution -------------------------------------------------
    rho, M_fit = fm.loess_forc_distribution(H, Hr, M, a.sf,
                                            clip_negative=not a.keep_negative)
    resid = M - M_fit
    print(f"Std of fit residuals: {np.std(resid):.4e} (magnetization units)")

    rho_file = f"{prefix}_rho.txt"
    np.savetxt(rho_file, np.column_stack([H, Hr, rho]), fmt="%.8e",
               delimiter="\t",
               header=f"FORC distribution, SF = {a.sf}\nH\tH_r\trho")
    print(f"Saved: {rho_file}")

    # --- parameters --------------------------------------------------------
    peaks = fm.distribution_parameters(H, Hr, rho, hc_step=a.hc_step,
                                       hc_min_secondary=a.hc_min_secondary,
                                       rel_height=a.rel_height)
    par_file = f"{prefix}_parameters.txt"
    header = (f"FORC distribution parameters, SF = {a.sf}\n"
              "hc_FORC: h_c of the maximum; DeltaHu: half-width at half height "
              "of the rho(h_u) profile at constant h_c;\n"
              "dHu_minus/dHu_plus: one-sided half-widths; truncated: side(s) "
              "where the profile reaches the data edge (lower bound).\n"
              "peak\thc_FORC\thu_peak\tDeltaHu\tdHu_minus\tdHu_plus\tFWHM"
              "\trho_rel\ttruncated\tn_forcs")
    with open(par_file, "w") as f:
        for line in header.split("\n"):
            f.write("# " + line + "\n")
        for k, pk in enumerate(peaks, start=1):
            f.write(f"{k}\t{pk['hc_FORC']:.4f}\t{pk['hu_peak']:.4f}\t"
                    f"{pk['DeltaHu']:.4f}\t{pk['dHu_minus']:.4f}\t"
                    f"{pk['dHu_plus']:.4f}\t{pk['FWHM']:.4f}\t"
                    f"{pk['rho_rel']:.3f}\t{pk['truncated'] or '-'}\t"
                    f"{pk['n_forcs']}\n")
    print(f"Saved: {par_file}")

    for k, pk in enumerate(peaks, start=1):
        tr = f"  [truncated: {pk['truncated']}]" if pk["truncated"] else ""
        print(f"  Maximum {k}: hc_FORC = {pk['hc_FORC']:.4f}, "
              f"DeltaHu = {pk['DeltaHu']:.4f} "
              f"(-{pk['dHu_minus']:.4f} / +{pk['dHu_plus']:.4f}), "
              f"rho_rel = {pk['rho_rel']:.2f}{tr}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
