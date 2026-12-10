"""
plot_forc_distribution.py
=========================

Plot a FORC diagram in (H, H_r) coordinates from the output of
compute_forc_distribution.py, with the h_c and h_u axes drawn on top.



The figure is saved as <RHO_FILE without extension>.png unless --output is given.
"""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# Colour map used 
COLORS = ["#302F60", "#1126E2", "#0DC526", "#E4E710", "#E47214", "#D81016"]
FORC_CMAP = LinearSegmentedColormap.from_list("forc_rainbow", COLORS)


def plot_forc(H, Hr, rho, label=None, temperature=None, lim=0.4,
              field_label=r"$\mu_0 H$ (T)", reversal_label=r"$\mu_0 H_r$ (T)",
              tick_step=0.1, levels=60, font_size=18, ax=None):
    """
    Draw the normalized FORC distribution rho/max(rho) in the (H, H_r) plane.

    The h_u axis (H = H_r) and the h_c axis (H = -H_r, H > 0) are drawn in
    white with tick marks every `tick_step`.
    """
    if ax is None:
        cm = 1 / 2.54
        fig, ax = plt.subplots(figsize=(15 * cm, 15 * cm))
    else:
        fig = ax.figure

    z = rho / np.max(rho)
    cf = ax.tricontourf(H, Hr, z, levels=levels, cmap=FORC_CMAP, vmin=0, vmax=1)
    ax.set_facecolor(FORC_CMAP(0.0))

    # colour bar
    cax = inset_axes(ax, width="40%", height="3%", loc="upper left",
                     borderpad=1.2)
    cbar = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=[0, 1])
    cbar.ax.set_xticklabels(["0", "1"])
    cbar.ax.tick_params(labelsize=font_size * 0.7, colors="white")
    cbar.set_label(r"$\rho_{FORC}$ (arb. u.)", color="white",
                   fontsize=font_size * 0.7, labelpad=0)
    cbar.outline.set_edgecolor("white")

    # h_u axis (H = H_r) and h_c axis (H = -H_r, H >= 0)
    ax.plot([-lim, lim], [-lim, lim], color="white", lw=1.5)
    ax.plot([0, lim], [0, -lim], color="white", lw=1.5)
    ticks = np.round(np.arange(-lim, lim + 1e-9, tick_step), 6) + 0.0
    tl = 0.012 * lim / 0.4  # tick half-length
    for t in ticks:
        # h_u ticks (point (t, t)), perpendicular to the diagonal
        ax.plot([t - tl, t + tl], [t + tl, t - tl], color="white", lw=1.2)
        ax.text(t - 4 * tl, t + 4 * tl, f"{t:.1f}".replace("-0.0", "0.0"), color="white",
                fontsize=font_size * 0.6, rotation=45, ha="center",
                va="center")
        # h_c ticks (point (t, -t)), t > 0
        if t > 1e-9:
            ax.plot([t - tl, t + tl], [-t - tl, -t + tl], color="white",
                    lw=1.2)
            ax.text(t - 4 * tl, -t - 4 * tl, f"{t:.1f}", color="white",
                    fontsize=font_size * 0.6, rotation=-45, ha="center",
                    va="center")
    ax.text(-0.80 * lim, -0.93 * lim, r"$h_u$", color="white",
            fontsize=font_size, rotation=45, ha="center", va="center")
    ax.text(0.93 * lim, -0.80 * lim, r"$h_c$", color="white",
            fontsize=font_size, rotation=-45, ha="center", va="center")

    # sample label
    if label or temperature:
        txt = "\n".join(s for s in [label, f"$T$ = {temperature}"
                                    if temperature else None] if s)
        ax.text(0.05, 0.62, txt, color="white", fontsize=font_size,
                fontweight="bold", transform=ax.transAxes, va="top")

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect(1)
    ax.set_xlabel(field_label, fontsize=font_size)
    ax.set_ylabel(reversal_label, fontsize=font_size)
    major = np.round(np.arange(-lim, lim + 1e-9, 2 * tick_step), 6)
    ax.set_xticks(major)
    ax.set_yticks(major)
    ax.tick_params(labelsize=font_size * 0.9)
    return fig, ax


def main(argv=None):
    p = argparse.ArgumentParser(description="Plot a FORC diagram.")
    p.add_argument("rho_file",
                   help="output of compute_forc_distribution.py (H, H_r, rho)")
    p.add_argument("--label", default=None, help='e.g. "FeGa7 | PE"')
    p.add_argument("--temperature", default=None, help='e.g. "5 K"')
    p.add_argument("--lim", type=float, default=0.4,
                   help="axis limit, same units as the data (default: 0.4)")
    p.add_argument("--tick-step", type=float, default=0.1,
                   help="spacing of the h_c/h_u ticks (default: 0.1)")
    p.add_argument("--output", default=None, help="output image file")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--show", action="store_true", help="show the figure")
    a = p.parse_args(argv)

    H, Hr, rho = np.loadtxt(a.rho_file, comments="#", unpack=True)
    fig, _ = plot_forc(H, Hr, rho, label=a.label, temperature=a.temperature,
                       lim=a.lim, tick_step=a.tick_step)
    out = a.output or os.path.splitext(a.rho_file)[0] + ".png"
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"Saved: {out}")
    if a.show:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
