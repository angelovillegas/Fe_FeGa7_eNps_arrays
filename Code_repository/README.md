# FORC distribution calculation

Python code to compute first-order reversal curve (FORC) distributions with
locally weighted regression (LOESS) smoothing, to extract their main
parameters (h_c^FORC and Δh_u), and to plot FORC diagrams.

This code was used to obtain the FORC distributions reported in:
*[A. Villegas et. al., Effects of Ga-doping on magnetic anisotropy and reversal in aligned Fe elongated nanoparticle arrays, ---, 2026, DOI:---]*.

## Contents

| File | Description |
|---|---|
| `forc_module.py` | Functions: input reading, LOESS FORC distribution, profiles and parameters |
| `compute_forc_distribution.py` | Script: computes ρ(H_r, H) and the distribution parameters |
| `plot_forc_distribution.py` | Script: plots the FORC diagram |
| `INPUT_FORMAT.txt` | Description of the input file |
| `requirements.txt` | Python dependencies |

## Requirements

Python with numpy, scipy and matplotlib:


## Usage

1. Prepare the input file as described in `INPUT_FORMAT.txt`.
2. Compute the distribution:

```
python compute_forc_distribution.py 
```

This writes two files next to the input:

- `<name>_rho.txt`: columns H, H_r, ρ (one row per measured point).
- `<name>_parameters.txt`: one row per maximum of the distribution, with
  h_c^FORC, h_u of the maximum, Δh_u (HWHM), the one-sided half-widths
  Δh_u⁻ and Δh_u⁺, the FWHM, the relative height of the maximum, a flag for
  profiles limited by the measured field range, and the number of FORCs in
  the profile.

3. Plot the diagram:

```
python plot_forc_distribution.py
```


## Method

**FORC distribution.** ρ(H_r, H) = −½ ∂²M/∂H_r∂H is evaluated at every
measured point by fitting
M = a₁ + a₂H_r + a₃H_r² + a₄H + a₅H² + a₆H_rH
to the N nearest measured points (Euclidean distance in the (H, H_r) plane),
with tricube weights w = (1 − (d/d_max)³)³, so that ρ = −a₆/2. The number of
points is N = (2SF + 1)² + 1, where SF is the smoothing factor (non-integer
values are allowed). Negative values of ρ are set to zero unless
`--keep-negative` is used.

**Rotated coordinates.** h_c = (H − H_r)/2 and h_u = (H + H_r)/2.

## References

- C. R. Pike, A. P. Roberts, K. L. Verosub, J. Appl. Phys. 85, 6660 (1999).
- A. P. Roberts, C. R. Pike, K. L. Verosub, J. Geophys. Res. 105, 28461 (2000).
- R. J. Harrison, J. M. Feinberg, Geochem. Geophys. Geosyst. 9, Q05016 (2008).
- F. Béron, L.-P. Carignan, D. Ménard, A. Yelon, in *Electrodeposited
  Nanowires and their Applications*, InTech (2010), pp. 167–188.
- F. Béron, D. Ménard, A. Yelon, J. Appl. Phys. 103, 07D908 (2008).

## License

*MIT*
