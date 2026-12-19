# Periodic FP-NMTO regression fixtures

These are regression inputs and continuity observations, not converged
material predictions. The historical masked-route runner and four SCF
trajectories are available at pymuffintin `5087a28` with libmuffintin
`f79d2cee`; they do not describe the raw interstitial projection.

## Diamond

`diamond.toml.gz` is the native V2 checkpoint of a neutral carbon atomic
superposition. It fixes the initial density as well as the geometry. Both
Input-V3 tasks refer to the decompressed `diamond.toml` next to the task.
[The input helper](../../test_nmto_baseline.py) stages both in a temporary
directory. The hard spheres have radius 1.4 bohr. Only the OMT task extends
them to 1.75 bohr, beyond half the nearest-neighbour distance of 2.919 bohr.

The frozen spherical-MT and OMT tasks use the same starting density,
three energy nodes and three irreducible k points.

## Class-A interstitial replay (`G-FPNMTO-I1v2`)

Run `python tests/check_nmto_i1.py` from the checkout root with the
version-1 raw export (libmuffintin `03e4fc1`). The constant-field check
uses $C = -0.375$ Ha and a hard-sphere volume fraction of $\pi/80$.
Complete versus blocked export parity is checked separately in
libmuffintin and by the native carbon MPI test.

For the band comparison, the runner zero-pads the diamond starting
density onto the finest field layout and builds **one** potential.
It truncates the raw and masked spectra at $7$, $24$ and $40$ inverse
bohr, retaining the finest quadrature, radial wells, interstitial mean,
energy nodes and USW cutoff of $9$ inverse bohr throughout. It compares
the four valence and four conduction energies at each of the three
irreducible points without shifting their energy zeros or updating the
density. Each projection is compared to its own finest spectrum.

| Maximum absolute difference | Bound |
|---|---|
| Interstitial mean versus $C$ | $10^{-14}$ Ha |
| Raw bands at 7 versus 40 | Half the corresponding masked error |
| Raw bands at 24 versus 40 | 0.5 meV |
| Raw versus masked bands at 40 | Record only |

The original `G-FPNMTO-I1` failed criterion 3 (harness `evd-0028`).
The user withdrew that criterion on 2026-12-20 (harness `evt-0101`).
For the worst level, the masked result approached the raw reference
roughly as $1/G$: 656, 191 and 118 meV at 7, 24 and 40 inverse bohr.
The 1.0 meV bound was therefore out of reach on this ladder.

## Class-A spline replay (`G-FPNMTO-S1v2`)

Use [the standalone runner](../../check_nmto_s1.py) with libmuffintin
`03e4fc1` and one thread. Use the P4 source tree only on the first call.
For example, from the P5 checkout with `P4_SRC` pointing to the P4
`src` directory and `REFERENCE` naming a temporary output file:

```sh
PYTHONPATH="$P4_SRC" python tests/check_nmto_s1.py --write-p4-reference "$REFERENCE"
PYTHONPATH="$PWD/src" python tests/check_nmto_s1.py --compare "$REFERENCE"
```

The shell target on $[1,1.5]$ bohr is
$v(r)=(1-x)^3(1+3x+6x^2)\exp(-r)$ with $x=2(r-1)$.
The fit uses the exact left jet, samples on the remaining 16 of 17
exponential knots and a zero right jet. Compare on 4,095 uniformly spaced
interior points and evaluate the endpoint derivatives analytically.

Both energy calculations use the first iteration on the same starting
density and the native shell knots. The runner records the P5 energy
per atom, the unmodified P4 result and their absolute difference. The
original `G-FPNMTO-S1` was superseded without a run: its proposed
fourfold linear reference had rank 22 for 53 columns on this quadrature.
By user decision on 2026-12-20 (harness `evt-0101`), only the shell fit
and the density jumps are scored in `G-FPNMTO-S1v2`.

| Quantity | Absolute bound |
|---|---|
| Interior shell error | $10^{-8}$ Ha |
| Shell endpoint residuals, orders 0, 1, 2 | $10^{-13}$, $10^{-12}$, $10^{-10}$ in atomic units |
| Schrödinger density jumps, orders 0, 1, 2 at both radii | $10^{-13}$, $10^{-10}$, $10^{-8}$ in atomic units |
| P5 versus native-knot P4 total energy | Record only (Ha/atom) |

The single `G-FPNMTO-S1v2` run on `57363f6` passed Q1 and five of six Q2
inequalities but failed at the hard radius: the absolute second-derivative
jump was $2.06 \times 10^{-8}\,\mathrm{bohr}^{-5}$ against a bound of
$10^{-8}\,\mathrm{bohr}^{-5}$ (`evd-0032`).
At steps of 0.004, 0.002 and 0.001 bohr, the apparent jump fell by about
a factor of eight per halving, as expected for the truncation error of
the one-sided quartic stencil (`evd-0033`).
The user accepted P5 on 2026-12-20 with that failure on record.
The numerical runner is unchanged and reproduces the failure at
$h = 10^{-3}$ bohr.

## Continuity

`continuity.npz` holds observations, not zero-jump targets. The three-node
periodic probe in [the test module](../../test_nmto_baseline.py) solves a
nonzero well with a smooth join to zero, independently of the shell fit.
For each of `schroedinger` and `scalar-koelling-harmon`, `.samples` indexes
boundary (1.0, 1.5 bohr), side (inner, outer), then distance (1–5 steps
of 0.001 bohr). The two one-sided quartics exclude the boundary point.
`.jumps` stores outer minus inner limits of density and its first and second
radial derivatives, in atomic units, at each boundary.
