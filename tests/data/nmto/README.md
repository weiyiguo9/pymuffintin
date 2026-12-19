# Periodic FP-NMTO regression fixtures

These are regression inputs and outputs, not converged material predictions.
The reference pair is pymuffintin `c65361493bb14d0d54525005c623ee9d9a3dfb86`
and libmuffintin `f79d2ceeb3f24bbd2961af637466254523938d76` (release,
`fft-fftw`). Both routes use the original masked interstitial projection.

## Diamond

`diamond.toml.gz` is the native V2 checkpoint of a neutral carbon atomic
superposition. It fixes the initial density as well as the geometry. Both
Input-V3 tasks refer to the decompressed `diamond.toml` next to the task.
[The input helper](../../test_nmto_baseline.py) stages both in a temporary
directory. The hard spheres have radius 1.4 bohr. Only the OMT task extends
them to 1.75 bohr, beyond half the nearest-neighbour distance of 2.919 bohr.

Each `<route>-mpi<ranks>.npz` comes from a separate call to `run_nmto_scf`
with that many MPI ranks. Compare like rank counts. The first history row
is the single step on the unchanged atomic density; later rows include
mixing. Both tasks reached their short-run stopping criteria on step four.
The last `E_tot` is the SCF reference in Ha per primitive cell.

| Keys | Contents and leading axes |
|---|---|
| `k_fractional`, `k_weights` | Irreducible points and weights in solver order |
| `V_0`, `E_tot`, `density_rms` | Reference constant (Ha), total energy and native density residual by iteration |
| `N_rep`, `N_occ`, `N_total` | Valence count **before** scaling, occupied valence count and normalized output including core (electrons/cell), by iteration |
| `jets.*` | All `BoundaryJets` fields by iteration, in site and real-harmonic order. The runner maps `kink_radii` to the frozen key `jets.potential_radii`. |
| `H_ref`, `S_ref`, `delta_H` | Nonorthogonal matrices by iteration and k point, before adding the Hermitian correction to the reference Hamiltonian |
| `antihermitian` | Frobenius norm of the correction minus its adjoint **before** projection, by iteration and k point |
| `eigenvalues` | Corrected band energies (Ha) by iteration and k point |
| `radial.<site>.<l>.*`, `omt.*` | First-step radial constructor inputs and, for OMT, shell reference and fit diagnostics, without an iteration axis |

## Class-R replay

`check_nmto_r1.py` and the four `*-mpi*.npz` trajectories describe the
masked route and are valid only through pymuffintin `5087a28`. Run from
that checkout root with the pinned native build above and one thread per
rank. This standalone comparison is not collected by pytest.
For the radial refactor, append `--check-radials` to the script invocation
to include the first-step radial samples and OMT fit.

```sh
for ranks in 1 2; do
    mpiexec -n "$ranks" python -m mpi4py tests/check_nmto_r1.py || exit 1
done
```

The check uses ordinary solver return values and copies shared arrays
before each iteration ends. It requires four iterations, checks each
energy and unscaled charge against the corresponding trajectory, and
scores matrices and bands separately at each k point. The archived
`delta_H` is the Hermitian correction used in the Hamiltonian. Only the
anti-Hermitian norm, not the entire unprojected matrix, was archived
before projection. That norm, the density residuals, `N_occ` and `N_total`
are reported only. The charge comparison is on `N_rep` before scaling.

## Class-A interstitial replay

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

The user withdrew criterion 3 on 2026-12-20 (harness `evd-0028`).
For the worst level, the masked result approached the raw reference
roughly as $1/G$: 656, 191 and 118 meV at 7, 24 and 40 inverse bohr.
The 1.0 meV bound was therefore out of reach on this ladder.

## Class-A spline replay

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
user removed Q3 from the verdict on 2026-12-20: the proposed fourfold
linear reference had rank 22 for 53 columns on this quadrature. Only
the shell fit and the density jumps are scored.

| Quantity | Absolute bound |
|---|---|
| Interior shell error | $10^{-8}$ Ha |
| Shell endpoint residuals, orders 0, 1, 2 | $10^{-13}$, $10^{-12}$, $10^{-10}$ in atomic units |
| Schrödinger density jumps, orders 0, 1, 2 at both radii | $10^{-13}$, $10^{-10}$, $10^{-8}$ in atomic units |
| P5 versus native-knot P4 total energy | Record only (Ha/atom) |

## Continuity

`continuity.npz` holds observations, not zero-jump targets. The three-node
periodic probe in [the test module](../../test_nmto_baseline.py) solves a
nonzero well with a smooth join to zero, independently of the shell fit.
For each of `schroedinger` and `scalar-koelling-harmon`, `.samples` indexes
boundary (1.0, 1.5 bohr), side (inner, outer), then distance (1–5 steps
of 0.001 bohr). The two one-sided quartics exclude the boundary point.
`.jumps` stores outer minus inner limits of density and its first and second
radial derivatives, in atomic units, at each boundary.
