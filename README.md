# pymuffintin

`pymuffintin` is the application layer and Python interface for
[`libmuffintin`](https://github.com/weiyiguo9/libmuffintin). It builds
Python-level electronic-structure workflows and algorithms on top of the
native library, including SCF orchestration, MTO/NMTO methods, auxiliary-basis
construction, Coulomb algorithms, and exchange calculations.

The intended architectural analogy is to a libcint-style separation between
a reusable computational library and its applications: `libmuffintin` is
the underlying library, while `pymuffintin` provides the Python-facing
application layer.

## Production workflows

For a first calculation, follow the
[diamond NMTO example](doc/06_regional_nmto_scf.md#31-from-an-atomic-start-to-a-restart).
It starts with a neutral atomic density and ends with a restart checkpoint.
For exchange on **fixed** scalar orbitals, start with
[the native MPB example](doc/07_fixed_orbital_exchange.md#32-concrete-construction-and-use).
These are separate entry points: the exchange adapter consumes native
product inputs, not the bands returned by the NMTO solver.

| Question | Derivation and implementation |
|---|---|
| How are overlapping wells fitted to a regional potential? | [01. Continuous constrained OMT fit](doc/01_continuous_omt_fit.md) |
| How do slopes and orbital samples share one Bloch boundary problem? | [02. Periodic unitary spherical waves](doc/02_periodic_spherical_waves.md) |
| How do radial fluxes and energy nodes determine the basis, Hamiltonian and overlap? | [03. From hard-sphere flux to NMTOs](doc/03_kink_to_nmto.md) |
| Which derivatives match at the hard and potential spheres? | [04. Radial seams of NMTO orbitals and density](doc/04_periodic_nmto_seams.md) |
| Which potential is subtracted from each orbital piece? | [05. Full-potential matrix correction](doc/05_full_potential_matrix.md) |
| How are bands filled, charge projected, and convergence and restart defined? | [06. Regional NMTO SCF](doc/06_regional_nmto_scf.md) |
| Which orbital is occupied in the Fock contraction, and where do the weights enter? | [07. Fixed-orbital exchange](doc/07_fixed_orbital_exchange.md) |

## Boundary

The native computational kernels and bindings belong to `libmuffintin`;
Python application logic, workflow orchestration, and algorithm experiments
belong to `pymuffintin`. The dependency direction is strictly `pymuffintin`
to `libmuffintin`, never the reverse.

The auxiliary-basis and exchange paths use provider protocols (`Orbitals`,
`LocalProduct`, `Coulomb` in `pymuffintin.providers`) and backend-neutral
array DTOs (`pymuffintin.contracts`). Algorithm code in `auxiliary/` and
`mbpt/` depends only on those contracts, never on a specific backend.

`libmuffintin` supplies the native kernels (SPEX mixed-product auxiliary
basis, k-point ISDF/THC, the Weinert/SPEX Coulomb operator) behind the
provider protocols. `pymuffintin` itself can still be imported without the
native extension built; workflows that use native kernels require it.
Foreign-dump adapters can implement the same protocols for comparison and
experiments, but these backend-neutral contracts do not change the package's
role as the application layer for `libmuffintin`.

The `MuffintinAdapter` in `backends/muffintin.py` consumes the
`libmuffintin.pyexport` schema (version 1), not Rust types directly, so it
stays pinned on the schema version rather than on `libmuffintin`'s internal
object model. See `libmuffintin`'s
[doc 21](https://github.com/weiyiguo9/libmuffintin/blob/main/doc/21_python_binding_and_export_schema.md)
for the schema and the pair-column convention
$`k\,N_{\mathrm{orb}}^2 + i\,N_{\mathrm{orb}} + j`$ used throughout.

## Modules

| Module | Content |
|---|---|
| `contracts` | Backend-neutral array DTOs: orbital windows, pair samples, auxiliary representations, Coulomb blocks, fixed occupations. |
| `providers` | `Orbitals` / `LocalProduct` / `Coulomb` protocols that any backend implements. |
| `backends.muffintin` | Adapts `libmuffintin` pyexport v1 arrays to the contracts above. |
| `auxiliary.lri` | Muffin-tin local-RI auxiliary fitting via a per-site overlap eigendecomposition. |
| `auxiliary.thc` | Weighted deterministic QRCP interpolative separable density fitting (ISDF) for the interstitial region. |
| `auxiliary.hybrid` | Concatenates a muffin-tin local-RI block with an interstitial THC block into one hybrid auxiliary representation, including the muffin-tin/interstitial cross block. |
| `coulomb` | Free-space and cubic-periodic continuous-source DMK with first-kind Chebyshev fields on balanced octrees. |
| `mto` | Real-harmonic unitary spherical waves, screened slope matrices, and value-and-derivative interpolation. |
| `regional` | Point sampling of exported interstitial-Fourier plus muffin-tin radial scalar fields. |
| `symmetry` | Unified `SymmetryDataset` mirroring the Rust `muffintin_symmetry` IR, detected via spglib, with spgrep little-group scalar and spinor irrep helpers. |
| `spex_log` | SPEX stdout parser: operation table (with time reversal), atom basis, and IBZ table, exported as a `libmuffintin.spexsym` v1 file for the Rust reader. Space-group classification lines are ignored. |
| `mbpt.hf` | Fixed-orbital Fock exchange and reference-versus-trial ablation. |
| `tensor` | Backend-neutral contraction IR and host-side linear-algebra primitives; see "Tensor backend" below. |

## Continuous Coulomb DMK

`AdaptiveTree.uniform(origin, lattice, level, periodic=...)` starts a cubic
partition. The origin is the lower corner; the three lattice vectors are
rows. A rotated cube is valid. The three booleans in `periodic` control
balance and point wrapping independently. The solvers currently require
either three open axes (the default) or three periodic axes.

For an existing partition, pass `AdaptiveTree(origin, lattice, levels, indices,
periodic=...)` with integer coordinates at each leaf's own level. Leaf arrays
are Morton ordered. Each entry in `layers` indexes one level; `leaf_ids` maps
its rows to leaf data or $-1$ for internal cells. Each internal cell owns
eight consecutive rows in the next level, with the z bit varying fastest.

`refine(mask, max_level=...)` splits marked leaves once and completes 2:1
balance at faces, edges and corners. The ceiling is mandatory and the Morton
representation supports levels 0–20. `coarsen(mask)` merges complete marked
sibling groups that preserve balance. `union(other)` takes the common
refinement on the same cell with the same boundary conditions. All masks
index the current Morton order.

`project_density(tree, callable, order=p)` samples Cartesian points by
level on ascending first-kind Chebyshev nodes and returns a `LeafDensity`.
It stores the same layout as `LeafField`: a real or complex DCT-II coefficient
array of shape `(n_leaves, p, p, p)`. `leaf_nodes` and `values()` use the same
flattening order. `evaluate` samples the local polynomial, `refined` transfers
it exactly to a finer tree, and `inner` uses the unweighted Chebyshev Gram
matrix on the common refinement.

`project_adaptive_density(tree, callable, order=..., tolerance=...,
max_level=...)` samples only new leaves, one batch per populated level
in a refinement round. It uses the volume-normalized $L^2$ norm of modes
with at least one index $\geq \max(1,p-2)$, in absolute density units.
This is an error indicator, not a bound. The result contains `density`,
the final per-leaf `tail_rms` and the Morton indices `unresolved` of all
leaves still above tolerance at the ceiling. Check those indices before
treating the projection as resolved.

For a periodic scalar density from irreducible k points, supply the raw
callable, a `SymmetryDataset` as `symmetry` and the mesh's
`active_operation_indices` as `symmetry_operation_indices`. Operations and
site positions are fractional relative to the tree origin. Signed axis
permutations and dyadic translations through `max_level` act directly
on sampled cubes. The tree closes under the selected operations before
sampling. A translation displaced by at most eight machine epsilons
from the grid is accepted only if `fractional_positions` proves that
the exact shift permutes sites within their crystallographic orbits.
`translation_correction` reports the largest fractional adjustment.

**Whole-valence NMTO projection is test-only.** See
[doc 08](doc/08_nmto_dmk_routes.md) for the measured cost, local
subtraction and the effect of smoother orbitals. The acceptance gate
`G-BDMK-1v2` failed on the earlier fixture, which predates the continuous
OMT fit: the next partition required 8,352 leaves against a budget of
4,096. The gate has not been rerun on the current fixture.

For periodic NMTO bands, pass the basis evaluator and the **unweighted**
matrices from `nmto_density_matrices(bands, occupations)` after the
corrected solve to `pymuffintin.mto.mt_bdmk_projection.project_nmto_density`.
It starts at the origin of the evaluator's cell and takes the same
`order`, `tolerance` and `max_level` keywords. The evaluator applies the
k weights; the tree averages the active symmetry operations. The returned
`density.integral()` measures represented charge before normalization,
not the occupation count. See the [frozen cubic example](tests/data/bdmk/).

`LeafDensity.linear_combination(fields, weights)` and
`field.rms_difference(other)` work on the union tree. After mixing,
`field.coarsened(tolerance, min_level=result.symmetry_min_level)` applies
the unweighted $L^2$ projection of sibling groups onto their parents.
A merge requires both the lost detail and the parent tail to have RMS
below $0.1$ times the tree tolerance, and must preserve 2:1 balance.
The constant test function in the projection preserves charge.

```python
import numpy as np
from pymuffintin.coulomb import AdaptiveTree, FastPeriodicDmk, project_density

tree = AdaptiveTree.uniform(np.zeros(3), np.eye(3), 1, periodic=(True,) * 3)
rho = project_density(tree, lambda xyz: np.sin(2 * np.pi * xyz[:, 0]), order=6)
solver = FastPeriodicDmk(rho, tolerance=1e-8)
field = solver.solve()
potential = field.evaluate(np.array([[0.25, 0.5, 0.5]]))
```

Both periodic solvers bound the original integrated charge by
`charge_tolerance` (electrons per cell, by default the solver tolerance).
They expose the signed `pre_removal_charge` and subtract the cell mean from
the constant coefficient on every leaf of a copy. The input is unchanged.

| Solver | Smooth part | Boundary |
|---|---|---|
| `ContinuousDmk` | Direct Gaussian-band cubature | Open |
| `PeriodicDmk` | Direct real-space and dense reciprocal Ewald sums | Periodic |
| `FastDmk` | Upward moments, sparse axis sweeps and downward interpolation | Open |
| `FastPeriodicDmk` | Same sweeps with periodic images and a FINUFFT reciprocal sum | Periodic |

The fast solvers use a common dyadic Gaussian split. With
$s=\sqrt{-\log(\mathrm{tolerance})}$ a correction band on width $h$
covers $[s/(4h),s/(2h)]$. The proxy order is the larger of the leaf order
and twice the requested number of decimal digits (16 at $10^{-8}$ and
20 at $10^{-10}$). This is an interpolation rule, not a guarantee on the
total potential error. The polynomial order of the output is the source
order, so off-grid accuracy also requires a tree that resolves the potential.

Both fast solvers return a `LeafField` on the source tree from `solve()`.
The periodic solver removes the constant mode of the interpolant. Subsequent
`field.evaluate(points)` calls need neither DMK nor FINUFFT. For independent
point targets, including exterior open-boundary probes, use `solver.apply`.
Outside the open root the solver evaluates the analytic coarse kernel
against root proxy charges rather than using a fixed Gaussian rule whose
accuracy would deteriorate with distance.

For a pair of leaves of widths $h_s,h_t$ the tree sweeps stop at the last
common level, of width $H=\max(h_s,h_t)$. With $u=1/(tH)$, the remaining
kernel integral separates into three dimensionless one-dimensional
Chebyshev moment tables and an outer quadrature with weight
$2 H^2 u/\sqrt{\pi}$. Tables depend only on order, tolerance and width
ratio. Geometric panels in $u$ resolve targets close to box faces. Only
the direct oracles use pointwise Duffy cubature.

Same-level work counts measure active one-axis translations, not full
box pairs. For $E_x,E_y,E_z$ active edges, $G$ Gaussians and order $q$,
the three sweeps cost approximately $2 G q^4 (E_x + E_y + E_z)$ floating
point operations. On a sparse level count the surviving mixed rows
$R_x,R_y$ rather than assuming they equal the target count $T$.
With $B=\min(2,G)$, the sweep tensors occupy at most
$q^3[T+B(R_x+R_y)]$ scalars beyond the input. The last axis accumulates
directly into the output. Stencils, bounded edge scratch, source hierarchy
and local tables are separate. `benchmarks/benchmark_dmk_tree.py` reports
same-tree timings and these per-level counts on a sparse example.

Install `pymuffintin[nufft]` for the fast periodic path. These are
density-to-potential kernels, not implementations of `providers.Coulomb`.
The continuous-source design follows
[`dmk`](https://github.com/flatironinstitute/dmk) and the Ewald normalization
follows [`PeriodicDMK`](https://github.com/xuanzhaogao/PeriodicDMK).

### Input-density electrostatics

`pymuffintin.mto.mt_bdmk.solve_electrostatics` takes a real periodic
`LeafDensity` for the valence, Cartesian site positions, nuclear charges,
Gaussian exponents and spherical core tables. Each table stores radii and
number density $n_c(r)$ on the extended mesh, without a radial Jacobian.
Use `None` for a site without core electrons. The valence partition must
resolve the compensation Gaussians as well as the valence density.

For each site the Gaussian $g_R$ has charge $N_{c,R}-Z_R$ and exponent
$\alpha_R$ in $\exp(-\alpha_R r^2)$. The local radial potential includes
the point nucleus. Periodic images and overlapping tails enter through
the spherical average of each translated potential. With $T=n_v+g$,
$D=n_c-g$ and $L=D-\sum_R Z_R\delta_R$, the tree solves for $V_T$.
Each site contributes a constant to $V_L$:

```math
s_R=\frac{2\pi}{3\Omega}\left(4\pi\int_0^\infty r^4 n_{c,R}(r)\,dr
-\frac{3(N_{c,R}-Z_R)}{2\alpha_R}\right).
```

The result's `evaluate` samples $V_T+V_L$ off the nuclei in the zero-cell-mean
gauge. `regular_nuclear_potential` omits just the divergent self term.
Reciprocity gives $\langle T,V_L\rangle=\langle L,V_T\rangle$, avoiding
singular tree quadrature. The returned `energy`, `coulomb` and `madelung`
are per-cell values on the same input density:

```math
\begin{aligned}
E_{\mathrm{es}} &= \tfrac12\langle T,V_T\rangle + \langle L,V_T\rangle
+ \tfrac12\langle L,V_L\rangle_{\mathrm{reg}},\\
\mathrm{coulomb} &= \langle n_v+n_c,V_T\rangle + \langle L,V_T\rangle
+ \langle D,V_L\rangle,\\
\mathrm{madelung} &= 2E_{\mathrm{es}} - \mathrm{coulomb}.
\end{aligned}
```

### LDA-PW92 radial XC overlay

`pymuffintin.mto.mt_bdmk_xc.evaluate_xc` uses a real periodic valence
field and the same spherical number-density tables as the electrostatic
split. It requires a native build exposing `evaluate_xc_points`. Pass
nonoverlapping partition radii inside the hard spheres and a Lebedev
angular order. The result provides `energy`, `density_potential_integral`
and `evaluate(points)` for the pointwise potential, all in Hartree.

For either $F(n)=n\varepsilon_{\mathrm{xc}}(n)$ or $F(n)=nV_{\mathrm{xc}}(n)$,
let $\Delta F=F(n_v+\sum_R n_{c,R})-F(n_v)$. Integrate the smooth term
once and partition only the nonlinear difference:

```math
Q_{\mathrm{tree}}\left[F(n_v)+\left(1-\sum_R w_R\right)\Delta F\right]
+ \sum_R Q_{R,\mathrm{radial}}\left[w_R\Delta F\right].
```

The window is the complement of the regularized incomplete beta function
$I_x(6,7)$ with $x=\min(1,r^2/R^2)$ for partition radius $R$. It suppresses
the cusp in the tree integrand without truncating physical core tails.
All kernel calls use the total density appropriate to the term; the native
energy output is already an energy per volume. The pointwise potential
uses the full density regardless of the integration windows.

## MTO interpolation and periodic NMTO

`pymuffintin.mto` implements the pure-Python
[Nohara–Andersen](https://arxiv.org/abs/1604.08097) value-and-derivative
construction. `usw` builds bare
real-harmonic structure matrices, screens them by real-space cluster
inversion, evaluates unitary spherical waves, and provides the periodic Bloch
sum. `vd` forms four-energy divided differences, the four super-unitary
functions through third radial derivative, and the minimum-norm fifth-energy
constraint weights used for open structures.

`omt` constructs an overlapping-muffin-tin reference (Andersen's OMTA).
`shell` extends the radial mesh into overlapping potential shells and
back-extrapolates free waves to the hard spheres. `kink` consumes screened
slopes and the exact radial boundary energy jets exported by `libmuffintin`,
while `nmto` forms ordinary and confluent matrix divided differences,
active-channel Schur downfolding, and strict Löwdin-orthogonalized
Hamiltonians. All required square systems use `tensor.solve`/`tensor.inv`;
the V&D and NMTO constructions never replace invertibility with a
pseudoinverse.

The independent `run_nmto_scf` path uses periodic spherical-boundary Green
operators, not inverse-first finite-cluster Bloch folding. A negative-reference
lattice sum and a reciprocal resolvent correction define the same periodic
envelope for matrices and density at either sign of the interstitial energy.
Install `pymuffintin[nmto]` for FINUFFT evaluation. The explicit numerical
controls replace `minimum-cells` in `[task.scf.nmto]`:

```toml
full-potential = "regional-fft"
energy-mesh = [-0.1, 0.2]
reciprocal-cutoff = 12.6
lattice-sum-radius = 16.0
reference-energy = -1.0
matrix-angular-order = 8
# xc-angular-order = 29  # optional Lebedev algebraic exactness degree
```

The full-potential route is independent of the reference potential.
`regional-fft` is the default and currently the only executable route.
It requires a regional field layout and G vectors. Both Python and TOML
reject `mt-bdmk` and the `[task.scf.nmto.bdmk]` table before checkpoint
loading. Checkpoints record `nmto.recipe.full_potential` and
`nmto.recipe.interstitial_projection` (`raw`, previously `masked`).

These are example settings, not converged diamond parameters. The reference
energy is a numerical splitting parameter, not a shift of the physical energy
mesh. Periodic orbitals retain inactive angular continuation inside spheres,
scalar-relativistic mass-weighted flux, and radial/tangential small-component
norms. There is no sampled-overlap remapping or nonpositive-mode clipping.
The Hamiltonian receives the nonconstant interstitial and nonspherical MT
potential matrix before solving bands and occupations, including the spherical
potential acting on inactive free partial waves. `matrix-angular-order`
controls the NMTO matrix sphere quadrature. The optional
`xc-angular-order` selects the regional muffin-tin XC Lebedev algebraic
exactness degree; an explicit value must be supported and is not rounded.
When omitted, native XC chooses a rule from the output angular basis. This is
separate from `angular-points` used for the atomic-start grid. Select
`[task.scf.mixing] kind = "linear"` or
`"pulay"`; Pulay also requires `history`. Both retain the specified `beta`.

### Production recipe

For a complete input, the order of the SCF update and the meaning of the
returned histories, see [doc 06](doc/06_regional_nmto_scf.md).

`run_nmto_scf` executes exactly one construction, and every checkpoint it
writes records it as `nmto.recipe.*` annotations (see `recipe_annotations`),
so two "FP-NMTO" results can be told apart without reading the call chain.
The laboratory modules `vd` and `coulomb.*` are **not** on this path: the
density and potential live in the `libmuffintin` regional field (muffin-tin
harmonics plus interstitial Fourier components) and the Coulomb problem is
solved by the native regional solver.

The matrix correction and the OMT fit use the same unmasked interstitial
Fourier coefficients but different integration rules. This requires
`RegionalPotential.export_interstitial()` with `raw_components_version = 1`.
Using `raw_components` avoids reconstructing a discontinuous sphere mask.
The masked `components` remain the LAPW operator input. Their zero mode
also gives the integral needed for the spherical-MT reference, without
including the unphysical continuation inside the spheres:

```math
V_0 = \frac{\tilde V_{\mathrm{masked}}(\mathbf 0)}{\Theta_0},
\qquad \Theta_0 = 1 - \frac{4\pi}{3\Omega}\sum_R a_R^3.
```

`nmto.recipe.reference_constant` records `interstitial-mean` for this
choice and `continuous-l2` for OMT. Earlier checkpoints used
`interstitial-g0` for the cell-normalized value or `least-squares` for
the sampled OMT fit.

| Dimension | `reference-potential = "spherical-mt"` (default) | `reference-potential = "omt"` |
|---|---|---|
| Reference potential | spherical average inside each hard sphere, interstitial mean $V_0$ outside | one constant plus overlapping wells; inside a hard sphere the site's spherical average **plus all penetrating tails** |
| Sphere radii | one radius `a` per site plays every role: USW hard sphere, kink sphere, augmentation partition, regional-field boundary | the same `a`, plus potential radii `s >= a` that may overlap |
| Radial functions | native solve to `a`; kink jets at `a` | native solve of the well to `s`; free continuation `u0` back to `a` matching value and mass-weighted flux at `s`; kink jets from `u0` at `a` |
| Augmentation | own active partial wave inside the own hard sphere, envelope elsewhere | additionally `(u-u0)/u0(a)` on every shell, additive across overlapping shells and into other hard spheres |
| [Full-potential matrix](doc/05_full_potential_matrix.md) | subtract the spherical well between active large components; small components see the nonspherical field | with extended wells, subtract each own well against its radial ket and the complete bra; integrate shell tails on native radial panels |
| Envelope, kink matrix, NMTO order, Löwdin, density, Coulomb | periodic hard-sphere USW; unchanged | unchanged |

`fit_omt_shells` fits $V_0$ and one degree-seven polynomial per active
shell by minimizing the cell integral of the squared error in the
superposed potential. The two free modes per shell are independent of
the native mesh. See [the continuous OMT fit](doc/01_continuous_omt_fit.md)
for the endpoint constraints, field moments and regularity trade-off.

With $s=a$ there is no tail. Requested potential radii are rounded up to
the next native exponential-mesh point. Interior shell nodes are for
radial sampling and matrix quadrature, not fit knots:

```toml
[task.scf.nmto]
reference-potential = "omt"
potential-radius-scale = 1.2      # s = 1.2 a for every site, or per species:
[task.scf.nmto.potential-radii]
C = 1.75                           # bohr, keyed by the site-id prefix
```

One degree-five spline represents the large component $u$ from the first
mesh point through $s$, with $a$ an interior knot for active shells.
The origin uses one-sided five-point derivatives; the outer slope comes
from the native boundary jet and the curvature from the radial equation.
Shell augmentation subtracts the analytic free wave $u_0$ matched at $s$,
not a second interpolant. Checkpoints identify this choice with
`nmto.recipe.radial_interpolation` and the tail with `nmto.recipe.shell_fit`.

For a second-order Schrödinger NMTO, the continuum $C^4$ matching argument
requires an active shell. A step in the spherical reference at a shell-less
boundary generally leaves only $C^1$ matching. For Koelling–Harmon, the
mass-weighted flux match allows a slope change and the small-component
density ends at the outer boundary. The numerical continuity probe tests
only the density and its first two derivatives in the Schrödinger case.

The reference Hamiltonian and overlap still come from the [kink formalism](doc/03_kink_to_nmto.md),
which treats each shell function as an exact solution of its own well. In
an overlap region that is Andersen's usual OMTA approximation, of second
order in the potential overlap; the explicit matrix correction addresses the
potential, not that kinetic-energy error. Hard spheres must not overlap in
either recipe. Results carry `nmto.scf.reference_constant_hartree`, the fit
RMS `nmto.scf.reference_fit_rms_hartree`, the nearest-neighbour distance,
and the maximum hard- and potential-sphere overlap fractions;
`NmtoScfResult` keeps `reference_constant_history` and
`reference_rms_history` per iteration.

The energy mesh must cover the bands that are to be trusted. An NMTO is
exact for the reference potential only at its nodes; states far outside the
node window are extrapolated, and the OMT recipe extrapolates less gracefully
than the default one. For conduction bands add a node in the conduction
region rather than moving the valence nodes:

```toml
[task.scf.nmto]
energy-mesh = [-0.35, 0.25, 0.85]   # valence-band bottom, mid gap region, conduction
```

Historical diamond results at a fixed potential (2x2x2 probe, sampled OMT
fit, converged LAPW on the same potential as reference): with the two-node
mesh `[-0.1, 0.2]` the four lowest
conduction bands deviate by 0.34 eV RMS for the default recipe and 0.44 eV
for `omt` with `s = 1.2 a`; with the three-node mesh above they deviate by
0.18 eV and 0.12 eV, and by 0.11 eV for `omt` plus `l-max = 3`. The valence
deviation (about 0.24 eV RMS for `omt`, 0.28 eV for the default) is
insensitive to the node placement, the overlap beyond `s = 1.2 a`, `l-max`,
and every numerical cutoff; it is the minimal-basis limit against the large
non-spherical potential inside the spheres, not a discretisation error.
Potential-sphere overlaps beyond about 20% keep lowering the fit RMS without
improving any band. The kinetic-energy overlap approximation was measured by
comparing the kink-derived overlap matrix with a direct quadrature of the
orbitals: the band norms change by at most 3e-4 between `s = a` and
`s = 1.4 a`, far below the quadrature noise of the direct integrals.

The energy convention is Hartree throughout, with the wave equation written as
`(-nabla^2/2 - E) psi = 0`. The finite-cluster constant-density regression uses
all 25 real harmonics through `l_max=4` and reproduces the published Table I
interstitial-volume errors for bcc (`N_R=51`, `a=0.8t`) and diamond
(`N_R=159`, `a=0.8t`). This is a fixed-parameter Python oracle, not a Rust
production density representation.

The frozen-hydrogen OMT regression pins the checkpoint's spherical interior
and checks overlap fractions at 3.2, 4.0 and 4.8 bohr. The
frozen-hydrogen NMTO/LAPW regression compares a second-order, s-channel NMTO at
Gamma with the lowest Gamma LAPW eigenvalue exported from the same checkpoint
using `g-cutoff = 5.0 Bohr^-1`; the two differ by less than 2 mHa. These are
same-checkpoint representation-pipeline regressions, not material or cross-code
accuracy claims.

### Sampling a periodic NMTO basis

`PeriodicNmtoBasisEvaluator` in `pymuffintin.mto` is independent of
occupations. Its inputs include the reference NMTO matrices and sampled
partial waves, not bands or occupations. All point arguments are Cartesian
coordinates in bohr with shape `(point, 3)`. The index `k_index` selects
one row of `k_cartesian`.

| Method | Result |
|---|---|
| `basis_values(points, k_index)` | Interpolated large `(point, basis)` and small `(point, 4, basis)` components |
| `basis_values_and_shell_pieces(points, k_index)` | The same two arrays plus per-image `(site, indices, distances, well_large, well_small)` for reference subtraction |
| `raw_density(points, density_matrices)` | Scalar density summed over k with the evaluator's weights |
| `density(points, density_matrices)` | The same density averaged over the active crystal symmetries |

Supply `nmto_density_matrices(bands, occupations)` after diagonalizing the
corrected Hamiltonian. These matrices do not include k weights. The basis
uses the Lagrange matrices of the reference problem, which the potential
correction does not modify. Each point block shares real-space reference
layers across k and uses one single-threaded type-2 NUFFT per k for all
energy nodes.

`NmtoScfResult.represented_valence_history` records the electron count
before scaling; `projection_charge_error_history` subtracts the occupied
valence count from it. The latter includes Fourier projection error.
For a separate overlap diagnostic, `mto.full_potential.quadrature_overlap`
integrates the large and small components on the physical quadrature.
It does not replace the kink overlap. `correction_antihermitian_norm_history`
stores the Frobenius norm of the correction minus its adjoint before
projection, indexed by iteration and k point.

### MPI NMTO-SCF

Install the optional dependencies with `pip install -e ".[nmto,mpi]"` and pass
the caller's communicator explicitly:

```python
from mpi4py import MPI
from pymuffintin.mto import run_nmto_scf

result = run_nmto_scf("input.toml", comm=MPI.COMM_WORLD)
if MPI.COMM_WORLD.rank == 0:
    print(result.total_energy)
```

Run the script with, for example,
`mpiexec -n 4 python -m mpi4py run_nmto.py`. All ranks must call the solver
with the same input. Without `comm`, the ordinary serial route is used.
In MPI mode, only communicator rank 0 returns `NmtoScfResult`; other ranks
return `None`. Consume results and create restart checkpoints on rank 0.
The application owns MPI initialization/finalization and output; the solver
does not initialize a second native MPI scheduler or write checkpoints.

Rank `i % size` owns k point `i`. Owners write disjoint k-major slices,
using prefix offsets for variable plane-wave counts. MPI-3 windows hold
one copy per shared-memory domain; node leaders handle inter-node transfers.
Periodic geometry, symmetry tables and communicators live for the SCF run.
Energy samples and NMTO matrices live in iteration windows, freed after
mixing or on exit. Returned results do not borrow their storage.

Full-potential integration accumulates one partial matrix per rank and k
point. Rank zero sums them in rank order before Hermitian projection.
Density sampling partitions the point blocks independently.

Occupations use the complete weighted spectrum and a common chemical
potential. Interstitial density coefficients use the serial uniform-grid FFT,
and normalization follows the assembled global density. Scalar XC uses fixed
muffin-tin radial-shell and interstitial point blocks, independent of rank
count. Workers borrow node-shared numerical inputs and write disjoint output
blocks; rank 0 integrates the assembled arrays in their original order. Small
interstitial FFTs and Hartree construction remain local to rank 0. Core-state
searches and fixed-energy radial solves are separate rank-distributed tasks.
Only rank 0 assembles complete native potential/core objects, evaluates energy,
mixes density, and constructs the restart result. Workers do not reconstruct
complete native density or potential objects from the shared inputs.
Small spectra and result matrices are also replicated. Rank-local tensor
contractions continue through `tensor.contract` on NumPy blocks, not through
collective CTF calls inside independently scheduled tasks.

Use one native thread per MPI rank: set `OMP_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1`, `TBLIS_NUM_THREADS=1`,
`VECLIB_MAXIMUM_THREADS=1`, and `RAYON_NUM_THREADS=1` before launch. This
execution model does not require a no-GIL Python build. MPI consistency
checks are not diamond material-accuracy or scaling acceptance.

For opt-in phase measurements, pass
`timing_callback=lambda iteration, phase, seconds: print(iteration, phase, seconds)`
to `run_nmto_scf`. Only rank 0 invokes it; ordinary runs do not print timings.
Serial and MPI runs both report `radial.prepare` for spherical MT or
`radial.reference` for OMT, followed by `radial.solve`. These are part of
`nmto`; there is no separate `radial` event. Phase timings can overlap
(for example, FFT planning is part of potential preparation), so do not
sum all callbacks.
The native Python extension enables `fft-fftw` by default and requires system
FFTW libraries. On Homebrew macOS, set
`LIBRARY_PATH="$(brew --prefix fftw)/lib"` when building the extension.

The focused collective checks can be run with
`mpiexec -n 4 python -m mpi4py -m pytest tests/test_nmto_mpi.py tests/test_tensor_ctf.py -q`.
The CTF check requires its separately installed Python binding. A single
machine exercises shared-memory execution, not physical cross-node scaling.

## Tensor backend

All fixed-structure multilinear contractions in `auxiliary/` and `mbpt/`
route through `pymuffintin.tensor.contract`, an `opt_einsum`-backed IR that
compiles and caches one expression per `(subscript, operand shapes)` pair
and evaluates it with backend dispatch following the operands' own array
type. The optional `tensor.CtfBackend` uses CTF's own Python binding through
the existing `asarray`/`to_host` interface:

```python
from pymuffintin import tensor

backend = tensor.CtfBackend()  # CTF must already be installed against the same MPI
tensor.register_backend(backend)
tensor.set_backend("ctf")
a = backend.asarray(host_a)
b = backend.asarray(host_b)
c = tensor.contract("ab,bc->ac", a, b)
host_c = backend.to_host(c)
```

CTF conversions and contractions must be entered collectively by its world
with compatible shapes. Selecting a backend does not convert NumPy operands
automatically or change their rank-local contraction behavior. CTF is not
used as a second scheduler inside NMTO's rank-local work. The adapter does
not select a CTF subcommunicator or manage MPI's lifetime.

`tensor.eigh`, `tensor.solve`, `tensor.inv`, `tensor.lstsq`, and
`tensor.pinv` are host-side gather
points by declaration, not by omission: they always run on numpy arrays,
because they either lack a distributed CTF-native equivalent or a caller
depends on numpy's exact ordering. The deterministic weighted-QRCP column
selection in `auxiliary/thc.py` is not routed through `tensor` at all and
stays fully sequential and host-side because reproducible weighted-QRCP ISDF
point selection depends on its exact pivot order.

## Install

```sh
# libmuffintin's native extension, built once with maturin develop
# inside the shared venv (see libmuffintin/doc/21 Python-binding acceptance):
cd /path/to/libmuffintin/python && maturin develop

cd /path/to/pymuffintin
pip install -e ".[test]"
```

## Test

```sh
pytest tests/ -q
```

The native exchange test (`tests/test_muffintin_exchange_pipeline.py`) exercises
`libmuffintin` through `MuffintinAdapter` on the tracked hydrogen fixture. The
frozen-checkpoint MTO tests (`tests/test_mto_hydrogen_checkpoint.py`) also use
the native extension. Contributor-facing test scope and fixture interpretation
are documented in [AGENTS.md](AGENTS.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
