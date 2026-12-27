# 05. Full-potential matrix correction for periodic NMTOs

Direct quadrature adds the scalar regional potential correction to the
reference kink Hamiltonian. It keeps the kink overlap, the orbital
interpolation, and the reference kinetic operator unchanged. The correction
uses the reference potential of each orbital piece, not the residual of the
superposed well fit.

## 1. Formulas

### 1.1 Physical field and reference wells

Use the notation of [doc 01](01_continuous_omt_fit.md). In a cell of volume
$\Omega$, the nonoverlapping hard spheres have radii $a_R$. The physical
potential $V$ is the unmasked Fourier field $U$ in the interstitial $I$
and the local harmonic field $M_R$ inside each hard sphere. The spherical
part is $`S_R=M_{R,00}/\sqrt{4\pi}`$.

The periodic envelope uses the constant $V_0$. With the spherical
muffin-tin reference, $V_0$ is the interstitial volume average of $U$.
With overlapping muffin tins (OMT), the fit supplies $V_0$ and the radial
tail $v_R$ on the shell $`a_R<r\le s_R`$. The own radial equation uses
$S_R$ inside the hard sphere and $V_0+v_R$ in its shell. The physical
field still changes representation at $a_R$, not at $s_R$.

### 1.2 Orbital pieces and scalar metric

Fix a Bloch vector $k$. The envelope is the periodic free-wave solution
of [doc 02](02_periodic_spherical_waves.md). At each energy node, the
hard-sphere augmentation replaces only the selected regular partial
waves of the envelope. It leaves the rest of the envelope in place. In a
shell, add the difference between the radial solution and its analytic
free continuation. See [doc 04](04_periodic_nmto_seams.md#11-the-represented-orbital)
for the piecewise large-component formula and its Bloch image phases.

For each active site and angular channel at node $i$, let $u_i$ and
$q_i$ be the physical large and radial small functions, with the factor
$1/r$ already included. The boundary normalization $b_i$ is the large
solution at $a_R$, or its free continuation at $a_R$ for an extended well.
For a real tesseral orbital harmonic $Y_L$, the well terms at the radial
knots are

```math
\frac{u_i}{b_i}Y_L,\qquad
\frac{1}{b_i}
\begin{pmatrix}
q_i Y_L\\
c^{-1} m_i^{-1}\, u_i\,r^{-1}\nabla_{\mathbb S^2}Y_L
\end{pmatrix}.
```

Here $m_i^{-1}$ is the native inverse-mass factor and $c$ is the speed
of light. The gradient is the Cartesian tangential gradient on the unit
sphere. The radial small term and the three tangential amplitudes form
the scalar Koelling–Harmon metric. They are not four Dirac spinor
components. Schrödinger channels have no small amplitudes. Off the radial
knots the evaluator interpolates the radial factors, including the
tangential prefactor, before angular assembly.

Apply the node Lagrange matrices from [doc 03](03_kink_to_nmto.md) to
the orbital pieces in the same site and channel order as the reference
matrices. Denote the full large row by $\psi$ and the four small rows by
$\sigma$. Use $\Psi$ for the stack of these five rows. A scalar matrix
element uses $\Psi^\dagger\Psi=\psi^\dagger\psi+\sigma^\dagger\sigma$;
there are no mixed large–small products. The node sum occurs before this
product, so different energy and angular channels can contribute to one
matrix element.

Let $\mathcal A_R$ be the active well piece on the home hard sphere
$H_R$. Let $\mathcal W_R$ be the well piece on the home shell $A_R$.
The shell contraction selects kets by site and sums the matching images
returned at those points. Both pieces use the normalized *radial
solution*, not the large-component difference used to augment the envelope.

### 1.3 Subtraction by region

With at least one extended well, start from $V-V_0$ on the complete
orbital. To obtain $V-S_R$ on the own hard-sphere radial ket, subtract
$`(S_R-V_0)\mathcal A_R`$. To obtain $V-V_0-v_R$ on a shell radial ket,
subtract $v_R\mathcal W_R$. The bra is the complete orbital in each
case. The raw matrix is the quadrature of

```math
\begin{aligned}
\Delta H_{\mathrm{raw}}={}&
  \int_I \Psi^\dagger(U-V_0)\Psi\,d^3x
  +\sum_R\int_{H_R}\Psi^\dagger(M_R-V_0)\Psi\,d^3x\\
 &-\sum_R\int_{H_R}\Psi^\dagger(S_R-V_0)\mathcal A_R\,d^3x
  -\sum_R\int_{A_R}\Psi^\dagger v_R\mathcal W_R\,d^3x .
\end{aligned}
```

Use one primitive cell for the interstitial and one home domain per site
for each sphere and shell integral. For exact Bloch waves the image
phases cancel under a common translation. At finite real-space cutoff
the home domains fix the evaluation coordinates (see doc 02). Shells
can overlap one another or enter another site's hard sphere. Evaluate
the complete orbital at every point, including both augmentations, but
subtract each shell well only against radial kets from its own site.
Subtracting the sum of all tails against all kets would also change the
free envelope and the other sites' radial pieces.

Without extended wells, the hard-sphere subtraction uses the active
large row $\alpha_R$ on both sides. The small row stack $\sigma_R$ exists
only inside its own hard sphere and sees the difference $M_R-S_R$.
The quadrature in this branch is

```math
\begin{aligned}
\Delta H_{\mathrm{raw}}={}&
 \int_I \psi^\dagger(U-V_0)\psi\,d^3x\\
 &+\sum_R\int_{H_R}\big[
 \psi^\dagger(M_R-V_0)\psi
 -\alpha_R^\dagger(S_R-V_0)\alpha_R
 +\sigma_R^\dagger(M_R-S_R)\sigma_R\big]\,d^3x .
\end{aligned}
```

The first hard-sphere term includes inactive free partial waves. A
spherical physical field can therefore still give a correction. The
hard-sphere contraction in this branch is not obtained by just dropping
the shell integral from the complete-bra expression above.

### 1.4 Corrected Hamiltonian

The complete-bra and piece-specific-ket subtractions need not give a
Hermitian raw matrix on the chosen quadrature. Project each $k$ matrix
before use:

```math
\begin{aligned}
\Delta H &= \tfrac12(\Delta H_{\mathrm{raw}}+\Delta H_{\mathrm{raw}}^\dagger),\\
H &= H_{\mathrm{ref}}+\Delta H,\qquad S=S_{\mathrm{ref}},\\
H_{\mathrm{L}} &= H_{\mathrm{ref,L}}+T^\dagger\Delta H T,
\qquad T=S_{\mathrm{ref}}^{-1/2}.
\end{aligned}
```

Use the original Löwdin transformation $T$. Do not substitute a sampled
overlap or feed the correction back into the kink matrices.

## 2. Algorithm

The branch depends on whether **any** well extends beyond its hard
sphere, not on the name of the reference. An OMT fit without extended
wells uses the same contraction as the spherical reference.

```mermaid
flowchart TD
    A["Prepare interstitial and hard-sphere weights"] --> B{"Any extended well?"}
    B -->|No| C["Interstitial: large component only"]
    C --> D["Hard spheres: active–active subtraction and separate small-component term"]
    B -->|Yes| E["Interstitial and hard spheres: contract all components"]
    E --> F["Subtract the own radial ket in each hard sphere"]
    F --> G["Subtract radial kets on each overlapping shell"]
    D --> H["Sum blocks separately for each Bloch vector"]
    G --> H
    H --> I["Hermitize and update both Hamiltonians"]
```

### 2.1 Interstitial

Reconstruct the unmasked Fourier field on a half-shifted uniform cell
grid. For reciprocal integer labels $g_j$, use
$`N_j=2\max_g\lvert g_j\rvert+3`$ points along axis $j$. Fractional grid
coordinates are $`(n_j+\tfrac12)/N_j`$. Before the inverse Fourier
transform, multiply the coefficients by the shift phase
$`\exp(i\pi\sum_j g_j/N_j)`$. Keep only the points outside all periodic
hard spheres, with weight $`\Omega/\prod_j N_j`$ per point. This point
selection supplies the interstitial mask.

### 2.2 Hard spheres and shells

Sample each hard sphere at the exported native radial knots. Multiply
each native $dr$ weight by $r^2$. The weights cover the sampled radial
interval only. Take $n_\theta$ Gauss–Legendre nodes in $\cos\theta$
and $2n_\theta$ equally spaced azimuths. With the angular product
weights, form the three scalar weights for $M_R-V_0$, $S_R-V_0$, and
$M_R-S_R$ at each point.

On each extended shell apply a three-node Gauss–Legendre rule to every
interval of the shell radial mesh. Use the same angular grid and multiply
the product weight by $r^2v_R(r)$. Do not mask shell points in hard
spheres or divide weights among overlapping shells.

## 3. Implementation

| Stage | Production binding |
| --- | --- |
| Regional field | [RegionalPotentialField.from_export](../src/pymuffintin/mto/full_potential.py) reads libmuffintin `RegionalPotential.export_interstitial()` with `raw_components_version = 1`. It takes the scalar row of `raw_components` and the scalar muffin-tin coefficients. The angular tag selects the potential's harmonic convention, independently of the real orbital harmonics. |
| Reference and radial data | [sample_nmto_radials](../src/pymuffintin/mto/potential.py) uses the current potential. With `spherical-mt`, `interstitial_reference_constant` divides the masked scalar zero mode by the interstitial volume fraction. With `omt`, `fit_omt_radial_wells` supplies the constant and shell tails. The solver uses the same interior monopoles in either case. |
| Quadrature | [sample_potential_fields](../src/pymuffintin/mto/full_potential.py) builds `PotentialSamples` using `NmtoScfSettings.matrix_angular_order`. `_prepare_full_potential_quadrature` forms the signed regional weights. `_shell_quadrature` forms the separate tail weights. |
| Orbital values | [PeriodicNmtoBasisEvaluator](../src/pymuffintin/mto/periodic_density.py) returns large values in `(point, basis)` order and small values in `(point, 4, basis)` order. For shell subtraction, `basis_values_and_shell_pieces` also returns radial kets and their point indices by site. `_active_sphere_values` in `full_potential.py` builds the own hard-sphere radial pieces directly at the native knots. |
| Raw matrix | `raw_full_potential_corrections` returns complex matrices in `(k, basis, basis)` order, with no averaging over $k$. Under MPI, rank zero prepares the regional weights. Ranks accumulate blocks, then rank zero sums the partial matrices in rank order and broadcasts the result. |
| Corrected matrix | [_solve_nmto_iteration](../src/pymuffintin/mto/scf.py) applies the Hermitian projection and updates `NmtoResult.hamiltonian` and `NmtoResult.lowdin.hamiltonian`. The original overlap and Löwdin transformation are reused. The corrected eigensystem and its use in the SCF loop are covered by [doc 06](06_regional_nmto_scf.md). |
