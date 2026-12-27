# 02. Periodic unitary spherical waves

The periodic NMTO envelope comes from a free Bloch boundary problem on the
active hard-sphere harmonics. One surface-layer solve per Bloch vector and energy
node supplies both the slope matrices and the orbitals used in real space.
For overlapping wells, [doc 01](01_continuous_omt_fit.md) supplies the
reference potential. [Doc 03](03_kink_to_nmto.md) uses the slopes to
construct the NMTO basis. [Doc 04](04_periodic_nmto_seams.md) examines
the resulting radial seams.

## 1. Formulas

### 1.1 Free Bloch resolvent and surface sources

Use Cartesian positions in bohr and energies in Hartree. The free
Hamiltonian is $H_0=-\nabla^2/2$. The physical energy node is $E$, and the
interstitial kinetic energy is $\epsilon=E-V_0$, where $V_0$ is the
background of the reference potential. The splitting energy $`\epsilon_*<0`$ is a separate
numerical parameter. It does not change $E$ or $V_0$.

The primitive cell has volume $\Omega$. Its direct lattice vectors are
$T$, and its reciprocal vectors are $G$. At fixed Cartesian Bloch vector
$k$, let $q=k+G$ and $t_q=|q|^2/2$. Away from free-resolvent poles, the
Bloch resolvent has the spectral representation

```math
\mathcal R_\epsilon(x,y)
=\frac{1}{\Omega}\sum_{G} e^{iq\cdot(x-y)}R_\epsilon(q),
\qquad R_\epsilon(q)=(t_q-\epsilon)^{-1}.
```

This follows by applying $H_0-\epsilon$ to the cell-normalized plane
waves. It defines the boundary problem for both signs of $\epsilon$;
no outgoing or standing-wave branch is selected at the node.

Let $B$ as a channel index denote a site $R_B$ and one orthonormal real
harmonic $Y_B$ of degree $\ell_B$. The hard-sphere radius is $a_B$ and is
shared by all harmonics on that site. Hard spheres do not overlap. The
source density for this channel is $Y_B(\hat r)\delta(r-a_B)/a_B^2$ on the
home sphere, with $r=|x-R_B|$. The factor $a_B^{-2}$ makes the source
pairing an angular integral, not an area integral.

Use the Bloch sum with phase $e^{ik\cdot T}$ on the image at $R_B+T$.
The resolvent of the home source automatically has this phase when
expressed as an infinite sum over real images. Its Fourier form factor
is the angular integral of the negative-sign plane wave:

```math
\begin{aligned}
F_{qB}
&=\int_{S^2} e^{-iq\cdot(R_B+a_B\omega)}Y_B(\omega)\,d\omega\\
&=4\pi(-i)^{\ell_B}e^{-iq\cdot R_B}
   Y_B(\hat q)\,\mathrm{j}_{\ell_B}(|q|a_B).
\end{aligned}
```

Here $\mathrm{j}_{\ell}$ is the standard spherical Bessel function. At
$q=0$ only the monopole survives. The active trace $\mathcal T$ projects
onto the same real harmonics on the primitive cell's hard spheres:

```math
(\mathcal T f)_A
=\int_{S^2}Y_A(\omega)f(R_A+a_A\omega)\,d\omega,
\qquad (\mathcal T e^{iq\cdot x})_A=F_{qA}^*.
```

This conjugation sets the relative phase of the target and source sites
in the boundary matrix. Orbitals at a point form a row over source
channels. Trace matrices have target channels on rows and source
channels on columns. Both use site-major ordering.

### 1.2 Negative reference layer and its projected trace

The regular radial wave $j_\ell(\epsilon,r)$ solves the free radial
equation

```math
(rf)''=\left(\frac{\ell(\ell+1)}{r^2}-2\epsilon\right)rf.
```

It approaches $r^\ell/(2\ell+1)!!$ at the origin and uses this same
leading coefficient at all energies. This removes the degree-dependent
wave-number factor of the standard spherical Bessel function. At the
negative reference set $`\kappa=\sqrt{-2\epsilon_*}`$. The decaying wave $h_\ell$ starts from
$h_0=-e^{-\kappa r}/r$ and uses the Wronskian $jh'-j'h=r^{-2}$, where
prime denotes the outward radial derivative. For a source image, put
$r_{<}=\min(r,a_B)$ and $r_{>}=\max(r,a_B)$, with $r$ measured from that
image. Its contribution to the reference layer $`W_*`$ is

```math
(W_*)_B^{T}(x)=-2 e^{ik\cdot T}Y_B(\hat r)
  j_{\ell_B}(\epsilon_*,r_{<})h_{\ell_B}(\epsilon_*,r_{>}).
```

The wave is continuous at the source. Integrating the radial equation
through the source gives $-a_B^2[f']/2=1$ for its radial amplitude.
This fixes the factor $-2$ with the stated Wronskian. The coincident-image
self trace is diagonal with entries $`-2j_*h_*`$ at the sphere radius.

For a noncoincident image use $d=R_A-R_B-T$, from the source to the
target. Nonoverlap permits the exterior source wave on the whole target
sphere. Define $\mathcal G_{ABc}$ as the angular integral of $Y_A Y_B Y_c$.
The translation coefficient in the real harmonic basis is

```math
H_{AB}^{T}
=4\pi e^{ik\cdot T}\sum_{c}(-1)^{\ell_B-\ell_c}
 \kappa^{\ell_A+\ell_B-\ell_c}\mathcal G_{ABc}
 h_{\ell_c}(\epsilon_*,|d|)Y_c(\hat d).
```

Only nonnegative even powers of $\kappa$ occur. To see the sign and
power, define the solid harmonic $\mathcal Y_L(d)=|d|^{\ell_L}Y_L(\hat d)$.
Projecting a smooth free solution $f$ on the target sphere yields
$4\pi j_{\ell_A}(\epsilon_*,a_A)\mathcal Y_A(\nabla)f(R_A)$.
This follows by expanding the sphere's plane wave in harmonics and using
the free Helmholtz equation. The source radial harmonic is
$(-1)^{\ell_B}\mathcal Y_B(\nabla)h_0$. Expand the product of the two
solid harmonics with Gaunt coefficients. Each term of degree $\ell_c$
has the remaining power in $\Delta^{(\ell_A+\ell_B-\ell_c)/2}$.
On $h_0$ away from the source, $\Delta h_0=\kappa^2 h_0$. Converting the
remaining solid differential operator back to a radial harmonic gives
$(-1)^{\ell_c}$ and $h_{\ell_c}Y_c$.

Let $`J_*`$ and $`H_*`$ denote the diagonal regular and decaying radial factors
on the spheres. In the bare matrix $H$, add the noncoincident translations and
the diagonal $P$, where $P_{AA}=(-1)^{\ell_A}\kappa^{2\ell_A+1}$.
Writing $`N_*=H_*-P J_*`$ gives the trace as

```math
B_*=\mathcal T W_*=-2\bigl(J_* H J_*+J_*N_*\bigr).
```

The two diagonal terms combine to the physical self trace $`-2J_*H_*`$.
The optionally retained first energy moment differentiates this trace
and layer **before** normalization. In each translation term, differentiate
both $h_{\ell_c}$ and $\kappa^p$ with $p=\ell_A+\ell_B-\ell_c$.
At the reference, $\dot\kappa=-1/\kappa$ and
$`\partial_\epsilon\kappa^p=p\kappa^p/(2\epsilon_*)`$. Apply the product
rule to the self term and to both radial factors of each translated
term. It follows that $`\dot B_*=\mathcal T\dot W_*`$ on the same image set.

### 1.3 Split at the node and normalization

Write $`\delta=\epsilon-\epsilon_*`$ and $`R_*=R_{\epsilon_*}`$.
Retain either the reference alone or the reference and its linear energy
moment. Their residual weights and derivatives at fixed $`\epsilon_*`$ are

```math
\begin{aligned}
\text{reference:}\quad
 U_\epsilon &= W_*, & d_\epsilon &= \delta R_\epsilon R_*,
 & \dot d_\epsilon &= R_\epsilon^2,\\
\text{first moment:}\quad
 U_\epsilon &= W_*+\delta\dot W_*, & d_\epsilon &= \delta^2 R_\epsilon R_*^2,
 & \dot d_\epsilon &= \delta R_\epsilon R_*(R_\epsilon+R_*).
\end{aligned}
```

Indeed $`R_\epsilon-R_*=\delta R_\epsilon R_*`$, and subtracting
$\delta R_*^2$ leaves $`\delta^2 R_\epsilon R_*^2`$. The derivative of
$R_\epsilon$ is $R_\epsilon^2$, not $-R_\epsilon^2$. The last derivative
is the factored difference $`R_\epsilon^2-R_*^2`$. Both splits represent
the same resolvent in the infinite-cutoff limit. They need not give
identical results at finite cutoffs.

Use real images with $|T|\le R_{\mathrm{lat}}$ and reciprocal modes with
$|k+G|\le q_{\mathrm{max}}$. With both sets held fixed at this $k$, define

```math
\begin{aligned}
W_\epsilon(x)&=U_\epsilon(x)
  +\Omega^{-1}\sum_q e^{iq\cdot x}d_\epsilon(q) F_{q\bullet},\\
B_\epsilon&=\mathcal T U_\epsilon+
  \Omega^{-1}F^\dagger\,\mathrm{diag}(d_\epsilon)F,\\
\dot B_\epsilon&=\mathcal T\dot U_\epsilon+
  \Omega^{-1}F^\dagger\,\mathrm{diag}(\dot d_\epsilon)F,\\
B_\epsilon C_\epsilon&=I,\qquad
\Phi_\epsilon(x)=W_\epsilon(x)C_\epsilon.
\end{aligned}
```

Here $\mathcal T U_\epsilon$ is $`B_*`$ or $`B_*+\delta\dot B_*`$, and its
energy derivative is zero or $`\dot B_*`$, respectively. The same split in
the matrix and point layer gives $\mathcal T\Phi_\epsilon=I$, including at
finite cutoffs on the primitive-cell spheres, up to numerical error.
The boundary condition is projected onto active harmonics. It does not
remove the inactive angular components of the point evaluator.

### 1.4 Slope, derivative and finite-cutoff consistency

Let $D_a=\mathrm{diag}(a_A)$ and write $J$ and $J_r$ for the diagonal
regular radial values and radial derivatives at the **node** energy on
the hard spheres. The ideal interior active trace propagates as
$j_\ell(\epsilon,r)/j_\ell(\epsilon,a)$. Its inside derivative is therefore
$J_r J^{-1}$. The exterior derivative adds the surface-layer jump
$-2D_a^{-2}C_\epsilon$. Multiplication by the row radius gives the
dimensionless slope $S_\epsilon$ used for kink matching:

```math
\begin{aligned}
S_\epsilon &= D_a J_r J^{-1}-2D_a^{-1}C_\epsilon,\\
\dot C_\epsilon&=-C_\epsilon\dot B_\epsilon C_\epsilon,\\
\dot S_\epsilon &=D_a\bigl(\dot J_r J^{-1}-J_r\dot J J^{-2}\bigr)
  +2D_a^{-1}C_\epsilon\dot B_\epsilon C_\epsilon.
\end{aligned}
```

The derivative follows from differentiating $B_\epsilon C_\epsilon=I$.
In the kink construction, differentiation in $E$ at fixed $V_0$ is
the same as differentiation in $\epsilon$. Radius weighting acts on
rows; it does not commute with the inverse trace. For a symmetric image
cutoff and real energies, $B_\epsilon$ is Hermitian and the flux-weighted
slope $D_a S_\epsilon$ is Hermitian. The unweighted slope need not be
Hermitian for unequal radii.

At finite cutoffs, the retained Fourier part is smooth. The reference
layer supplies the derivative jump, and its first energy moment has
zero jump because the source strength is energy independent. Thus the
normalization and the stated jump on a retained source agree between
the matrix and the evaluated envelope. The finite interior trace need
not solve the node-energy Helmholtz equation. The slope matrix uses
the **analytic** regular continuation, not a differentiation of the
truncated point evaluator. A finite list cut off by $|T|$ is also not
exactly Bloch covariant under translation of the evaluation points.
These are separate truncation effects; see [doc 04](04_periodic_nmto_seams.md)
for their relevance to radial seams.

## 2. Algorithm

1. For one Bloch vector, enumerate the real images and shifted reciprocal
   modes. Build the angular form factors and the negative-reference trace.
   For the first-moment split, also form the analytic real-trace derivative.
2. At each node, evaluate the factored reciprocal residual and its
   derivative. Form the trace and solve the square unit-trace problem.
   Use that inverse trace and its derivative for the slope data.
3. For each block of Cartesian points, evaluate the reference layer and,
   if needed, its moment. Sum the smooth correction for all nodes at one
   Bloch vector with a type-2 nonuniform FFT, then add the normalized real layer.
   Transform the integer $G$ modes, not $k+G$; restore the Bloch phase
   with $e^{ik\cdot x}$ at the original points.

For the transform, an equivalent way to apply the factored residual is
to store the unsubtracted resolvent coefficients $`R_\epsilon F C_\epsilon/\Omega`$.
Scale each mode by $\delta R_*$ for the reference split, or by
$`(\delta R_*)^2`$ for the first-moment split. These are precisely the
reciprocal weights of the boundary problem. The unsubtracted coefficients
are not the coefficients to transform and add to the real layer directly.

## 3. Implementation

| Production object | Binding |
|---|---|
| Hard-sphere geometry and one Cartesian Bloch vector | [`PeriodicUswGeometry`](../src/pymuffintin/mto/periodic.py) takes lattice rows, Cartesian sites, hard-sphere radii, and the real harmonic list. `g_cutoff` bounds `k + G`; `lattice_radius` bounds `T`. |
| Negative-reference matrices and radial factors | `PeriodicUswGeometry._reference_bare` builds Gaunt-weighted translations. `reference_boundary`, `reference_regular`, and `reference_hankel` are shared across nodes at this geometry. `ReferenceMoment` adds the unnormalized derivatives in `first-moment` mode. |
| Node solve and matrix output | `PeriodicUswGeometry.sample` returns `PeriodicUswSample`, with `slope`, `slope_derivative`, `boundary_inverse`, and the unsubtracted `fourier_coefficients` of shape `(mode, basis)`. A zero denominator on a retained mode raises a free-resolvent pole error. The boundary inverse uses a square solve, not a pseudoinverse. |
| Real point layer | `PeriodicUswGeometry.reference_values` returns `(point, basis)` in `reference` mode or `(2, point, basis)` in `first-moment` mode, ordered as value and energy derivative. Passing a Cartesian Bloch mesh adds a leading `k` axis. |
| Node point values | `evaluate_energy_nodes` returns `(node, point, basis)`. It packs all nodes at one $k$ into one positive-sign FINUFFT type-2 call and applies the same inverse trace to the real-space layer. `PeriodicUswSample.evaluate` returns the single-node `(point, basis)` slice. |

[`NmtoScfSettings`](../src/pymuffintin/mto/scf.py) reads
`reciprocal-cutoff`, `lattice-sum-radius`, and `reference-energy` from
`[task.scf.nmto]`. The cutoffs must be positive and the reference energy
negative. `usw-split` defaults to `reference`; `first-moment` is the other
implemented choice. The lattice data and the split are fixed for the
SCF run. `_prepare_periodic_basis` builds the geometry on the selected
Bloch mesh, sharing its arrays via `PeriodicUswArrays` in the MPI path.
Each iteration subtracts the current `interstitial_zero` from the
physical mesh before `_periodic_samples` solves the free node problems.

`_periodic_nmto_results` passes the slopes, their derivatives, the
physical energy mesh, and the radial boundary jets to `build_kink_mesh`.
[`PeriodicNmtoBasisEvaluator`](../src/pymuffintin/mto/periodic_density.py)
uses those same node samples for augmentation and interpolation in the
full-potential matrix and the density. A real-layer block can be shared
across nodes and Bloch vectors because only its translation phases
depend on $k$.
