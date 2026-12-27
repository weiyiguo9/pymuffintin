# 04. Radial seams of periodic NMTO orbitals and density

The hard sphere and the potential sphere have different third derivative
defects in the original split. A finite Fourier remainder misses a
surface term at the hard sphere. At the potential sphere the interpolated
radial wave leaves the free continuation with the wrong higher derivatives. Neither fact
determines the fifth derivative or the cost of approximating the density.

For the periodic layer and its projected trace see [doc 02](02_periodic_spherical_waves.md).
[Doc 03](03_kink_to_nmto.md) derives the kink cancellation for general
interpolation order; here the three-node case isolates the radial jumps.

## 1. Formulas

### 1.1 The represented orbital

Use Hartree and bohr, $[f]=f(r^+)-f(r^-)$, outward radial differentiation
at fixed direction, and the own well of [doc 01](01_continuous_omt_fit.md).
Assume $0<a<s$, active Schrödinger channels and three distinct energy
nodes. Take a local trace across **one** sphere, with the touching image
present and the periodic chart fixed. At a crossing, hold the other
branches fixed; a ray crossing several interfaces is a separate problem.

At fixed Bloch vector $k$ write $\epsilon_i=E_i-V_0$, $q=k+G$,
$t_q=|q|^2/2$, $R_i=(t_q-\epsilon_i)^{-1}$ and
$`\delta_i=\epsilon_i-\epsilon_*`$. The negative splitting energy
$`\epsilon_*`$ is not the reference constant $V_0$. Let $F$ contain the
Fourier surface factors, $B_*$ the projected real layer trace, and
$C_i$ the inverse boundary matrix. For retained modes in the default split,

```math
\begin{aligned}
B_i &= B_*+\Omega^{-1} F^\dagger
  \,\mathrm{diag}(\delta_i R_i R_*) F,\qquad C_i=B_i^{-1},\\
\Phi_i(x) &= W_*(x)C_i+
  \Omega^{-1}\sum_q e^{iq\cdot x}\delta_i R_i R_* F_q C_i .
\end{aligned}
```

Rows of orbitals multiply matrices on the **right**. For one source
image $(R,T)$ let $Y$ denote its row of real harmonics, including
$e^{ik\cdot T}$ and zeros on other sites. Its part of $`W_*`$ is
$`-2Y j_*(r_{<})h_*(r_{>})`$, with $r_{<}=\min(r,a)$ and $r_{>}=\max(r,a)$.
The regular and decaying waves have $jh'-j'h=1/r^2$. Radial factors
on the source channels are diagonal. Write $\tilde u_i$ for the one
large-component spline across the entire mesh and $b_i=u_{0i}(a)$
for normalization by the analytic free continuation from $s$.
The own contribution beyond the envelope is

```math
A_i(r)=
\begin{cases}
 \tilde u_i(r)/b_i-j_i(r)/j_i(a),&r\le a,\\
 (\tilde u_i(r)-u_{0i}(r))/b_i,&a<r\le s,\\
 0,&s<r .
\end{cases}
\qquad
\psi(x)=\sum_i\left(\Phi_i(x)+\sum_{R,T}Y_{RT} A_{i,RT}(r_{RT})\right)L_i .
```

The full envelope remains inside. Overlapping shell images add, even
inside another hard sphere. In taking a local jump the other smooth
terms cancel from the orbital difference, **not** from the density
contraction. All formulas below suppress the common $Y$ on jump rows.

### 1.2 Hard sphere: two energies and a radial knot

Define the slope jumps of the layer, of the free subtractions and of
their sum, respectively, by

```math
J_i=-2a^{-2}C_i,\qquad
U_i=j'_i(a)/j_i(a)-u'_{0i}(a)/b_i,\qquad
T_i=J_i+U_i=2a^{-2}K_i .
```

The first equality follows from the Wronskian. The last uses the slope
matrix $a j'_i/j_i-2a^{-1}C_i$ and the free inverse mass $1/2$ in
the kink matrix $K_i$. Powers of $a$ act rowwise. The finite Fourier
sum is a trigonometric polynomial with no jumps. The common spline
cancels through order four only.

For $w_i=1/\prod_{j\ne i}(E_i-E_j)$ set
$D=\sum_i w_i K_i^{-1}$ and $L_i=K_i^{-1}w_iD^{-1}$. Then

```math
\sum_i \epsilon_i^m K_i L_i =
\begin{cases}
0,&m=0,1,\\
D^{-1},&m=2 .
\end{cases}
```

Indeed the scalar divided difference annihilates constants and linear
functions and returns one on a monic quadratic. No matrix commutation
is assumed.

A continuous pair of free waves at energy $\epsilon$ with slope jump
$d$ has derivative jumps $p_m(\epsilon)d$. Put $y=rf$ and
$Q=\ell(\ell+1)/r^2-2\epsilon$. Differentiate $y''=Qy$ with $[y]=0$,
$[y']=ad$ and divide back by $r$. At $r=a$,

```math
\begin{aligned}
p_1&=1,\qquad p_2=-2/a,\\
p_3&=Q+6/a^2,\qquad p_4=2Q'-4Q/a-24/a^3,\\
p_5&=Q^2+3Q''-10Q'/a+20Q/a^2+120/a^4 .
\end{aligned}
```

The two free subtractions run at $\epsilon_i$ but the layer runs at
$\epsilon_*$. For derivative orders $m=3,4,5$ define jump rows
$F_m,B_m$ (distinct from the surface factors and boundary matrices)
and a radial jump $R_m^a$:

```math
\begin{aligned}
F_m &= \sum_i \big(p_m(\epsilon_*)-p_m(\epsilon_i)\big)J_i L_i,\\
B_m &= \sum_i p_m(\epsilon_i)T_i L_i,\qquad
R_m^a = \sum_i [\tilde u_i^{(m)}]_a\, b_i^{-1} L_i,\\
[\psi^{(m)}]_a &= F_m+B_m+R_m^a .
\end{aligned}
```

Here $F_m$ is the **missing node layer** at finite Fourier cutoff, not
a jump of the retained Fourier modes. $B_m$ is the kink intrinsic to the
energy interpolation with a node-energy layer. Both use the actual
finite matrices. Value, slope and curvature match. In particular,

```math
\begin{aligned}
[\psi^{(3)}]_a&=F_3=2\sum_i\delta_i J_iL_i,\\
[\psi^{(4)}]_a&=F_4=-(4/a)F_3,\\
[\psi^{(5)}]_a&=F_5+8a^{-2}D^{-1}+R_5^a .
\end{aligned}
```

Only the quadratic coefficient of $p_5$ survives in $B_5$. The **current**
$F_5$ includes the linear part of $p_5$ as well. At any simple interior
quintic knot a fifth jump is possible, not mandatory. It is the difference
of adjacent constant fifth derivatives; the knot at $a$ is no exception.

A first energy moment in the unnormalized real layer replaces $`W_*`$
by $`W_*+\delta_i\partial_\epsilon W_*`$. The reciprocal residual becomes
$`\delta_i^2 R_i R_*^2`$; the trace and its energy derivative must use
the identical split. This removes $F_3,F_4$ and leaves

```math
F_5^{\mathrm{moment}}=-4\sum_i \delta_i^2 J_i L_i .
```

Two distinct negative references with linear interpolation instead give
$-4\sum_i(\epsilon_i-\alpha)(\epsilon_i-\beta)J_iL_i$.
Neither negative reference can be a positive node. That does **not**
exclude cancellation after summation or density contraction. Exact
node layers, or retaining the second moment as well, remove this
representation term through five. For the ordinary NMTO construction
a fourth distinct energy node annihilates the quadratic kink moment;
it does not repair the other terms. These statements concern identities,
not the numerics of a recalculated basis.

#### First moment at finite cutoffs

Use a star dot for the energy derivative of a reference quantity
**before** normalization, and a node dot for differentiation in
$\epsilon_i$ with $\epsilon_*$ fixed. Factor the residual rather than
subtract nearly equal resolvents:

```math
\begin{aligned}
d_i&=R_i-R_*-\delta_iR_*^2=\delta_i^2 R_iR_*^2,\\
\dot d_i&=R_i^2-R_*^2=\delta_i R_i R_* (R_i+R_*),\\
B_i&=B_*+\delta_i\dot B_*+
 \Omega^{-1}F^\dagger\,\mathrm{diag}(d_i)F,\\
\dot B_i&=\dot B_*+\Omega^{-1}F^\dagger\,\mathrm{diag}(\dot d_i)F,\\
C_i&=B_i^{-1},\qquad \dot C_i=-C_i\dot B_i C_i,\\
S_i&=a j'_i(a)/j_i(a)-2a^{-1}C_i,\\
\dot S_i&=a\frac{\dot j'_i(a)j_i(a)-j'_i(a)\dot j_i(a)}{j_i(a)^2}
          +2a^{-1} C_i\dot B_i C_i,\\
\Phi_i(x)&=\left(W_*(x)+\delta_i\dot W_*(x)
 +\Omega^{-1}\sum_q e^{iq\cdot x}d_i F_q\right)C_i .
\end{aligned}
```

The divided difference of $B$ at two nodes has the same real term
$`\dot B_*`$ and reciprocal weight $`R_i R_j-R_*^2`$. Neither derivative
can replace $`\dot B_*`$ by a truncated Fourier sum of $`R_*^2`$.
At $\delta_i=0$ the two splits agree in value, not generally in node
derivative. For each image

```math
\dot W_*=-2Y\left(\dot j_*(r_{<})h_*(r_{>})
                     +j_*(r_{<})\dot h_*(r_{>})\right).
```

The Wronskian is energy independent, so the differentiated source has
zero slope jump. At order $m$ the missing-layer coefficient is now
$`p_m(\epsilon_*)+\delta_i\dot p_m(\epsilon_*)-p_m(\epsilon_i)`$.
This vanishes **at each node** for $m=3,4$ and equals $-4\delta_i^2$
at five. The intrinsic terms through four still require the three-node
moments. Differentiating a normalized orbital instead would also
differentiate its source strength.

#### Differentiating the finite real trace

Write $\kappa=\sqrt{-2\epsilon_*}$, $\dot\kappa=-1/\kappa$.
For row $A$, column $B$ and translated angular channel $c$ define
$p=\ell_A+\ell_B-\ell_c$. In the bare matrix $H$, the self term is
$P_\ell=(-1)^\ell\kappa^{2\ell+1}$ on the diagonal. Each nonzero
displacement $d=R_A-R_B-T$ contributes

```math
\begin{aligned}
H_{AB}^{Tc}&=g_{ABc} \kappa^p h_c(|d|),\\
\dot H_{AB}^{Tc}&=g_{ABc}\kappa^p
 \left(\dot h_c(|d|)+\frac{p}{2\epsilon_*}h_c(|d|)\right),\\
g_{ABc}&=4\pi(-1)^{\ell_B-\ell_c}
 \mathcal G_{ABc}Y_c(\hat d)e^{ik\cdot T},\qquad
\dot P_\ell=\frac{2\ell+1}{2\epsilon_*}P_\ell .
\end{aligned}
```

Here $\mathcal G$ is the real Gaunt integral; retain nonnegative even
$p$. With diagonal factors $j,h$ evaluated on the source spheres,
$n=h-Pj$ and $\dot n=\dot h-\dot Pj-P\dot j$,

```math
B_*=-2(jHj+jn),\qquad
\dot B_*=-2(\dot jHj+j\dot Hj+jH\dot j+\dot j n+j\dot n).
```

In particular the two self terms combine to $-2jh$ and their derivatives
to $-2(\dot jh+j\dot h)$. The regular series term of order $k$ in
energy differentiates with multiplier $k/\epsilon_*$; for the decaying
wave $h_0=-e^{-\kappa r}/r$ and $\dot h_0=-e^{-\kappa r}/\kappa$.
Differentiate the recurrence for higher degrees, including its powers
of $\kappa$. At the center only $j_0(0)=1$ survives, with zero energy
derivative.

At fixed angular degree the real derivative thus carries an extra
factor of order distance in the far field. Truncating translations
by $|T|$ is not truncating by source distance: the displacement of
the target within or beyond the cell matters. Use identical images
for the trace and point layer, include every touching source, and
check omitted images and Bloch wrap separately from the finite-mode
identity. A finite translation list is not exactly Bloch covariant.

### 1.3 Potential sphere and the radial split at both seams

At $s$ the layer is smooth. Only the shell terminates:

```math
[\psi^{(m)}]_s=R_m^s=
\sum_i \big(u_{0i}^{(m)}(s)-\tilde u_i^{(m)}(s^-)\big)b_i^{-1}L_i,
\qquad m=3,4,5 .
```

The sampled value, native slope and ODE curvature match the free
continuation in this Schrödinger case. For the continuous well $V$
use $Q=\ell(\ell+1)/r^2+2(V-E_i)$. With $y=ru$,

```math
y^{(n+2)}=\sum_{j=0}^{n}\binom{n}{j}Q^{(j)} y^{(n-j)} .
```

The pins in doc 01 match $V,V',V''$. Thus the ODE solution extended
across either seam matches through four. Only $Q'''$ can jump in the
fifth derivative, giving $[u^{(5)}]=2[V''']u$. Use the own radial
well, not the sum of neighboring tails:

```math
[V''']_a=v'''(a^+)-S'''(a^-),\qquad [V''']_s=-v'''(s^-).
```

For a reproducible **fixed-data** split, evaluate the ODE jump with the
stored value at $`b\in\{a,s\}`$ and use the clamped MT interpolation
convention of doc 01 for $S$. Define

```math
M_3^b=M_4^b=0,\qquad
M_5^b=2[V''']_b\sum_i \tilde u_i(b)b_i^{-1}L_i,\qquad
I_m^b=R_m^b-M_m^b .
```

The three sources are representation ($F_m+I_m^a$ at $a$, $I_m^s$
at $s$), basis ($B_m$ at $a$ only), and model ($M_m^b$).
The latter is an ODE benchmark, **not** an extra jump to add to the
measured spline. At $a$ the interior third derivative is not itself
pinned; a different reconstruction shifts $M_5^a$ and $I_5^a$ oppositely.
The radial solver receives samples, not the continuous polynomial.
$I_m^b$ includes both the interpolation of the supplied values and any
inconsistency of those values and jets with the continuous ODE. In this
fixture the native potential midpoint rule accounts for most of the
sample mismatch (section 3.3). This additive decomposition
does not identify the causal response to changing a fitted well.

### 1.4 Density: mixed products matter

Let $\psi_j=\partial_r^j\psi$ for $j=0,1,2$ denote the common full traces.
Let $d_m$ be the orbital jump of **one** source including $Y$. Define
$`\langle d,u\rangle=2\,\mathrm{Re}\sum_k w_k d_k P_k u_k^\dagger`$,
with unweighted occupied matrices $P_k$ and Brillouin weights $w_k$.
Apply the spatial symmetry average to each result, rotating the ray
as well as the point. The source contributions are

```math
\begin{aligned}
[n^{(3)}]&=\langle d_3,\psi_0\rangle,\\
[n^{(4)}]&=\langle d_4,\psi_0\rangle+4\langle d_3,\psi_1\rangle,\\
[n^{(5)}]&=\langle d_5,\psi_0\rangle+5\langle d_4,\psi_1\rangle
                   +10\langle d_3,\psi_2\rangle .
\end{aligned}
```

Two discontinuous factors cannot occur together before order six,
so summing sources is exact through five. The orbital fourth-to-third
ratio is not the density ratio. The model term at $s$ is
$`-4v'''(s^-)\,\mathrm{Re}\sum_k w_k\psi_{\mathrm{own},k}P_k\psi_{0,k}^\dagger`$
before spatial averaging. The own row uses the normalized partial
wave at $s$, neither the vanishing augmentation nor the total orbital.

## 2. Algorithms

For the first moment, construct both real traces once per Bloch vector.
At each energy form the matched boundary, slope and their derivatives
before constructing kinks, divided differences and the reference
Hamiltonian and overlap. Synthesize the two unnormalized layers once
per point block, apply the node weights, then contract with the same
inverse used by the reciprocal part. Recompute the augmented matrix
corrections, bands, occupations and density; changing only the density
sampler is not this construction.

### 2.1 Separate measurement from attribution

1. Map the site and ray by each inverse space-group operation. Wrap
   the point once, keeping the corresponding image phase. Include all
   other images in the smooth background and all overlapping wells.
2. Differentiate both branches independently. A plane wave contributes
   $(iq\cdot\hat n)^m$ times itself. For a displaced radial center
   differentiate both radius and harmonic; freezing the angle is valid
   only at the central site. Differentiate the actual left and right
   spline pieces, not an ODE replacement.
3. On each side apply the complete Leibniz sum to the occupied quadratic
   form, then subtract the two results. Independently assemble the source
   rows of section 1 and contract with the common low traces. Compare both the
   component identities and the contracted totals.
4. For an octree estimate keep signed, direction-dependent jumps. A local
   term is $`[n^{(m)}](r-b)_+^m/m!`$. A centered planar cut gives neither
   a bound for curved, off-center cuts nor an estimate of all smooth
   variation over a leaf. Distinct seams, the radial knots and the
   nuclear cusp have different supports.

### 2.2 Higher endpoint constraints without a degree-nine default

Let $x_0,\ldots,x_{N-1}$ be the data sites. A clamped degree $p$
B-spline with simple interior data knots has $N+p-1$ coefficients.
Keep the values and the first two left derivatives; supply right
derivatives one through four from the free jet. A septic has $N+6$
coefficients. A quintic has $N+4$; two extra simple interior knots
**without new value data** raise it to $N+6$ while retaining $C^4$.
A nonic with four derivatives at each end would change the left
contract too.

Endpoint triangular systems fix three coefficients on the left and
five on the right. For each remaining interior value at $x_j$ the
paired column is $i=j+2$ in zero-based indexing. With knots $t$,
$x_j=t_{j+7}$ for the septic and $x_j=t_{j+5+e_j}$ for the enriched
quintic, where $0\le e_j\le2$ counts earlier added knots. In both
cases $t_i<x_j<t_{i+p+1}$. The Schoenberg–Whitney condition proves
unisolvence for distinct added interior knots away from data sites.
It says nothing about numerical stability.

To measure conditioning, scale derivative rows of order $m$ by
$h^m/m!$ with the adjacent **data** spacing on that end. After endpoint
elimination the interior collocation block $B$ is totally nonnegative.
Its inverse has checkerboard signs, so solving $Bz=((-1)^j)_j$
gives the inverse absolute row sums as $|z_j|$. For the full matrix
include the endpoint columns of the inverse:

```math
\begin{pmatrix}D_e&0\\E&B\end{pmatrix}^{-1}
=\begin{pmatrix}D_e^{-1}&0\\-B^{-1}ED_e^{-1}&B^{-1}\end{pmatrix}.
```

### 2.3 Separate potential sampling, integration and orbital interpolation

Start at the measured outer value and slope, with every wave divided
by its original $u_0(a)$. In Schrödinger variables $P=ru$, $Q=ru'/2$,
the first-order system on a shell panel is

```math
\frac{d}{dr}\begin{pmatrix}P\\Q\end{pmatrix}
=\begin{pmatrix}
1/r & 2\\
\ell(\ell+1)/(2r^2)+v(r)-\epsilon_i & -1/r
\end{pmatrix}
\begin{pmatrix}P\\Q\end{pmatrix}.
```

1. Apply the forward step to the two columns of the identity and
   solve with this transition matrix to reconstruct the preceding state.
   A step with negated spacing is not the inverse of a Runge–Kutta step.
   Compare the reconstructed values with the stored ones. The last two
   values also determine an independent final slope through this map.
2. For fixed terminal data, compare the sampled potential and the fitted
   polynomial using both the production step and accurate panel integration.
   Subtract along one path through these four cases. The difference at
   fixed potential measures integration error; the difference at fixed
   integrator measures the effect of the potential representation. Do
   not add the two alternative paths.
3. Restrict the production spline to the shell. Its first two derivatives
   at $a$ and $s$, with the shell values, uniquely recover that restriction.
   By linearity, transfer the changes of values and endpoint data separately
   through the spline, then through the density formula at fixed common
   traces. The remaining error is interpolation of accurate ODE data
   relative to the model jump. For a different spline space, measure
   both sides anew at **all** its knots.

## 3. Implementation

### 3.1 Bindings and consequences of changes

`NmtoScfSettings.usw_split` and `PeriodicUswGeometry.usw_split` select
`reference` (default) or `first-moment`. The TOML key is `usw-split`
under `[task.scf.nmto]`. The checkpoint recipe records
`nmto.recipe.usw_split`. This is a choice of envelope, not a new
full-potential route. The original untagged diamond archive is identified
by its digest and uses `reference`. New archives record their split;
replay uses that tag, not the caller's current settings.

`reference_values` returns the original point-by-channel layer or,
for `first-moment`, a pair stacked before the point axis, with the
optional Bloch-vector axis still first. Shared windows carry the
additional trace derivative and both sphere-factor derivatives only
for the moment split. Node arrays retain the full Fourier coefficients
$R_i F_q C_i/\Omega$; `evaluate_energy_nodes` applies $`\delta_iR_*`$
or $`(\delta_iR_*)^2`$ before the same batched transform. The following
diagnostic tables refer to the **original** frozen split, not a new solve.

| Source | Current contract | What a change would affect |
|---|---|---|
| Finite split | `periodic.py`: `PeriodicUswGeometry.sample`, `reference_values` and `evaluate_energy_nodes` | A moment requires matching real layers, reciprocal residual, boundary and derivative, slopes, and `scf.py` shared geometry and node arrays. Changing the finite cutoff alone supplies no jump. Recompute reference matrices and corrections; bands and represented charge can change. |
| Radial representation | `potential.py`: `solve_nmto_radials`; `shell.py`: `free_continuation`; `density.py`: `ScalarRadialSamples`; `_radial_spline.py`: `clamped_radial_spline` | Constrain the outer jet consistently and address nodal accuracy. At fixed native jets and continuation, interpolation alone leaves reference matrices unchanged but can change sampled corrections, bands and charge. A changed radial solve can also move the reference matrices. |
| Basis | `kink.py`: `build_kink_mesh`; `nmto.py`: `lagrange_matrices` and `nmto_hamiltonian_overlap` | Adding a node changes radial and periodic samples, divided differences, reference matrices, occupations and generally bands and represented charge. |
| Potential model | `omt.py`: `fit_omt_shells`; `omt_projection.py`: `project_omt_field`; `potential.py`: `fit_omt_radial_wells` | Matching third derivatives or changing roll-off changes the trial space, moments, pins, radial solve and shell quadrature. Refit and recompute; bands and charge need not be invariant. |

`periodic_density.py` uses the same augmented orbitals in `raw_density`
and `basis_values_and_shell_pieces`. The latter exposes the **own**
waves used by `full_potential.py` in `raw_full_potential_corrections`.
Changing the tree sampler alone would break that contract. The density
here is before regional projection or charge normalization.

For scalar Koelling–Harmon, `_evaluate_basis` subtracts the continuation
only for the large component. The shell carries the small radial and
tangential amplitudes up to $s$, then drops them. They can therefore
have a value jump and so can their density contribution. Moreover the
large-component match is one of flux, not necessarily slope. The
Schrödinger jump reduction does not apply there.

### 3.2 Eight-carbon diagnostic

The [frozen first step](../tests/data/bdmk/README.md) uses three
energies, one irreducible point, 192 operations, $a=1.4$, $s=1.75$,
and $\epsilon_*=-1$. On the 721 value sites (705 through $a$ and 16
more), the extreme data spacings are $1.07049\times10^{-6}$ and
$0.0242369$ bohr. The two new knots below are the midpoints of the
last two intervals, at 1.71381245 and 1.73788154 bohr.

| Degree, derivative counts left / right | Coefficients | Interior condition number, infinity norm | Scaled full condition number, infinity norm |
|---|---:|---:|---:|
| 5, 2 / 2, current | 725 | 7.51 | 265 |
| 7, 2 / 4 | 727 | $6.14\times10^{180}$ | $2.70\times10^{183}$ |
| 5, 2 / 4, two extra knots | 727 | 9.77 | 8190 |

These are collocation estimates for the specified placement and scaling,
using 260 decimal digits for band elimination on binary64 entries.
The unbalanced septic is unusable in ordinary precision on this mesh.
The enriched quintic avoids that instability; this does not bound its
fifth derivatives or the interpolation error on a box.

On a grid of normalized $(12,j,k)$ with $0\le j\le12$ and
$-j\le k\le j$ in the site-zero symmetry wedge, supplemented by bond,
antibond and $(1,2,3)$ rays, the absolute third density jump ranged
from 0.637 to 0.985 at $a$ and 0.122 to 0.304 at $s$. Fifth jumps
ranged from 559 to 865 and 1251 to 3309 respectively, in electrons
per bohr to the power $3+m$. At $a$ the basis term alone was only
0.107 to 0.161 in magnitude; the radial residual partially canceled
the much larger model term. These are sampled ranges on a fixed field,
not extrema, recalculated bands or a leaf-count prediction.

### 3.3 What produces the outer sample mismatch

The `solve_scalar_radial_block` binding passes the sampled well through
`sample_scalar_radials_on_potential`. In libmuffintin `03e4fc1`,
[the scalar update](https://github.com/weiyiguo9/libmuffintin/blob/03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e/crates/mt-sphere/src/valence.rs#L925-L960)
takes one classical RK4 step per panel. Both middle stages use the
arithmetic radius and
[linear interpolation of the radius times potential](https://github.com/weiyiguo9/libmuffintin/blob/03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e/crates/mt-sphere/src/valence.rs#L1344-L1348):

```math
V_m=\frac{r_j V_j+r_{j+1}V_{j+1}}{r_j+r_{j+1}} .
```

On site zero the final midpoint tail is $-0.0054662$ Ha versus
$-0.0016036$ Ha from the fitted polynomial. The following are maximum
absolute differences in $u/u_0(a)$ across sites, channels and energies,
anchored at the same outer data. Accurate integration uses DOP853
separately on each panel.

| Comparison | Penultimate value | All shell values including endpoints |
|---|---:|---:|
| Stored vs inverse native step | $8.91\times10^{-15}$ | $8.30\times10^{-14}$ |
| RK4 vs accurate, linear $rV$ | $2.32\times10^{-10}$ | $1.06\times10^{-8}$ |
| Linear $rV$ vs polynomial, both accurate | $1.40246\times10^{-6}$ | $7.51\times10^{-5}$ |
| RK4 vs accurate, both polynomial | $8.60\times10^{-8}$ | $6.58\times10^{-7}$ |

The slope inferred from the last two stored values differs from the
supplied normalized slope by at most $3.63\times10^{-13}$; the free
curvature differs from the clamp by at most $1.34\times10^{-15}$.
The mismatch is predominantly the deliberate midpoint approximation,
not an inconsistent endpoint or a failure to implement RK4. Reducing
only the step error on the piecewise linear $rV$ leaves that mismatch.
Using polynomial stages would also require consistent energy sensitivity
stages and new boundary data.

On the bond ray the sample discrepancy alone contributes
$(-0.3241,-34.14,-1669.5)$ to density orders three through five.
Interpolation of accurate polynomial-well samples contributes
$(+0.0203,+9.25,+1804.2)$ relative to the ODE model. The change of
left clamp contributes about $-0.10$ at order five. Thus the measured
radial residual $(-0.3038,-24.89,+134.6)$ hides a large cancellation.

### 3.4 Where a four-derivative clamp moves the jumps

Use the two midpoint knots of section 3.2. Hold matrices, normalization,
analytic continuation and the fitted well fixed. For stored data rebuild
the global spline. For the ODE control, integrate the polynomial well
inward from $s$ and clamp the shell at $a$ to the resulting slope and
curvature. This control is local to the shell, not a matched new inner
solution. In each case differentiate both sides of the resulting density.

| Bond ray, outward density jumps | Third at $s$ | Fourth at $s$ | Fifth at $s$ | Largest absolute fifth jump strictly inside shell |
|---|---:|---:|---:|---:|
| Stored, current quintic | −0.304 | −24.89 | −3309 | 3972 |
| Stored, enriched quintic | 0 | 0 | −9717 | 89609 |
| ODE control, current quintic | +0.0203 | +9.25 | −1639 | 1921 |
| ODE control, enriched quintic | 0 | 0 | −2944 | 2458 |

Zeros denote imposed conditions. On the three rays the measured
residual magnitudes were at most $1.31\times10^{-9}$ and
$3.67\times10^{-8}$ at orders three and four. In the stored field,
the last interior knot exceeds the outer seam in fifth jump magnitude
on every ray. Across the 15 interior knots, median absolute jumps are
448, 234 and 380 for bond, antibond and generic rays. With enrichment
of the stored data, the largest jump moves to the first new knot at
1.71381245 bohr. Reasonable collocation conditioning does not imply
small derivatives on short panels. Nearby signed jumps can cancel
in a leaf; their magnitudes alone do not determine the leaf error.
