# 01. Continuous constrained overlapping-muffin-tin fit

The fitted quantity is the **sum** of a constant and all periodic wells.
Only the contribution of a site's own well plus the constant is pinned
inside its hard sphere. A neighbour's tail can still enter that sphere.

The fitted constant and wells supply the [radial boundary data](03_kink_to_nmto.md).
The [full-potential matrix](05_full_potential_matrix.md) subtracts each well
on its own orbital piece, not the total fit residual on every orbital.

The original sampled fit imposed these pins but minimized a weighted
sum on the full-potential **matrix** grid. A shell panel could have few or no grid
points despite having positive volume. The resulting sample gain could
remove knots or replace the background equation by an interstitial mean.
That procedure changed both the measure and the trial space. Restoring
the cell volume measure alone did not control narrow endpoint layers.
Here each shell has one polynomial with two free modes, regardless of
how densely the radial solver samples it.

## 1. Formulas

### 1.1 Regional target and superposed reference

Use Cartesian coordinates in bohr, potentials in Hartree, a cell $C$ of
volume $\Omega$ and the real inner product
$`\langle f,g\rangle=\int_C f g\,d^3x`$. For site $R$ and lattice translation
$T$, write $r_{RT}=|x-R-T|$. The hard balls $H_{RT}$ of radii $a_R$ do
not overlap. Let $I$ denote the interstitial indicator and $[f_R]$ the
periodic sum of a radial function:

```math
I=1-\sum_{RT}1_{H_{RT}},\qquad
[f_R](x)=\sum_T f_R(r_{RT}),\qquad
|I|=\int_C I\,d^3x=\Omega-\sum_R\frac{4\pi a_R^3}{3}.
```

The interstitial target is the finite, unmasked Fourier field $U$.
Inside $H_{JT}$ the target is the muffin-tin (MT) field $M_J$, with local
radius $t$ and direction $\hat n$. Split off its spherical average $S_J$:

```math
\begin{aligned}
U(x)&=\sum_{\mathbf G} U_{\mathbf G} e^{i\mathbf G\cdot x},
& U_{-\mathbf G}&=U_{\mathbf G}^*,\\
M_J(t,\hat n)&=S_J(t)+D_J(t,\hat n),
& S_J(t)&=M_{J,00}(t)/\sqrt{4\pi},\\
D_J(t,\hat n)&=\sum_{\ell>0,m} M_{J,\ell m}(t)Y_{\ell m}(\hat n).
\end{aligned}
```

Write the reference as $V_0+\sum_R[q_R]$. The own well $q_R$ equals
$S_R-V_0$ inside the hard sphere, the tail $v_R$ on $a_R<r\le s_R$, and
zero beyond the potential radius $s_R$. Extend each tail by zero outside
its shell. With $v=\sum_R[v_R]$ the reference and mean squared error are

```math
\begin{aligned}
V_{\mathrm{ref}}(x)&=
\begin{cases}
V_0+v(x), & I(x)=1,\\
S_J(t)+v(x), & x\in H_{JT},
\end{cases}\\
\mathcal J&=\frac{1}{\Omega}\left[
\int_{I=1}(U-V_0-v)^2\,d^3x
+\sum_{JT}\int_{C\cap H_{JT}}(D_J-v)^2\,d^3x\right].
\end{aligned}
```

All interstitial integrals are over one cell. Even outside every shell,
the interstitial contributes to the equation for $V_0$. No part of an
overlap is assigned exclusively to either site.

### 1.2 A fixed trial space for the whole shell

An active shell has the following one-sided endpoint conditions:

```math
\begin{aligned}
(v_R,v_R',v_R'')(a_R)&=(S_R(a_R)-V_0,S_R'(a_R),S_R''(a_R)),\\
(v_R,v_R',v_R'')(s_R)&=(0,0,0).
\end{aligned}
```

These pins do not make an unpenalized $L^2$ projection smooth under
mesh refinement. At a fixed positive radius a mismatch of amplitude
$A$ can be corrected in a layer of width $\delta$ at a squared volume
cost of order $A^2\delta$, with slopes of order $A/\delta$ and curvatures
of order $A/\delta^2$. The volume error can converge without a smooth
limit satisfying the endpoint data. A finer piecewise polynomial space
can make such layers cheaper, not suppress them.

Suppress the site index and let $w=s-a>0$ and $x=(r-a)/w$. A quintic
Hermite polynomial matches the six pins. The basis functions for the
inner value, slope and curvature, with derivatives taken in $x$, are

```math
\begin{aligned}
H_0(x)&=(1-x)^3(1+3x+6x^2),\\
H_1(x)&=x(1-x)^3(1+3x),\\
H_2(x)&=\tfrac12 x^2(1-x)^3 .
\end{aligned}
```

Any polynomial correction that preserves both endpoint jets has triple
zeros at zero and one. Through degree seven the remaining factor is
linear. The entire tail is therefore

```math
\begin{aligned}
v(r)&=(S(a)-V_0)H_0(x)+w S'(a)H_1(x)+w^2 S''(a)H_2(x)\\
&\quad+x^3(1-x)^3\big[c_0+c_1(2x-1)\big].
\end{aligned}
```

This is the lowest degree allowing an independent mean and tilt of the
correction. The positive bubble $b_{R0}=x^3(1-x)^3$ weights the shell
interior; $b_{R1}=(2x-1)b_{R0}$ lets the correction move inward or
outward. Each site fits its own two coefficients. Define $P_R=H_0$
and let $L_R$ be the Hermite part evaluated at $V_0=0$, so
$v_R=L_R-V_0P_R+c_{R0}b_{R0}+c_{R1}b_{R1}$. All five functions vanish
off the shell. When $s_R=a_R$ the site contributes no shell functions.

Resampling at fixed radii, target and endpoint data cannot change this
minimizer. Refining the **represented field** can change its moments,
the inner jet and the mesh-rounded outer radius. If these inputs
converge, the limiting widths are positive and the limiting Gram matrix
is nonsingular, finite-dimensional continuity gives convergence of the
coefficients and derivatives. This does not imply monotonicity or a
uniform bound for shrinking shells.

### 1.3 First variation and relation to OMTA

Put $L=\sum_R[L_R]$, $P=\sum_R[P_R]$ and
$Y=IU+\sum_{JT}1_{H_{JT}}D_J$. The physical residual is

```math
e=Y-L-V_0(I-P)-\sum_{Rj}c_{Rj}[b_{Rj}].
```

The background variation is **$I-P$**, not $1$ or $I$ alone. Each
own interior cancels the constant, and varying $V_0$ changes the
Hermite part of each tail by $`-H_0\,\delta V_0`$. For the spherical mean
$\bar e_R(r)$ of the periodic residual about $R$, stationarity of
$\mathcal J$ therefore gives

```math
\begin{aligned}
0&=\langle [b_{Rj}],e\rangle
=4\pi\int_{a_R}^{s_R} r^2 b_{Rj}(r)\bar e_R(r)\,dr,\qquad j=0,1,\\
0&=\langle I-P,e\rangle
=\int_{I=1}e\,d^3x
-\sum_R4\pi\int_{a_R}^{s_R} r^2 P_R(r)\bar e_R(r)\,dr .
\end{aligned}
```

[Zwierzycki and Andersen, *The Overlapping Muffin-Tin Approximation*,
§2, Eqs. (1)–(5)](https://arxiv.org/pdf/0808.0105#page=3) minimize the
same volume error but vary the entire radial well and the constant
independently. Their variations give $\bar e_R(r)=0$ almost everywhere
in the well and $`\int_C e\,d^3x=0`$. Here only the free shell moments
vanish, and the second equation above replaces the zero-mean condition.
Imposing that condition as well would change the constrained problem.

### 1.4 Normal equations and residual

Index the test functions by $b_0=I-P$ and $b_u=[b_{Rj}]$ for free
indices $u=(R,j)$. With $z=(V_0,c)$ the equations are $Gz=d$, where
$G_{\alpha\beta}=\langle b_\alpha,b_\beta\rangle$ and
$d_\alpha=\langle b_\alpha,Y-L\rangle$. Expanding the background row:

```math
\begin{aligned}
G_{00}&=|I|-2\langle I,P\rangle+\langle P,P\rangle,\\
G_{0u}&=\langle I,b_u\rangle-\langle P,b_u\rangle,\qquad
G_{uw}=\langle b_u,b_w\rangle,\\
d_0&=\int_{I=1}U\,d^3x-\langle P,Y\rangle
-\langle I,L\rangle+\langle P,L\rangle,\\
d_u&=\langle b_u,Y\rangle-\langle b_u,L\rangle .
\end{aligned}
```

Only pair products occur, even in a triple overlap. The continuous cell
RMS is $\sqrt{\langle e,e\rangle/\Omega}$, with

```math
\langle e,e\rangle=\langle Y,Y\rangle-2\langle L,Y\rangle
+\langle L,L\rangle-2z^{\mathsf T}d+z^{\mathsf T}Gz.
```

With no shells the only equation is $`|I|V_0=\int_{I=1}U\,d^3x`$.
This is a limit of the same fit, not an alternative equation for a
poorly conditioned shell. Adding a common constant to $U$ and every
$S_R$ shifts $V_0$ by that constant and leaves every $v_R$ unchanged.

For distinct centres the variations are independent. In a null
combination, take an open patch of one outer sphere away from all other
shell and hard-sphere boundaries. The other terms are analytic across
the patch. Since the shell vanishes outside, its polynomial variation
must vanish just inside and hence throughout the shell. The inner value
forces $\delta V_0=0$, and the two bubbles are linearly independent.
Applying this argument at each site proves uniqueness. Without shells
it suffices that $|I|>0$. Uniqueness does not guarantee good numerical
conditioning.

### 1.5 Geometry and field moments

Unfold one periodic sum onto the home shell. Concentric products reduce
to $`4\pi\int r^2 f(r)g(r)\,dr`$. For two centres separated by $d>0$,
the azimuth-integrated volume element is $`2\pi rt\,dr\,dt/d`$. On a
home panel $[p,q]$ and a second panel $[u,v]$ the product integral is

```math
\frac{2\pi}{d}\int_p^q r f(r)
\int_{\max(u,|d-r|)}^{\min(v,d+r)}t g(t)\,dt\,dr ,
```

where an empty intersection contributes zero. For $\langle I,[f_R]\rangle$
subtract the intersections with all hard balls from the whole shell,
using $g=1$ on $[0,a_J]$.

For a shell basis function $f$ supported in the home shell $A_R$,
the field moment is

```math
m_R(f)=\langle [f],Y\rangle
=\int_{A_R}f U\,d^3x+
\sum_{JT}\int_{A_R\cap H_{JT}}f(D_J-U)\,d^3x .
```

The first term uses the smooth Fourier continuation. Its exact spherical
mean at radius $r$ is

```math
\bar U_R(r)=\sum_{\mathbf G}U_{\mathbf G}
e^{i\mathbf G\cdot R}j_0(|\mathbf G|r),\qquad
\int_{A_R} f U\,d^3x=4\pi\int_{a_R}^{s_R}r^2 f(r)\bar U_R(r)\,dr .
```

In each lens subtract that same continuation and add the nonspherical
MT field. For the subtraction take the axis from $R$ to $J+T$, distance
$d$. At $d-a_J<r<d+a_J$ the cap has axial coordinate $z$, transverse
radius $\rho$ and azimuth $\phi$:

```math
\frac{r^2+d^2-a_J^2}{2d}\le z\le r,\qquad
\rho^2=(r-z)(r+z),\qquad d^3x=r\,dr\,dz\,d\phi .
```

For the MT addition reverse the axis: $\hat e$ points from $J+T$ back
to $R$. Azimuthal averaging selects the zero magnetic component **in
this rotated frame**. In the original harmonic basis the ring mean is

```math
\overline{D_J}(t,\mu)=\sum_{\ell>0}P_\ell(\mu)
\sum_m M_{J,\ell m}(t)Y_{\ell m}(\hat e),\qquad
\mu=\frac{d^2+t^2-r^2}{2dt}.
```

All stored magnetic components enter. For a home panel $[p,q]$ the
contribution is

```math
\frac{2\pi}{d}\int_0^{a_J}t\,dt
\int_{\max(p,d-t)}^{\min(q,d+t)}r f(r)\overline{D_J}(t,\mu)\,dr .
```

Setting $w=(r-d)/t$ gives $\mu=-w+t(1-w^2)/(2d)$ and measure
$`2\pi r t^2\,dw\,dt/d`$, regular even if the shell reaches the MT centre.

For any finite Fourier series $A$, integration outside the hard balls
gives the remaining two global moments:

```math
\begin{aligned}
\mathcal I(A)&=\Omega A_{\mathbf 0}
-\sum_{J,\mathbf G} A_{\mathbf G}e^{i\mathbf G\cdot J}
\frac{4\pi a_J^3}{3}\frac{3j_1(|\mathbf G|a_J)}{|\mathbf G|a_J},\\
\int_{I=1}U\,d^3x&=\mathcal I(U),\\
\langle Y,Y\rangle&=\mathcal I(U^2)+
\sum_J\int_0^{a_J}t^2\sum_{\ell>0,m}|M_{J,\ell m}(t)|^2\,dt .
\end{aligned}
```

The ball form factor is one at zero argument. Restricting the finite
raw field to the interstitial need not give the zero mode of a field
masked **before** Fourier truncation. The latter is still used by the
separate spherical-MT recipe.

## 2. Algorithm

1. **Build the geometry.** Enumerate every intersecting relative image
   using reciprocal-lattice bounds and a Cartesian distance test, not a
   nearest-image choice. Count each image once per ordered home integral;
   transpose the opposite site block. Diagonal blocks include both $T$
   and $-T$ for nonzero self images. Tangencies have zero volume.
2. **Integrate the geometric products.** For a two-centre product
   split the outer interval at $d$, $|d-u|$, $d+u$,
   $|d-v|$ and $d+v$ wherever internal. The bounds are then affine.
   Concentric products have degree at most 16. The two-centre inner
   integrand has degree at most 8 and the integrated outer polynomial at
   most 17, so finite Gauss–Legendre (GL) rules integrate the Gram and
   indicator terms exactly in exact arithmetic.
3. **Project the target.** Integrate the exact Fourier spherical mean
   radially. For each intersecting hard ball, integrate the subtraction
   and addition separately on their smooth domains. On the raw cap use
   GL in radius and axial coordinate, with an even uniform azimuthal
   rule. Opposite azimuths cancel odd transverse powers so the paired
   integrand is smooth in $\rho^2$ at the pole. For the MT contribution
   split at all MT field knots, the first clipped point and the switches
   $|d-p|$, $|d-q|$. The inner polynomial degree in $w$ is at most
   $8+2\ell_{\max}$. Moving bounds can contain $1/t$, so the outer
   rule is not generally exact. No angular grid samples a region mask.
4. **Form the global moments.** Use a zero-padded linear Fourier
   convolution for $U^2$ with room for the doubled support. This is
   polynomial multiplication, not grid integration. Use harmonic
   orthonormality and panel integration for the nonspherical MT norm.
5. **Solve the joint system.** Scale with $D_{ii}=\sqrt{G_{ii}}$ and
   solve $H(Dz)=D^{-1}d$ for $H=D^{-1}GD^{-1}$. Use the scaled spectrum
   to detect loss of rank, not to change the trial space. Combine the
   Hermite and bubble terms and evaluate the residual from the same moments. Near zero,
   cancellation in the squared norm limits the precision of the RMS.

## 3. Implementation

### 3.1 Field and shell representation

The regional field fixes the Fourier modes, MT radial mesh and angular
cutoff. Its scalar channel uses `raw_components[0]` (export version 1).
MT channels use the exported real-tesseral or complex Condon–Shortley
convention, clamped quintic interpolation and clipping below the first
node. Drop the monopole by channel rather than subtracting two singular
potentials. The hard-radius value, slope and curvature use the last five
interior mesh points.

| Binding in `pymuffintin.mto` | Contract |
| --- | --- |
| `omt_projection.project_omt_field` | Project raw Fourier and uncontracted MT coefficients, independently of the matrix samples and `matrix-angular-order`. |
| `omt.SHELL_FREE_MODES` | Fixed at $K=2$ for every active shell. `SHELL_DEGREE` is derived as $5+K$, not set separately. |
| `omt.radial_basis` | Use degree-elevated Bernstein coefficients for the five columns $H_0,H_1,H_2,b_{R0},b_{R1}$ in that order. The same columns enter geometry, field moments and the fitted tail. |
| `omt.OmtFitMoments` | `interstitial_integral` is the unnormalized raw integral and `target_norm_squared` is the squared norm of $Y$. Each entry in `shell_moments` contains five moments in column order for an active site, none for an inactive site. |
| `omt.fit_omt_shells(..., moments=...)` | Assemble the geometric products and solve jointly for one background and two coefficients per active site. Return an `OmtShellReference`. |
| `potential.fit_omt_radial_wells` | Extend the native meshes, project and fit once, then supply $S_R$ inside and $V_0+v_R$ on each site's extended mesh to the radial solve. |
| `omt.OmtFitDiagnostics` | `overlap_fractions`, `smallest_scaled_eigenvalue`, `largest_scaled_eigenvalue`, `weighted_residual_norm` and `weighted_rms` refer to the continuous problem. |

The fit runs on rank zero in MPI mode, using the same projection and
solve as in serial. The fitted reference and radial inputs are shared
before the distributed radial solves. Native nodes inside the shell
sample the fitted polynomial for the radial solve and partition the
separate matrix quadrature. They are not fit knots.

### 3.2 Integration orders and checkpoint conventions

| Integral | Production rule per smooth panel |
| --- | --- |
| Concentric products | GL 9 |
| Two-centre and indicator products | GL 9 outer, GL 5 inner |
| Whole-shell raw moment | Analytic spherical mean per plane wave, GL 11 in radius |
| Raw cap subtraction | GL $k+6$ in $r$, GL $(k+1)/2$ in $z$, $k+1$ uniform azimuths |
| MT lens addition | GL $\max(12,\ell_{\max}+8)$ in $t$, GL $\ell_{\max}+5$ in $w$ |
| Nonspherical MT norm | GL 7 on each quintic field panel, including the clipped first segment |

Bound the represented bandwidth $G_{\max}$ by rounding the largest
wave number up to an integer in inverse bohr, allowing for floating-point
error at the integer. Split a whole-shell integration panel of width
$h$ into equal parts until $G_{\max} h/2\le 0.23$ on each part.
GL 11 integrates the degree-nine radial weight and test function times
a degree-12 wave approximation exactly. These subdivisions do not alter
the trial polynomial. Split positive MT lens panels
geometrically where necessary to keep the upper-to-lower radius ratio
at most two. The raw cap uses a single-thread type-2 NUFFT with requested
precision $10^{-13}$.

For the raw cap, let $r_{\max}=\min(s_R,d+a_J)$ and
$x=G_{\max}\sqrt{(a_J/d)(r_{\max}^2-(d-a_J)^2)}$. Use the first odd
$k=K_{\mathrm{wave}}$ with positive denominator and

```math
\frac{2(x/2)^{k+1}}{(k+1)!\,[1-x/(2(k+2))]}<8\epsilon_{\mathrm{mach}} .
```

The order $k$ bounds a per-wave approximation remainder, not the error
of the fitted coefficients. It is independent of the free dimension
$K$. The cap rule integrates Cartesian polynomials through degree $k$
times the radial test function: after azimuthal integration the axial
degree is at most $k$ and the mapped radial degree at most $2k+10$.
The whole-shell term needs no angular rule.

The scaled solve of size $n$ uses `tensor.eigh` and `tensor.solve`.
A nonpositive Gram diagonal or
$\lambda_{\min}(H)\le n\epsilon_{\mathrm{mach}}\lambda_{\max}(H)$
is a failure, not a request to remove modes, regularize or anchor $V_0$.

| Checkpoint annotation | OMT meaning |
| --- | --- |
| `nmto.recipe.reference_constant` | `continuous-l2`, including when all shells are absent |
| `nmto.recipe.shell_fit` | `c2-hermite-degree-7` for active shells, otherwise `none` |
| `nmto.recipe.shell_control_policy` | `fixed-2-bubble-galerkin-v1` for active shells, otherwise `none` |
| `nmto.scf.reference_fit_rms_hartree` | Continuous cell RMS in Hartree, not the sampled RMS of earlier `least-squares` checkpoints |

### 3.3 Measured trade-off on two captured fields

An **unscored P6 trial-space diagnostic** used first-step fields from
the [primitive](../tests/test_nmto_baseline.py) and
[conventional](../tests/nmto_cubic.py) diamond inputs at pymuffintin
`a11aac7` with libmuffintin `03e4fc1`. It
compared the continuous piecewise-quintic fit on the native mesh with
projections of each saved field onto whole-shell polynomials. The
diagnostic used a common degree-eleven Bernstein representation and
restricted its free modes, solving for $V_0$ each time. These are
measurements on stored potentials, not an acceptance run or a new SCF
calculation. The two fields differ and do not form a refinement series.

| Diamond field | Trial space | Cell RMS (Ha) | Peak slope (Ha/bohr) | Peak curvature (Ha/bohr²) | C-1 final step (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| Primitive, 2 C | Native quintics | 0.202252 | 12.284 | 419.18 | 50.60 |
| Primitive, 2 C | Two bubbles | 0.214583 | 7.695 | 145.39 | 21.44 |
| Conventional, 8 C | Native quintics | 0.100905 | 13.487 | 1198.18 | 29.84 |
| Conventional, 8 C | Two bubbles | 0.109144 | 4.120 | 81.25 | 1.60 |

Peaks are absolute maxima over all sites and radii. The last column is
the magnitude of the tail at the penultimate native node divided by
its magnitude at the inner edge, not a fraction of total variation.
For conventional C-1 the last step occupied only 6.92% of the width.
Its native fit reached both peak slope and peak curvature within that
step despite the exact zero jet at the outer edge.

The two-mode fit increased RMS by 6.10% and 8.16%, respectively, relative
to the native fits. Relative to a Hermite lift alone it removed 30.51%
and 23.15% of the **squared** residual. More modes can lower RMS while
bringing back steep layers: with six modes the primitive RMS was
0.198568 Ha but the peak curvature was 785.30 Ha/bohr². Two modes allow
independent mean and tilt; they do not minimize RMS over all dimensions.
These potential diagnostics do not establish errors in density or bands.
