# 08. Which part of the NMTO density belongs on the DMK tree?

Keep the **whole-valence tree (A) for tests and cost comparisons only**.
Use [regional NMTO](06_regional_nmto_scf.md) for production SCF. The
expensive step measured here was representing the density on the tree,
before any Coulomb convolution. This result does not rule out using DMK
for a smoother residual (B).

## 1. The source of the periodic Poisson problem

In a periodic cell $\Omega$, place a nonoverlapping ball of radius $a_R$
around each nucleus $R$, including periodic images. These balls form the
**muffin-tin (MT) region**. The **interstitial** is everything left over.
With lattice translations $T$ in $\Lambda$, the partition is

```math
B_R=\left\{x\in\Omega:\min_{T\in\Lambda}\lVert x-R-T\rVert\le a_R\right\},
\qquad
\Omega_{\mathrm{MT}}=\bigcup_R B_R,
\qquad
\Omega_{\mathrm{I}}=\Omega\setminus\Omega_{\mathrm{MT}} .
```

The hard radius $a_R$ determines where an atomic radial solution joins
an extended wave. The potential radius $s_R$ determines how far the
site's **reference well** extends. In overlapping MT (OMT) a well can
extend into the interstitial and even into a neighboring ball without
changing the partition. Neither region imposes a shape on the physical
density. Poisson's equation is posed on the whole cell.

Let $n_v$ be the valence electron density. At site $R$, let $p_R$ be the
valence contribution treated locally and $g_R$ a smooth charge matching
the multipole moments of the core, nucleus and $p_R$ together. With
positive electron number density, the electrostatic sources are

```math
\rho_{\mathrm{tree}} = n_v - \sum_R p_R + \sum_R g_R,
\qquad
\rho_R^{\mathrm{loc}} = n_{c,R} - Z_R \delta_R + p_R - g_R .
```

The tree and local potentials add. Even with $p_R=0$, the nuclear point
charge stays off the tree. For a neutral periodic cell the tree solves
$-\Delta V_{\mathrm{tree}}=4\pi\rho_{\mathrm{tree}}$ with zero mean.
The study below stops at approximating $n_v$. Its density errors are
not potential errors: the inverse Laplacian damps high frequencies.

### 1.1 Where regularity is lost

The spheres are smooth; derivatives of the density across them need
not be. Consider one site in the nonrelativistic three-energy NMTO
basis. Drop the site index on $a$ and $s$ and write $[f]=f(r^+)-f(r^-)$
for an outward jump away from other interfaces. The sketches show the
reference potential, not the density. Shading marks geometrically cut
cells, not refinement flags.

![A step at the hard radius in spherical MT, a smooth OMT tail, and a grid slice cut by both OMT interfaces](figures/08_nmto_interfaces.svg)

**Radial channels.** Around one nucleus, expand the wave at energy $E_i$
in spherical harmonics. In each term $u_i(r)Y_{\ell m}(\hat r)$ the
angular dependence is known. The radial amplitude $u_i$ solves a
one-dimensional Schrödinger equation in the spherical well (atomic units):

```math
u_i'' + \frac{2}{r}u_i' =
\left(\frac{\ell(\ell+1)}{r^2}+2(V-E_i)\right)u_i .
```

**Kink cancellation.** At the hard sphere the atomic and extended waves
match in value, but their normal derivatives can differ. Such a *kink*
would give a surface delta in the distributional Laplacian. The matrix
$K_i$ collects these slope jumps in the active channels, with each row
scaled by $a^2/2$. The [NMTO construction](03_kink_to_nmto.md)
combines the three energy samples with matrix weights $L_i$ chosen to
preserve the boundary values and cancel the kinks, respectively:

```math
\sum_i L_i=I,\qquad \sum_i K_iL_i=0 .
```

**Spherical MT: a step in the reference potential.** The interior
potential $S_R$ ends at $s=a$. Its boundary value need not equal the
exterior constant $V_0$. Subtracting the two radial equations at $a$ gives

```math
[u_i'']_a = -\frac{2}{a}[u_i']_a + 2\big(V_0-S_R(a^-)\big)u_i(a).
```

The first term cancels in the NMTO sum. The second survives precisely
because the boundary value is preserved. The orbital and hence the
density are generally only $C^1$ there.

**OMT: two joins even with a smooth well.** Between $a$ and $s$ the
[fitted tail](01_continuous_omt_fit.md) matches the value and first two
derivatives of the interior potential at $a$ and of the constant at $s$.
This removes the potential step, but two distinct defects remain:

| Interface | Why a third derivative can jump |
|---|---|
| Hard sphere $a$ | The real-space part of the periodic wave uses one reference energy. The atomic corrections use three different energies. After slope cancellation, a missing energy-dependent surface term remains. A finite Fourier sum is smooth and cannot cancel that jump. |
| Potential sphere $s$ | The radial spline meets the exterior free wave in value, slope and curvature. Its third derivative is not constrained to match. The exact radial solution for the smooth well would match through order four. |

Thus the original OMT representation is generally $C^2$ at both joins.
Restoring the first energy moment means adding the missing term linear
in the energy difference to the real-space wave and removing it from
the Fourier remainder. It repairs the hard-sphere defect, not the
outer radial interpolation. [Doc 04](04_periodic_nmto_seams.md) derives
both jumps.

### 1.2 The octree and its Chebyshev leaves

The root is the entire periodic cube of side $L$. Bisecting a box along
all three axes gives eight children. A **leaf** is a box not split
further; at level $q$ its width is $h=L/2^q$. The leaves partition the
cell independently of the spheres. Leaves touching at a face, edge or
corner, including across periodic boundaries, differ by at most one
level (2:1 balance).

On a leaf $B$ centered at $c_B$, sample the density at the tensor
product of the $p$ roots of the first-kind Chebyshev polynomial $T_p$:

```math
t_j=-\cos\frac{(2j+1)\pi}{2p},\qquad j=0,\ldots,p-1,
\qquad x_{ijk}=c_B+\frac{h}{2}(t_i,t_j,t_k).
```

A separable DCT-II gives the coefficients of one polynomial per leaf:

```math
P_B(x)=\sum_{i,j,k=0}^{p-1} C^B_{ijk}
T_i(\xi_1)T_j(\xi_2)T_k(\xi_3),
\qquad \boldsymbol{\xi}=2(x-c_B)/h .
```

At $p=12$ this means 1,728 samples and degree at most 11 **per axis**.
There is no matching constraint between leaves and no second polynomial
on the other side of a sphere cutting the same leaf.

### 1.3 What a cut leaf sees

Let $d$ be signed distance along the outward normal. If all lower
derivatives of the occupied orbitals match, the possible density jump
at order $m$ follows by differentiating the squared amplitudes. With
occupations and sampling weights absorbed into $w_j$,

```math
J_m = [\partial_d^m n_v]
= 2\,\mathrm{Re}\sum_j w_j\,\overline{\psi_j}\,[\partial_d^m\psi_j] .
```

The factor multiplying the jump is the **full** orbital, including
neighboring tails. The jump can therefore vary with direction or cancel.
Relative to a smooth continuation from the inside, the first nonzero
jump contributes the one-sided term

```math
\frac{J_m}{m!}\,\max(d,0)^m .
```

One tensor polynomial must fit both sides. At fixed degree and fixed
relative cut position, this term scales as $h^m$ on a box of width $h$:
typically $m=2$ for spherical MT and $m=3$ for the original OMT split.
This is a local scaling argument, not an error bound. Even if $m$ rises
to five, a large coefficient can still force refinement.

## 2. Three approaches

| Route | What changes | Main limitation |
|---|---|---|
| **A. Direct projection** | Set $p_R=0$ and refine wherever the full valence density is hard to interpolate. | A nuclear cusp touches only a few boxes per level. A whole sphere of radius $a$ intersects on the order of $(a/h)^2$ boxes in three dimensions. |
| **B. Local subtraction** | Treat the hard spheres with Weinert and use DMK for the smooth part, or subtract atom-centered contributions extending through the overlapping shells. | A hard-sphere correction alone leaves the outer seam. Overlapping corrections need consistent cross terms in the energy. Neither variant has a measured speedup here. |
| **C. Smoother orbitals** | Restore the first energy moment at the hard radius $a_R$ and improve radial sampling and matching at the potential radius $s_R$. | This changes the input to A or B, not the Poisson solver. Only the hard-sphere change was tested in the comparison below. |

## 3. Cost of direct projection in OMT

The [paired study](https://github.com/weiyiguo9/libmuffintin/blob/426a9960b632012575b0a627676e96bd412a89f9/evidence/2026-12-22-mt-bdmk-v3-d1a-proposal/d2_cost.csv)
used pymuffintin `828c9f8` and two frozen first-step OMT solutions for
[eight-carbon diamond](../tests/data/bdmk/README.md), not a comparison
with spherical MT. Both used the same 27 periodic images, four MPI ranks,
order $p=12$ and a maximum depth of six. The
[refinement rule](../src/pymuffintin/coulomb/projection.py) keeps modes
of degree 10 or 11 in at least one coordinate to form the tail $P_B^{\mathrm{tail}}$.
It marks a leaf when the volume-normalized norm
$`\lvert B\rvert^{-1/2}\lVert P_B^{\mathrm{tail}}\rVert_{L^2(B)}`$
exceeds $10^{-7}$. Each tree was compared with its own direct orbital
evaluation at independent points at least $0.2a_R$ from each nucleus.
The relative peak error divides
the largest absolute error by the largest reference density on that set.

| Input to A | Leaves | Projection time | Relative $L^2$ error | Relative peak error |
|---|---:|---:|---:|---:|
| Original reference | 13,728 | 1,878 s | 1.20e-7 | 1.00e-6 |
| With the first moment | 11,040 | 1,735 s | 8.21e-8 | 6.84e-7 |

The first moment reduced leaf count by 19.6% but projection time by
only 7.6%. It brought the relative $L^2$ error below $10^{-7}$.
Neither tree met the relative peak target of $5\times10^{-7}$. All peak
violations occurred in boxes that passed the local tail test. Separately,
each tree still had 64 boxes above the tail target at maximum depth.
These timings do not establish a speedup at matched accuracy.
