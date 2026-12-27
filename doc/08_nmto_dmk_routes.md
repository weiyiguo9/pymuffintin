# 08. Which part of the NMTO density belongs on the DMK tree?

Keep the **whole-valence tree (A) for tests and cost comparisons only**.
Use [regional NMTO](06_regional_nmto_scf.md) for production SCF. The
expensive step measured here was representing the density on the tree,
before any Coulomb convolution. This result does not rule out using DMK
for a smoother residual (B).

## 1. What goes on the tree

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
charge stays off the tree.

## 2. Three approaches

| Route | What changes | Main limitation |
|---|---|---|
| **A. Direct projection** | Set $p_R=0$ and refine wherever the full valence density is hard to interpolate. | A nuclear cusp touches only a few boxes per level. Halve the box width and a spherical seam intersects roughly four times as many boxes. |
| **B. Local subtraction** | Treat the hard spheres with Weinert and use DMK for the smooth part, or subtract atom-centered contributions extending through the overlapping shells. | A hard-sphere correction alone leaves the outer seam. Overlapping corrections need consistent cross terms in the energy. Neither variant has a measured speedup here. |
| **C. Smoother orbitals** | Restore the first energy moment at the hard radius $a_R$ and improve radial sampling and matching at the potential radius $s_R$. | This changes the input to A or B, not the Poisson solver. Only the hard-sphere change was tested in the comparison below. |

The original density is continuous: its **third radial derivative** can
jump at both spheres. A polynomial spanning a seam must approximate
both sides. Even after matching four derivatives, a large fifth-order
term can still force refinement. [Doc 04](04_periodic_nmto_seams.md)
derives the two defects and explains why their remedies differ.

## 3. Cost of direct projection

The [paired study](https://github.com/weiyiguo9/libmuffintin/blob/426a9960b632012575b0a627676e96bd412a89f9/evidence/2026-12-22-mt-bdmk-v3-d1a-proposal/d2_cost.csv)
used pymuffintin `828c9f8` and two frozen first-step solutions for
[eight-carbon diamond](../tests/data/bdmk/README.md). Both used the same
27 periodic images, four MPI ranks, 12 Chebyshev nodes per axis, a
tail target of $10^{-7}$ and a maximum depth of six. Each tree was
compared with its own direct orbital evaluation at independent points
at least $0.2a_R$ from each nucleus. The relative peak error divides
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
