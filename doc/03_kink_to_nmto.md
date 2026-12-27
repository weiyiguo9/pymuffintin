# 03. From hard-sphere flux to an energy-independent NMTO basis

At one Bloch vector the periodic waves give a matrix of boundary slopes.
The radial solutions give one flux per channel. Their mismatch defines the
kink matrix. This chapter derives the interpolation matrices, reference
Hamiltonian and overlap used by the periodic SCF calculation. They have
one row and column per site and angular channel, **not** per energy node.

The inputs are the [periodic waves](02_periodic_spherical_waves.md) and
either spherical muffin tins or the [overlapping wells](01_continuous_omt_fit.md).
The [full-potential correction](05_full_potential_matrix.md) changes the
Hamiltonian only after this construction.

## 1. Formulas

### 1.1 Energy and boundary data

Use Hartree and bohr. Let $E_0,\ldots,E_N$ be distinct **absolute**
energies. In one fixed potential the envelope sees $\epsilon_i=E_i-V_0$,
so $\partial_{E_i}\epsilon_i=1$. The negative splitting energy of the
periodic Green function does not enter this shift. Primes denote radial
derivatives of the physical radial function and dots denote energy
derivatives at fixed potential and fixed radius.

For a spherical muffin tin take the native solution $u$ at the hard
radius $a$. Its flux is $\eta u'$, with $\eta=1/2$ for Schrödinger
and $\eta=[2+(E-V)/c^2]^{-1}$ for scalar Koelling–Harmon.
The radial equations are in
[libmuffintin doc 04](https://github.com/weiyiguo9/libmuffintin/blob/main/doc/04_schrodinger_and_scalar_relativistic_radial_equations.md).

For an overlapping muffin tin (OMT) solve the own well to $s\ge a$.
Continue inward in the constant potential using two independent free
solutions $J$ and $H$ at $\epsilon$. With $u_0=Jb_1+Hb_2$, match the
value and **flux**, not necessarily the slope, at $s$:

```math
M(r)=
\begin{pmatrix}J(r)&H(r)\\J'(r)&H'(r)\end{pmatrix},
\qquad M(s)b=y,\qquad
y=\begin{pmatrix}u(s)\\2\eta(s)u'(s)\end{pmatrix}.
```

Differentiate the same two equations. The derivative of the inward wave
includes both the motion of the amplitudes and that of the free solutions:

```math
\begin{aligned}
M(s)\dot b&=\dot y-\dot M(s)b, &
\dot y&=\begin{pmatrix}\dot u(s)\\
2[\dot\eta(s)u'(s)+\eta(s)\dot u'(s)]\end{pmatrix},\\
\begin{pmatrix}u_0(a)\\u_0'(a)\end{pmatrix}&=M(a)b, &
\begin{pmatrix}\dot u_0(a)\\\dot u_0'(a)\end{pmatrix}
&=\dot M(a)b+M(a)\dot b .
\end{aligned}
```

At the kink sphere use $f=u$ and the native $\eta$ in the spherical
case, but $f=u_0$ and constant inverse mass $1/2$ in the OMT case.
Even at $s=a$ the latter prescription transports the native flux:
$u_0'(a)/2=\eta(a)u'(a)$. The large component used for augmentation
is normalized by $f(a)$ in either case.

### 1.2 Kink matrix

Let $A$ be diagonal in channels with the hard radius repeated on each
site. Denote the dimensionless slope of doc 02 by $S^{\mathrm{wave}}$
to distinguish it from the overlap $S$. The wave contributes a slope
divided by the radius, with kinetic prefactor $1/2$; the interior
contributes a logarithmic derivative times its inverse mass. Multiplying
the flux difference by the surface factor gives

```math
\begin{aligned}
d_\alpha&=\frac{f'_\alpha(a_\alpha)}{f_\alpha(a_\alpha)},&
\dot d_\alpha&=\frac{\dot f'_\alpha}{f_\alpha}
             -\frac{f'_\alpha\dot f_\alpha}{f_\alpha^2},\\
K(E)&=\tfrac12 A S^{\mathrm{wave}}(E-V_0)
       -A^2\,\mathrm{diag}(\eta_\alpha d_\alpha),\\
\dot K(E)&=\tfrac12 A\dot S^{\mathrm{wave}}(E-V_0)
       -A^2\,\mathrm{diag}(\dot\eta_\alpha d_\alpha+\eta_\alpha\dot d_\alpha).
\end{aligned}
```

The radius multiplies the **row** of the slope matrix. These are the
analytic boundary data of the reference problem, not derivatives fitted
to sampled orbital values. The finite-cutoff distinction matters for
[radial continuity](04_periodic_nmto_seams.md).

### 1.3 Interpolation on the right

Write $G_i=K(E_i)^{-1}$. Differentiating $K G=I$ gives
$\dot G_i=-G_i\dot K_iG_i$. For a matrix function the divided difference
is taken entry by entry:

```math
G[x_0,\ldots,x_p]=
\frac{G[x_1,\ldots,x_p]-G[x_0,\ldots,x_{p-1}]}{x_p-x_0},
\qquad G[x]=G(x),\qquad G[x,x]=\dot G(x).
```

Let $X$ denote the ordered list of nodes. The highest ordinary divided
difference has the barycentric form

```math
w_i=\frac{1}{\prod_{j\ne i}(E_i-E_j)},\qquad
D=G[X]=\sum_i w_i G_i,\qquad L_i=w_i G_iD^{-1}.
```

If $\phi_i(x)$ is a row of augmented channel functions, the NMTO row is
$\chi(x)=\sum_i\phi_i(x)L_i$. Two identities explain the order of the
factors. The matrices sum to the identity, and $K_iL_i=w_iD^{-1}$.
Since the divided difference of a polynomial of degree less than $N$
vanishes,

```math
\sum_i L_i=I,\qquad
\sum_i E_i^m K_iL_i=
\begin{cases}
0,&0\le m<N,\\
D^{-1},&m=N .
\end{cases}
```

Thus the lower energy moments of the kink cancel. Placing $D^{-1}$ on
the left would in general destroy the second identity. The same moment
relations hold after a common energy shift, but the Hamiltonian below
uses the absolute nodes.

### 1.4 Two energy arguments give the overlap and Hamiltonian

For the reference overlap the two-energy kernel is $K[E_i,E_j]$.
For Hermitian kink matrices the inverse identity gives

```math
G_i^\dagger K[E_i,E_j]G_j=-G[E_i,E_j].
```

At a coincident pair this is just the inverse derivative above.
Multiplication by the interpolation matrices on the two sides therefore
reduces the overlap to a double divided difference. Write $X^{(2)}$
for the list with each node repeated twice, and $X^-$ for that list
with **one copy** of the final node removed. Define

```math
B=G[X^{(2)}]=\sum_{ij}w_iw_jG[E_i,E_j],\qquad
P=G[X^-].
```

The equality follows by taking the ordinary divided difference first
in one argument and then in the other, grouping equal nodes together.
For the energy moment, multiplication by the independent variable $z$
gives $(zG)[X^{(2)}]=E_N B+P$. Hence the matrix pair is

```math
S=-D^{-\dagger} B D^{-1},\qquad
H_{\mathrm{ref}}=E_N S-D^{-\dagger}P D^{-1}.
```

Here $D^{-\dagger}=(D^{-1})^\dagger$. Keep the adjoint explicitly for
complex Bloch matrices. Both results are projected onto their Hermitian
parts. The overlap comes from the kink construction, not a second fit of
sampled orbitals. In particular these equations do not remove the
kinetic approximation associated with overlapping wells.

### 1.5 Coordinates for the band solve

With $`S=U\,\mathrm{diag}(\lambda)U^\dagger`$ and all $\lambda>0$, set

```math
T=U\,\mathrm{diag}(\lambda^{-1/2})U^\dagger,\qquad
T^\dagger S T=I,\qquad
\bar H_{\mathrm{ref}}=T^\dagger H_{\mathrm{ref}}T .
```

The corrected solve adds $T^\dagger\Delta H T$ to this last matrix.
If $Z$ contains its orthonormal eigenvectors, $C=T Z$ multiplies the
original basis row $\chi$. Using $Z$ directly with that row changes
the physical density.

## 2. Algorithm

1. At fixed potential solve each radial equation once per site, angular
   momentum and node. For OMT match at the outer radius and evaluate
   the free continuation at the hard radius. Repeat the boundary data
   over magnetic quantum numbers.
2. At each Bloch vector pair the slope and its derivative at each shifted
   energy with the radial data at the corresponding absolute energy.
   Form the kink matrices and their inverse derivatives.
3. Use the highest ordinary difference as the common right denominator.
   Solve for each interpolation matrix on the right.
   Build the two Hermite tables with adjacent repeated nodes and supplied
   first derivatives. Form the two inverse sandwiches.
4. Hermitize the reference pair and compute the symmetric Löwdin
   transformation. Keep the interpolation matrices for evaluating both
   the correction and the density. A singular solve or a nonpositive
   overlap is not replaced by a pseudoinverse or a truncated basis.

## 3. Implementation

All paths below are relative to [`pymuffintin.mto`](../src/pymuffintin/mto/).
The periodic driver uses every real harmonic in increasing site, then
increasing $\ell$ and $m$ order. It does not insert a passive-channel
Schur complement.

| Step | Binding | Contract |
|---|---|---|
| Radial data | [`potential.solve_nmto_radials`](../src/pymuffintin/mto/potential.py) | Native `solve_scalar_radial_block` returns the physical radial data and energy derivatives. |
| OMT match | [`shell.free_continuation` and `continuation_jets`](../src/pymuffintin/mto/shell.py) | Nonzero kinetic energy; decaying irregular solution below zero, standing Neumann above. |
| Kink | [`kink.build_kink_mesh`](../src/pymuffintin/mto/kink.py) | Its argument named `potential_radii` receives `jets.kink_radii`, **not** the outer shell radii. |
| Matrix construction | [`nmto.build_nmto`](../src/pymuffintin/mto/nmto.py) | `green_mesh`, `lagrange_matrices`, `nmto_hamiltonian_overlap` and `lowdin_orthogonalize` produce one `NmtoResult` per Bloch vector. |
| Interpolation and diagonalization | [`electrons.interpolate_nmto_basis` and `solve_nmto_bands`](../src/pymuffintin/mto/electrons.py) | The former uses reference weights. The latter runs on the corrected results in [doc 06](06_regional_nmto_scf.md). |

For `n_site` sites and angular cutoff `l_max` the channel count is
$M=n_{\mathrm{site}}(\ell_{\max}+1)^2$. The leading axis in the node
tables is energy, not the band index:

```text
BoundaryJets                  (N + 1, M)         per value or derivative
KinkMesh.values, derivatives  (N + 1, M, M)
NmtoResult
├─ green, green_derivatives   (N + 1, M, M)
├─ lagrange_matrices          (N + 1, M, M)
├─ hamiltonian, overlap       (M, M)
└─ lowdin
   ├─ transformation          (M, M)
   ├─ hamiltonian             (M, M)
   └─ overlap_eigenvalues     (M,)
```

Adding energy nodes raises the interpolation order, not the number of
bands. Choose the node window for the energies of interest. Increasing
the number of angular channels changes the basis dimension instead.
