# 07. Fixed-orbital exchange

Given a frozen scalar product input and occupations for one spin channel,
compute the Fock matrix and its exchange energy. The orbitals and potential
stay fixed. This is a separate calculation from the regional NMTO loop,
not a self-consistent Hartree–Fock solver.

The native scalar product and $k-q$ conventions are in
[libmuffintin doc 18](https://github.com/weiyiguo9/libmuffintin/blob/main/doc/18_lapw_mpb_thc_integration.md).
The Python interchange schema is in
[libmuffintin doc 21](https://github.com/weiyiguo9/libmuffintin/blob/main/doc/21_python_binding_and_export_schema.md).
The native Coulomb expansion and Weinert blocks are in
[libmuffintin doc 15](https://github.com/weiyiguo9/libmuffintin/blob/main/doc/15_weinert_coulomb_metric.md).

## 1. Formulas

### 1.1 Pair vertices

For transfer $q$, the pair column labeled by $k,i,j$ combines the internal
orbital $i$ at mapped point $k-q$ with external orbital $j$ at $k$. At a
sampled point $r$, the scalar-spin pair is

```math
\rho^{q,k}_{ij}(r)=e^{iG_{\mathrm{wrap}}(k,q)\cdot r}
\left[\psi^{L*}_{k-q,i}(r)\psi^L_{k,j}(r)
+\psi^{S*}_{k-q,i}(r)\psi^S_{k,j}(r)\right].
```

The native sampler supplies the large and small orbital components and the
adapter applies the per-column reciprocal-wrap phase. The $G_{\mathrm{wrap}}$
and $k-q$ gauge is the one defined in libmuffintin doc 18; it is not a second
pair convention.

Write the auxiliary coefficients as $C^q_{kij,A}$, with pair rows and
auxiliary columns. The flattened pair index is

```math
\mathrm{column}(k,i,j)=k n_{\mathrm{orb}}^2+i n_{\mathrm{orb}}+j.
```

### 1.2 Sampled auxiliary coordinates

At fixed transfer let $X_{xp}$ be the sampled pair values, with grid
point $x$ and flattened pair index $p$. On each region form
$`Y=\mathrm{diag}(\sqrt{\omega_x})X`$ with quadrature weights $\omega_x$.
There are two distinct uses of this weighted matrix.

**Muffin-tin local RI.** For each represented site diagonalize the pair
overlap. With relative cutoff $\eta$, keep the columns

```math
Y^\dagger Y=U\Lambda U^\dagger,\qquad
C^{\mathrm{MT}}_{p a}=U_{p a}\sqrt{\lambda_a},
\qquad \lambda_a>\eta\lambda_{\max}.
```

Each site contributes an independent block. The squared residual is
the sum of the discarded eigenvalues over sites.

**Interstitial ISDF.** Select rows $J$ by column-pivoted QR on $Y^{\mathsf T}$.
The fit uses weighted samples, but the vertex uses the **unweighted**
values at the selected points:

```math
\min_\zeta\ \lVert Y-\zeta Y_{J,:}\rVert_F,\qquad
C^{\mathrm{I}}_{p a}=X_{J_a,p}.
```

The hybrid representation concatenates the site blocks and then the
interstitial columns. This changes the auxiliary dimension, not the
pair ordering.

### 1.3 Coulomb pairing

For a representation with Coulomb matrix $V^q$, its pair-space kernel is

```math
K^q_{kij,k'i'j'}=
\sum_{A,B} C^{q*}_{kij,A}V^q_{AB}C^q_{k'i'j',B}.
```

For a sampled representation, start from the native mixed-product basis
(MPB) kernel

```math
K^q_{p r}=\sum_{A,B}(C^{q,\mathrm{MPB}}_{p,A})^*
V^{q,\mathrm{MPB}}_{AB}C^{q,\mathrm{MPB}}_{r,B},
```

then project it into the requested coordinates. With $C^q$ now denoting
the trial coefficients and the star denoting elementwise conjugation,

```math
D^q=\mathrm{pinv}(C^{q*}),\qquad
V^{q,\mathrm{trial}}=\frac{1}{2}\left[D^qK^q(D^q)^\dagger
+\left(D^qK^q(D^q)^\dagger\right)^\dagger\right].
```

This describes the adapter's projection, not a separately assembled
sample-grid Coulomb algorithm. In a hybrid basis the matrix is full: the MT–MT,
MT–interstitial, interstitial–MT, and interstitial–interstitial blocks are
retained. The native MPB reference itself contains the corresponding
muffin-tin and interstitial Coulomb couplings described in libmuffintin doc 15.

### 1.4 Exchange and energy weights

For one selected scalar spin channel, the Fock contraction is

```math
\Sigma^x_{k,jl}=-\sum_q w_q\sum_i f_{k-q,i}
\sum_{A,B}C^{q*}_{kij,A}V^q_{AB}C^q_{kil,B}.
```

Here $k-q$ is taken from the explicit native map for each $q$;
$f_{k-q,i}$ is the occupation of the internal orbital, and $j,l$ are the
external orbital indices at $k$. The exchange-energy output is

```math
E_x=\frac{1}{2}\sum_k w_k\sum_j f_{k,j}
\mathrm{Re}\Sigma^x_{k,jj}.
```

The $q$ weights enter the self-energy; the $k$ weights enter the energy trace.
Quadrature weights of a parent sampling grid are used only while constructing
sampled auxiliary representations. They are not another factor in this
exchange contraction. The implementation does not infer weights, occupations,
chemical potential, or spin degeneracy from orbital energies.

## 2. Algorithms

Choose one spin channel and the same retained band window for all
transfers. The diagram shows the two ways to obtain a matched pair
of vertices and Coulomb matrix for each transfer. The sampled path
**also needs the native MPB**.

```mermaid
flowchart TD
    A["Frozen scalar input for one transfer"] --> B["Build MPB vertices and Coulomb matrix"]
    B --> C{"Which coordinates?"}
    C -->|Native MPB| D["Use native vertices and matrix"]
    C -->|Sampled| E["Sample pairs on the supplied grid"]
    E --> F["Fit site RI, interstitial ISDF or both"]
    C -->|Sampled| G["Form MPB pair kernel for projection"]
    G --> H["Project kernel into fitted coordinates"]
    F --> H
    D --> I["Contract with mapped occupations and transfer weight"]
    H --> I
    I --> J["Sum transfers, then take the weighted energy trace"]
```

The representation and its Coulomb block must refer to the same transfer
and auxiliary ordering. Sum each transfer once. The internal occupation
is gathered at the mapped point before contraction; the final trace uses
the external occupations at the original point.

## 3. Implementation

### 3.1 Input and provider boundary

`MuffintinAdapter.from_files(checkpoint_path, input_path)` lazily imports
`libmuffintin`, loads the checkpoint with `load_checkpoint`, and constructs
`CheckpointPhysics`. It passes the input path to
`CheckpointPhysics.scalar_product_input` for $q=0$, reads the ordered
`k_fractional` coordinates from `export_orbitals`, and constructs the rest of
the $q$ slice from those coordinates. The native input is the existing Input
V3 TOML accepted by `scalar_product_input`. Use a full mesh closed under
the resulting transfers: every $k-q$ must fold onto an existing point.
The NMTO-only input in doc 06 is not a native product configuration.

The native/Python boundary uses `libmuffintin.pyexport` version 1. The adapter
consumes `export_orbitals`, `export_pair_layout`, `export_kq_map`,
`export_geometry`, `export_radials`, `sample_scalar_orbitals`, and the MPB
vertex/Coulomb exports. Exported arrays are converted into the backend-neutral
contracts in [`contracts.py`](../src/pymuffintin/contracts.py).
Important Python shapes are:

| Contract | Shape and meaning |
| --- | --- |
| `OrbitalWindow` | `energies[n_k,n_orb]`, one basis-by-band eigenvector matrix per $k$, the common band start, and one selected `spin`. |
| `PairLayout` | `n_columns` counts all ordered pairs at all points. `column(k_index, left, right)` implements section 1.1. |
| `PairSamples` | `values[n_point,n_columns]`, Cartesian `points[n_point,3]`, `weights[n_point]`, and site indices (`-1` for every non-MT sample). |
| `AuxiliaryRepresentation` | Pair coefficients with `n_columns` rows, grouped into ordered regional blocks. |
| `CoulombBlock` | One complex square matrix and its matching `q_index` and explicit Gamma policy. |
| `FixedOccupation` | `values[n_k,n_orb]`, `k_weights[n_k]`, `q_weights[n_q]`, and `k_minus_q_indices[n_q,n_k]`. |

`Orbitals`, `LocalProduct`, and `Coulomb` are the provider protocols in
[`providers.py`](../src/pymuffintin/providers.py).
[`MuffintinAdapter`](../src/pymuffintin/backends/muffintin.py) supplies
the native-backed orbital, MPB, sampling and Coulomb operations.

### 3.2 Concrete construction and use

Supply the two paths, MPB cutoffs (`product_l_max`, `product_g_max`,
`overlap_tolerance`), Coulomb expansion order `coulomb_lexp` and the
`float64` arrays `occupancies`, `k_weights` and `q_weights` in section 3.1.
Use per-spin occupations and normalized weights. The contraction does not
renormalize them.

```python
import numpy as np

from pymuffintin.backends.muffintin import MuffintinAdapter
from pymuffintin.contracts import FixedOccupation
from pymuffintin.mbpt import fixed_orbital_exchange

adapter = MuffintinAdapter.from_files(checkpoint_path, input_path)
representations = tuple(
    adapter.build_mpb(
        q_index,
        spin=0,
        product_l_max=product_l_max,
        product_g_max=product_g_max,
        overlap_tolerance=overlap_tolerance,
    )
    for q_index in range(adapter.n_q)
)
coulomb_blocks = tuple(
    adapter.coulomb(
        representation,
        gamma_policy="spherical_average_subtracted",
        lexp=coulomb_lexp,
    )
    for representation in representations
)
occupation = FixedOccupation(
    values=occupancies,
    k_weights=k_weights,
    q_weights=q_weights,
    k_minus_q_indices=np.stack(
        [adapter.k_minus_q_indices(q_index) for q_index in range(adapter.n_q)]
    ),
)
result = fixed_orbital_exchange(representations, coulomb_blocks, occupation)
```

For a sampled representation, keep the same adapter and call `build_mpb`
first for each transfer. It caches **one** MPB per transfer, so use the
same spin and cutoffs through the corresponding Coulomb request. Passing
the cached MPB object itself returns its native matrix. Other objects with
the matching layout take the projection in section 1.3. The only supported
`gamma_policy` is `"spherical_average_subtracted"`.

| Sampled step | Binding and return value |
|---|---|
| Parent grid | `adapter.sample(q_index, points, weights, regions, spin=...)` returns `PairSamples`. Supply Cartesian points, quadrature weights and native region tags. MT rows identify a site and radial index; all other rows are grouped as interstitial. |
| Site blocks | [`muffin_tin_lri(samples, cutoff=...)`](../src/pymuffintin/auxiliary/lri.py) returns one representation containing all represented sites. |
| Interstitial | [`interstitial_thc(samples, rank=...)`](../src/pymuffintin/auxiliary/thc.py) returns a representation and an `IsdfSelection`. Its point indices refer to the original parent grid. |
| Combined | [`build_hybrid_coulomb(mt, interstitial, adapter, gamma_policy=..., lexp=...)`](../src/pymuffintin/auxiliary/hybrid.py) returns the concatenated representation and one full Coulomb block. |

### 3.3 Outputs and scope boundary

[`fixed_orbital_exchange`](../src/pymuffintin/mbpt/hf.py) returns an
`ExchangeResult` containing `sigma_x` with shape `[n_k,n_orb,n_orb]` and one
finite scalar `exchange_energy`. There is no output by $q$, no orbital update,
and no separate spin axis or spin sum. `spin` must therefore be selected
consistently when building the native pair inputs and occupations.

`PairLayout.core_orbital` is descriptive metadata here. The MPB and sampled
builders use the full retained `n_orb` pair window, while `FixedOccupation`
and `ExchangeResult` have no valence/core sector separation. This path does
not implement CV, VC, or CC exchange or return separate valence/core
self-energies; it must not be read as core–valence exchange support.
