# Frozen cubic OMT valence density

**The octree projection is unaccepted.** Its acceptance gate
`G-BDMK-1v2` failed on the earlier fixture, which predates the continuous
OMT fit: the next partition required 8,352 leaves against a budget of
4,096. The gate has not been rerun on the current fixture. Pytest checks
replay and wiring, not acceptance.

[The generator and loader](../../bdmk_fixture.py) use the first corrected
`regional-fft` band solve on the neutral atomic superposition, not a
converged SCF density. Production revisions:

- pymuffintin `da5b8bf222dbb6275baf5b2058c43a12f17a1121`
  (raw interstitial potential and continuous constrained OMT fit)
- libmuffintin `03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e` (release,
  `fft-fftw`); wheel SHA-256
  `6daa5ef629a961b00568d0ae0a738dd1b50819d9bb13f7733f003a360356753f`
- `diamond.npz` SHA-256
  `f6db3d7500b6e884275b2227bbbf02662ef8b5c28f559b08d900b00a0c306631`

Run `python tests/bdmk_fixture.py` with the generator from this directory's
revision and the production sources above to regenerate. The generator
uses the [same input](../../nmto_cubic.py) as the first-step diamond test.
The eight carbon sites occupy a cubic cell of width 6.740879853675 bohr.
All sites use `schroedinger`, a $1s$ core and active $s,p$ channels. There
are 705 radial points through the 1.4 bohr hard radius and 16 more through
the 1.75 bohr potential radius. The 12 bohr real-space cutoff includes
all adjacent images, including cube corners. The energy nodes are
$-0.35,0.25,0.85$ Ha. A half-shifted $2\times2\times2$ mesh gives one
irreducible point and 192 active spatial operations.

The archive stores the unweighted density matrices handed to the regional
projector before charge normalization. The [continuous shell fit](../../../doc/01_continuous_omt_fit.md)
uses one degree-seven polynomial with two free modes per active shell.
The corrected solve had 32 occupied valence electrons and the unscaled
regional projection represented 32.18803439. Neither count is the
independent quadrature reference for the tree.

The radial inputs include the outer slope and curvature used to clamp
each quintic and the numeric fields of the analytic free continuation.
The archive also holds the geometry, active symmetry, NMTO matrix results,
corrected spectrum, occupations and nuclear charges. The same core solve
used in the iteration supplies the full 818-point radial meshes through
6.76947522 bohr and the occupied densities $2(P^2+Q^2)/(4\pi r^2)$,
including the spill beyond the hard sphere. Loading uses no pickle and
rebuilds the periodic envelopes from geometry and energies without the
native extension or a new potential, radial or band solve.

[The standalone check](../../check_bdmk_1.py) uses the direct symmetry
average on a spherical quadrature independent of the tree. From an atom,
the rays cover $x\ge y\ge |z|$ up to the diamond Voronoi faces
$x+y+z=3L/8$ and $x+y=L/2$ for cell width $L$. The 192 equivalent wedges
cover the whole cell. The rule splits at the local sphere boundaries and
at entry into the nearest neighbor's overlapping shell. Charge includes
the nucleus region; the volume-weighted relative error norms exclude
$r<0.2a_R$. The maximum is normalized by the maximum absolute reference
density over the same probes. No occupation normalization is applied.
If the next balanced partition exceeds the leaf budget the check fails
before sampling it. Errors on the preceding complete tree are reported
only as diagnostics in that case.
