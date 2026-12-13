---
title: Twelve-test-mass model
description:
    Definitions, equations, numerics and limits of the correlated Newtonian
    noise model of the ET-Δ triangle.
---

The twelve-test-mass model computes the Newtonian noise (NN) that the seismic
field imprints on the three interferometers of a triangular detector, including
the correlation between interferometers. Each interferometer is a Michelson of
two Fabry–Pérot arms, so its strain is set by four cavity mirrors (test masses),
twelve in all. The model gives the one-sided cross-spectral density (CSD) matrix
$C_{kl}(f)$ of the three strain channels, and the same matrix at the level of
the test masses. The Python interface is documented in
[Twelve test masses](api/twelve.md); this page defines what is computed.

## Notation and conventions

| Symbol                   | Meaning                                                       | Unit       |
| ------------------------ | ------------------------------------------------------------- | ---------- |
| $f$, $\omega = 2\pi f$   | frequency, angular frequency ($f > 0$; spectra are one-sided) | Hz, rad/s  |
| $\rho_0$, $c_P$, $c_S$   | density, P-wave and S-wave speed of the half space            | kg/m³, m/s |
| $\lambda_L$, $\mu_L$     | Lamé parameters of the medium                                 | Pa         |
| $G$                      | gravitational constant                                        | m³/(kg s²) |
| $\mathbf r = (x, y, z)$  | position; $z$ is depth, positive downward                     | m          |
| $\mathbf u$, $\mathbf a$ | seismic displacement; Newtonian acceleration of a mass        | m, m/s²    |
| $\nu$                    | corner (vertex) index, $\nu = 0, 1, 2$                        |            |
| $j, j'$; $k, l$          | test-mass index; interferometer index                         |            |
| $L$                      | cavity length (input to end test mass)                        | m          |
| $S_\nu(f)$, $p_\nu(f)$   | incoming one-axis PSD at corner $\nu$; its P fraction         | m²/Hz      |
| $F_\nu = 1/\kappa_\nu^2$ | level factor ($\kappa_\nu$: amplitude mitigation factor)      |            |
| $U_{\nu;jj'}(f)$         | along-beam displacement CSD of masses $j, j'$ of corner $\nu$ | m²/Hz      |
| $C_{kl}(f)$              | strain CSD between interferometers $k, l$                     | 1/Hz       |
| $\alpha_{kl}(f)$         | correlation coefficient $C_{kl}/\sqrt{C_{kk} C_{ll}}$         |            |

Coordinates are horizontal $x, y$ and depth $z$. Interferometer $k$ sits at
vertex $k$ of the triangle; its positive arm runs to vertex $k+1$ and its
negative arm to vertex $k+2$.

**Cross-spectral density.** For two real channels $x_a(t)$, $x_b(t)$ sampled at
$f_s$ over $N$ samples, with $X = \mathrm{rfft}(x)$ and $E[\cdot]$ the average
over realisations,

$$
C_{ab}(f) = \frac{2}{f_s N}\, E\!\left[X_a\, X_b^{*}\right]
$$

(Harms, Living Rev. Relativ. 22, 6 (2019), eqs. 274–275). A signal $x(t) =
\mathrm{Re}[\hat x\, e^{-i\omega t}]$ has a Fourier transform proportional to
$\hat x^{*}$, so for one mode of power $P$ whose channels have the responses
$R_a$, $R_b$ per unit amplitude,

$$
C_{ab} = P\, R_a^{*} R_b .
$$

$C$ is Hermitian and positive semidefinite at every frequency. A pure delay
$x_b(t) = x_a(t - \tau)$ gives $C_{ab} = C_{aa}\, e^{+2\pi i f \tau}$.
`scipy.signal.csd(x_a, x_b)` returns the conjugate, $C_{ba}$; compare with
`csd(x_b, x_a)`.

## The field

**Medium.** One homogeneous isotropic elastic half space $z \ge 0$. There is no
layering, attenuation, topography or scattering by the cavern.

**Incident body waves.** The field is an incoherent sum of plane waves arriving
from below. A mode is one wave type $\tau \in \{\mathrm{P}, \mathrm{SV},
\mathrm{SH}\}$ from one upgoing direction $\mathbf n$ (with $n_z < 0$) and a
random phase. With $\phi$ the azimuth of $\mathbf n$ and $\mathbf t =
(-\sin\phi, \cos\phi, 0)$,

$$
\text{P: } \hat{\mathbf e} = \mathbf n, \qquad
\text{SH: } \hat{\mathbf e} = \mathbf t, \qquad
\text{SV: } \hat{\mathbf e} = \mathbf t \times \mathbf n ,
$$

and the wavevector is $\mathbf K = (\omega/c_\tau)\,\mathbf n$ with $c_P$ for P
and $c_{SV} = c_{SH} = c_S$. Modes are independent. With a normalised direction
density $\varrho(\mathbf n)$ on the upgoing hemisphere (isotropic by default,
$\varrho = 1/2\pi$) and the PSDs $A_\tau(f)$ of the incident displacement
amplitude of each type, the power of a mode is $P_m =
A_{\tau(m)}\,\varrho(\mathbf n_m)\,\Delta\Omega_m$.

**Free surface.** Each incident component is accompanied by three reflected ones
with the same horizontal wavevector $k_h$ and vertical wavenumbers $q_P =
\sqrt{(\omega/c_P)^2 - k_h^2}$, $q_S = \sqrt{(\omega/c_S)^2 - k_h^2}$. Their
amplitudes follow from the traction-free conditions at $z = 0$,

$$
\sigma_{xz} = \sigma_{yz} = \sigma_{zz} = 0, \qquad
\sigma_{ij} = \lambda_L \delta_{ij}\, \nabla\!\cdot\!\mathbf u
+ \mu_L(\partial_i u_j + \partial_j u_i),
$$

a $3\times 3$ linear system (Knott 1899; Aki & Richards 2002, ch. 5). It
includes P–SV conversion and the evanescent reflected P wave: for an incident SV
wave beyond the critical angle $k_h > \omega/c_P$, $q_P$ is imaginary and the
root with $\mathrm{Im}\,q_P > 0$ is taken, so the component decays with depth.
SH decouples. The free-field displacement of a mode is the sum of its four
components, $\mathbf u_m(\mathbf r) = \sum_q \xi_q\, \hat{\mathbf e}_q\,
e^{i\mathbf K_q\cdot\mathbf r}$.

**Rayleigh component (optional).** An independent Rayleigh surface-wave field
can be added, with its own surface vertical displacement PSD and the half-space
Rayleigh phase speed. Its displacement at depth $z$ is the Rayleigh
eigenfunction times the surface amplitude; gravity and cavern terms are those
below. It is a check: it contributes well below the body waves at a depth of
hundreds of metres. It is set through the Rayleigh share $r_\nu(f)$, the
fraction of the total horizontal one-axis PSD at the test-mass depth that it
carries ($r_\nu = 0$: none).

## Field parameters: level, P fraction and level factor

The body-wave field of corner $\nu$ is given by three inputs, defined on the
**incoming** field (upgoing P, SV and SH waves, before the free-surface
reflections and conversions are added):

$$
S = S^{(P)} + S^{(S)}, \qquad p = S^{(P)}/S ,
$$

with $S$ the one-axis displacement PSD (m²/Hz) and $p$ the P fraction. For an
isotropic incoming ensemble a P wave gives $A_P/3$ along any axis, and the two
shear types together $(A_{SV} + A_{SH})/3$, so

$$
A_P = 3\,p\,S, \qquad A_{SV} = A_{SH} = 1.5\,(1 - p)\,S .
$$

The corner level is $F_\nu S_\nu(f)$ with the level factor $F_\nu =
1/\kappa_\nu^2$ ($\kappa_\nu = 1$: no mitigation, the default). $S$ and $p$ may
depend on frequency and differ between corners. $(S, p)$ do not depend on depth.
The reference value for an equipartitioned diffuse field is

$$
p_{\mathrm{eq}} = \frac{1}{1 + 2\,(c_P/c_S)^3},
$$

for example 0.059 at $c_P/c_S = 2$ (`p_equipartition`); it is a reference value
of $p$ only.

At depth $z$ the **total** field (incident plus reflected) differs from the
incoming one. Its one-axis PSDs, reported as diagnostics and never used as
inputs, are

$$
S_{\mathrm{tot},h}(z) = \tfrac12 \sum_{a\in\{x,y\}} \sum_m P_m |u_{m,a}(z)|^2,
\qquad
S_{\mathrm{tot},v}(z) = \sum_m P_m |u_{m,z}(z)|^2 .
$$

The incoming field is the natural input because it is what a full-space model
(Harms, arXiv:2608.22401, eq. 8) calls the field, where incoming and total
coincide. A P fraction defined on a P–SV-only ensemble that excludes SH is not
comparable with this $p$.

## Gravity at a test mass

A test mass at $\mathbf r_0$ feels three contributions, all linear in the
free-field displacement of a mode.

**Bulk density and free surface.** The medium has the density perturbation
$\delta\rho = -\rho_0 \nabla\!\cdot\!\mathbf u$ in $z > 0$ and the moving free
surface carries $\delta\sigma = -\rho_0 u_z(z = 0)$ ($u_z$ positive downward):

$$
\mathbf a_{\mathrm{bulk+surf}}(\mathbf r_0) =
G\!\int_{z>0}\!\delta\rho\,\frac{\mathbf r - \mathbf r_0}{|\mathbf r - \mathbf r_0|^3}\,d^3r
+ G\!\int_{z=0}\!\delta\sigma\,\frac{\mathbf r - \mathbf r_0}{|\mathbf r - \mathbf r_0|^3}\,d^2r_h .
$$

For one plane component the horizontal integral is exact (a Fourier grating) and
the depth overlap has a closed form. In the full space (no surface) this is
$\mathbf a = 4\pi G \rho_0\, \mathbf u_P$, with $\mathbf u_P$ the longitudinal
part of $\mathbf u$: shear waves source no gravity. The half space tends to this
limit far below the surface.

**Cavern.** A test mass sits in a cavern of radius $R$ small compared with the
wavelength. The missing rock, displaced with the total free-field displacement
at the test mass, adds a dipole layer on the cavern wall:

$$
\mathbf a_{\mathrm{cav}}(\mathbf r_0) = -\tfrac{4\pi}{3}\, G \rho_0\, \mathbf u_m(\mathbf r_0),
$$

independent of $R$ at leading order. Deep in the medium, bulk plus cavern give

$$
\mathbf a = \tfrac{8\pi}{3} G\rho_0\, \mathbf u_P - \tfrac{4\pi}{3} G\rho_0\, \mathbf u_S ,
$$

so shear waves (SH, which has no bulk term, entirely) reach the strain only
through the cavern. The term is valid for $kR \ll 1$ (relative correction of
order $(kR)^2/10$). The total is $\mathbf a_m = \mathbf a_{\mathrm{bulk+surf}} +
\mathbf a_{\mathrm{cav}}$ per unit incident amplitude.

## Displacement and strain

**Displacement.** The mirror is a free mass above the suspension resonances.
With $d^2/dt^2 \to -\omega^2$,

$$
\delta\mathbf x_{m,j}(f) = -\frac{\mathbf a_m(\mathbf r_j)}{\omega^2}.
$$

The test mass is small compared with the wavelength, so only the acceleration at
its centre matters.

**Along-beam projection.** Only the displacement along the beam axis
$\boldsymbol\eta_j$ (the unit vector from the input to the end test mass) enters
the interferometer phase at first order:

$$
v_{m,j}(f) = \boldsymbol\eta_j\cdot\delta\mathbf x_{m,j}
= -\frac{\boldsymbol\eta_j\cdot\mathbf a_m(\mathbf r_j)}{\omega^2}.
$$

Transverse motion enters at second order; vertical motion and rotations, through
Earth curvature, tilt and cross-coupling, at about $10^{-3}$ in amplitude. Both
are neglected.

**Four-mirror strain.** The beamsplitter is suppressed by the arm-cavity gain
and is not a test mass. With $u_j = \boldsymbol\eta_j\cdot\delta\mathbf x_j$,

$$
h_k = \frac{(u_{\mathrm{ETM1}} - u_{\mathrm{ITM1}}) - (u_{\mathrm{ETM2}} - u_{\mathrm{ITM2}})}{L}
= \sum_j c_{kj}\, u_j, \qquad c_{kj} \in \{-1/L,\,0,\,+1/L\}.
$$

For a long-wavelength metric perturbation this reduces to the usual $d_k : h$.

## Corners, block-diagonal assembly, outputs

Each corner (vertex) $\nu$ holds four test masses: the two input masses of
interferometer $\nu$, the first end mass of interferometer $\nu - 1$ and the
second end mass of interferometer $\nu + 1$ (indices mod 3). In the layout the
two low-frequency beam tubes of a tunnel are $s$ apart (`tube_spacing`); every
interferometer's `inner_arm` uses the inner tube, so every tunnel holds one
inner and one outer beam and the three corners are identical up to a 120°
rotation.

- Each corner has its **own** field: its own $S_\nu(f)$, $p_\nu(f)$, $F_\nu$ and
  optional Rayleigh share. The default is identical corners; asymmetric corners
  are one input change.
- Corners are **independent**. Test masses of different corners are about 10 km
  apart, and their correlation is set to zero: no pair between corners is ever
  computed.
- The $12\times 12$ test-mass CSD is block diagonal, $U = \mathrm{diag}(U_0,
  U_1, U_2)$, with $4\times 4$ blocks. Each block is a Gram matrix, hence
  positive semidefinite, so $U$ and the channel matrix are valid covariances.

**Outputs.** Let $m$ run over all modes of corner $\nu$. Then

$$
U_{\nu;jj'}(f) = \sum_m P_m(f)\, v_{m,j}^{*}\, v_{m,j'} \qquad (\mathrm{m^2/Hz}),
$$

with the continuous limit $\sum_m P_m \to \sum_\tau \int A_\tau \varrho\,
d\Omega$, and the $3\times 3$ channel matrix with the coupling matrix of the
strain formula,

$$
C_{kl}(f) = \sum_{j,j'} c_{kj}\, U_{jj'}(f)\, c_{lj'} \qquad (1/\mathrm{Hz}).
$$

It is Hermitian and positive semidefinite. The contribution of the test-mass
pair $(j, j')$ to a fixed channel pair is $\Pi^{(kl)}_{jj'} = c_{kj} U_{jj'}
c_{lj'}$ (non-zero only inside a corner), and

$$
\sum_{j,j'} \Pi^{(kl)}_{jj'}(f) = C_{kl}(f)
$$

so a figure of which test-mass pair carries the correlation and the channel
matrix come from the same numbers. The wave types are independent, so the corner
block is a linear recombination of dimensionless unit-power blocks $\tilde
U^\tau_\nu = \int \varrho\, d\Omega\, v^{\tau *}_j v^\tau_{j'}$ that do not
depend on $S$, $p$ or $F$:

$$
U_\nu(f) = F_\nu S_\nu(f)\left[\,3 p_\nu \tilde U^{\mathrm P}_\nu
+ 1.5\,(1 - p_\nu)\big(\tilde U^{\mathrm{SV}}_\nu + \tilde U^{\mathrm{SH}}_\nu\big)\right]
\;(+\ \text{Rayleigh block}).
$$

A scan in $p$ or a change of spectrum is therefore a cheap recombination
(`TwelveCornerCovariance.recombine`); the same holds for $C$ and $\Pi$. With
identical corners every block is the 120° rotation of the others, the diagonal
of $U_\nu$ is the same for the four masses, and $C_{11} = C_{22} = C_{33}$.

A result (`TwelveCornerCovariance`) holds `channel_matrix` `(F, 3, 3)`, the
test-mass blocks (`corner_blocks`, the block-diagonal `tm_matrix`), the pair
contributions, the unit blocks per wave type (`type_blocks`) and a `metadata`
mapping with the provenance of the run (package version, configuration hash and
YAML, engine and node count, preset, whether the result is provisional, the
normalisation).

## Normalisations

The raw level is set by $F_\nu S_\nu$. A normalisation multiplies it by a real
positive factor $g(f)$ so that a chosen output matches a target curve. Exactly
one mode applies at a time; the factor scales the unit blocks, $U$, $C$ and
$\Pi$ identically, so the sum rule is preserved. It is applied last, after the
corner fields.

**`test_mass`: fix the single-test-mass level.** For corner $\nu$ the
single-test-mass strain-equivalent PSD is

$$
S_{1,\nu}(f) = \frac{1}{4L^2}\sum_{j\in\nu} U_{\nu;jj}(f) \qquad (1/\mathrm{Hz}),
$$

the mean over the four masses of the corner, so no mass is the reference. Then
$g_\nu(f) = S_{\mathrm{target},\nu}(f)/S_{1,\nu}(f)$. The target is a
single-test-mass curve (for example the body-wave term of a noise budget that
sums four uncorrelated test masses, divided by 4 and by $\kappa_\nu^2$); the
level factor $F_\nu$ drops out of the result, so the mitigation of a corner
belongs in its target. The channel PSD then follows from the geometry and is
generally not four times $S_1$: the two input masses of one interferometer are
correlated, which gives about 3/4 of that value at low frequency.

**`channel_mean`: fix the mean channel level.**

$$
g(f) = \frac{S_{\mathrm{target}}(f)}{\left[C_{11}(f) + C_{22}(f) + C_{33}(f)\right]/3},
$$

applied to all corners, so that the mean channel PSD equals the target. One real
factor per frequency multiplies every corner, so **coherences are unchanged**
and the relative differences between channels and corners are kept (the ratios
$F_\nu : F_{\nu'}$ survive). When correlation cases that differ in $p$, speeds,
distances or corner asymmetry are compared, `channel_mean` makes every case have
the same mean channel PSD, so only the correlation differs. It exists wherever
$\sum_k C_{kk} > 0$; the engine raises an error where it is zero.

Under both modes the level $S$ drops out of every result: only the meaning of
$p$ affects the coherences.

## Frequency stretch

Every term depends on the speeds only through $\omega/c$ times a length (a pair
distance, the depth, the tube spacing). Scaling **both** speeds by $s$ at fixed
lengths therefore gives

$$
\alpha_{kl}(f;\, s c_P,\, s c_S) = \alpha_{kl}(f/s;\, c_P,\, c_S).
$$

The PSDs change only by one real factor common to all channels ($\propto
s^{-4}$, from $\delta x = -a/\omega^2$ with $a$ a function of $\omega/c$), which
the normalisations remove. The cavern term has no length scale at leading order,
so it does not break the property. Limits: it holds at fixed $p$ and fixed
$c_P/c_S$ (a frequency-dependent $p(f)$ is not stretched); scaling the lengths
by $1/s$ is the same operation only if all lengths scale together (pair
distances, depth and tube spacing); the finite-radius cavern correction of order
$(kR)^2/10$, which the model does not include, would break it.

## Numerics

`TwelveTestMassConfig.numerics.engine` selects the engine; all engines return
the same result class.

- `quadrature` (default): for masses at one depth the azimuth integral is done
  analytically (Jacobi–Anger expansion, a finite combination of the Bessel
  functions $J_0$, $J_1$, $J_2$ of $k_h \rho_{jj'}$), which leaves a smooth
  integral over the incidence angle. It is evaluated by Gauss–Legendre
  quadrature; for SV incidence the integral is split at the critical angle
  $\sin\gamma_c = c_S/c_P$, where the reflected P wave turns evanescent. The
  node count is controlled automatically: starting from an estimate of the
  oscillation of the integrand, it moves up a fixed ladder of counts, and a
  result is accepted when the next rung agrees to `tolerance` (default
  $10^{-6}$, in the normalised error $\max|U_{mn} -
  U'_{mn}|/\sqrt{U_{mm}U_{nn}}$); the finer result is returned. `n_theta` fixes
  the count instead. The recorded `nodes` is the largest count used. It needs
  equal-depth masses and an isotropic direction density.
- `grid`: a two-dimensional midpoint grid of incident directions (`n_polar`,
  `n_azimuth`), the reference implementation. Slower, supports anisotropic
  directional densities, and serves as a cross-check.
- `closed_form`: the full-space closed form with spherical Bessel kernels ($1 -
  j_0 + 2 j_2$ family, Harms 2019; Badaracco & Harms 2019). It has no free
  surface and no Rayleigh component. It is an independent benchmark of the other
  engines and a self-contained fallback.

Convergence control means a result carries a numerical error bound you chose
(`tolerance`), not a fixed grid; compare two engines or two tolerances for any
configuration far from the tested ones.

## Presets (provisional)

A configuration may name a preset instead of giving the site parameters. Both
presets are **provisional**: using one emits a warning and sets
`metadata["provisional"]`, and the values are to be replaced before production
data. There is no default preset; the seismic `spectrum` is always required.

| Parameter                                                | `et_lf_triangle` | `simplified_400m` |
| -------------------------------------------------------- | ---------------- | ----------------- |
| $c_P$ (m/s)                                              | 5000             | 6000              |
| $c_S$ (m/s)                                              | 2500             | 3500              |
| $\rho_0$ (kg/m³)                                         | 2700             | 2500              |
| input-mass distance $d_{\mathrm{ITM}}$ from vertex (m)   | 64.12            | 65                |
| end-mass distance $d_{\mathrm{ETM}}$ from far vertex (m) | 536.35           | 465               |
| cavity length $L$ (m)                                    | 10 000           | 10 000            |
| tube spacing (m)                                         | 3.8              | 0                 |
| depth (m)                                                | 300              | 300               |
| cavern radius $R$ (m)                                    | 10               | 10                |
| $p$ of the incoming field                                | 1/3              | 0.3               |

`et_lf_triangle` follows the layout of a provisional low-frequency ET-Δ triangle
(chiral two-tube layout, positive arm in the inner tube; the layout follows the
public layout code). `simplified_400m` is a simplified geometry around the
single inter-interferometer distance of 400 m of Harms (arXiv:2608.22401); the
paper gives one distance but the layout needs two, so the end-mass distance is
chosen such that the input-mass–end-mass pair on one arm line is 400 m apart.
This mapping is a provisional choice. The Rayleigh share is zero in both.

## Example: the correlation coefficient

`docs/examples/twelve_tm_alpha.py` prints $\alpha(f)$ of interferometers 1 and 2
for both presets and for $p = p_{\mathrm{eq}}$ (0.059 and 0.090 for the two
media) and $p = 1/3$. The seismic level drops out of $\alpha$. For identical
corners all three pairs of interferometers have the same $\alpha$, which is
real.

| Preset            | $p$             | 1 Hz   | 2 Hz   | 3 Hz   | 5 Hz   | 7 Hz   | 10 Hz  |
| ----------------- | --------------- | ------ | ------ | ------ | ------ | ------ | ------ |
| `et_lf_triangle`  | $p_\mathrm{eq}$ | -0.389 | -0.134 | -0.041 | +0.024 | +0.051 | +0.023 |
| `et_lf_triangle`  | 1/3             | -0.397 | -0.237 | -0.164 | +0.029 | +0.107 | +0.077 |
| `simplified_400m` | $p_\mathrm{eq}$ | -0.459 | -0.343 | -0.207 | -0.076 | +0.039 | +0.069 |
| `simplified_400m` | 1/3             | -0.460 | -0.364 | -0.276 | -0.126 | +0.056 | +0.117 |

The table is checked against the script's output by the test suite.

## Benchmarks

The test suite checks the engine against independent references. Numbers below
are the tolerances and values asserted by `tests/twelve/test_benchmarks.py`.

- **Full space.** The direction-grid engine with the free surface switched off
  agrees with the closed form to $10^{-3}$ in the normalised error $\max
  |C_{mn} - C'_{mn}|/\sqrt{C_{mm} C_{nn}}$ over all corners at 1, 5, 10 and 20
  Hz.
- **Deep limit.** The free surface reflects every upgoing wave, so far below it
  the half-space field is the incident plus the reflected field: twice the
  incident power. At the equipartition fraction $p_{\mathrm{eq}}$ this is the
  isotropic full-space field, and the half space at a depth of 40 P wavelengths
  equals twice the closed form to $10^{-3}$ at 1, 5 and 20 Hz. The deviation
  shrinks with depth (the error at 3 wavelengths is more than ten times the one
  at 40), and at $p = 1/3$ no depth reaches the full space (the error stays
  above 0.05), because P–SV conversion changes the composition.
- **Published pair benchmark** (Harms, arXiv:2608.22401): two input masses 65 m
  apart in a 60° V, 5000/2500 m/s, $p = 1/3$, 5 Hz, full space with cavern. The
  acceleration coherence of the pair is +0.473 (to ±0.0005), the strain element
  in units of the shear single-mass PSD is −0.948 (±0.003), and the single-mass
  PSD in the same units is $3p + 1$ (2 at $p = 1/3$, to $10^{-3}$), also from
  the direction-grid engine independently of the closed form.
- The closed form shares no code path with the engine except the result class.

## Limitations

Not modelled: layering, attenuation, topography, scattering of the field by the
cavern, non-spherical halls and tunnels, rotations and vertical or transverse
strain coupling, **correlations between corners** (about 10 km apart), cavern
acoustic noise in the seismic model, and transient sources. The cavern term is
leading order in $kR$. Site parameters (medium, layout, depth, cavern radius,
spectrum and $p$) are caller inputs; the presets above are provisional.

## References

- Harms, J. (2019), _Terrestrial Gravity Fluctuations_, Living Rev. Relativ. 22,
  6, doi:10.1007/s41114-019-0022-2.
- Harms, J., arXiv:2608.22401 (full-space model of the ET triangle, eq. 8).
- Badaracco, F. and Harms, J. (2019), Class. Quantum Grav.,
  doi:10.1088/1361-6382/ab28c1 (arXiv:1903.07936).
- Knott, C. G. (1899), Phil. Mag. 48, 64–97; Aki, K. and Richards, P. G. (2002),
  _Quantitative Seismology_, 2nd ed., ch. 5 (free-surface reflection).
- Weaver, R. L. (1982), J. Acoust. Soc. Am. 71, 1608 (equipartition in a diffuse
  elastic field).
