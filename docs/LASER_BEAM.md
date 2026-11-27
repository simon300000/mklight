# Laser beam source and beam analyses

MKLight can describe a rectangular multimode laser beam, such as the beam of
an excimer laser, as an optional source of an optical system, and trace it
through the sequential system to show the spot's shape, size and fluence
after long free paths, relays and imaging optics.

Code: the model in `crates/mklight-core/src/model/beam.rs`, the tracing and
metrics in `crates/mklight-analysis/src/beam.rs`, the engine analyses in
`crates/mklight-engine/src/analysis/beam.rs`, the tests in
`crates/mklight-analysis/tests/beam.rs`.

## 1. Model

```json
"laser_beam": {
  "x": {"width_mm": 24, "profile": "flat_top", "divergence_mrad": 1,
        "angular_profile": "gaussian", "offset_mm": 0, "tilt_mrad": 0},
  "y": {"width_mm": 12, "profile": "flat_top", "divergence_mrad": 3},
  "pulse_energy_mj": 500,
  "repetition_rate_hz": 0
}
```

`laser_beam` is an optional key of `OpticalSystem`. A system without it
serialises and hashes exactly as before, and every other analysis keeps
using the aperture and fields: the beam is a separate source that only the
beam analyses read. A beam system still needs a valid aperture and fields
for the lens analyses; the samples use an object-space NA equal to the
divergence half-angle and object heights at the near field's centre, edges
and corner.

Per axis (`x`, `y`, independent of each other):

| key | default | meaning |
|---|---|---|
| `width_mm` | required | near-field full width at half maximum |
| `profile` | `flat_top` | `flat_top` (super-Gaussian of order 20), `super_gaussian` (order `order`), `gaussian`, `uniform` (hard-edged rectangle) |
| `order` | 6 | super-Gaussian order, `super_gaussian` only |
| `divergence_mrad` | required | **full-angle** FWHM divergence; 0 = collimated |
| `angular_profile` | `gaussian` | `gaussian` or `uniform` (uniform over the full angle) |
| `offset_mm` | 0 | decentre of the near field |
| `tilt_mrad` | 0 | pointing: angle of the beam axis in this axis' plane |

A super-Gaussian of order n and FWHM W is `I(x) = exp(−ln 2·|2x/W|ⁿ)`, so
`width_mm` is the FWHM for every profile (n = 2 is the Gaussian).
`pulse_energy_mj` (default 500) scales fluence; `repetition_rate_hz` (0 = not
given) gives the average power. The beam uses the system's primary
wavelength (the samples use 248 nm, KrF).

Validation codes (CONVENTIONS §13): `invalid_beam_width`,
`invalid_beam_order`, `invalid_divergence`, `beam_angle_out_of_range`,
`invalid_pulse_energy`, `invalid_repetition_rate`, and `non_finite`.

## 2. Assumptions

* **Geometric optics.** An excimer beam has M² of order 100–1000: it is far
  from a single coherent mode, its far field is set by the many-mode
  divergence, and diffraction at the apertures and at the near field's
  edges is small against it. Rays are traced without phase; there is no
  interference, speckle or diffraction ringing. For a beam with M² near 1
  (a single-mode laser) this model is wrong; use the wave analyses.
* **Separable source.** Each ray's start point is drawn from the near field
  and its direction from the angular profile, independently and per axis.
  After a free path z the profile is the near field convolved with the
  angular profile scaled by z. Real lasers correlate position and angle
  (the far field differs across the aperture); that is not modelled.
* **Near-field plane.** The near field lies on the trace's starting plane:
  the object surface for a finite object (its thickness is the path from
  the laser to the first surface), the plane through the first vertex for
  an object at infinity. The beam travels along +z.
* **Energy.** Each ray carries E/N times its bulk (internal) transmittance.
  Rays stopped by a fixed semi-diameter or an aperture, missing a surface,
  totally reflected or failing carry nothing. Fresnel and coating losses are
  not applied (ideal AR coatings).
* **Dispersion range.** At deep-UV wavelengths check the glass data range:
  the built-in FUSED_SILICA covers 0.21–3.71 µm and CAF2 0.23–9.7 µm, so 248,
  308 and 351 nm are inside, 193 nm (ArF) is outside both. Outside its range
  a glass's dispersion formula is extrapolated and every result's
  `run_info.warnings` and the `validate` analysis (`material_range`) say so;
  nothing is extrapolated silently. Load a catalogue whose data covers 193 nm
  for ArF work.

## 3. Analyses

Both analyses are in the category `beam`, are deterministic for a seed (ray
i uses Philox stream `(seed, i)`), run on the CPU in parallel, and stop with
an error on a system without `laser_beam`.

### `beam_profile` — Beam profile

Settings (few, with defaults): `surface` (null = image, 0 = near field),
`distance_mm` (free propagation after the surface along the beam, 0 = on the
surface). Advanced (`x-advanced` in the schema): `rays` (1 000 000;
preview 100 000), `bins` (100 map pixels across the longer side, square
pixels), `half_size_mm` (null fits the map to the beam about its centroid)
and `seed`.

Result: `plane`, `rays` (launched, arrived, clipped, lost), `energy`
(pulse, transmitted mJ and fraction, average power W or null), metrics `x`
and `y` with their Monte Carlo standard errors `sigma_x`, `sigma_y`,
`peak_fluence` with `peak_fluence_sigma`, `max_pixel_fluence`,
`plateau_fluence`, `uniformity`, and the grids `map` and
`profiles`. Buffers: `fluence` [ny, nx] mJ/cm², `section_x` / `section_y`
(map row and column through the centroid, mJ/cm²), `profile_x` /
`profile_y` (marginal energy per length, mJ/mm). Coordinates are in the
plane's surface frame.

### `beam_caustic` — Beam caustic

Settings: `surface` (null = the image, 0 = the near field), `start_mm`
(0), `end_mm` (50 000); advanced `steps` (26), `rays` (200 000; preview
50 000), `seed`.
The rays are traced to the surface once and then propagated in straight
lines in the medium after it; surfaces further on are ignored (a warning
says so). Result: `points[]` with `distance_mm`, the metrics `x`, `y` and
their batch standard errors `sigma_x`, `sigma_y`.

## 4. Metrics

Per axis, from the beam's **marginal** distribution along that axis (the 2-D
distribution integrated over the other axis; for a separable beam this is
its profile, and it is the distribution ISO 11146 second moments use):

| metric | definition | computed from |
|---|---|---|
| `centroid` | energy-weighted mean | rays, exact |
| `d4sigma` | 4 × standard deviation | rays, exact |
| `width_90` | 95 % quantile − 5 % quantile (central 90 % of the energy) | rays, exact (weighted quantiles) |
| `fwhm` | distance between the outermost 50 % crossings | profile |
| `width_1e2` | outermost 1/e² (13.5 %) crossings | profile |
| `edge_10_90` | [low side, high side]: distance from the 10 % to the 90 % crossing on each side | profile |

The profile is a histogram: in `beam_profile` 4 cells per map pixel, in
`beam_caustic` `0.25·√N` cells over the beam's extent (64 … 1024; 250 for
10⁶ rays, about 4000 rays per cell on a flat top). Its peak (the 100 %
level) is a quadratic fitted to the central half of the span where a
moving average (about 1 % of the cells) stays above 90 % of its maximum:
on a flat top that is the plateau's mean, on a peaked profile its vertex;
the raw maximum would be biased upwards by sampling noise. Crossings are
found by searching from the outside in for the first cell at or above
the level, then refined by a least-squares quadratic through the cells
around it (the window grows to at most 2 % of the cells on each side while
the smoothed profile at its ends stays within ±15 % of the peak of the
level). The refinement averages the cells' noise, which would otherwise
push the outermost crossing outwards, and follows the edge's curvature.

**Sharp edges.** An edge narrower than 3 profile cells (a homogenised
field, an image of a hard aperture) is measured again from the rays: a
histogram within ±8 cells of its half-maximum crossing on cells 1/32 as
wide, made monotone across the edge by isotonic regression (pool adjacent
violators; no smoothing kernel to blur the edge), and its outermost 10, 50,
90 % and 1/e² crossings interpolated between the neighbouring cells of
the pooled blocks. These replace the edge widths, the FWHM and the 1/e²
width. Each axis reports `edge_resolution` (mm, per side): the cell the
edge was measured on. An edge narrower than about twice it is
resolution-limited, and the apps show it as "≤ 2 × cell".

2-D quantities from the fluence map (square pixels, mJ/cm²):

* `peak_fluence` (with its standard error `peak_fluence_sigma`) is the
  peak to compare with damage thresholds. The largest pixel of a Monte
  Carlo map is not: it is the maximum of thousands of noisy pixels and
  overestimates the peak by +4 % to +33 % at 1 000 000 rays and by up to
  +57 % at 100 000 rays (table below). It is still reported, as
  `max_pixel_fluence`, since it shows hot spots. Local fits to the map do
  not solve this well either: a window mean is biased low by the profile's
  curvature, a local quadratic is noisy, and both see pixel averaging.
  `peak_fluence` (`separable_peak` in the code) uses the rays directly:

  ```text
  F_peak = E_W / (Ex_W · Ey_W) · Px · Py
  ```

  with `E_W` the energy in a rectangle of ±0.35 FWHM about the
  half-maximum midpoints, `Ex_W` (`Ey_W`) the energy whose x (y) lies in
  the rectangle's x (y) range, and `Px`, `Py` the peaks of the marginal
  profiles (energy per length). For a separable beam `F = E·p(x)·q(y)` this
  is exactly `E·max p·max q`, for any profile and window. A marginal
  profile's peak depends on its edges (`profile_peak`, `peak_estimate`):
  * **Soft edges** (1.5 × the 10–90 % edge width reaches past the central
    70 % of the span above 90 % of the smoothed maximum): the mean over that
    central 70 % when its fitted curvature is within 2 standard errors of
    zero (a plateau), else a quadratic's maximum over the central half.
  * **Sharp edges** (a homogenised field, an image of a flat top): the top
    reaches to 1.5 edge widths (at least twice the smoothing window) from
    the edges, since a homogenised field's marginal is a periodic sum of
    the beam's profile and often highest next to its edges (§7). The peak
    is the maximum of a degree-4 least-squares polynomial over it. That
    maximum follows the noise upwards: its bias falls as N^(−a), a = ½
    where the maximum lies at an end of the top or the top shows no
    structure (an F test of the polynomial against the mean at the 25 %
    level), a = 1 at a smooth interior maximum. The batches (N/8 rays)
    measure it against the whole sample and it is removed:
    `P − (P̄_batch − P)/(8^a − 1)`.

  `peak_fluence_sigma` is a bootstrap of the whole estimator over the 8
  batches (64 resamples with replacement, × √(8/7)), so the noise of the
  bias correction and of the model's choices is in it (coverage table in
  §7). On a sharp-edged plateau this σ is about 4× the plateau mean's
  (0.6 % at 1e6 rays): the price of not assuming the top is flat. Before the sharp-edge model the plateau mean gave
  the field's centre, 2.2 % below its peak on `excimer_homogeniser`. For a beam
  that is not separable, the window energy is still exact and only the
  ratio from window mean to peak assumes separability. A hot spot is not
  the peak of a separable model; `max_pixel_fluence` and the map show it.
* `plateau_fluence` is the mean over the **uniformity region**, the
  rectangle of 80 % of the FWHM in x and y centred on the half-maximum
  midpoints, with each pixel weighted by its overlap with the rectangle.
  It is meant for flat tops; on a peaked profile it is a region average
  below the peak.
* `uniformity.peak_to_valley` is (max − min)/mean over the pixels at least
  half inside the region and `uniformity.rms` the weighted pixel standard
  deviation/mean; `uniformity.noise_rms` is the RMS the ray counting noise
  alone gives (√Σw²/Σw per pixel). Uniformity is only meaningful when `rms`
  is well above `noise_rms`; otherwise trace more rays or use fewer bins.

Monte Carlo standard errors: the rays are split into 8 batches by ray index
(i mod 8); each batch's metrics are computed on the same grid and
`sigma = std(batches)/√8`. The σ of a σ from 8 batches is about 25 %.

## 5. Verification

Every number below comes from `cargo test -p mklight-analysis --test tests
beam:: -- --nocapture` (fixed seeds). Each test asserts
|computed − reference| ≤ 5σ (+ one profile cell for the binned metrics);
the systems are invented for the tests.

**Metric extraction alone** (exact cell averages of the analytic profile, no
rays; 400 cells): the peak is exact for a trapezoid and an order-20 flat
top and within 1e-4 for a Gaussian; FWHM, 1/e² and edge errors are below
0.004 mm (≤ 0.02 cell) and fall with the cell size. Weighted quantiles and
moments on a fine Gaussian grid: 90 % width and D4σ within 1e-3 mm.

**Free propagation, 1 000 000 rays** (reference | computed | σ, mm):

| case | metric | reference | computed | σ |
|---|---|---|---|---|
| uniform 24 mm ⊗ uniform 1 mrad, 10 m (trapezoid) | FWHM | 24.000 | 23.988 | 0.061 |
| | 1/e² | 31.293 | 31.298 | 0.025 |
| | 90 % | 24.202 | 24.199 | 0.007 |
| | D4σ | 30.022 | 30.022 | 0.009 |
| | edge 10–90 (lo / hi) | 8.000 | 8.044 / 7.963 | 0.038 / 0.113 |
| uniform 12 mm ⊗ uniform 3 mrad, 10 m | FWHM | 30.000 | 29.962 | 0.059 |
| | 90 % | 30.000 | 30.017 | 0.018 |
| | D4σ | 37.310 | 37.332 | 0.022 |
| Gaussian 10 mm ⊗ Gaussian 1 mrad, 10 m (quadrature) | FWHM | 14.142 | 14.143 | 0.055 |
| | 1/e² = D4σ | 24.022 | 24.049 / 24.035 | 0.042 / 0.015 |
| | 90 % | 19.757 | 19.752 | 0.017 |
| Gaussian 5 mm ⊗ Gaussian 3 mrad, 10 m | FWHM | 30.414 | 30.591 | 0.076 |
| | D4σ | 51.662 | 51.711 | 0.019 |
| flat top (order 20) 24 mm, z = 0 | FWHM | 24.000 | 23.986 | 0.016 |
| | 1/e² | 25.306 | 25.308 | 0.012 |
| | 90 % | 21.493 | 21.494 | 0.007 |
| | D4σ | 27.633 | 27.628 | 0.012 |
| | edge 10–90 | 1.821 | 1.832 / 1.850 | 0.043 / 0.068 |
| super-Gaussian order 6, 12 mm, z = 0 | FWHM | 12.000 | 11.959 | 0.028 |
| | D4σ | 14.396 | 14.396 | 0.011 |
| uniform 24 mm ⊗ Gaussian 3 mrad, 5 m (erf) | FWHM | 24.950 | 24.884 | 0.079 |
| | 1/e² | 38.516 | 38.494 | 0.033 |
| | 90 % | 30.765 | 30.779 | 0.012 |
| | D4σ | 37.646 | 37.648 | 0.008 |
| | edge 10–90 | 14.973 | 15.228 / 15.192 | 0.097 / 0.288 |
| uniform 12 mm ⊗ Gaussian 1 mrad, 5 m (erf) | FWHM | 12.025 | 12.088 | 0.031 |

The references are closed forms where they exist (trapezoid FWHM = max(a,
b), edges 0.8·min(a, b), D4σ = 4√((a² + b²)/12); Gaussian widths in
quadrature; super-Gaussian 1/e² = W(2/ln 2)^(1/n)) and otherwise numerical
quadrature of the analytic density (90 % width of a trapezoid, the erf
profile `erf((W/2 + x)/√2s) + erf((W/2 − x)/√2s)`), each cross-checked
against the other where both exist. The largest deviations are about 3σ,
consistent with the σ estimate's own 25 % spread.

**Caustic** (`caustic_matches_the_convolution`,
`caustic_after_the_relay_follows_abcd`; 1 000 000 rays; references: the
flat top ⊗ Gaussian divergence by tabulated numerical convolution, and
after the relay's image `x = A·x₀ + B·θ` with real-ray A and B). Largest
|error| and |error|/σ over every point:

| case | FWHM | 1/e² | 90 % | D4σ |
|---|---|---|---|---|
| excimer_30m, 0 … 50 m (26 planes, x and y) | 0.43 %, 1.9σ | 0.35 %, 2.0σ | 0.23 %, 2.6σ | 0.12 %, 1.5σ |
| `beam_profile` of the same beam at 4, 22, 38 m | 0.49 %, 1.2σ | 0.22 %, 3.9σ | 0.08 %, 2.3σ | 0.06 %, 1.5σ |
| excimer_relay, 0 … 2 m after the workpiece (11 planes) | 0.37 %, 2.2σ | 0.29 %, 2.3σ | 0.18 %, 6.3σ | 0.16 %, 2.8σ |

The tests require ≤ 1 % and ≤ 3σ + 0.1 %; the 0.1 % covers the references
themselves where σ is far smaller (the relay's linear ABCD model ignores
its small aberrations: 0.18 % on the 90 % width, where σ is 0.03 %).
Before the fix (40 rays per profile cell and plain outermost crossings) the
caustic's FWHM was 4.6–8.7 % too large, e.g. y at 22 m 72.28 mm against
66.50 mm (now 66.58 mm).

**Monte Carlo convergence** (Gaussian ⊗ Gaussian D4σ, 6 seeds each):

| rays | RMS error (mm) | reported σ (mm) |
|---|---|---|
| 10 000 | 0.226 | 0.150 |
| 100 000 | 0.049 | 0.051 |
| 1 000 000 | 0.020 | 0.015 |

The reported σ falls by 2.9 and 3.4 per decade (√10 = 3.16).

**Through optics** (the `excimer_relay` sample). The real-ray ABCD
matrices from finite-difference traces give A = −0.500010 at the workpiece
and B = −600 mm/rad 300 mm behind it:

| case | reference | computed | σ |
|---|---|---|---|
| Gaussian 10 mm/1 mrad, image, FWHM x = |A|·W | 5.000 | 5.059 | 0.026 |
| D4σ x at the image | 8.493 | 8.490 | 0.004 |
| 300 mm behind the image, FWHM x = √((AW)² + (BΘ)²) | 5.036 | 5.101 | 0.042 |
| D4σ x, 300 mm behind | 8.554 | 8.550 | 0.004 |
| D4σ y (6 mm/3 mrad), 300 mm behind | 5.943 | 5.953 | 0.007 |
| flat top at the image, FWHM x (−0.5 × 24) | 12.000 | 12.001 | 0.012 |
| flat top at the image, FWHM y (−0.5 × 12) | 6.000 | 5.999 | 0.003 |
| flat top at the image, D4σ x | 13.817 | 13.806 | 0.005 |
| pointing 0.5 mrad: centroid x = B·tilt, 300 mm behind | −0.300 | −0.300 | 0.005 |
| decentre 1 mm: centroid y = A·offset | −0.500 | −0.497 | 0.003 |

**Peak fluence** (`peak_fluence_is_unbiased`, `…_at_many_rays`; references
E/effective area for flat tops, E/(24·30 mm²) for the trapezoid,
E/(2πσxσy) for the Gaussian, flat top/A² for the relay, and E·max p·max q
by numerical convolution for the default beam at 20 and 30 m; mJ/cm²,
error in % and in σ):

| case | reference | 1e6, 100 bins | 1e6, 200 bins | 4e6, 100 | 1.6e7, 100 | max pixel at 1e6, 100 |
|---|---|---|---|---|---|---|
| flat top 24 × 12 mm, z = 0 | 176.60 | −0.07 % (−0.5σ) | −0.06 % (−0.4σ) | −0.02 % (−0.3σ) | −0.02 % (−0.9σ) | +18.7 % |
| uniform ⊗ uniform trapezoid, 10 m | 69.44 | −0.03 % (−0.2σ) | −0.04 % (−0.2σ) | +0.08 % (+0.8σ) | +0.06 % (+1.5σ) | +18.9 % |
| Gaussian ⊗ Gaussian, 10 m | 102.59 | +0.28 % (+0.5σ) | +0.25 % (+0.4σ) | +0.15 % (+0.4σ) | +0.12 % (+0.8σ) | +4.4 % |
| relay image, −0.5 × | 706.36 | −0.06 % (−0.4σ) | −0.05 % (−0.3σ) | −0.01 % (−0.2σ) | −0.02 % (−0.6σ) | +18.8 % |
| default beam, 20 m | 27.290 | +0.44 % (+0.8σ) | +0.45 % (+0.8σ) | +0.17 % (+0.5σ) | +0.14 % (+0.9σ) | +3.4 % |
| default beam, 30 m | 14.173 | −0.25 % (−0.5σ) | −0.36 % (−0.7σ) | −0.21 % (−1.0σ) | +0.09 % (+0.9σ) | +0.6 % |

At 200 bins, 4e6 and 1.6e7 rays every case is within 0.30 % and 1.6σ
(the 1.6e7-ray runs are an ignored test). σ at 1e6 rays is 0.14 % (flat
tops) to 0.6 % (Gaussian). At 1e5 rays every case is within 2.3 % and
1.6σ. Without noise (weighted point grids) the estimate is exact for a
trapezoid and within 0.03 % for a Gaussian.

This table predates the sharp-edge model (§4): the flat top at z = 0 and
the relay image now take the polynomial over their tops, with σ 0.63 %
at 1e6 rays instead of 0.14 %; their bias and σ coverage over 20 seeds
are in §7.

**Energy and units:**

| check | reference | computed |
|---|---|---|
| collimated Gaussian 10 mm through a 12 × 6 mm aperture: T = erf(6/√2σ)·erf(3/√2σ) | 0.43808 | 0.43876 (σ 0.00078) |
| point source, 2 mrad full-angle Gaussian, 10 000 mm: FWHM | 20.00 mm | 19.76 (σ 0.21) |
| point source, 2 mrad full-angle uniform, 10 000 mm: 90 % width | 18.00 mm | 17.97 |
| 100 mJ uniform over 10 × 10 mm: plateau fluence | 100.00 mJ/cm² | 100.07 (σ 0.12) |
| default flat top, 500 mJ, 24 × 12 mm: plateau fluence | 176.46 mJ/cm² | 176.68 (σ 0.22) |
| 100 mJ at 50 Hz | 5 W | 5.000 W |
| fluence map integrated over its pixels | 100 mJ | 100 mJ (1e-9) |
| free space: transmitted fraction | 1 | 1 |
| caustic at 10 000 mm vs profile at 10 000 mm (same rays) | identical D4σ and 90 % width | identical |

Divergence is a full angle (the point-source FWHM equals z·Θ, not 2zΘ or
zΘ/2), distances are millimetres throughout, fluence is mJ/cm² (mJ per
mm² × 100). A uniform beam's pixel RMS equals its counting-noise RMS (0.0716
vs 0.0715), so `noise_rms` is a correct floor.

## 6. Samples

* `excimer_30m` — "Excimer beam, 30 m free propagation": the default KrF
  beam from the laser exit (object) to a plane 30 m away (image); about
  34 × 98 mm FWHM there.
* `excimer_relay` — "Excimer beam delivery, 4f relay": two fused-silica
  plano-convex lenses, f₁ = 1000 mm and f₂ = 500 mm, afocal, near field at
  L1's front focus; the workpiece 3 m from the laser receives a −0.5×
  image, 12 × 6 mm at about 700 mJ/cm². The Fourier plane between the
  lenses (the stop) holds the far field, 1 × 3 mm FWHM, peaking near 15 J/cm².

* `excimer_homogeniser` — "Excimer beam homogeniser": an imaging
  homogeniser with cylindrical lens arrays and a condenser turning the
  beam into a 10 × 10 mm flat top of about 500 mJ/cm² (§7).

They are in `mklight_core::samples::beams()` (and `catalog()`, which the
CLI, the Python bindings and the apps' `samples.json` use), not in
`samples::all()`, which every solver's test suite sweeps as lens fixtures.

## 7. Homogeniser

### Design

An **imaging homogeniser** splits the beam with a first lens array LA1
into channels and superposes them on a field with a second array LA2 and a
condenser of focal length F. LA2 stands one lenslet focal length f behind
LA1 (air-equivalent, vertex to vertex), so LA1 is in LA2's front focal
plane: LA2 images each LA1 lenslet aperture to infinity and the condenser
images all of them onto its back focal plane. Paraxially, a ray at `u`
from its lenslet's centre at LA1 leaves LA2 at the angle −u/f whatever
its own angle, so it lands at

```text
X = −u·F/f,      field size  D = p·F/f      (p = pitch)
```

The field's edges are images of the lenslet edges: sharp, and independent
of the beam's divergence (which changes only the angles at the field).
Conditions:

* **No crosstalk (acceptance):** light entering a lenslet at angle θ
  focuses at f·θ from the LA2 lenslet's centre; it stays in that lenslet
  while |θ| ≤ p/2f = D/2F. Beyond it, it lands outside the field
  (a ghost field displaced by D).
* **Geometric validity:** the Fresnel number N_F = p²/4λf ≫ 1; the
  diffraction edge width is about λ/(2·NA) with NA = p/2F at the field. A
  coherent beam would add interference ripple with period λF/p; an
  excimer beam (M² of 100–1000) washes it out, and MKLight does not model
  it (§2).
* **Uniformity:** the field's marginal is the periodic sum of the beam's
  marginal at LA1 over the lenslets, `g(X) = (f/F)·Σᵢ b(i·p − X·f/F)`: a
  smooth beam spanning many lenslets sums to nearly flat; its edges leave
  a bowl or ripple of a few per cent. Lenslets cut by an aperture add a
  step.

`excimer_homogeniser` (KrF 248 nm, fused silica n = 1.508551, default
beam 24 × 12 mm, 1 × 3 mrad, 500 mJ):

| | x | y |
|---|---|---|
| pitch p | 2.2 mm | 1.7 mm |
| lenslet f, R = f(n − 1) | 110 mm, 55.941 mm | 85 mm, 43.227 mm |
| lenslets in the aperture | 13 (beam fills about 11) | 9 (about 7) |
| field D = p·F/f, F = 500 mm | 10 mm | 10 mm |
| acceptance p/2f | 10 mrad | 10 mrad |
| beam divergence half-angle (FWHM/2) | 0.5 mrad | 1.5 mrad |
| Fresnel number p²/4λf | 44 | 34 |
| lenslet sag | 10.8 µm | 8.4 µm |

Layout: laser exit, 100 mm, LA1x, 10 mm, LA1y, LA2y and LA2x at
air-equivalent distances f_y and f_x from their partners (3 mm plates,
plano-convex, curved side to the laser), 50 mm to the condenser (plano-
convex, R = 254.275 mm, 8 mm), image at its paraxial back focus
(F − t/n = 494.697 mm). The stop is LA1x, so the lens analyses aim chief
rays through object space only (their paraxial model of a lens array is
its axial lenslet). The beam fills the field with 500 mJ/cm²; its
semi-analytic peak (at the corners) is 508.05 mJ/cm².

### Verification

`cargo test -p mklight-analysis --test tests homogeniser`; the 1e8-ray
direct map is an ignored test (`… homogeniser::direct -- --ignored`).
References: the design formula, and a **semi-analytic field** computed
without the tracer: `g(X)` above per axis, with `b` the order-20
super-Gaussian convolved numerically with the Gaussian divergence over the
air-equivalent path to that axis's first array, fluence `E·gx(X)·gy(Y)`.
Variants (invented for the test): crossed cylindrical arrays on the two
faces of one plate (f = 110 mm both, field 10 × 7.727 mm), spherical
lenslets 2 × 2 mm with f = 100 mm, and the sample with apertures at the
beam's edges (11 × 7 lenslets).

1 000 000 rays, 100 bins (seed 7; σ from the batches):

| case | quantity | reference | engine | error |
|---|---|---|---|---|
| sample | FWHM x / y (mm) | 10.0000 | 9.9988 / 10.0005 | −0.012 % / +0.005 % |
| sample | edge 10–90 % (mm) | geometric blur < 0.01 | 0.029–0.035 | one profile cell (0.035) |
| sample | transmitted | 1.0000 | 1.0000 | |
| sample | plateau fluence | 498.18 | 498.97 | +0.16 % (0.3σ) |
| sample | peak fluence | 508.05 | 508.18 | +0.03 % (0.1σ) |
| crossed | FWHM y | 7.7273 | 7.7236 | −0.05 % |
| crossed | peak fluence | 657.80 | 659.73 | +0.29 % (0.6σ) |
| spherical | peak fluence | 505.88 | 504.45 | −0.28 % (0.8σ) |
| clipped | transmitted | 0.9588 | 0.9588 | −0.004 % |
| clipped | peak fluence | 493.49 | 492.08 | −0.28 % (0.9σ) |

The plateau and FWHM of every case agree within 0.17 % and 0.05 %. The
pixel RMS at 20 bins (0.0151) is the semi-analytic structure (0.0057)
and the counting noise (0.0143) in quadrature (0.0154).

**Direct map, 1e8 rays** (0.05 mm pixels, 0.5 mm windows, noise 0.2 %
per window): the centre and the four corner windows agree with the
semi-analytic field within −0.24 … +0.37 % (sample +0.00 … +0.30 %);
the map departs from the outer product of its own marginals by 0.17–0.19 %
RMS, the windows' noise: every variant is separable within noise, so
the separable peak formula holds and only the marginal peaks needed
fixing.

**Peak and its σ: coverage over 20 seeds** (`homogeniser::peak_sigma_coverage`,
ignored test). References: the phase-1 cases' closed forms (§5) and, for
the homogenisers, the semi-analytic peak × the mean map/semi-analytic
window ratio of the 1e8-ray map (1.0020, 1.0019, 0.9996, 1.0020). Bias =
mean error ± its standard error; scatter/σ = the seeds' standard
deviation over the mean reported `peak_fluence_sigma` (1 for an honest
σ; required 0.7–1.5 and |bias| ≤ 0.3 %):

| case | bias 1e6 | scatter/σ 1e6 | bias 4e6 | scatter/σ 4e6 | σ at 1e6 |
|---|---|---|---|---|---|
| flat top 24 × 12, z = 0 | +0.14 ± 0.13 % | 0.91 | +0.03 ± 0.07 % | 1.03 | 0.63 % |
| uniform ⊗ uniform trapezoid, 10 m | +0.08 ± 0.05 % | 0.88 | +0.04 ± 0.02 % | 0.70 | 0.27 % |
| Gaussian ⊗ Gaussian, 10 m | +0.11 ± 0.10 % | 0.92 | +0.04 ± 0.06 % | 1.26 | 0.49 % |
| relay image (−0.5 ×) | +0.14 ± 0.13 % | 0.92 | +0.04 ± 0.07 % | 1.03 | 0.63 % |
| default beam, 20 m | +0.15 ± 0.10 % | 0.94 | +0.08 ± 0.05 % | 0.94 | 0.49 % |
| default beam, 30 m | +0.07 ± 0.10 % | 0.96 | −0.01 ± 0.05 % | 0.99 | 0.48 % |
| homogeniser (cylindrical) | −0.24 ± 0.15 % | 0.89 | −0.14 ± 0.06 % | 0.84 | 0.75 % |
| crossed arrays | −0.23 ± 0.14 % | 0.84 | −0.04 ± 0.07 % | 0.99 | 0.75 % |
| spherical lenslets | −0.21 ± 0.09 % | 0.80 | −0.09 ± 0.04 % | 0.78 | 0.50 % |
| clipped 11 × 7 | −0.14 ± 0.06 % | 1.18 | −0.15 ± 0.03 % | 1.11 | 0.23 % |

Every |bias| ≤ 0.24 % and every scatter/σ is 0.70–1.26. The clipped
variant's −0.15 % at both ray counts is within the reference's own
uncertainty (the map/semi-analytic ratio differs by 0.1 % between the
centre and the corner windows). Earlier estimators failed this: the
plateau mean (−2.2 % on the sample), and a choice between mean and
polynomial with the batch spread as σ (σ up to 3× too small for the
spherical and clipped variants).

**Edges.** The field's physical edge, from 2e7 directly traced rays on
0.5 µm cells (smoothed over 2.5 µm; `homogeniser::edges_against_a_fine_direct_histogram`,
ignored), against the engine (sharp edges re-measured on 1.1 µm cells; 100
bins, so the profile cell is 35 µm):

| | reference 10–90 % (mm) | engine 1e6 rays | engine 4e6 rays | FWHM ref / engine 4e6 |
|---|---|---|---|---|
| x, low / high side | 0.0145 / 0.0150 | 0.0122 / 0.0165 (σ 0.002) | 0.0151 / 0.0155 (σ 0.002) | 9.9992 / 9.9997 |
| y, low / high side | 0.0063 / 0.0062 | 0.0050 / 0.0080 (σ 0.002) | 0.0059 / 0.0052 (σ 0.0004) | 9.9988 / 9.9989 |

The edges are 6–15 µm, the blur of the lenslet and condenser aberrations
(an ideal imaging homogeniser's edge does not depend on the divergence).
Before the re-measurement the engine reported 0.030 mm, one profile cell.
The unit test `beam::tests::sharp_edges_are_measured_on_fine_cells`
checks a step blurred by σ = 4 µm (10–90 % = 10.25 µm) within 10 %.

**Energy:** with the arrays' clear apertures at the beam's edges the
transmitted fraction is the beam's fraction within ±12.1 × ±5.95 mm at
the first arrays (0.9588, semi-analytic), as traced; LA2 and the
condenser clip nothing. Lens-array geometry itself is verified in
`crates/mklight-trace/tests/lens_array.rs` (SURFACES §11).
