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
surface), `rays` (1 000 000; preview 100 000), `bins` (100 map pixels across
the longer side, square pixels). Advanced (`x-advanced` in the schema):
`half_size_mm` (null fits the map to the beam about its centroid) and
`seed`.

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

Settings: `surface` (0 = the near field), `start_mm` (0), `end_mm`
(50 000), `steps` (26), `rays` (200 000; preview 50 000), advanced `seed`.
The rays are traced to the surface once and then propagated in straight
lines in the medium after it; surfaces further on are ignored (a warning
says so). Result: `points[]` with `distance_mm` and the metrics `x`, `y`.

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

The profile is a histogram with 4 cells per map pixel. Its peak (the 100 %
level) is a quadratic fitted to the central half of the span where a
moving average (about 1 % of the cells) stays above 90 % of its maximum:
on a flat top that is the plateau's mean, on a peaked profile its vertex;
the raw maximum would be biased upwards by sampling noise. Crossings are
interpolated linearly between cell centres, searching from the outside
in.

2-D quantities from the fluence map (square pixels, mJ/cm²):

* `peak_fluence` (with its standard error `peak_fluence_sigma`) is the
  peak to compare with damage thresholds. The largest pixel of a Monte
  Carlo map is not: it is the maximum of thousands of noisy pixels and
  overestimates the peak by +4 % to +19 % at the default 1 000 000 rays
  and 100 bins, and by up to +57 % at 100 000 rays (table below). It is
  still reported, as `max_pixel_fluence`, since it shows hot spots.
  `peak_fluence` (`peak_estimate` in the code) locates and measures the
  peak on independent rays: for each of the 8 batches, the other 7 place an
  elliptical window at their smoothed maximum and that batch gives the
  window's value; the peak is the mean over the batches, its σ their
  spread. The window's semi-axes are 0.25 × FWHM per axis, shrunk to 0.18,
  0.12 or 0.08 × FWHM until the full map shows no significant (3σ)
  curvature in it: the value is then the window mean (a plateau: a flat
  top's or a trapezoid's flat part). If every window is curved the profile
  is peaked and the value is a least-squares 2-D quadratic's value at the
  window centre (exact for a parabola, −0.2 % for a Gaussian over ±0.59σ).
  The window centre stays within 0.15 × FWHM of the half-maximum
  midpoints, so a hot spot further out is seen only in
  `max_pixel_fluence` and the map.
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
| uniform 24 mm ⊗ uniform 1 mrad, 10 m (trapezoid) | FWHM | 24.000 | 24.015 | 0.095 |
| | 1/e² | 31.293 | 31.351 | 0.066 |
| | 90 % | 24.202 | 24.199 | 0.007 |
| | D4σ | 30.022 | 30.022 | 0.009 |
| | edge 10–90 (lo / hi) | 8.000 | 8.073 / 7.765 | 0.086 / 0.071 |
| uniform 12 mm ⊗ uniform 3 mrad, 10 m | FWHM | 30.000 | 29.870 | 0.115 |
| | 90 % | 30.000 | 30.017 | 0.018 |
| | D4σ | 37.310 | 37.332 | 0.022 |
| Gaussian 10 mm ⊗ Gaussian 1 mrad, 10 m (quadrature) | FWHM | 14.142 | 14.137 | 0.067 |
| | 1/e² = D4σ | 24.022 | 24.138 / 24.035 | 0.066 / 0.015 |
| | 90 % | 19.757 | 19.752 | 0.017 |
| Gaussian 5 mm ⊗ Gaussian 3 mrad, 10 m | FWHM | 30.414 | 30.523 | 0.202 |
| | D4σ | 51.662 | 51.711 | 0.019 |
| flat top (order 20) 24 mm, z = 0 | FWHM | 24.000 | 23.979 | 0.013 |
| | 1/e² | 25.306 | 25.333 | 0.011 |
| | 90 % | 21.493 | 21.494 | 0.007 |
| | D4σ | 27.633 | 27.628 | 0.012 |
| | edge 10–90 | 1.821 | 1.766 / 1.812 | 0.029 / 0.074 |
| super-Gaussian order 6, 12 mm, z = 0 | FWHM | 12.000 | 11.928 | 0.029 |
| | D4σ | 14.396 | 14.396 | 0.011 |
| uniform 24 mm ⊗ Gaussian 3 mrad, 5 m (erf) | FWHM | 24.950 | 24.964 | 0.111 |
| | 1/e² | 38.516 | 38.642 | 0.103 |
| | 90 % | 30.765 | 30.779 | 0.012 |
| | D4σ | 37.646 | 37.648 | 0.008 |
| | edge 10–90 | 14.973 | 15.091 / 15.028 | 0.186 / 0.295 |
| uniform 12 mm ⊗ Gaussian 1 mrad, 5 m (erf) | FWHM | 12.025 | 12.120 | 0.030 |

The references are closed forms where they exist (trapezoid FWHM = max(a,
b), edges 0.8·min(a, b), D4σ = 4√((a² + b²)/12); Gaussian widths in
quadrature; super-Gaussian 1/e² = W(2/ln 2)^(1/n)) and otherwise numerical
quadrature of the analytic density (90 % width of a trapezoid, the erf
profile `erf((W/2 + x)/√2s) + erf((W/2 − x)/√2s)`), each cross-checked
against the other where both exist. The largest deviations are about 3σ,
consistent with the σ estimate's own 25 % spread. Outermost crossings at
low levels (1/e²) lean slightly outwards with noise (+1 to +2σ).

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

**Peak fluence** (`peak_fluence_is_unbiased`, default 100 bins; reference
| `peak_fluence` (σ) | `max_pixel_fluence`, mJ/cm²):

| case | rays | reference | peak_fluence | max pixel |
|---|---|---|---|---|
| flat top 24 × 12 mm, 500 mJ, z = 0 (E / effective area) | 1e6 | 176.60 | 176.90 (0.40), +0.2 % | 209.71, +18.7 % |
| | 1e5 | 176.60 | 176.05 (1.09), −0.3 % | 277.38, +57.1 % |
| uniform ⊗ uniform trapezoid, 10 m (E / (24 · 30 mm²)) | 1e6 | 69.44 | 69.52 (0.16), +0.1 % | 82.60, +18.9 % |
| | 1e5 | 69.44 | 69.03 (0.60), −0.6 % | 104.98, +51.2 % |
| Gaussian ⊗ Gaussian, 10 m (E / 2πσxσy) | 1e6 | 102.59 | 102.79 (0.40), +0.2 % | 107.15, +4.4 % |
| | 1e5 | 102.59 | 102.80 (0.99), +0.2 % | 117.58, +14.6 % |
| relay image, −0.5 × (flat top / A²) | 1e6 | 706.36 | 707.72 (1.61), +0.2 % | 838.86, +18.8 % |
| | 1e5 | 706.36 | 704.21 (4.29), −0.3 % | 1109.73, +57.1 % |

On noise-free maps the estimate returns a plateau exactly and a Gaussian
peak to −0.15 % (quartic term and sub-pixel offset).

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

They are in `mklight_core::samples::beams()` (and `catalog()`, which the
CLI and Python bindings use), not in `samples::all()`, which every solver's
test suite sweeps as lens fixtures, nor yet in the apps' `samples.json`.
