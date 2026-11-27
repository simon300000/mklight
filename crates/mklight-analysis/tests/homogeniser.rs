//! The excimer imaging homogeniser (docs/LASER_BEAM.md §7) against
//! independent references.
//!
//! * The design formula: field size D = p·F/f per axis (FWHM), sharp
//!   edges (an imaging homogeniser's field edge does not depend on the
//!   beam's divergence).
//! * A semi-analytic field, computed without the tracer: in each axis the
//!   ideal imaging homogeniser maps the point `u` of every lenslet (from
//!   its centre) to the field point `X = −u·F/f`, so the field's marginal
//!   is the periodic sum of the beam's marginal at the first array,
//!   `g(X) = (f/F)·Σᵢ b(i·p − X·f/F)` over the lenslets the apertures hold,
//!   and the fluence is `E·gx(X)·gy(Y)`. `b` is the near field (super-
//!   Gaussian) convolved with the divergence over the path to the first
//!   array of that axis. Peak, plateau, transmitted fraction and pixel
//!   uniformity follow from it.
//! * A direct, high-ray-count fluence map (ignored test, 1e8 rays): window
//!   means against the semi-analytic field and the map's separability.
//!
//! The variants (crossed cylindrical arrays on one plate, spherical
//! lenslets, apertures at the beam edges) are invented for the test.
use mklight_analysis::beam::*;
use mklight_core::model::ApertureShape;
use mklight_core::samples::{self, homogeniser::*};
use mklight_core::{JobContext, MaterialRef, OpticalSystem, SurfaceShape};
use mklight_trace::SequentialTracer;

const FWHM_SIGMA: f64 = 2.354_820_045_030_949_3;
const N: f64 = 1.508_550_710_919_197;

fn tracer(s: OpticalSystem) -> SequentialTracer {
    mklight_analysis::tracer_for(s).unwrap()
}

fn profile(t: &SequentialTracer, rays: usize, bins: usize, seed: u64) -> BeamProfile {
    let s = BeamProfileSettings {
        rays,
        bins,
        seed,
        ..Default::default()
    };
    beam_profile(t, &s, &JobContext::new()).unwrap()
}

/// One axis of a homogeniser for the semi-analytic field.
#[derive(Clone, Copy, Debug)]
struct Axis {
    /// Near-field FWHM (order-20 super-Gaussian), full-angle FWHM Gaussian
    /// divergence (mrad), air-equivalent path from the laser to the first
    /// array of this axis.
    width: f64,
    divergence: f64,
    path: f64,
    pitch: f64,
    f_array: f64,
    /// Lenslets the apertures hold (odd; centred on the axis).
    cells: usize,
}

/// The beam's normalised marginal at the first array, tabulated.
struct Density {
    lo: f64,
    h: f64,
    v: Vec<f64>,
}

impl Density {
    fn new(a: &Axis) -> Self {
        let s = a.divergence * 1e-3 / FWHM_SIGMA * a.path;
        let near = |x: f64| (-std::f64::consts::LN_2 * (2.0 * x / a.width).abs().powi(20)).exp();
        let h = 0.002;
        let half = 0.5 * a.width + 4.0 + 10.0 * s;
        let n = (2.0 * half / h) as usize + 1;
        let lo = -half;
        let k = (8.0 * s / h).ceil() as isize;
        let kernel: Vec<f64> = (-k..=k)
            .map(|j| (-0.5 * (j as f64 * h / s).powi(2)).exp())
            .collect();
        let ksum: f64 = kernel.iter().sum();
        let mut v: Vec<f64> = (0..n)
            .map(|i| {
                let x = lo + i as f64 * h;
                kernel
                    .iter()
                    .enumerate()
                    .map(|(j, w)| w * near(x - (j as isize - k) as f64 * h))
                    .sum::<f64>()
                    / ksum
            })
            .collect();
        let total: f64 = v.iter().sum::<f64>() * h;
        v.iter_mut().for_each(|y| *y /= total);
        Density { lo, h, v }
    }
    fn at(&self, x: f64) -> f64 {
        let t = (x - self.lo) / self.h;
        if t < 0.0 || t >= (self.v.len() - 1) as f64 {
            return 0.0;
        }
        let i = t.floor() as usize;
        let f = t - i as f64;
        self.v[i] * (1.0 - f) + self.v[i + 1] * f
    }
}

/// The semi-analytic field marginal `g(X)` (per mm) of one axis.
struct Marginal {
    axis: Axis,
    density: Density,
}

impl Marginal {
    fn new(axis: Axis) -> Self {
        Marginal {
            axis,
            density: Density::new(&axis),
        }
    }
    /// Field size D = p·F/f.
    fn size(&self) -> f64 {
        self.axis.pitch * F_CONDENSER / self.axis.f_array
    }
    fn at(&self, x: f64) -> f64 {
        let a = &self.axis;
        let m = a.f_array / F_CONDENSER;
        if x.abs() > 0.5 * self.size() {
            return 0.0;
        }
        let half = (a.cells / 2) as i64;
        (-half..=half)
            .map(|i| self.density.at(i as f64 * a.pitch - x * m))
            .sum::<f64>()
            * m
    }
    /// Samples of `g` at `n` + 1 points across `[a, b]`.
    fn samples(&self, a: f64, b: f64, n: usize) -> Vec<f64> {
        (0..=n)
            .map(|i| self.at(a + (b - a) * i as f64 / n as f64))
            .collect()
    }
    fn max(&self) -> f64 {
        let d = 0.5 * self.size() * (1.0 - 1e-9);
        self.samples(-d, d, 20_000).into_iter().fold(0.0, f64::max)
    }
    /// Mean over `|X| ≤ half`.
    fn mean(&self, half: f64) -> f64 {
        let s = self.samples(-half, half, 20_000);
        s.iter().sum::<f64>() / s.len() as f64
    }
    /// Integral over the field: the fraction of the beam the lenslets hold.
    fn total(&self) -> f64 {
        let d = 0.5 * self.size();
        self.mean(d * (1.0 - 1e-12)) * 2.0 * d
    }
    /// Mean over `[a, b]`.
    fn window(&self, a: f64, b: f64) -> f64 {
        let s = self.samples(a, b, 2_000);
        s.iter().sum::<f64>() / s.len() as f64
    }
}

/// The sample's two axes. The y arrays come after the first x array's
/// plate and the first gap.
fn sample_axes() -> [Axis; 2] {
    let beam = mklight_core::model::LaserBeam::default();
    [
        Axis {
            width: beam.x.width_mm,
            divergence: beam.x.divergence_mrad,
            path: LEAD_IN,
            pitch: PITCH_X,
            f_array: F_ARRAY_X,
            cells: CELLS_X as usize,
        },
        Axis {
            width: beam.y.width_mm,
            divergence: beam.y.divergence_mrad,
            path: LEAD_IN + PLATE / N + GAP_1,
            pitch: PITCH_Y,
            f_array: F_ARRAY_Y,
            cells: CELLS_Y as usize,
        },
    ]
}

/// The semi-analytic references of a homogeniser (mJ/cm²).
struct Reference {
    gx: Marginal,
    gy: Marginal,
    energy: f64,
}

impl Reference {
    fn new(axes: [Axis; 2]) -> Self {
        Reference {
            gx: Marginal::new(axes[0]),
            gy: Marginal::new(axes[1]),
            energy: mklight_core::model::LaserBeam::default().pulse_energy_mj,
        }
    }
    fn peak(&self) -> f64 {
        self.energy * self.gx.max() * self.gy.max() * 100.0
    }
    /// The engine's plateau region: 80 % of the FWHM (= D) in each axis.
    fn plateau(&self) -> f64 {
        let (dx, dy) = (self.gx.size(), self.gy.size());
        self.energy * self.gx.mean(0.4 * dx) * self.gy.mean(0.4 * dy) * 100.0
    }
    fn transmitted(&self) -> f64 {
        self.gx.total() * self.gy.total()
    }
}

/// The homogeniser with crossed cylindrical arrays on both faces of one
/// plate (x lenslets in front, y lenslets behind): the x and y arrays are
/// then equally far apart, so both axes share f = 110 mm and the field is
/// 10 × 7.727 mm.
fn crossed() -> (OpticalSystem, [Axis; 2]) {
    let mut sys = samples::excimer_homogeniser();
    let f = F_ARRAY_X;
    let c = 1.0 / (f * (N - 1.0));
    let ax = SurfaceShape::LensArray {
        pitch_x: PITCH_X,
        pitch_y: 0.0,
        curvature_x: c,
        curvature_y: 0.0,
    };
    // Convex towards the condenser on the back face.
    let ay = SurfaceShape::LensArray {
        pitch_x: 0.0,
        pitch_y: PITCH_Y,
        curvature_x: 0.0,
        curvature_y: -c,
    };
    let s = &mut sys.surfaces;
    let gap = f - PLATE / N;
    // laser, [1 ax | 2 ay], [3 ax | 4 ay], condenser…
    s[1].shape = ax.clone();
    s[2].shape = ay.clone();
    s[2].thickness = gap;
    s[3].shape = ax;
    s[3].material = MaterialRef::glass("FUSED_SILICA");
    s[4].shape = ay;
    s[4].thickness = TO_CONDENSER;
    s.drain(5..9);
    for (i, surf) in s.iter_mut().enumerate() {
        surf.id = mklight_core::SurfaceId(i as u64);
    }
    sys.stop = 5;
    let mut axes = sample_axes();
    axes[1].path = LEAD_IN + PLATE / N;
    axes[1].f_array = f;
    (sys, axes)
}

/// Spherical lenslets, 2 × 2 mm, f = 100 mm: a 10 × 10 mm field from one
/// pair of 2-D arrays.
fn spherical() -> (OpticalSystem, [Axis; 2]) {
    let mut sys = samples::excimer_homogeniser();
    let (p, f) = (2.0, 100.0);
    let c = 1.0 / (f * (N - 1.0));
    let la = SurfaceShape::LensArray {
        pitch_x: p,
        pitch_y: p,
        curvature_x: c,
        curvature_y: c,
    };
    let (cx, cy) = (15usize, 9usize);
    let rect = Some(ApertureShape::Rectangular {
        half_x: 0.5 * cx as f64 * p,
        half_y: 0.5 * cy as f64 * p,
    });
    let s = &mut sys.surfaces;
    s[1].shape = la.clone();
    s[2].thickness = f - PLATE / N;
    s[3].shape = la;
    s[4].thickness = TO_CONDENSER;
    for surf in &mut s[1..5] {
        surf.aperture = rect.clone();
    }
    s.drain(5..9);
    for (i, surf) in s.iter_mut().enumerate() {
        surf.id = mklight_core::SurfaceId(i as u64);
    }
    sys.stop = 5;
    let mut axes = sample_axes();
    for (a, cells) in axes.iter_mut().zip([cx, cy]) {
        a.path = LEAD_IN;
        a.pitch = p;
        a.f_array = f;
        a.cells = cells;
    }
    (sys, axes)
}

/// The sample with the first arrays' apertures at the outer lenslets'
/// edges, 11 × 7 lenslets (x: ±12.1 mm, y: ±5.95 mm), cutting the beam's
/// edges: 3.5 % of the energy and a stronger structure on the top.
fn clipped() -> (OpticalSystem, [Axis; 2]) {
    let mut sys = samples::excimer_homogeniser();
    let wide = 100.0;
    for surf in &mut sys.surfaces[1..9] {
        surf.aperture = None;
    }
    sys.surfaces[1].aperture = Some(ApertureShape::Rectangular {
        half_x: 5.5 * PITCH_X,
        half_y: wide,
    });
    sys.surfaces[3].aperture = Some(ApertureShape::Rectangular {
        half_x: wide,
        half_y: 3.5 * PITCH_Y,
    });
    let mut axes = sample_axes();
    axes[0].cells = 11;
    axes[1].cells = 7;
    (sys, axes)
}

fn report(name: &str, what: &str, reference: f64, got: f64, sigma: f64) {
    eprintln!(
        "homogeniser {name:<26} {what:<22} ref {reference:10.4} engine {got:10.4} σ {sigma:8.4} ({:+.3} %, {:+.1}σ)",
        100.0 * (got / reference - 1.0),
        (got - reference) / sigma
    );
}

/// Field size, edges, plateau, peak, energy and uniformity of the sample
/// and its variants against the design formula and the semi-analytic field.
#[test]
fn homogeniser_matches_the_design_and_the_semi_analytic_field() {
    let cases = [
        (
            "excimer_homogeniser",
            samples::excimer_homogeniser(),
            sample_axes(),
        ),
        ("crossed arrays", crossed().0, crossed().1),
        ("spherical lenslets", spherical().0, spherical().1),
        ("clipped 11 × 7", clipped().0, clipped().1),
    ];
    for (name, sys, axes) in cases {
        let t = tracer(sys);
        let r = Reference::new(axes);
        let p = profile(&t, 1_000_000, 100, 7);
        let cell = [p.profiles.pitch()[0], p.profiles.pitch()[1]];
        // Field size: FWHM = D = p·F/f; sharp edges.
        for (k, (m, s, g)) in [(&p.x, &p.sigma_x, &r.gx), (&p.y, &p.sigma_y, &r.gy)]
            .into_iter()
            .enumerate()
        {
            let d = g.size();
            report(name, &format!("FWHM {}", ["x", "y"][k]), d, m.fwhm, s.fwhm);
            assert!(
                (m.fwhm - d).abs() <= 3.0 * s.fwhm + 0.25 * cell[k],
                "{name}: {}",
                m.fwhm
            );
            for e in m.edge_10_90 {
                eprintln!(
                    "homogeniser {name:<26} edge 10–90 {}        {e:.4} mm (profile cell {:.4})",
                    ["x", "y"][k],
                    cell[k]
                );
                assert!(e <= 2.0 * cell[k], "{name}: edge {e}");
            }
        }
        // Energy: the lenslets the apertures hold.
        let tr = r.transmitted();
        report(name, "transmitted", tr, p.energy.transmitted_fraction, 1e-4);
        assert!((p.energy.transmitted_fraction - tr).abs() < 2e-3, "{name}");
        // Plateau and peak fluence.
        report(
            name,
            "plateau fluence",
            r.plateau(),
            p.plateau_fluence,
            p.peak_fluence_sigma,
        );
        assert!(
            (p.plateau_fluence / r.plateau() - 1.0).abs() < 3e-3,
            "{name}"
        );
        let want = r.peak();
        report(
            name,
            "peak fluence",
            want,
            p.peak_fluence,
            p.peak_fluence_sigma,
        );
        let z = (p.peak_fluence - want) / p.peak_fluence_sigma;
        // A single run at 1e6 rays: within 3σ (σ about 0.5–0.8 % here; the
        // bias over seeds is `peak_sigma_coverage`).
        assert!(
            (p.peak_fluence / want - 1.0).abs() <= 0.005f64.max(3.0 * p.peak_fluence_sigma / want),
            "{name}"
        );
        assert!(z.abs() <= 3.0, "{name}: {z}σ");
    }
}

/// The estimator's bias before the sharp-edged top model: on this field
/// the mean over the central 70 % of the marginals (a plateau) gives the
/// centre, 2.2 % below the corners where the field is highest. Kept as a
/// check that the semi-analytic field really is bowl-shaped.
#[test]
fn homogenised_top_is_highest_at_the_edges() {
    let r = Reference::new(sample_axes());
    let centre = r.energy * r.gx.at(0.0) * r.gy.at(0.0) * 100.0;
    eprintln!(
        "homogeniser centre {centre:.3} peak {:.3} mJ/cm² ({:+.2} %)",
        r.peak(),
        100.0 * (r.peak() / centre - 1.0)
    );
    assert!(r.peak() / centre - 1.0 > 0.015);
}

/// Uniformity: the pixel RMS is the field's own structure averaged over
/// each pixel, plus the counting noise.
#[test]
fn homogeniser_uniformity_is_the_structure_plus_noise() {
    let t = tracer(samples::excimer_homogeniser());
    let r = Reference::new(sample_axes());
    let p = profile(&t, 1_000_000, 20, 3);
    let u = &p.uniformity;
    // The semi-analytic pixel values over the same region (pixels at least
    // partly inside, weighted by overlap, as the engine does).
    let px = (p.map.x_range[1] - p.map.x_range[0]) / p.map.n[0] as f64;
    let (cx, cy) = (p.x.centroid, p.y.centroid);
    let (hx, hy) = (0.4 * p.x.fwhm, 0.4 * p.y.fwhm);
    let mut vals = Vec::new();
    for j in 0..p.map.n[1] {
        let y0 = p.map.y_range[0] + j as f64 * px;
        let fy = ((y0 + px).min(cy + hy) - y0.max(cy - hy)) / px;
        if fy <= 0.0 {
            continue;
        }
        for i in 0..p.map.n[0] {
            let x0 = p.map.x_range[0] + i as f64 * px;
            let fx = ((x0 + px).min(cx + hx) - x0.max(cx - hx)) / px;
            if fx <= 0.0 {
                continue;
            }
            let v = r.gx.window(x0, x0 + px) * r.gy.window(y0, y0 + px);
            vals.push((v, fx.min(1.0) * fy.min(1.0)));
        }
    }
    let sw: f64 = vals.iter().map(|v| v.1).sum();
    let mean = vals.iter().map(|(v, w)| v * w).sum::<f64>() / sw;
    let structure = (vals
        .iter()
        .map(|(v, w)| w * (v - mean).powi(2))
        .sum::<f64>()
        / sw)
        .sqrt()
        / mean;
    let want = structure.hypot(u.noise_rms);
    eprintln!(
        "homogeniser uniformity: rms {:.4} noise {:.4} structure (semi-analytic) {structure:.4} → expected {want:.4}",
        u.rms, u.noise_rms
    );
    // The σ of an RMS from n pixels is about rms/√(2n).
    let sigma = want / (2.0 * u.pixels as f64).sqrt();
    assert!((u.rms - want).abs() <= 4.0 * sigma, "{} vs {want}", u.rms);
    assert!(structure > 2.0 * sigma, "the structure must be resolved");
}

/// Image points of `rays` rays traced directly (no beam analysis), with
/// their energies.
fn direct_points(sys: &OpticalSystem, rays: usize, seed: u64) -> Vec<(f64, f64, f64)> {
    use mklight_core::Vec3;
    use mklight_core::rng::Philox;
    use mklight_trace::{Ray, TraceOptions, TraceStatus, trace_ray};
    use rayon::prelude::*;
    let t = tracer(sys.clone());
    let rs = t.system();
    let beam = sys.laser_beam.unwrap();
    let opts = TraceOptions::default().to_surface(rs.surfaces.len() - 1);
    let e_ray = beam.pulse_energy_mj / rays as f64;
    (0..rays)
        .into_par_iter()
        .filter_map(|i| {
            let mut rng = Philox::new(seed, i as u64);
            let ([x, y], d) = beam.sample(&mut rng);
            let ray = Ray::new(Vec3::new(x, y, 0.0), Vec3::new(d[0], d[1], d[2]));
            let r = trace_ray(rs, &ray, rs.primary_wavelength, &opts, None);
            matches!(r.status, TraceStatus::Ok)
                .then(|| (r.ray.pos.x, r.ray.pos.y, e_ray * r.transmittance))
        })
        .collect()
}

/// The physical edges of the homogenised field: a model-free reference
/// from 2e7 directly traced rays on 0.5 µm cells (smoothed over 2.5 µm),
/// with the levels relative to the semi-analytic marginal peak, against
/// the engine's edges (measured again on fine cells since they are sharp)
/// at 1e6 and 4e6 rays. Slow: run with `--ignored`.
#[test]
#[ignore]
fn edges_against_a_fine_direct_histogram() {
    let sys = samples::excimer_homogeniser();
    let r = Reference::new(sample_axes());
    let pts = direct_points(&sys, 20_000_000, 77);
    for (k, g) in [(0usize, &r.gx), (1, &r.gy)] {
        let peak = r.energy * g.max();
        let d = 0.5 * g.size();
        let cell = 0.0005;
        let n = 400; // ±0.1 mm about each edge
        let mut reference = [[0.0; 3]; 2];
        for (side, sign) in [(0usize, -1.0), (1, 1.0)] {
            let lo = sign * d - 0.5 * n as f64 * cell;
            let mut v = vec![0.0; n];
            for p in &pts {
                let c = if k == 0 { p.0 } else { p.1 };
                let i = ((c - lo) / cell).floor();
                if i >= 0.0 && (i as usize) < n {
                    v[i as usize] += p.2 / cell;
                }
            }
            let s: Vec<f64> = (0..n)
                .map(|i| {
                    let (a, b) = (i.saturating_sub(2), (i + 2).min(n - 1));
                    v[a..=b].iter().sum::<f64>() / (b - a + 1) as f64
                })
                .collect();
            // Outermost crossing of each level, interpolated.
            let crossing = |level: f64| {
                let l = level * peak;
                let idx: Vec<usize> = (0..n).collect();
                let order: Box<dyn Iterator<Item = &usize>> = if side == 0 {
                    Box::new(idx.iter())
                } else {
                    Box::new(idx.iter().rev())
                };
                for &i in order {
                    if s[i] >= l {
                        let j = if side == 0 { i - 1 } else { i + 1 };
                        let f = (l - s[j]) / (s[i] - s[j]);
                        let xi = lo + (i as f64 + 0.5) * cell;
                        let xj = lo + (j as f64 + 0.5) * cell;
                        return xj + f * (xi - xj);
                    }
                }
                f64::NAN
            };
            reference[side] = [crossing(0.1), crossing(0.5), crossing(0.9)];
        }
        let edge = |side: usize| (reference[side][2] - reference[side][0]).abs();
        let fwhm = reference[1][1] - reference[0][1];
        let t = tracer(sys.clone());
        for rays in [1_000_000, 4_000_000] {
            let p = profile(&t, rays, 100, 3);
            let (m, s) = if k == 0 {
                (&p.x, &p.sigma_x)
            } else {
                (&p.y, &p.sigma_y)
            };
            eprintln!(
                "edges {} {rays:>8} rays: 10–90 ref {:.4} / {:.4} engine {:.4} / {:.4} (σ {:.4} / {:.4}, cell {:.4}); FWHM ref {fwhm:.4} engine {:.4} (σ {:.4})",
                ["x", "y"][k],
                edge(0),
                edge(1),
                m.edge_10_90[0],
                m.edge_10_90[1],
                s.edge_10_90[0],
                s.edge_10_90[1],
                m.edge_resolution[0],
                m.fwhm,
                s.fwhm
            );
        }
    }
}

/// A fluence map from `rays` rays traced directly (no beam analysis):
/// pixels of `pixel` mm over `[-half, half]²` on the image, mJ/cm².
fn direct_map(sys: &OpticalSystem, rays: usize, half: f64, pixel: f64) -> (Vec<f64>, usize) {
    use mklight_core::Vec3;
    use mklight_core::rng::Philox;
    use mklight_trace::{Ray, TraceOptions, TraceStatus, trace_ray};
    use rayon::prelude::*;
    let t = tracer(sys.clone());
    let rs = t.system();
    let beam = sys.laser_beam.unwrap();
    let n = (2.0 * half / pixel).round() as usize;
    let opts = TraceOptions::default().to_surface(rs.surfaces.len() - 1);
    let e_ray = beam.pulse_energy_mj / rays as f64;
    let chunk = 1_000_000;
    let map = (0..rays.div_ceil(chunk))
        .into_par_iter()
        .map(|c| {
            let mut m = vec![0.0; n * n];
            for i in c * chunk..((c + 1) * chunk).min(rays) {
                // Streams of a seed the beam analyses here do not use.
                let mut rng = Philox::new(99, i as u64);
                let ([x, y], d) = beam.sample(&mut rng);
                let ray = Ray::new(Vec3::new(x, y, 0.0), Vec3::new(d[0], d[1], d[2]));
                let r = trace_ray(rs, &ray, rs.primary_wavelength, &opts, None);
                if !matches!(r.status, TraceStatus::Ok) {
                    continue;
                }
                let (i, j) = (
                    ((r.ray.pos.x + half) / pixel).floor(),
                    ((r.ray.pos.y + half) / pixel).floor(),
                );
                if i >= 0.0 && j >= 0.0 && (i as usize) < n && (j as usize) < n {
                    m[j as usize * n + i as usize] += e_ray * r.transmittance;
                }
            }
            m
        })
        .reduce(
            || vec![0.0; n * n],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                a
            },
        );
    let to_fluence = 100.0 / (pixel * pixel);
    (map.into_iter().map(|e| e * to_fluence).collect(), n)
}

/// The direct map at 1e8 rays against the semi-analytic field: window
/// means at the centre and the corners (where the field is highest), and
/// the map's departure from the outer product of its own marginals over the
/// top. Then the estimator at 1e6, 4e6 and 1.6e7 rays against the
/// semi-analytic peak scaled by the map's corner windows. Slow:
/// `cargo test --release -p mklight-analysis --test tests
/// homogeniser::direct -- --ignored --nocapture`.
#[test]
#[ignore]
fn direct_map_confirms_the_field_and_the_peak() {
    let cases = [
        (
            "excimer_homogeniser",
            samples::excimer_homogeniser(),
            sample_axes(),
        ),
        ("crossed arrays", crossed().0, crossed().1),
        ("spherical lenslets", spherical().0, spherical().1),
        ("clipped 11 × 7", clipped().0, clipped().1),
    ];
    let pixel = 0.05;
    let rays = 100_000_000;
    let e_ray = 500.0 / rays as f64;
    for (name, sys, axes) in cases {
        let r = Reference::new(axes);
        let (dx, dy) = (r.gx.size(), r.gy.size());
        let half = 0.5 * dx.max(dy) + 0.5;
        let (map, n) = direct_map(&sys, rays, half, pixel);
        // Mean of the pixels in [x0, x0 + w] × [y0, y0 + w].
        let at = |x0: f64, y0: f64, w: f64| {
            let i0 = ((x0 + half) / pixel).round() as usize;
            let j0 = ((y0 + half) / pixel).round() as usize;
            let k = (w / pixel).round() as usize;
            let mut s = 0.0;
            for j in j0..j0 + k {
                for i in i0..i0 + k {
                    s += map[j * n + i];
                }
            }
            s / (k * k) as f64
        };
        let semi = |x0: f64, y0: f64, w: f64| {
            r.energy * r.gx.window(x0, x0 + w) * r.gy.window(y0, y0 + w) * 100.0
        };
        // Counting noise of a window of fluence m: 1/√(rays in it).
        let noise = |m: f64, w: f64| 1.0 / (m / 100.0 * w * w / e_ray).sqrt();
        // Windows of 0.5 mm: the centre and, 0.35 mm inside the edges, the
        // four corners.
        let w = 0.5;
        let (ex, ey) = (0.5 * dx - 0.35 - w, 0.5 * dy - 0.35 - w);
        let mut ratio = 0.0;
        for (label, x0, y0) in [
            ("centre", -0.25, -0.25),
            ("corner ++", ex, ey),
            ("corner −+", -ex - w, ey),
            ("corner +−", ex, -ey - w),
            ("corner −−", -ex - w, -ey - w),
        ] {
            let (m, s) = (at(x0, y0, w), semi(x0, y0, w));
            eprintln!(
                "direct {name:<22} {label:<10} map {m:9.3} semi-analytic {s:9.3} ({:+.3} %, noise {:.3} %)",
                100.0 * (m / s - 1.0),
                100.0 * noise(m, w)
            );
            ratio += 0.2 * m / s;
        }
        // Separability over the top (0.35 mm inside the edges), in 0.5 mm
        // windows: the map against the outer product of its marginals.
        let (nx, ny) = (((dx - 0.7) / w) as usize, ((dy - 0.7) / w) as usize);
        let (x0, y0) = (-0.5 * nx as f64 * w, -0.5 * ny as f64 * w);
        let mut win = vec![0.0; nx * ny];
        for b in 0..ny {
            for a in 0..nx {
                win[b * nx + a] = at(x0 + a as f64 * w, y0 + b as f64 * w, w);
            }
        }
        let total: f64 = win.iter().sum();
        let mx: Vec<f64> = (0..nx)
            .map(|a| (0..ny).map(|b| win[b * nx + a]).sum())
            .collect();
        let my: Vec<f64> = (0..ny)
            .map(|b| (0..nx).map(|a| win[b * nx + a]).sum())
            .collect();
        let (mut worst, mut ss) = (0.0f64, 0.0);
        for b in 0..ny {
            for a in 0..nx {
                let d = win[b * nx + a] / (mx[a] * my[b] / total) - 1.0;
                worst = worst.max(d.abs());
                ss += d * d;
            }
        }
        eprintln!(
            "direct {name:<22} separability: rms {:.3} %, max {:.3} % (window noise {:.3} %)",
            100.0 * (ss / (nx * ny) as f64).sqrt(),
            100.0 * worst,
            100.0 * noise(total / (nx * ny) as f64, w)
        );
        let t = tracer(sys);
        let want = r.peak() * ratio;
        // Six seeds at 1e6 and 4e6 rays, one at 1.6e7: the mean error (the
        // bias, ± its standard error) and the RMS of error/σ (1 for an
        // honest σ).
        for (rays, seeds) in [(1_000_000, 6), (4_000_000, 6), (16_000_000, 1)] {
            let (mut errs, mut zs) = (Vec::new(), Vec::new());
            for seed in 1..=seeds {
                let p = profile(&t, rays, 100, seed);
                errs.push(100.0 * (p.peak_fluence / want - 1.0));
                zs.push((p.peak_fluence - want) / p.peak_fluence_sigma);
            }
            let k = errs.len() as f64;
            let mean = errs.iter().sum::<f64>() / k;
            let sd =
                (errs.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / (k - 1.0).max(1.0)).sqrt();
            let rms_z = (zs.iter().map(|z| z * z).sum::<f64>() / k).sqrt();
            eprintln!(
                "peak {name:<22} {rays:>9} rays × {seeds}: ref {want:8.3} mean error {mean:+.3} % (± {:.3}), spread {sd:.3} %, RMS error/σ {rms_z:.2}",
                sd / k.sqrt()
            );
        }
    }
}

/// Coverage of `peak_fluence_sigma`: over 20 seeds at 1e6 and 4e6 rays,
/// the observed scatter of the peak over the mean reported σ (1 for an
/// honest σ; required 0.7…1.5) and the mean error (|bias| ≤ 0.3 %), for
/// the phase-1 separable cases (beam.rs `peak_cases`) and the homogeniser
/// variants. The homogenisers' references are the semi-analytic peaks
/// scaled by the 1e8-ray direct map's window ratios
/// (`direct_map_confirms_the_field_and_the_peak`). Slow: `cargo test
/// --release -p mklight-analysis --test tests homogeniser::peak_sigma --
/// --ignored --nocapture`.
#[test]
#[ignore]
fn peak_sigma_coverage() {
    let mut cases: Vec<(String, SequentialTracer, usize, f64, f64)> = crate::beam::peak_cases()
        .into_iter()
        .map(|(n, t, s, d, r)| (n.to_string(), t, s, d, r))
        .collect();
    for (name, (sys, axes), ratio) in [
        (
            "homogeniser (cylindrical)",
            (samples::excimer_homogeniser(), sample_axes()),
            1.002_035,
        ),
        ("crossed arrays", crossed(), 1.001_877),
        ("spherical lenslets", spherical(), 0.999_605),
        ("clipped 11 × 7", clipped(), 1.001_950),
    ] {
        let want = Reference::new(axes).peak() * ratio;
        let image = sys.surfaces.len() - 1;
        cases.push((name.into(), tracer(sys), image, 0.0, want));
    }
    let mut failures = Vec::new();
    for (name, t, surface, d, want) in &cases {
        for rays in [1_000_000, 4_000_000] {
            let (mut errs, mut sigmas) = (Vec::new(), Vec::new());
            for seed in 1..=20 {
                let s = BeamProfileSettings {
                    surface: Some(*surface),
                    distance_mm: *d,
                    rays,
                    seed: 1000 + seed,
                    ..Default::default()
                };
                let p = beam_profile(t, &s, &JobContext::new()).unwrap();
                errs.push(p.peak_fluence / want - 1.0);
                sigmas.push(p.peak_fluence_sigma / want);
            }
            let k = errs.len() as f64;
            let bias = errs.iter().sum::<f64>() / k;
            let rms = (errs.iter().map(|e| e * e).sum::<f64>() / k).sqrt();
            let scatter = (errs.iter().map(|e| (e - bias).powi(2)).sum::<f64>() / (k - 1.0)).sqrt();
            let sigma = sigmas.iter().sum::<f64>() / k;
            eprintln!(
                "coverage {name:<36} {rays:>8}: bias {:+.3} % (± {:.3}), scatter {:.3} %, mean σ {:.3} %, scatter/σ {:.2}, RMS error/σ {:.2}",
                100.0 * bias,
                100.0 * scatter / k.sqrt(),
                100.0 * scatter,
                100.0 * sigma,
                scatter / sigma,
                rms / sigma
            );
            if !(0.7..=1.5).contains(&(scatter / sigma)) || bias.abs() > 0.003 {
                failures.push(format!("{name} {rays}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
