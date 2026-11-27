//! Laser beam analyses against analytic references (docs/LASER_BEAM.md §5).
//!
//! * Metric extraction on noise-free binned profiles (no ray sampling).
//! * Free propagation: uniform ⊗ uniform (trapezoid), Gaussian ⊗ Gaussian
//!   (quadrature), super-Gaussian near field at z = 0, uniform near field ⊗
//!   Gaussian divergence (erf closed form). Each metric must agree with the
//!   reference within `K_SIGMA` Monte Carlo standard errors plus the
//!   profile's bin width where binning enters.
//! * The Monte Carlo error falls as 1/√N.
//! * Through optics: the excimer relay against real-ray ABCD matrices,
//!   pointing against a real traced ray, magnification of the near field.
//! * Energy: a hard aperture clips the analytic fraction; units of
//!   divergence, distance, fluence and power.
//!
//! Every system here is invented for the test. Run with `--nocapture` to
//! print the reference-versus-computed tables.

use mklight_analysis::beam::*;
use mklight_core::model::{
    AngularProfile, ApertureShape, BeamAxis, LaserBeam, NearFieldProfile, Wavelength,
};
use mklight_core::{
    ApertureSpec, Field, FieldKind, FieldSet, JobContext, MaterialRef, OpticalSystem, Surface,
    SurfaceShape, WavelengthSet, samples,
};
use mklight_trace::{Ray, SequentialTracer, TraceOptions, trace_ray};

/// Agreement in Monte Carlo standard errors.
const K_SIGMA: f64 = 5.0;

const FWHM_SIGMA: f64 = 2.354_820_045_030_949_3;

fn axis(w: f64, profile: NearFieldProfile, div: f64, angular: AngularProfile) -> BeamAxis {
    BeamAxis {
        width_mm: w,
        profile,
        order: 6.0,
        divergence_mrad: div,
        angular_profile: angular,
        offset_mm: 0.0,
        tilt_mrad: 0.0,
    }
}

fn beam(x: BeamAxis, y: BeamAxis, energy: f64) -> LaserBeam {
    LaserBeam {
        x,
        y,
        pulse_energy_mj: energy,
        repetition_rate_hz: 0.0,
    }
}

/// Near field at the object, a stop plane `z` mm later, the image on it.
fn free_space(b: LaserBeam, z: f64) -> OpticalSystem {
    let mut s = OpticalSystem::new_empty();
    s.name = "free space".into();
    s.wavelengths = WavelengthSet {
        wavelengths: vec![Wavelength {
            um: 0.248,
            weight: 1.0,
        }],
        primary: 0,
    };
    s.aperture = ApertureSpec::ObjectSpaceNa { value: 0.002 };
    s.fields = FieldSet {
        kind: FieldKind::ObjectHeight,
        fields: vec![Field::new(0.0, 0.0)],
    };
    s.surfaces = vec![
        Surface::new(0, SurfaceShape::Plane, z, MaterialRef::Air),
        Surface::new(1, SurfaceShape::Plane, 0.0, MaterialRef::Air),
        Surface::new(2, SurfaceShape::Plane, 0.0, MaterialRef::Air),
    ];
    s.stop = 1;
    s.laser_beam = Some(b);
    s
}

fn tracer(s: OpticalSystem) -> SequentialTracer {
    mklight_analysis::tracer_for(s).unwrap()
}

fn profile(t: &SequentialTracer, surface: usize, d: f64, rays: usize, seed: u64) -> BeamProfile {
    let s = BeamProfileSettings {
        surface: Some(surface),
        distance_mm: d,
        rays,
        seed,
        ..Default::default()
    };
    beam_profile(t, &s, &JobContext::new()).unwrap()
}

// ---------------------------------------------------------------------------
// Numerical references from an analytic density

fn erf(x: f64) -> f64 {
    // Numerical Recipes `erfccheb` (fractional error < 1.2e-7).
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t
        * (-z * z - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    if x >= 0.0 { 1.0 - r } else { r - 1.0 }
}

/// Reference metrics of a symmetric, unimodal density `f` (maximum at 0)
/// on `[-x_max, x_max]`.
#[derive(Clone, Copy, Debug)]
struct Reference {
    fwhm: f64,
    w1e2: f64,
    w90: f64,
    d4: f64,
    edge: f64,
}

fn crossing(f: &dyn Fn(f64) -> f64, level: f64, x_max: f64) -> f64 {
    // Outermost: bisection between the last point below and the first at
    // or above, scanning inwards from x_max.
    let target = level * f(0.0);
    let n = 200_000;
    let mut hi = x_max;
    for k in 0..=n {
        let x = x_max * (1.0 - k as f64 / n as f64);
        if f(x) >= target {
            let (mut a, mut b) = (x, hi);
            for _ in 0..80 {
                let m = 0.5 * (a + b);
                if f(m) >= target { a = m } else { b = m }
            }
            return 0.5 * (a + b);
        }
        hi = x;
    }
    0.0
}

fn reference(f: &dyn Fn(f64) -> f64, x_max: f64) -> Reference {
    let n = 400_000;
    let h = 2.0 * x_max / n as f64;
    // Simpson on the cumulative and second moment.
    let xs: Vec<f64> = (0..=n).map(|i| -x_max + i as f64 * h).collect();
    let ws: Vec<f64> = (0..=n)
        .map(|i| {
            if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            }
        })
        .collect();
    let total: f64 = xs.iter().zip(&ws).map(|(x, w)| w * f(*x)).sum::<f64>() * h / 3.0;
    let m2: f64 = xs
        .iter()
        .zip(&ws)
        .map(|(x, w)| w * x * x * f(*x))
        .sum::<f64>()
        * h
        / 3.0;
    // 5 % tail: trapezoidal cumulative from the left.
    let mut acc = 0.0;
    let mut q05 = 0.0;
    for i in 1..=n {
        let da = 0.5 * (f(xs[i - 1]) + f(xs[i])) * h;
        if acc + da >= 0.05 * total {
            q05 = xs[i - 1] + h * (0.05 * total - acc) / da;
            break;
        }
        acc += da;
    }
    let half = |l: f64| crossing(f, l, x_max);
    Reference {
        fwhm: 2.0 * half(0.5),
        w1e2: 2.0 * half((-2.0f64).exp()),
        w90: -2.0 * q05,
        d4: 4.0 * (m2 / total).sqrt(),
        edge: half(0.1) - half(0.9),
    }
}

/// Assert each metric of `m` (with standard errors `s`) against `r`,
/// allowing `K_SIGMA·σ + bin` for the binned metrics; print the table.
fn check(label: &str, m: &AxisMetrics, s: &AxisMetrics, r: &Reference, bin: f64) {
    let rows = [
        ("FWHM", m.fwhm, s.fwhm, r.fwhm, bin),
        ("1/e²", m.width_1e2, s.width_1e2, r.w1e2, bin),
        ("90 %", m.width_90, s.width_90, r.w90, 0.0),
        ("D4σ", m.d4sigma, s.d4sigma, r.d4, 0.0),
        ("edge lo", m.edge_10_90[0], s.edge_10_90[0], r.edge, bin),
        ("edge hi", m.edge_10_90[1], s.edge_10_90[1], r.edge, bin),
    ];
    for (name, got, sigma, want, b) in rows {
        let tol = K_SIGMA * sigma + b;
        eprintln!(
            "{label:<28} {name:<8} ref {want:>10.4} got {got:>10.4} diff {:>+8.4} σ {sigma:.4} ({:+.1}σ)",
            got - want,
            (got - want) / sigma
        );
        assert!(
            (got - want).abs() <= tol,
            "{label} {name}: {got} vs {want} (σ {sigma}, tolerance {tol})"
        );
    }
}

fn bin_x(p: &BeamProfile) -> f64 {
    (p.profiles.x_range[1] - p.profiles.x_range[0]) / p.profiles.n[0] as f64
}

fn bin_y(p: &BeamProfile) -> f64 {
    (p.profiles.y_range[1] - p.profiles.y_range[0]) / p.profiles.n[1] as f64
}

// ---------------------------------------------------------------------------
// Metric extraction alone

/// The exact bin averages of `f` over `n` cells of width `h` from `lo`.
fn binned(f: &dyn Fn(f64) -> f64, lo: f64, h: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let a = lo + i as f64 * h;
            (0..64)
                .map(|k| f(a + (k as f64 + 0.5) * h / 64.0))
                .sum::<f64>()
                / 64.0
        })
        .collect()
}

#[test]
fn metric_extraction_on_noise_free_profiles() {
    let trapezoid = |x: f64| {
        // rect(24) ⊗ rect(10), peak 1.
        ((17.0 - x.abs()) / 10.0).clamp(0.0, 1.0)
    };
    let sigma = 14.142_135_623_730_95 / FWHM_SIGMA;
    let gauss = |x: f64| (-0.5 * (x / sigma).powi(2)).exp();
    let sg = |x: f64| (-std::f64::consts::LN_2 * (2.0 * x / 24.0).abs().powi(20)).exp();
    type Density<'a> = &'a dyn Fn(f64) -> f64;
    let cases: [(&str, Density, f64); 3] = [
        ("trapezoid 24 ⊗ 10", &trapezoid, 25.0),
        ("Gaussian FWHM 14.14", &gauss, 40.0),
        ("super-Gaussian n=20 W=24", &sg, 20.0),
    ];
    for (name, f, half) in cases {
        let r = reference(f, half);
        for n in [200, 400, 1600] {
            let h = 2.0 * half / n as f64;
            let v = binned(f, -half, h, n);
            let w = profile_widths(&v, -half, h);
            let rel_peak = w.peak - 1.0;
            eprintln!(
                "{name:<26} n {n:>5} h {h:.4}: peak {rel_peak:+.2e} FWHM {:+.5} 1/e² {:+.5} edge {:+.5}/{:+.5}",
                w.fwhm - r.fwhm,
                w.width_1e2 - r.w1e2,
                w.edge_10_90[0] - r.edge,
                w.edge_10_90[1] - r.edge
            );
            // The bias is far below a bin.
            assert!(rel_peak.abs() < 2e-3, "{name} n {n}: peak {}", w.peak);
            for (got, want) in [
                (w.fwhm, r.fwhm),
                (w.width_1e2, r.w1e2),
                (w.edge_10_90[0], r.edge),
                (w.edge_10_90[1], r.edge),
            ] {
                assert!(
                    (got - want).abs() < 0.25 * h + 2e-3 * want,
                    "{name} n {n}: {got} vs {want}"
                );
            }
            assert!((w.fwhm_center).abs() < 1e-9 + 0.01 * h);
        }
    }
    // The closed forms of the trapezoid confirm the numerical reference.
    let r = reference(&trapezoid, 25.0);
    assert!((r.fwhm - 24.0).abs() < 1e-6);
    assert!((r.w1e2 - (34.0 - 20.0 * (-2.0f64).exp())).abs() < 1e-6);
    assert!((r.edge - 8.0).abs() < 1e-6);
    assert!((r.d4 - 4.0 * ((24.0f64.powi(2) + 100.0) / 12.0).sqrt()).abs() < 1e-6);
    assert!((r.w90 - (34.0 - 2.0 * 24.0f64.sqrt())).abs() < 1e-4);

    // Energy quantiles and moments of weighted points, without binning: a
    // fine grid of the Gaussian weighted by its density.
    let xs: Vec<f64> = (0..200_001).map(|i| -40.0 + i as f64 * 4e-4).collect();
    let ws: Vec<f64> = xs.iter().map(|&x| gauss(x)).collect();
    let (c, d4) = centroid_d4sigma(&xs, &ws);
    assert!(c.abs() < 1e-12);
    assert!((d4 - 4.0 * sigma).abs() < 1e-6, "{d4}");
    let w90 = central_width(&xs, &ws, 0.9);
    assert!(
        (w90 - 2.0 * 1.644_853_626_951_472 * sigma).abs() < 1e-3,
        "{w90}"
    );
}

// ---------------------------------------------------------------------------
// Free propagation against analytic references

#[test]
fn uniform_near_field_with_uniform_divergence_is_a_trapezoid() {
    use AngularProfile::Uniform as U;
    // x: rect 24 mm ⊗ rect 10 m · 1 mrad = 10 mm; y: rect 12 ⊗ rect 30 mm.
    let b = beam(
        axis(24.0, NearFieldProfile::Uniform, 1.0, U),
        axis(12.0, NearFieldProfile::Uniform, 3.0, U),
        500.0,
    );
    let t = tracer(free_space(b, 10_000.0));
    let p = profile(&t, 0, 10_000.0, 1_000_000, 11);
    let trap = |a: f64, b: f64| {
        let small = a.min(b);
        move |x: f64| ((0.5 * (a + b) - x.abs()) / small).clamp(0.0, 1.0)
    };
    let (fx, fy) = (trap(24.0, 10.0), trap(12.0, 30.0));
    check(
        "uniform⊗uniform x (24, 10)",
        &p.x,
        &p.sigma_x,
        &reference(&fx, 25.0),
        bin_x(&p),
    );
    check(
        "uniform⊗uniform y (12, 30)",
        &p.y,
        &p.sigma_y,
        &reference(&fy, 30.0),
        bin_y(&p),
    );
    assert!(p.x.centroid.abs() < K_SIGMA * p.sigma_x.centroid);
    assert_eq!(p.rays.arrived, p.rays.launched);
    assert!((p.energy.transmitted_fraction - 1.0).abs() < 1e-9);
}

#[test]
fn gaussian_widths_add_in_quadrature() {
    use AngularProfile::Gaussian as G;
    // FWHM² = W² + (zΘ)²: x √(10² + 10²), y √(5² + 30²).
    let b = beam(
        axis(10.0, NearFieldProfile::Gaussian, 1.0, G),
        axis(5.0, NearFieldProfile::Gaussian, 3.0, G),
        500.0,
    );
    let t = tracer(free_space(b, 10_000.0));
    let p = profile(&t, 0, 10_000.0, 1_000_000, 12);
    for (label, m, s, fwhm, bin) in [
        (
            "Gaussian⊗Gaussian x",
            &p.x,
            &p.sigma_x,
            200f64.sqrt(),
            bin_x(&p),
        ),
        (
            "Gaussian⊗Gaussian y",
            &p.y,
            &p.sigma_y,
            925f64.sqrt(),
            bin_y(&p),
        ),
    ] {
        let sg = fwhm / FWHM_SIGMA;
        let r = Reference {
            fwhm,
            w1e2: 4.0 * sg,
            w90: 2.0 * 1.644_853_626_951_472 * sg,
            d4: 4.0 * sg,
            edge: sg * ((2.0 * 10f64.ln()).sqrt() - (2.0 * (1.0f64 / 0.9).ln()).sqrt()),
        };
        // The numerical reference of the same density agrees.
        let g = |x: f64| (-0.5 * (x / sg).powi(2)).exp();
        let rn = reference(&g, 8.0 * sg);
        assert!((rn.fwhm - r.fwhm).abs() < 1e-6 && (rn.w90 - r.w90).abs() < 1e-3 * r.w90);
        check(label, m, s, &r, bin);
    }
}

#[test]
fn super_gaussian_near_field_at_the_start() {
    // The default excimer near field: flat top (super-Gaussian order 20)
    // 24 × 12 mm, and a super-Gaussian of order 6 for comparison.
    let mut y = axis(
        12.0,
        NearFieldProfile::SuperGaussian,
        3.0,
        AngularProfile::Gaussian,
    );
    y.order = 6.0;
    let b = beam(
        axis(
            24.0,
            NearFieldProfile::FlatTop,
            1.0,
            AngularProfile::Gaussian,
        ),
        y,
        500.0,
    );
    let t = tracer(free_space(b, 1000.0));
    let p = profile(&t, 0, 0.0, 1_000_000, 13);
    let sgx = |x: f64| (-std::f64::consts::LN_2 * (2.0 * x / 24.0).abs().powi(20)).exp();
    let sgy = |x: f64| (-std::f64::consts::LN_2 * (2.0 * x / 12.0).abs().powi(6)).exp();
    let (rx, ry) = (reference(&sgx, 20.0), reference(&sgy, 15.0));
    // Closed forms: 1/e² = W·(2/ln 2)^(1/n); edges from ln(1/L)/ln 2.
    let ln2 = std::f64::consts::LN_2;
    assert!((rx.w1e2 - 24.0 * (2.0 / ln2).powf(0.05)).abs() < 1e-6);
    assert!(
        (rx.edge - 12.0 * ((10f64.ln() / ln2).powf(0.05) - ((1.0f64 / 0.9).ln() / ln2).powf(0.05)))
            .abs()
            < 1e-6
    );
    check("flat top n=20, z = 0, x", &p.x, &p.sigma_x, &rx, bin_x(&p));
    check(
        "super-Gaussian n=6, z = 0, y",
        &p.y,
        &p.sigma_y,
        &ry,
        bin_y(&p),
    );
    // Fluence of the default flat-top near field (both axes order 20):
    // the plateau mean over the central 80 % of the FWHM is the peak
    // fluence E/∫∫(I/I₀) times the mean of I/I₀ over that region.
    let t = tracer(free_space(LaserBeam::default(), 1000.0));
    let p = profile(&t, 0, 0.0, 1_000_000, 15);
    let mean_sg = |w: f64| {
        let n = 20_000;
        (0..n)
            .map(|k| {
                let x = 0.4 * w * (2.0 * (k as f64 + 0.5) / n as f64 - 1.0);
                (-std::f64::consts::LN_2 * (2.0 * x / w).abs().powi(20)).exp()
            })
            .sum::<f64>()
            / n as f64
    };
    let peak = LaserBeam::default().near_field_peak_fluence();
    let want = peak * mean_sg(24.0) * mean_sg(12.0);
    let sigma = p.plateau_fluence * p.uniformity.noise_rms / (p.uniformity.pixels as f64).sqrt();
    eprintln!(
        "flat-top near field 500 mJ: plateau fluence ref {want:.3} got {:.3} mJ/cm² (σ {sigma:.3}); peak E/A_eff {peak:.3}; rms {:.4} vs noise {:.4}",
        p.plateau_fluence, p.uniformity.rms, p.uniformity.noise_rms
    );
    // The region's pixels straddle its edges by up to half a pixel, where
    // the profile has fallen to 0.99: allow 0.2 % beside the noise.
    assert!((p.plateau_fluence - want).abs() < K_SIGMA * sigma + 2e-3 * want);
}

#[test]
fn uniform_near_field_with_gaussian_divergence_matches_erf() {
    // rect(W) ⊗ Gaussian(σ = zσθ):
    // I(x) ∝ erf((W/2 + x)/(√2 s)) + erf((W/2 − x)/(√2 s)).
    let b = beam(
        axis(
            24.0,
            NearFieldProfile::Uniform,
            3.0,
            AngularProfile::Gaussian,
        ),
        axis(
            12.0,
            NearFieldProfile::Uniform,
            1.0,
            AngularProfile::Gaussian,
        ),
        500.0,
    );
    let z = 5000.0;
    let t = tracer(free_space(b, z));
    let p = profile(&t, 0, z, 1_000_000, 14);
    for (label, m, s, w, div, bin) in [
        (
            "uniform⊗Gaussian x (24, 3 mrad)",
            &p.x,
            &p.sigma_x,
            24.0,
            3.0,
            bin_x(&p),
        ),
        (
            "uniform⊗Gaussian y (12, 1 mrad)",
            &p.y,
            &p.sigma_y,
            12.0,
            1.0,
            bin_y(&p),
        ),
    ] {
        let sg = z * div * 1e-3 / FWHM_SIGMA;
        let f = move |x: f64| {
            erf((0.5 * w + x) / (std::f64::consts::SQRT_2 * sg))
                + erf((0.5 * w - x) / (std::f64::consts::SQRT_2 * sg))
        };
        let r = reference(&f, 0.5 * w + 8.0 * sg);
        assert!((r.d4 - 4.0 * (w * w / 12.0 + sg * sg).sqrt()).abs() < 1e-4 * r.d4);
        check(label, m, s, &r, bin);
    }
}

#[test]
fn monte_carlo_error_falls_as_one_over_root_n() {
    use AngularProfile::Gaussian as G;
    let b = beam(
        axis(10.0, NearFieldProfile::Gaussian, 1.0, G),
        axis(10.0, NearFieldProfile::Gaussian, 1.0, G),
        500.0,
    );
    let t = tracer(free_space(b, 10_000.0));
    let want = 4.0 * 200f64.sqrt() / FWHM_SIGMA;
    let mut sig = Vec::new();
    for n in [10_000, 100_000, 1_000_000] {
        // The RMS error over 6 seeds, and the mean reported σ.
        let mut e2 = 0.0;
        let mut s = 0.0;
        for seed in 0..6 {
            let p = profile(&t, 0, 10_000.0, n, 100 + seed);
            e2 += (p.x.d4sigma - want).powi(2);
            s += p.sigma_x.d4sigma;
        }
        let (rms, s) = ((e2 / 6.0).sqrt(), s / 6.0);
        eprintln!("N {n:>8}: D4σ rms error {rms:.5} mm, reported σ {s:.5} mm");
        sig.push((rms, s));
    }
    for k in 0..2 {
        let ratio = sig[k].1 / sig[k + 1].1;
        assert!((ratio / 10f64.sqrt() - 1.0).abs() < 0.35, "σ ratio {ratio}");
        // Observed errors stay within a few reported σ.
        assert!(sig[k].0 < 3.0 * sig[k].1, "{:?}", sig[k]);
    }
}

// ---------------------------------------------------------------------------
// Through optics

/// Real-ray ABCD of one axis from surface 0 to the plane `d` after the
/// image: a ray launched at (x0, θ0) arrives at A·x0 + B·θ0 with slope
/// C·x0 + D·θ0 (finite differences of exact traces about the axis).
fn real_abcd(t: &SequentialTracer, axis_x: bool, d: f64) -> [f64; 4] {
    let sys = t.system();
    let wl = sys.primary_wavelength;
    let shoot = |x0: f64, th: f64| {
        let (px, py, dx, dy) = if axis_x {
            (x0, 0.0, th.tan(), 0.0)
        } else {
            (0.0, x0, 0.0, th.tan())
        };
        let k = 1.0 / (1.0 + dx * dx + dy * dy).sqrt();
        let r = trace_ray(
            sys,
            &Ray::new(
                mklight_core::Vec3::new(px, py, 0.0),
                mklight_core::Vec3::new(dx * k, dy * k, k),
            ),
            wl,
            &TraceOptions::unclipped(),
            None,
        );
        assert!(r.status.is_ok());
        let (p, dir) = (r.ray.pos, r.ray.dir);
        let tt = (d - p.z) / dir.z;
        let (pos, slope) = if axis_x {
            (p.x + tt * dir.x, dir.x / dir.z)
        } else {
            (p.y + tt * dir.y, dir.y / dir.z)
        };
        (pos, slope)
    };
    let (h, a) = (1e-3, 1e-6);
    let (p1, s1) = shoot(h, 0.0);
    let (p2, s2) = shoot(-h, 0.0);
    let (p3, s3) = shoot(0.0, a);
    let (p4, s4) = shoot(0.0, -a);
    [
        (p1 - p2) / (2.0 * h),
        (p3 - p4) / (2.0 * a),
        (s1 - s2) / (2.0 * h),
        (s3 - s4) / (2.0 * a),
    ]
}

#[test]
fn relay_images_the_near_field_and_follows_abcd() {
    let base = samples::excimer_relay();
    // Gaussian ⊗ Gaussian through the relay: FWHM² = (A·W)² + (B·Θ)² on
    // planes behind the image.
    let mut sys = base.clone();
    let g = |w: f64, d: f64| axis(w, NearFieldProfile::Gaussian, d, AngularProfile::Gaussian);
    sys.laser_beam = Some(beam(g(10.0, 1.0), g(6.0, 3.0), 500.0));
    let t = tracer(sys);
    let image = t.system().surfaces.len() - 1;
    for d in [0.0, 300.0] {
        let p = profile(&t, image, d, 400_000, 21);
        for (axis_x, m, s, w, div) in [
            (true, &p.x, &p.sigma_x, 10.0, 1.0),
            (false, &p.y, &p.sigma_y, 6.0, 3.0),
        ] {
            let [a, b, _, _] = real_abcd(&t, axis_x, d);
            let fwhm = ((a * w).powi(2) + (b * div * 1e-3).powi(2)).sqrt();
            let sg = fwhm / FWHM_SIGMA;
            eprintln!(
                "relay {} d {d:>5}: A {a:+.6} B {b:+.3} mm/rad, FWHM ref {fwhm:.4} got {:.4} (σ {:.4}), D4σ ref {:.4} got {:.4} (σ {:.4})",
                if axis_x { "x" } else { "y" },
                m.fwhm,
                s.fwhm,
                4.0 * sg,
                m.d4sigma,
                s.d4sigma
            );
            let bin = if axis_x { bin_x(&p) } else { bin_y(&p) };
            assert!((m.fwhm - fwhm).abs() < K_SIGMA * s.fwhm + bin + 1e-3 * fwhm);
            assert!((m.d4sigma - 4.0 * sg).abs() < K_SIGMA * s.d4sigma + 1e-3 * fwhm);
        }
        assert!(p.energy.transmitted_fraction > 0.999_99, "{:?}", p.rays);
    }

    // Magnification −0.5 of the default flat-top near field: widths and
    // edges halve (the divergence adds nothing at the image, B ≈ 0).
    let t = tracer(base.clone());
    let [a, b, _, _] = real_abcd(&t, true, 0.0);
    assert!((a + 0.5).abs() < 1e-4 && b.abs() < 0.05, "A {a} B {b}");
    let p = profile(&t, image, 0.0, 1_000_000, 22);
    let sgx = |x: f64| (-std::f64::consts::LN_2 * (2.0 * x / 24.0).abs().powi(20)).exp();
    let sgy = |x: f64| (-std::f64::consts::LN_2 * (2.0 * x / 12.0).abs().powi(20)).exp();
    let scale = |r: Reference, m: f64| Reference {
        fwhm: r.fwhm * m,
        w1e2: r.w1e2 * m,
        w90: r.w90 * m,
        d4: r.d4 * m,
        edge: r.edge * m,
    };
    let (rx, ry) = (reference(&sgx, 20.0), reference(&sgy, 10.0));
    check(
        "relay image x (−0.5 × 24)",
        &p.x,
        &p.sigma_x,
        &scale(rx, -a),
        bin_x(&p) + 2e-3,
    );
    let [ay, _, _, _] = real_abcd(&t, false, 0.0);
    check(
        "relay image y (−0.5 × 12)",
        &p.y,
        &p.sigma_y,
        &scale(ry, -ay),
        bin_y(&p) + 2e-3,
    );

    // Pointing and decentre move the centroid as a real ray from the beam
    // axis does: x' = A·offset + B·tilt.
    let mut sys = base.clone();
    let mut bm = LaserBeam::default();
    bm.x.tilt_mrad = 0.5;
    bm.y.offset_mm = 1.0;
    sys.laser_beam = Some(bm);
    let t = tracer(sys);
    let d = 300.0;
    let p = profile(&t, image, d, 400_000, 23);
    let [ax, bx, _, _] = real_abcd(&t, true, d);
    let [ay, by, _, _] = real_abcd(&t, false, d);
    let (cx, cy) = (bx * 0.5e-3, ay * 1.0);
    eprintln!(
        "relay pointing: centroid x ref {cx:.4} got {:.4} (σ {:.4}); y ref {cy:.4} got {:.4} (σ {:.4})",
        p.x.centroid, p.sigma_x.centroid, p.y.centroid, p.sigma_y.centroid
    );
    let _ = (ax, by);
    assert!((p.x.centroid - cx).abs() < K_SIGMA * p.sigma_x.centroid + 1e-3);
    assert!((p.y.centroid - cy).abs() < K_SIGMA * p.sigma_y.centroid + 1e-3);
}

#[test]
fn free_space_trace_equals_free_propagation() {
    let t = tracer(free_space(LaserBeam::default(), 30_000.0));
    let a = profile(&t, 2, 0.0, 50_000, 5);
    let b = profile(&t, 0, 30_000.0, 50_000, 5);
    for (u, v) in [(a.x, b.x), (a.y, b.y)] {
        assert!((u.d4sigma - v.d4sigma).abs() < 1e-9);
        assert!((u.width_90 - v.width_90).abs() < 1e-9);
        assert!((u.fwhm - v.fwhm).abs() < 1e-6);
    }
    // Deterministic for a seed.
    let c = profile(&t, 2, 0.0, 50_000, 5);
    assert_eq!(a.fluence, c.fluence);
    assert_eq!(a.x, c.x);
}

// ---------------------------------------------------------------------------
// Energy and units

#[test]
fn hard_aperture_clips_the_analytic_fraction() {
    // Collimated Gaussian 10 mm FWHM through a 12 × 6 mm rectangle:
    // T = erf(6/(√2σ))·erf(3/(√2σ)).
    let g = axis(
        10.0,
        NearFieldProfile::Gaussian,
        0.0,
        AngularProfile::Gaussian,
    );
    let mut sys = free_space(beam(g, g, 200.0), 100.0);
    sys.surfaces[1].aperture = Some(ApertureShape::Rectangular {
        half_x: 6.0,
        half_y: 3.0,
    });
    let t = tracer(sys);
    let n = 400_000;
    let p = profile(&t, 2, 0.0, n, 31);
    let sg = 10.0 / FWHM_SIGMA;
    let want =
        erf(6.0 / (std::f64::consts::SQRT_2 * sg)) * erf(3.0 / (std::f64::consts::SQRT_2 * sg));
    let sigma = (want * (1.0 - want) / n as f64).sqrt();
    eprintln!(
        "rectangular aperture: transmitted ref {want:.5} got {:.5} (σ {sigma:.5}); {} rays clipped",
        p.energy.transmitted_fraction, p.rays.clipped
    );
    assert!((p.energy.transmitted_fraction - want).abs() < K_SIGMA * sigma);
    assert!((p.energy.transmitted_mj - 200.0 * p.energy.transmitted_fraction).abs() < 1e-9);
    assert_eq!(p.rays.clipped + p.rays.arrived, n);
}

#[test]
fn units_of_divergence_distance_fluence_and_power() {
    // Full-angle FWHM in mrad: a point-like source with 2 mrad Gaussian
    // divergence is 20 mm FWHM after 10 000 mm (= 10 m), not 40 or 10.
    let tiny = |a| axis(1e-6, NearFieldProfile::Gaussian, 2.0, a);
    let t = tracer(free_space(
        beam(
            tiny(AngularProfile::Gaussian),
            tiny(AngularProfile::Uniform),
            100.0,
        ),
        10_000.0,
    ));
    let p = profile(&t, 0, 10_000.0, 400_000, 41);
    eprintln!(
        "units: Gaussian 2 mrad @ 10 m FWHM {:.4} (σ {:.4}); uniform 2 mrad full width (90 % width / 0.9) {:.4}",
        p.x.fwhm,
        p.sigma_x.fwhm,
        p.y.width_90 / 0.9
    );
    assert!((p.x.fwhm - 20.0).abs() < K_SIGMA * p.sigma_x.fwhm + bin_x(&p));
    // Uniform: the full angle is the full width; 90 % of a rect is 0.9 W.
    assert!((p.y.width_90 - 18.0).abs() < K_SIGMA * p.sigma_y.width_90);
    assert!((p.y.fwhm - 20.0).abs() < K_SIGMA * p.sigma_y.fwhm + bin_y(&p));

    // The caustic's distances are in mm too, and its rays are the
    // profile's: the same seed gives the same moments at 10 000 mm.
    let c = beam_caustic(
        &t,
        &BeamCausticSettings {
            surface: Some(0),
            start_mm: 0.0,
            end_mm: 10_000.0,
            steps: 3,
            rays: 400_000,
            seed: 41,
        },
        &JobContext::new(),
    )
    .unwrap();
    let last = c.points.last().unwrap();
    assert_eq!(last.distance_mm, 10_000.0);
    assert!((last.x.d4sigma - p.x.d4sigma).abs() < 1e-9);
    assert!((last.y.width_90 - p.y.width_90).abs() < 1e-9);
    assert!(
        (c.points[1].x.fwhm - 10.0).abs() < 0.2,
        "{}",
        c.points[1].x.fwhm
    );

    // Fluence in mJ/cm²: 100 mJ uniform over 10 × 10 mm = 1 cm² is
    // 100 mJ/cm²; at 50 Hz the average power is 5 W.
    let u = axis(
        10.0,
        NearFieldProfile::Uniform,
        0.0,
        AngularProfile::Gaussian,
    );
    let mut b = beam(u, u, 100.0);
    b.repetition_rate_hz = 50.0;
    let t = tracer(free_space(b, 1000.0));
    let p = profile(&t, 2, 0.0, 1_000_000, 42);
    let noise = p.uniformity.noise_rms / (p.uniformity.pixels as f64).sqrt();
    eprintln!(
        "units: uniform 100 mJ on 1 cm²: plateau {:.3} mJ/cm² (σ {:.3}), uniformity rms {:.4} vs noise {:.4}, power {} W",
        p.plateau_fluence,
        noise * 100.0,
        p.uniformity.rms,
        p.uniformity.noise_rms,
        p.energy.average_power_w
    );
    assert!((p.plateau_fluence - 100.0).abs() < K_SIGMA * noise * 100.0 + 0.1);
    assert!((p.energy.average_power_w - 5.0).abs() < 1e-9);
    // A uniform beam's pixel RMS is the counting noise alone.
    assert!((p.uniformity.rms / p.uniformity.noise_rms - 1.0).abs() < 0.1);
    // The map integrates to the pulse energy.
    let px = (p.map.x_range[1] - p.map.x_range[0]) / p.map.n[0] as f64;
    let e: f64 = p.fluence.iter().sum::<f64>() * px * px / 100.0;
    assert!((e - 100.0).abs() < 1e-9, "{e}");
}

#[test]
fn deep_uv_out_of_range_glass_is_reported() {
    // The built-in fused silica's dispersion data starts at 0.21 µm: at
    // 193 nm the index is extrapolated and every result says so.
    let mut sys = samples::excimer_relay();
    sys.wavelengths.wavelengths[0].um = 0.193;
    let t = tracer(sys);
    let p = profile(&t, 6, 0.0, 10_000, 1);
    assert!(
        p.run_info
            .warnings
            .iter()
            .any(|w| w.contains("outside material data range")),
        "{:?}",
        p.run_info.warnings
    );
    // At 248 nm both fused silica and CaF₂ are inside their ranges.
    let t = tracer(samples::excimer_relay());
    let p = profile(&t, 6, 0.0, 10_000, 1);
    assert!(p.run_info.warnings.iter().all(|w| !w.contains("outside")));
}

#[test]
fn beam_samples_trace() {
    for (name, sys) in samples::beams() {
        let t = tracer(sys);
        let p = beam_profile(
            &t,
            &BeamProfileSettings {
                rays: 50_000,
                ..Default::default()
            },
            &JobContext::new(),
        )
        .unwrap();
        eprintln!(
            "{name}: x FWHM {:.3} y FWHM {:.3} mm, peak {:.1} mJ/cm², T {:.5}",
            p.x.fwhm, p.y.fwhm, p.peak_fluence, p.energy.transmitted_fraction
        );
        assert!(p.energy.transmitted_fraction > 0.999, "{name}");
        let c = beam_caustic(&t, &BeamCausticSettings::default(), &JobContext::new()).unwrap();
        assert_eq!(c.points.len(), 26);
    }
}

// ---------------------------------------------------------------------------
// Peak fluence

#[test]
fn separable_peak_is_exact_without_noise() {
    // Weighted grids of points standing in for rays: weight = density ×
    // cell area, so the "rays" carry no sampling noise.
    // A whole number of grid steps per profile cell (no aliasing).
    let h = 0.025;
    let grid = |f: &dyn Fn(f64, f64) -> f64, half: [f64; 2]| {
        let (mut x, mut y, mut e) = (Vec::new(), Vec::new(), Vec::new());
        let (nx, ny) = ((2.0 * half[0] / h) as usize, (2.0 * half[1] / h) as usize);
        for j in 0..ny {
            for i in 0..nx {
                let (u, v) = (
                    -half[0] + (i as f64 + 0.5) * h,
                    -half[1] + (j as f64 + 0.5) * h,
                );
                x.push(u);
                y.push(v);
                e.push(f(u, v) * h * h);
            }
        }
        (x, y, e)
    };
    let profiles = |half: [f64; 2]| Grid {
        n: [(half[0] / 0.1) as usize, (half[1] / 0.05) as usize],
        x_range: [-half[0], half[0]],
        y_range: [-half[1], half[1]],
    };
    // Gaussian, σ 4 × 2 mm, peak 3 mJ/mm².
    let g = |u: f64, v: f64| 3.0 * (-0.5 * ((u / 4.0).powi(2) + (v / 2.0).powi(2))).exp();
    // Trapezoid ⊗ trapezoid (rect 10 ⊗ rect 4, rect 6 ⊗ rect 2), peak 2.
    let tr = |u: f64, a: f64, b: f64| ((0.5 * (a + b) - u.abs()) / a.min(b)).clamp(0.0, 1.0);
    let t = |u: f64, v: f64| 2.0 * tr(u, 10.0, 4.0) * tr(v, 6.0, 2.0);
    type Density2<'a> = &'a dyn Fn(f64, f64) -> f64;
    type Case<'a> = (&'a str, Density2<'a>, [f64; 2], [f64; 2], f64);
    let cases: [Case; 2] = [
        (
            "Gaussian",
            &g,
            [20.0, 10.0],
            [4.0 * FWHM_SIGMA, 2.0 * FWHM_SIGMA],
            3.0,
        ),
        ("trapezoid", &t, [9.0, 6.0], [10.0, 6.0], 2.0),
    ];
    for (name, f, half, fwhm, want) in cases {
        let (x, y, e) = grid(f, half);
        let p = separable_peak(
            &x,
            &y,
            &e,
            [0.0, 0.0],
            [PEAK_WINDOW * fwhm[0], PEAK_WINDOW * fwhm[1]],
            &profiles(half),
            None,
        )
        .0 / 100.0;
        eprintln!("noise-free {name}: peak {p} (want {want})");
        assert!((p / want - 1.0).abs() < 5e-4, "{name}: {p}");
    }
}

/// Density at 0 of a centred near field (FWHM `w`, super-Gaussian order
/// `n`, 0 = uniform) convolved with a centred Gaussian of standard
/// deviation `s` (0 = none): ∫ N(x) G(x) dx / ∫ N.
fn convolved_peak_density(w: f64, n: f64, s: f64) -> f64 {
    let near = |x: f64| {
        let u = (2.0 * x / w).abs();
        if n == 0.0 {
            if u < 1.0 { 1.0 } else { 0.0 }
        } else {
            (-std::f64::consts::LN_2 * u.powf(n)).exp()
        }
    };
    let k = 400_000;
    let half = w + 10.0 * s;
    let h = 2.0 * half / k as f64;
    let xs = (0..k).map(|i| -half + (i as f64 + 0.5) * h);
    let total: f64 = xs.clone().map(near).sum::<f64>() * h;
    if s == 0.0 {
        return 1.0 / total;
    }
    let g = |x: f64| (-0.5 * (x / s).powi(2)).exp() / (s * (std::f64::consts::TAU).sqrt());
    xs.map(|x| near(x) * g(x)).sum::<f64>() * h / total
}

/// The peak-fluence cases: name, tracer, surface, distance, reference
/// (mJ/cm²).
pub(crate) fn peak_cases() -> Vec<(&'static str, SequentialTracer, usize, f64, f64)> {
    use AngularProfile::{Gaussian as G, Uniform as U};
    use NearFieldProfile::{Gaussian as NG, Uniform as NU};
    let gauss_peak = |fx: f64, fy: f64, e: f64| {
        let (sx, sy) = (fx / FWHM_SIGMA, fy / FWHM_SIGMA);
        e / (std::f64::consts::TAU * sx * sy) * 100.0
    };
    // The default beam (flat tops ⊗ Gaussian divergence) after z mm.
    let default_at = |z: f64| {
        let sx = z * 1e-3 / FWHM_SIGMA;
        let sy = z * 3e-3 / FWHM_SIGMA;
        500.0
            * convolved_peak_density(24.0, 20.0, sx)
            * convolved_peak_density(12.0, 20.0, sy)
            * 100.0
    };
    let relay = samples::excimer_relay();
    let image = relay.surfaces.len() - 1;
    vec![
        (
            "flat top 24 × 12, z = 0",
            tracer(free_space(LaserBeam::default(), 1000.0)),
            0,
            0.0,
            LaserBeam::default().near_field_peak_fluence(),
        ),
        (
            "uniform ⊗ uniform trapezoid, 10 m",
            tracer(free_space(
                beam(axis(24.0, NU, 1.0, U), axis(12.0, NU, 3.0, U), 500.0),
                10_000.0,
            )),
            0,
            10_000.0,
            // Peak density 1/max(a, b) per axis.
            500.0 / (24.0 * 30.0) * 100.0,
        ),
        (
            "Gaussian ⊗ Gaussian, 10 m",
            tracer(free_space(
                beam(axis(10.0, NG, 1.0, G), axis(5.0, NG, 3.0, G), 500.0),
                10_000.0,
            )),
            0,
            10_000.0,
            gauss_peak(200f64.sqrt(), 925f64.sqrt(), 500.0),
        ),
        (
            // |M| = 0.500 010 (real-ray A) squares into the fluence.
            "relay image (−0.5 ×)",
            tracer(relay),
            image,
            0.0,
            LaserBeam::default().near_field_peak_fluence() / (0.500_010f64 * 0.500_010),
        ),
        (
            "default beam, 20 m",
            tracer(free_space(LaserBeam::default(), 1000.0)),
            0,
            20_000.0,
            default_at(20_000.0),
        ),
        (
            "default beam, 30 m",
            tracer(free_space(LaserBeam::default(), 1000.0)),
            0,
            30_000.0,
            default_at(30_000.0),
        ),
    ]
}

/// Every case at every ray count and bin count: |error| ≤ `rel` and
/// ≤ `k_sigma` standard errors.
fn check_peaks(rays: &[usize], bins: &[usize], rel: f64, k_sigma: f64) {
    // The reference density agrees with the closed form at z = 0:
    // 1 / (W·Γ(1.05)/(ln 2)^0.05).
    assert!((convolved_peak_density(24.0, 20.0, 0.0) * 24.0 * 0.991_509 - 1.0).abs() < 1e-5);
    for (name, t, surface, d, want) in peak_cases() {
        for &n in rays {
            for &b in bins {
                let s = BeamProfileSettings {
                    surface: Some(surface),
                    distance_mm: d,
                    rays: n,
                    bins: b,
                    seed: 51,
                    ..Default::default()
                };
                let p = beam_profile(&t, &s, &JobContext::new()).unwrap();
                let err = p.peak_fluence / want - 1.0;
                let z = (p.peak_fluence - want) / p.peak_fluence_sigma;
                eprintln!(
                    "peak {name:<34} N {n:>8} bins {b:>3}: ref {want:8.3} peak {:8.3} (σ {:.3}, {:+.2} %, {z:+.1}σ), max pixel {:8.2} ({:+.1} %)",
                    p.peak_fluence,
                    p.peak_fluence_sigma,
                    100.0 * err,
                    p.max_pixel_fluence,
                    100.0 * (p.max_pixel_fluence / want - 1.0)
                );
                assert!(err.abs() <= rel, "{name} N {n} bins {b}: {err}");
                assert!(z.abs() <= k_sigma, "{name} N {n} bins {b}: {z}σ");
            }
        }
    }
}

#[test]
fn peak_fluence_is_unbiased() {
    check_peaks(&[1_000_000], &[100, 200], 0.005, 3.0);
}

/// The same at 4e6 and 1.6e7 rays (slow in a debug build): run with
/// `cargo test --release -p mklight-analysis --test tests beam::peak -- --ignored`.
#[test]
#[ignore]
fn peak_fluence_is_unbiased_at_many_rays() {
    check_peaks(&[4_000_000, 16_000_000], &[100, 200], 0.005, 3.0);
}

#[test]
fn peak_fluence_at_few_rays() {
    // 1e5 rays: within 3σ (σ about 1 %).
    check_peaks(&[100_000], &[100], 0.04, 3.0);
}

// ---------------------------------------------------------------------------
// Caustic accuracy

/// The density of `A·x₀ + θ` with x₀ from a flat top (super-Gaussian order
/// 20, FWHM `w`) and θ Gaussian of standard deviation `s` (mm), tabulated
/// and interpolated; half-range of the table.
fn flat_top_blur(w: f64, a: f64, s: f64) -> (impl Fn(f64) -> f64, f64) {
    let near = move |x0: f64| (-std::f64::consts::LN_2 * (2.0 * x0 / w).abs().powi(20)).exp();
    let half = 0.65 * w * a.abs() + 9.0 * s;
    let m = 6001;
    let k = 3000;
    let step = 1.3 * w / k as f64;
    let x0s: Vec<f64> = (0..k)
        .map(|i| -0.65 * w + (i as f64 + 0.5) * step)
        .collect();
    let table: Vec<f64> = (0..m)
        .map(|j| {
            let x = -half + 2.0 * half * j as f64 / (m - 1) as f64;
            if s < 1e-9 {
                return near(x / a);
            }
            x0s.iter()
                .map(|&x0| near(x0) * (-0.5 * ((x - a * x0) / s).powi(2)).exp())
                .sum::<f64>()
        })
        .collect();
    let f = move |x: f64| {
        let u = (x + half) / (2.0 * half) * (m - 1) as f64;
        if !(0.0..(m - 1) as f64).contains(&u) {
            return 0.0;
        }
        let i = u.floor() as usize;
        let t = u - i as f64;
        table[i] * (1.0 - t) + table[i + 1] * t
    };
    (f, half)
}

/// FWHM, 1/e², 90 % and D4σ of `m` (σ `s`) against `r`: within `rel` and
/// within 3σ plus 0.1 % (the floor covers the reference itself: the
/// tabulated convolution, the real-ray ABCD model of the relay, and the
/// profile's cells, where σ is far smaller).
fn check_widths(label: &str, m: &AxisMetrics, s: &AxisMetrics, r: &Reference, rel: f64) {
    for (name, got, sigma, want) in [
        ("FWHM", m.fwhm, s.fwhm, r.fwhm),
        ("1/e²", m.width_1e2, s.width_1e2, r.w1e2),
        ("90 %", m.width_90, s.width_90, r.w90),
        ("D4σ", m.d4sigma, s.d4sigma, r.d4),
    ] {
        let e = got / want - 1.0;
        let z = (got - want) / sigma;
        eprintln!(
            "{label:<30} {name:<5} ref {want:9.3} got {got:9.3} ({:+.2} %, {z:+.1}σ)",
            100.0 * e
        );
        assert!(
            e.abs() <= rel && (got - want).abs() <= 3.0 * sigma + 1e-3 * want,
            "{label} {name}: {got} vs {want} ({z}σ)"
        );
    }
}

#[test]
fn caustic_matches_the_convolution() {
    // The default beam (excimer_30m), 0 … 50 m after the near field.
    let t = tracer(samples::excimer_free_propagation());
    let c = beam_caustic(
        &t,
        &BeamCausticSettings {
            surface: Some(0),
            rays: 1_000_000,
            ..Default::default()
        },
        &JobContext::new(),
    )
    .unwrap();
    for p in &c.points {
        let z = p.distance_mm;
        for (axis, m, s, w, div) in [
            ("x", &p.x, &p.sigma_x, 24.0, 1.0),
            ("y", &p.y, &p.sigma_y, 12.0, 3.0),
        ] {
            let (f, half) = flat_top_blur(w, 1.0, z * div * 1e-3 / FWHM_SIGMA);
            let r = reference(&f, half);
            check_widths(
                &format!("caustic {axis} {:5.1} m", z / 1000.0),
                m,
                s,
                &r,
                0.01,
            );
        }
    }
    // The profile at the same distances.
    for z in [4_000.0, 22_000.0, 38_000.0] {
        let p = profile(&t, 0, z, 1_000_000, 61);
        for (axis, m, s, w, div) in [
            ("x", &p.x, &p.sigma_x, 24.0, 1.0),
            ("y", &p.y, &p.sigma_y, 12.0, 3.0),
        ] {
            let (f, half) = flat_top_blur(w, 1.0, z * div * 1e-3 / FWHM_SIGMA);
            let r = reference(&f, half);
            check_widths(
                &format!("profile {axis} {:5.1} m", z / 1000.0),
                m,
                s,
                &r,
                0.01,
            );
        }
    }
}

#[test]
fn caustic_after_the_relay_follows_abcd() {
    // Default caustic of the relay: after the image (the workpiece),
    // 0 … 2 m; x' = A·x₀ + B·θ from real rays.
    let t = tracer(samples::excimer_relay());
    let c = beam_caustic(
        &t,
        &BeamCausticSettings {
            end_mm: 2000.0,
            steps: 11,
            rays: 1_000_000,
            ..Default::default()
        },
        &JobContext::new(),
    )
    .unwrap();
    assert_eq!(c.surface, 6);
    assert!(c.run_info.warnings.iter().all(|w| !w.contains("ignored")));
    for p in &c.points {
        let d = p.distance_mm;
        for (axis_x, m, s, w, div) in [
            (true, &p.x, &p.sigma_x, 24.0, 1.0),
            (false, &p.y, &p.sigma_y, 12.0, 3.0),
        ] {
            let [a, b, _, _] = real_abcd(&t, axis_x, d);
            let (f, half) = flat_top_blur(w, a, (b * div * 1e-3 / FWHM_SIGMA).abs());
            let r = reference(&f, half);
            let label = format!("relay {} {:6.0} mm", if axis_x { "x" } else { "y" }, d);
            check_widths(&label, m, s, &r, 0.01);
        }
    }
}
