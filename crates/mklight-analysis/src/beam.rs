//! Laser beam analyses (`docs/LASER_BEAM.md`): geometric Monte-Carlo rays
//! of the system's [`LaserBeam`] through the sequential system.
//!
//! * [`beam_profile`]: fluence map (mJ/cm²) on a plane, marginal profiles
//!   and cross-sections, and the beam's size metrics per axis with Monte
//!   Carlo standard errors.
//! * [`beam_caustic`]: the size metrics against distance after a surface
//!   (free propagation in the medium after it).
//!
//! Every ray `i` draws its start point and direction from its own Philox
//! stream `(seed, i)`, so results are deterministic and independent of
//! threading. A ray carries `E/N` (pulse energy over launched rays) times
//! its internal (bulk absorption) transmittance; Fresnel and coating
//! losses are not applied. Rays stopped by an aperture, missing a surface
//! or failing carry nothing.
//!
//! The metrics of one axis come from the beam's *marginal* distribution
//! along it (the 2-D distribution integrated over the other axis), which for
//! a separable beam is its profile: centroid and D4σ (second moment) and
//! the 90 % energy width (5 % … 95 % quantiles) exactly from the rays;
//! FWHM, 1/e² width and 10–90 % edge widths from a fine histogram
//! ([`profile_widths`]) whose peak is a quadratic fit over its top,
//! taking the outermost crossings of each level. Uniformity uses the 2-D
//! map over the central 80 % of the FWHM in both axes.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use mklight_core::job::RunTimer;
use mklight_core::model::LaserBeam;
use mklight_core::rng::Philox;
use mklight_core::{JobContext, MkError, MkResult, RunInfo, Vec3};
use mklight_trace::{Ray, SequentialTracer, TraceOptions, TraceStatus, trace_ray};

use crate::util::{nf, run_info};

/// Rays per parallel task (and between cancellation checks).
const CHUNK: usize = 4096;

/// Independent batches for the Monte Carlo standard errors.
pub const BATCHES: usize = 8;

/// Marginal profile bins per map bin along the longer side.
const PROFILE_OVERSAMPLE: usize = 4;

// ---------------------------------------------------------------------------
// Settings

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BeamProfileSettings {
    /// Surface index of the plane; `None` = the image surface. Surface 0
    /// is the near field (starting plane).
    pub surface: Option<usize>,
    /// Free propagation after the surface along the beam (mm); 0 is the
    /// surface itself.
    pub distance_mm: f64,
    /// Launched rays.
    pub rays: usize,
    /// Map bins across the longer side (square pixels).
    pub bins: usize,
    /// Map half-size `[x, y]` (mm) about the centroid; `None` fits the beam.
    pub half_size_mm: Option<[f64; 2]>,
    pub seed: u64,
}

impl Default for BeamProfileSettings {
    fn default() -> Self {
        BeamProfileSettings {
            surface: None,
            distance_mm: 0.0,
            rays: 1_000_000,
            bins: 100,
            half_size_mm: None,
            seed: 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BeamCausticSettings {
    /// Surface after which the beam propagates freely (0 = the near field).
    pub surface: usize,
    /// First and last distance after the surface (mm).
    pub start_mm: f64,
    pub end_mm: f64,
    /// Planes from start to end (inclusive).
    pub steps: usize,
    pub rays: usize,
    pub seed: u64,
}

impl Default for BeamCausticSettings {
    fn default() -> Self {
        BeamCausticSettings {
            surface: 0,
            start_mm: 0.0,
            end_mm: 50_000.0,
            steps: 26,
            rays: 200_000,
            seed: 1,
        }
    }
}

// ---------------------------------------------------------------------------
// Results

/// Size metrics of one axis (mm). Undefined values (a level the profile
/// never falls below inside its range, an empty plane) are NaN (`null`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AxisMetrics {
    #[serde(with = "nf")]
    pub centroid: f64,
    /// Full width at half maximum.
    #[serde(with = "nf")]
    pub fwhm: f64,
    /// Full width at 1/e² (13.5 %) of the maximum.
    #[serde(with = "nf")]
    pub width_1e2: f64,
    /// Width holding the central 90 % of the energy (5 % … 95 %).
    #[serde(with = "nf")]
    pub width_90: f64,
    /// Four standard deviations of the marginal distribution.
    #[serde(with = "nf")]
    pub d4sigma: f64,
    /// 10 %–90 % edge widths `[low side, high side]`.
    #[serde(with = "nf::arr2")]
    pub edge_10_90: [f64; 2],
}

impl AxisMetrics {
    const NAN: AxisMetrics = AxisMetrics {
        centroid: f64::NAN,
        fwhm: f64::NAN,
        width_1e2: f64::NAN,
        width_90: f64::NAN,
        d4sigma: f64::NAN,
        edge_10_90: [f64::NAN; 2],
    };

    fn values(&self) -> [f64; 7] {
        [
            self.centroid,
            self.fwhm,
            self.width_1e2,
            self.width_90,
            self.d4sigma,
            self.edge_10_90[0],
            self.edge_10_90[1],
        ]
    }

    fn from_values(v: [f64; 7]) -> Self {
        AxisMetrics {
            centroid: v[0],
            fwhm: v[1],
            width_1e2: v[2],
            width_90: v[3],
            d4sigma: v[4],
            edge_10_90: [v[5], v[6]],
        }
    }
}

/// Fate of the launched rays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RayCounts {
    pub launched: usize,
    /// Reached the plane.
    pub arrived: usize,
    /// Stopped by an aperture or a fixed semi-diameter.
    pub clipped: usize,
    /// Missed a surface, total internal reflection, or a numerical failure.
    pub lost: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeamEnergy {
    /// Pulse energy leaving the laser (mJ).
    pub pulse_mj: f64,
    /// Energy reaching the plane (mJ).
    pub transmitted_mj: f64,
    pub transmitted_fraction: f64,
    /// Transmitted energy × repetition rate (W); null without a rate.
    #[serde(with = "nf")]
    pub average_power_w: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeamPlane {
    pub surface: usize,
    pub distance_mm: f64,
    pub wavelength_um: f64,
}

/// Plateau uniformity over the central 80 % of the FWHM in x and y.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Uniformity {
    /// (max − min) / mean of the map pixels.
    #[serde(with = "nf")]
    pub peak_to_valley: f64,
    /// Standard deviation / mean of the map pixels.
    #[serde(with = "nf")]
    pub rms: f64,
    /// The RMS the Monte Carlo sampling alone gives (pixel counting noise);
    /// `rms` well above it is real non-uniformity.
    #[serde(with = "nf")]
    pub noise_rms: f64,
    /// Map pixels in the region.
    pub pixels: usize,
}

/// A grid along x and y: `n[0] × n[1]` cells spanning `x_range × y_range`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Grid {
    pub n: [usize; 2],
    pub x_range: [f64; 2],
    pub y_range: [f64; 2],
}

impl Grid {
    fn pitch(&self) -> [f64; 2] {
        [
            (self.x_range[1] - self.x_range[0]) / self.n[0] as f64,
            (self.y_range[1] - self.y_range[0]) / self.n[1] as f64,
        ]
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeamProfile {
    pub run_info: RunInfo,
    pub plane: BeamPlane,
    pub rays: RayCounts,
    pub energy: BeamEnergy,
    pub x: AxisMetrics,
    pub y: AxisMetrics,
    /// Monte Carlo standard errors of `x` and `y` (from [`BATCHES`]
    /// independent batches).
    pub sigma_x: AxisMetrics,
    pub sigma_y: AxisMetrics,
    /// Peak fluence (mJ/cm²): a local quadratic fit to the map around its
    /// maximum ([`peak_estimate`]).
    #[serde(with = "nf")]
    pub peak_fluence: f64,
    /// Monte Carlo standard error of `peak_fluence`.
    #[serde(with = "nf")]
    pub peak_fluence_sigma: f64,
    /// The largest map pixel (mJ/cm²): biased upwards by sampling noise,
    /// by several per cent at the default sampling.
    #[serde(with = "nf")]
    pub max_pixel_fluence: f64,
    /// Mean fluence over the uniformity region (mJ/cm²).
    #[serde(with = "nf")]
    pub plateau_fluence: f64,
    pub uniformity: Uniformity,
    /// The fluence map: pixel `(i, j)` covers x cell i, y cell j.
    pub map: Grid,
    /// Marginal profiles: `n[0]` cells over `x_range`, `n[1]` over
    /// `y_range`.
    pub profiles: Grid,
    /// Fluence (mJ/cm²), `[ny, nx]`, row 0 at the low y, x fastest.
    #[serde(skip)]
    pub fluence: Vec<f64>,
    /// The map row and column through the centroid (mJ/cm²).
    #[serde(skip)]
    pub section_x: Vec<f64>,
    #[serde(skip)]
    pub section_y: Vec<f64>,
    /// Marginal energy per unit length (mJ/mm).
    #[serde(skip)]
    pub profile_x: Vec<f64>,
    #[serde(skip)]
    pub profile_y: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CausticPoint {
    /// Distance after the surface (mm).
    pub distance_mm: f64,
    pub x: AxisMetrics,
    pub y: AxisMetrics,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeamCaustic {
    pub run_info: RunInfo,
    pub surface: usize,
    pub wavelength_um: f64,
    pub rays: RayCounts,
    pub energy: BeamEnergy,
    pub points: Vec<CausticPoint>,
}

// ---------------------------------------------------------------------------
// Tracing

/// Rays that reached a surface, in its local frame.
#[derive(Clone, Debug, Default)]
pub struct BeamRays {
    /// Ray index (its Philox stream), point, direction after the surface,
    /// and energy (mJ).
    pub index: Vec<u64>,
    pub pos: Vec<Vec3>,
    pub dir: Vec<Vec3>,
    pub energy: Vec<f64>,
    pub counts: RayCounts,
    pub pulse_mj: f64,
}

/// The system's beam, or an error naming the missing source.
pub fn system_beam(tracer: &SequentialTracer) -> MkResult<LaserBeam> {
    tracer.system().snapshot.system().laser_beam.ok_or_else(|| {
        MkError::InvalidModel("the system has no laser beam source (laser_beam)".to_string())
    })
}

/// Launch `rays` rays of `beam` (seed `seed`) and trace them to surface
/// `surface` at the primary wavelength.
pub fn trace_beam(
    tracer: &SequentialTracer,
    beam: &LaserBeam,
    surface: usize,
    rays: usize,
    seed: u64,
    ctx: &JobContext,
) -> MkResult<BeamRays> {
    let sys = tracer.system();
    let n_surf = sys.surfaces.len();
    if surface >= n_surf {
        return Err(MkError::InvalidParam(format!(
            "surface {surface} does not exist (the image is {})",
            n_surf - 1
        )));
    }
    if rays == 0 {
        return Err(MkError::InvalidParam("rays must be ≥ 1".into()));
    }
    let wl = sys.primary_wavelength;
    let opts = TraceOptions::default().to_surface(surface.max(1));
    let e_ray = beam.pulse_energy_mj / rays as f64;
    let chunks = rays.div_ceil(CHUNK);
    let done = std::sync::atomic::AtomicUsize::new(0);
    type Hit = (u64, Result<(Vec3, Vec3, f64), bool>);
    let parts: Vec<MkResult<Vec<Hit>>> = (0..chunks)
        .into_par_iter()
        .map(|c| {
            ctx.check()?;
            let from = c * CHUNK;
            let to = (from + CHUNK).min(rays);
            let mut out = Vec::with_capacity(to - from);
            for i in from..to {
                let mut rng = Philox::new(seed, i as u64);
                let ([x, y], d) = beam.sample(&mut rng);
                let ray = Ray::new(Vec3::new(x, y, 0.0), Vec3::new(d[0], d[1], d[2]));
                let hit = if surface == 0 {
                    Ok((ray.pos, ray.dir, 1.0))
                } else {
                    let r = trace_ray(sys, &ray, wl, &opts, None);
                    match r.status {
                        TraceStatus::Ok => Ok((r.ray.pos, r.ray.dir, r.transmittance)),
                        TraceStatus::Clipped { .. } => Err(true),
                        _ => Err(false),
                    }
                };
                out.push((i as u64, hit));
            }
            let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            ctx.report(0.8 * k as f64 / chunks as f64, "tracing beam rays");
            Ok(out)
        })
        .collect();
    let mut b = BeamRays {
        pulse_mj: beam.pulse_energy_mj,
        counts: RayCounts {
            launched: rays,
            ..Default::default()
        },
        ..Default::default()
    };
    for part in parts {
        for (i, hit) in part? {
            match hit {
                Ok((p, d, t)) => {
                    b.index.push(i);
                    b.pos.push(p);
                    b.dir.push(d);
                    b.energy.push(e_ray * t);
                    b.counts.arrived += 1;
                }
                Err(true) => b.counts.clipped += 1,
                Err(false) => b.counts.lost += 1,
            }
        }
    }
    Ok(b)
}

impl BeamRays {
    /// Sign of the beam's travel along the surface's z (+1 unless most of
    /// the energy travels towards −z, as after a mirror).
    fn travel_sign(&self) -> f64 {
        let s: f64 = self
            .dir
            .iter()
            .zip(&self.energy)
            .map(|(d, e)| d.z * e)
            .sum();
        if s < 0.0 { -1.0 } else { 1.0 }
    }

    /// Transverse points on the plane `distance` (mm, along the beam) after
    /// the surface: the hit points themselves at 0, else the crossings of
    /// the plane `z = ±distance`.
    pub fn on_plane(&self, distance: f64) -> (Vec<f64>, Vec<f64>) {
        if distance == 0.0 {
            return (
                self.pos.iter().map(|p| p.x).collect(),
                self.pos.iter().map(|p| p.y).collect(),
            );
        }
        let z = self.travel_sign() * distance;
        self.pos
            .iter()
            .zip(&self.dir)
            .map(|(p, d)| {
                let t = (z - p.z) / d.z;
                (p.x + t * d.x, p.y + t * d.y)
            })
            .unzip()
    }

    fn transmitted(&self) -> f64 {
        self.energy.iter().sum()
    }

    fn energy(&self, beam: &LaserBeam) -> BeamEnergy {
        let t = self.transmitted();
        BeamEnergy {
            pulse_mj: self.pulse_mj,
            transmitted_mj: t,
            transmitted_fraction: t / self.pulse_mj,
            average_power_w: beam
                .average_power_w()
                .map_or(f64::NAN, |p| p * t / self.pulse_mj),
        }
    }
}

// ---------------------------------------------------------------------------
// Metric extraction

/// Weighted mean and `4σ` of `p`.
pub fn centroid_d4sigma(p: &[f64], w: &[f64]) -> (f64, f64) {
    let sw: f64 = w.iter().sum();
    if !(sw > 0.0) {
        return (f64::NAN, f64::NAN);
    }
    let c = p.iter().zip(w).map(|(x, w)| x * w).sum::<f64>() / sw;
    let v = p
        .iter()
        .zip(w)
        .map(|(x, w)| (x - c).powi(2) * w)
        .sum::<f64>()
        / sw;
    (c, 4.0 * v.sqrt())
}

/// Weighted quantile `q` of the sorted values `p` (each holding weight
/// `w` around it): linear interpolation of the cumulative weight at the
/// sample midpoints.
fn quantile_sorted(p: &[f64], w: &[f64], q: f64) -> f64 {
    let total: f64 = w.iter().sum();
    let target = q * total;
    let mut acc = 0.0;
    for i in 0..p.len() {
        let mid = acc + 0.5 * w[i];
        if mid >= target {
            if i == 0 {
                return p[0];
            }
            let prev = acc - 0.5 * w[i - 1];
            let f = (target - prev) / (mid - prev);
            return p[i - 1] + f * (p[i] - p[i - 1]);
        }
        acc += w[i];
    }
    p[p.len() - 1]
}

/// Width holding the central `fraction` of the weight of `p`.
pub fn central_width(p: &[f64], w: &[f64], fraction: f64) -> f64 {
    if p.is_empty() {
        return f64::NAN;
    }
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_unstable_by(|&a, &b| p[a].total_cmp(&p[b]));
    let ps: Vec<f64> = idx.iter().map(|&i| p[i]).collect();
    let ws: Vec<f64> = idx.iter().map(|&i| w[i]).collect();
    let a = 0.5 * (1.0 - fraction);
    quantile_sorted(&ps, &ws, 1.0 - a) - quantile_sorted(&ps, &ws, a)
}

/// The level (of the smoothed maximum) above which [`profile_widths`]
/// fits its peak.
pub const PEAK_FIT_LEVEL: f64 = 0.9;

/// Level crossings of a binned profile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProfileWidths {
    /// Peak: the maximum of a quadratic fitted to the central half of the
    /// span where the smoothed profile is at or above [`PEAK_FIT_LEVEL`] of
    /// its maximum.
    pub peak: f64,
    pub fwhm: f64,
    /// Midpoint of the half-maximum crossings.
    pub fwhm_center: f64,
    pub width_1e2: f64,
    /// 10–90 % edge widths `[low side, high side]`.
    pub edge_10_90: [f64; 2],
}

/// Widths of the profile `v` whose bin `i` is centred at `lo + (i + ½)·h`
/// (see [`ProfileWidths`]). Every crossing is the outermost: searching from
/// each end inwards, the first bin at or above the level, interpolated
/// linearly with its outer neighbour. A level the first or last bin already
/// reaches is undefined (NaN).
pub fn profile_widths(v: &[f64], lo: f64, h: f64) -> ProfileWidths {
    let nan = ProfileWidths {
        peak: f64::NAN,
        fwhm: f64::NAN,
        fwhm_center: f64::NAN,
        width_1e2: f64::NAN,
        edge_10_90: [f64::NAN; 2],
    };
    let n = v.len();
    let Some(&vmax) = v.iter().max_by(|a, b| a.total_cmp(b)) else {
        return nan;
    };
    if !(vmax > 0.0) || n < 3 {
        return nan;
    }
    // Quadratic least squares over the span where a moving average (of
    // about 1 % of the bins, at least 3) reaches PEAK_FIT_LEVEL of its own
    // maximum: the average keeps sampling noise out of the threshold.
    let k = (n / 100).max(1);
    let smooth: Vec<f64> = (0..n)
        .map(|i| {
            let (lo, hi) = (i.saturating_sub(k), (i + k).min(n - 1));
            v[lo..=hi].iter().sum::<f64>() / (hi - lo + 1) as f64
        })
        .collect();
    let smax = smooth.iter().copied().fold(0.0, f64::max);
    let thr = PEAK_FIT_LEVEL * smax;
    let a0 = smooth.iter().position(|&y| y >= thr).unwrap_or(0);
    let b0 = smooth.iter().rposition(|&y| y >= thr).unwrap_or(n - 1);
    // The central half of that span: a flat top's plateau without its
    // shoulders (which would bend the fit and raise its vertex), or the
    // top of a peaked profile.
    let q = (b0 - a0) / 4;
    let (a, b) = if b0 - a0 - 2 * q + 1 >= 5 {
        (a0 + q, b0 - q)
    } else {
        (a0, b0)
    };
    let peak = if b - a + 1 >= 5 {
        let c = 0.5 * (a + b) as f64;
        let mut s = [0.0f64; 5];
        let mut t = [0.0f64; 3];
        for (i, &y) in v.iter().enumerate().take(b + 1).skip(a) {
            let u = i as f64 - c;
            let mut up = 1.0;
            for k in 0..5 {
                s[k] += up;
                if k < 3 {
                    t[k] += up * y;
                }
                up *= u;
            }
        }
        let m = [[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]];
        match solve3(m, t) {
            Some([c0, c1, c2]) => {
                let (ua, ub) = (a as f64 - c, b as f64 - c);
                let f = |u: f64| c0 + c1 * u + c2 * u * u;
                let mut best = f(ua).max(f(ub));
                if c2 < 0.0 {
                    let u0 = -c1 / (2.0 * c2);
                    if u0 > ua && u0 < ub {
                        best = best.max(f(u0));
                    }
                }
                best
            }
            None => vmax,
        }
    } else {
        vmax
    };
    let x = |i: f64| lo + (i + 0.5) * h;
    let left = |level: f64| -> f64 {
        let l = level * peak;
        let i = v.iter().position(|&y| y >= l).unwrap_or(n);
        if i == 0 || i == n {
            return f64::NAN;
        }
        let f = (l - v[i - 1]) / (v[i] - v[i - 1]);
        x(i as f64 - 1.0 + f)
    };
    let right = |level: f64| -> f64 {
        let l = level * peak;
        let i = v.iter().rposition(|&y| y >= l).unwrap_or(n);
        if i == n - 1 || i == n {
            return f64::NAN;
        }
        let f = (v[i] - l) / (v[i] - v[i + 1]);
        x(i as f64 + f)
    };
    let width = |level: f64| right(level) - left(level);
    ProfileWidths {
        peak,
        fwhm: width(0.5),
        fwhm_center: 0.5 * (left(0.5) + right(0.5)),
        width_1e2: width((-2.0f64).exp()),
        edge_10_90: [left(0.9) - left(0.1), right(0.1) - right(0.9)],
    }
}

fn solve3(m: [[f64; 3]; 3], r: [f64; 3]) -> Option<[f64; 3]> {
    let det = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(m);
    if d.abs() < 1e-300 {
        return None;
    }
    let mut out = [0.0; 3];
    for (k, o) in out.iter_mut().enumerate() {
        let mut mk = m;
        for (row, rv) in mk.iter_mut().zip(r) {
            row[k] = rv;
        }
        *o = det(mk) / d;
    }
    Some(out)
}

/// Histogram of `p` (weights `w`) over `n` cells from `lo` of width `h`,
/// as weight per unit length.
fn histogram(p: &[f64], w: &[f64], lo: f64, h: f64, n: usize) -> Vec<f64> {
    let mut v = vec![0.0; n];
    for (x, w) in p.iter().zip(w) {
        let k = ((x - lo) / h).floor();
        if k >= 0.0 && (k as usize) < n {
            v[k as usize] += w;
        }
    }
    v.iter_mut().for_each(|x| *x /= h);
    v
}

/// The metrics of one axis from points `p` with weights `w`, with the
/// marginal profile over `n` cells from `lo` of width `h`.
pub fn axis_metrics(p: &[f64], w: &[f64], lo: f64, h: f64, n: usize) -> (AxisMetrics, Vec<f64>) {
    if p.is_empty() {
        return (AxisMetrics::NAN, vec![0.0; n]);
    }
    let (c, d4) = centroid_d4sigma(p, w);
    let prof = histogram(p, w, lo, h, n);
    let pw = profile_widths(&prof, lo, h);
    (
        AxisMetrics {
            centroid: c,
            fwhm: pw.fwhm,
            width_1e2: pw.width_1e2,
            width_90: central_width(p, w, 0.9),
            d4sigma: d4,
            edge_10_90: pw.edge_10_90,
        },
        prof,
    )
}

/// A range about the bulk of `p`: the 0.05 % … 99.95 % quantiles, widened
/// by 20 % on each side (at least ±1 µm).
fn auto_range(p: &[f64], w: &[f64]) -> [f64; 2] {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_unstable_by(|&a, &b| p[a].total_cmp(&p[b]));
    let ps: Vec<f64> = idx.iter().map(|&i| p[i]).collect();
    let ws: Vec<f64> = idx.iter().map(|&i| w[i]).collect();
    let (a, b) = (
        quantile_sorted(&ps, &ws, 0.0005),
        quantile_sorted(&ps, &ws, 0.9995),
    );
    let m = (0.2 * (b - a)).max(1e-3);
    [a - m, b + m]
}

/// Per-axis metrics of `(px, py)` over profile grids, without maps.
fn plane_metrics(px: &[f64], py: &[f64], w: &[f64], n: usize) -> (AxisMetrics, AxisMetrics) {
    if px.is_empty() {
        return (AxisMetrics::NAN, AxisMetrics::NAN);
    }
    let one = |p: &[f64]| {
        let r = auto_range(p, w);
        let h = (r[1] - r[0]) / n as f64;
        axis_metrics(p, w, r[0], h, n).0
    };
    (one(px), one(py))
}

// ---------------------------------------------------------------------------
// Analyses

/// Fluence map, profiles and metrics of the system's beam on a plane
/// (module docs).
pub fn beam_profile(
    tracer: &SequentialTracer,
    s: &BeamProfileSettings,
    ctx: &JobContext,
) -> MkResult<BeamProfile> {
    let timer = RunTimer::start();
    let beam = system_beam(tracer)?;
    let sys = tracer.system();
    let surface = s.surface.unwrap_or(sys.surfaces.len() - 1);
    if !(s.distance_mm.is_finite()) {
        return Err(MkError::InvalidParam("distance_mm must be finite".into()));
    }
    if s.bins < 4 {
        return Err(MkError::InvalidParam("bins must be ≥ 4".into()));
    }
    let rays = trace_beam(tracer, &beam, surface, s.rays, s.seed, ctx)?;
    let (px, py) = rays.on_plane(s.distance_mm);
    let w = &rays.energy;
    let mut warnings = Vec::new();

    // Map geometry: square pixels, `bins` across the longer side, centred
    // on the centroid.
    let (cx, _) = centroid_d4sigma(&px, w);
    let (cy, _) = centroid_d4sigma(&py, w);
    let half = match s.half_size_mm {
        Some(h) => {
            if !(h[0] > 0.0 && h[1] > 0.0 && h[0].is_finite() && h[1].is_finite()) {
                return Err(MkError::InvalidParam(
                    "half_size_mm must be positive".into(),
                ));
            }
            h
        }
        None if px.is_empty() => [1.0, 1.0],
        None => {
            let (rx, ry) = (auto_range(&px, w), auto_range(&py, w));
            [(rx[1] - cx).max(cx - rx[0]), (ry[1] - cy).max(cy - ry[0])]
        }
    };
    let (cx0, cy0) = if px.is_empty() { (0.0, 0.0) } else { (cx, cy) };
    let pixel = 2.0 * half[0].max(half[1]) / s.bins as f64;
    let nx = ((2.0 * half[0] / pixel).round() as usize).max(1);
    let ny = ((2.0 * half[1] / pixel).round() as usize).max(1);
    let map = Grid {
        n: [nx, ny],
        x_range: [cx0 - 0.5 * nx as f64 * pixel, cx0 + 0.5 * nx as f64 * pixel],
        y_range: [cy0 - 0.5 * ny as f64 * pixel, cy0 + 0.5 * ny as f64 * pixel],
    };
    let profiles = Grid {
        n: [nx * PROFILE_OVERSAMPLE, ny * PROFILE_OVERSAMPLE],
        x_range: map.x_range,
        y_range: map.y_range,
    };
    let ph = profiles.pitch();

    // Fluence map (and Σw² for the counting noise).
    let mut sum = vec![0.0; nx * ny];
    let mut sum2 = vec![0.0; nx * ny];
    let mut batch_sum = vec![vec![0.0; nx * ny]; BATCHES];
    let mut on_map = 0.0;
    for (r, ((x, y), e)) in px.iter().zip(&py).zip(w).enumerate() {
        let i = ((x - map.x_range[0]) / pixel).floor();
        let j = ((y - map.y_range[0]) / pixel).floor();
        if i >= 0.0 && j >= 0.0 && (i as usize) < nx && (j as usize) < ny {
            let k = j as usize * nx + i as usize;
            sum[k] += e;
            sum2[k] += e * e;
            batch_sum[rays.index[r] as usize % BATCHES][k] += e;
            on_map += e;
        }
    }
    let to_fluence = 100.0 / (pixel * pixel); // mJ per pixel → mJ/cm²
    let fluence: Vec<f64> = sum.iter().map(|e| e * to_fluence).collect();
    let transmitted = rays.transmitted();
    if transmitted > 0.0 && on_map < 0.99 * transmitted {
        warnings.push(format!(
            "{:.1} % of the transmitted energy falls outside the map",
            100.0 * (1.0 - on_map / transmitted)
        ));
    }

    ctx.report(0.85, "beam metrics");
    let (mx, profile_x) = axis_metrics(&px, w, profiles.x_range[0], ph[0], profiles.n[0]);
    let (my, profile_y) = axis_metrics(&py, w, profiles.y_range[0], ph[1], profiles.n[1]);

    // Batch standard errors.
    let batch_metrics: Vec<(AxisMetrics, AxisMetrics)> = (0..BATCHES)
        .into_par_iter()
        .map(|b| {
            let sel: Vec<usize> = (0..px.len())
                .filter(|&k| rays.index[k] as usize % BATCHES == b)
                .collect();
            let (bx, by, bw): (Vec<f64>, Vec<f64>, Vec<f64>) = {
                let mut bx = Vec::with_capacity(sel.len());
                let mut by = Vec::with_capacity(sel.len());
                let mut bw = Vec::with_capacity(sel.len());
                for &k in &sel {
                    bx.push(px[k]);
                    by.push(py[k]);
                    bw.push(w[k]);
                }
                (bx, by, bw)
            };
            (
                axis_metrics(&bx, &bw, profiles.x_range[0], ph[0], profiles.n[0]).0,
                axis_metrics(&by, &bw, profiles.y_range[0], ph[1], profiles.n[1]).0,
            )
        })
        .collect();
    let sigma = |pick: fn(&(AxisMetrics, AxisMetrics)) -> AxisMetrics| {
        let vals: Vec<[f64; 7]> = batch_metrics.iter().map(|m| pick(m).values()).collect();
        let mut out = [0.0; 7];
        for (k, o) in out.iter_mut().enumerate() {
            let m = vals.iter().map(|v| v[k]).sum::<f64>() / BATCHES as f64;
            let var = vals.iter().map(|v| (v[k] - m).powi(2)).sum::<f64>() / (BATCHES - 1) as f64;
            *o = (var / BATCHES as f64).sqrt();
        }
        AxisMetrics::from_values(out)
    };
    let (sigma_x, sigma_y) = (sigma(|m| m.0), sigma(|m| m.1));

    // Cross-sections through the centroid.
    let col = (((cx0 - map.x_range[0]) / pixel).floor() as usize).min(nx - 1);
    let row = (((cy0 - map.y_range[0]) / pixel).floor() as usize).min(ny - 1);
    let section_x = fluence[row * nx..(row + 1) * nx].to_vec();
    let section_y: Vec<f64> = (0..ny).map(|j| fluence[j * nx + col]).collect();

    // Uniformity over the central 80 % of the FWHM.
    let ux = profile_widths(&profile_x, profiles.x_range[0], ph[0]).fwhm_center;
    let uy = profile_widths(&profile_y, profiles.y_range[0], ph[1]).fwhm_center;
    // Pixels weighted by their overlap with the region rectangle.
    let overlap = |lo: f64, c: f64, half: f64| (lo + pixel).min(c + half) - lo.max(c - half);
    let mut region: Vec<(f64, f64)> = Vec::new();
    let mut noise = 0.0;
    if ux.is_finite() && uy.is_finite() {
        for j in 0..ny {
            let fy = overlap(map.y_range[0] + j as f64 * pixel, uy, 0.4 * my.fwhm) / pixel;
            if fy <= 0.0 {
                continue;
            }
            for i in 0..nx {
                let fx = overlap(map.x_range[0] + i as f64 * pixel, ux, 0.4 * mx.fwhm) / pixel;
                if fx <= 0.0 {
                    continue;
                }
                let k = j * nx + i;
                let f = fx.min(1.0) * fy.min(1.0);
                region.push((fluence[k], f));
                noise += f * sum2[k] * to_fluence * to_fluence;
            }
        }
    }
    let (uniformity, plateau) = if region.len() >= 2 {
        let sw: f64 = region.iter().map(|r| r.1).sum();
        let mean = region.iter().map(|(v, f)| v * f).sum::<f64>() / sw;
        // Extremes over the pixels at least half inside.
        let (lo, hi) = region
            .iter()
            .filter(|r| r.1 >= 0.5)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &(v, _)| {
                (a.min(v), b.max(v))
            });
        let var = region
            .iter()
            .map(|(v, f)| f * (v - mean).powi(2))
            .sum::<f64>()
            / sw;
        (
            Uniformity {
                peak_to_valley: (hi - lo) / mean,
                rms: var.sqrt() / mean,
                noise_rms: (noise / sw).sqrt() / mean,
                pixels: region.len(),
            },
            mean,
        )
    } else {
        (
            Uniformity {
                peak_to_valley: f64::NAN,
                rms: f64::NAN,
                noise_rms: f64::NAN,
                pixels: region.len(),
            },
            f64::NAN,
        )
    };
    let max_pixel_fluence = fluence.iter().copied().fold(f64::NAN, f64::max);
    let batch_fluence: Vec<Vec<f64>> = batch_sum
        .iter()
        .map(|b| b.iter().map(|e| e * to_fluence * BATCHES as f64).collect())
        .collect();
    let fwhm_px = [mx.fwhm / pixel, my.fwhm / pixel];
    let center_px = [(ux - map.x_range[0]) / pixel, (uy - map.y_range[0]) / pixel];
    let (peak_fluence, peak_fluence_sigma) =
        peak_estimate(&fluence, &batch_fluence, nx, ny, center_px, fwhm_px);
    if rays.counts.arrived == 0 {
        warnings.push("no ray reaches the plane".into());
    }
    let energy = rays.energy(&beam);
    ctx.report(1.0, "");
    Ok(BeamProfile {
        run_info: run_info(timer, tracer, "beam_profile", s, Some(s.seed), warnings),
        plane: BeamPlane {
            surface,
            distance_mm: s.distance_mm,
            wavelength_um: sys.wavelengths_um[sys.primary_wavelength],
        },
        rays: rays.counts,
        energy,
        x: mx,
        y: my,
        sigma_x,
        sigma_y,
        peak_fluence,
        peak_fluence_sigma,
        max_pixel_fluence,
        plateau_fluence: plateau,
        uniformity,
        map,
        profiles,
        fluence,
        section_x,
        section_y,
        profile_x,
        profile_y,
    })
}

/// Window semi-axes of [`peak_estimate`], × FWHM per axis, largest first.
pub const PEAK_WINDOWS: [f64; 4] = [0.25, 0.18, 0.12, 0.08];

/// How far window centre plus semi-axis may reach from the half-maximum
/// midpoints in [`peak_estimate`], × FWHM per axis; the centre itself
/// stays within 0.15 × FWHM.
pub const PEAK_REACH: f64 = 0.4;

/// Peak of the fluence map `f` (`nx` × `ny`, x fastest) and its standard
/// error, from the independent batch maps `batches` (each scaled to the
/// full energy; at least 2), the midpoints of the beam's half-maximum
/// crossings `center_px` and its FWHM `fwhm_px`, in pixels (cell
/// coordinates: pixel i spans i … i + 1).
///
/// The largest pixel of a Monte Carlo map is biased upwards by counting
/// noise: it is the maximum of many noisy values, and so is any value read
/// where the same noisy data put the maximum. The estimate therefore
/// locates and measures the peak on independent rays (cross-fitting over
/// the K batches), over an elliptical window:
///
/// 1. window and model, from the full map: for each window of
///    [`PEAK_WINDOWS`] (semi-axes × FWHM, at least 2 pixels) in turn,
///    placed at the map's smoothed maximum (box half-widths of half the
///    semi-axes) with its centre within `min(0.15, PEAK_REACH − s)` × FWHM
///    of `center_px`, a 2-D quadratic is fitted by least squares. The first
///    window where neither curvature differs from zero by 3 standard
///    errors (from the residuals) is a plateau: its model is the window
///    mean. If every window is curved the profile is peaked: the model is
///    the quadratic's value at the centre of the largest window (which
///    removes the curvature bias of averaging);
/// 2. for each batch k, the other K − 1 batches place the window (their
///    smoothed maximum) and batch k gives the model's value there;
/// 3. the peak is the mean of the K values, its standard error their
///    standard deviation over √K.
///
/// A flat top's window thus shrinks until it is inside the plateau (a
/// trapezoid's flat part, or the > 99 % part of an order-20 super-Gaussian);
/// a Gaussian is fitted over ±0.59σ. Noise-free maps give a plateau exactly
/// and a smooth peak to within its quartic term over the window (−0.2 % for
/// a Gaussian) and the vertex's sub-pixel offset. A hot spot more than
/// 0.15 × FWHM from the beam's centre is not the peak; `max_pixel_fluence`
/// still shows it.
pub fn peak_estimate(
    f: &[f64],
    batches: &[Vec<f64>],
    nx: usize,
    ny: usize,
    center_px: [f64; 2],
    fwhm_px: [f64; 2],
) -> (f64, f64) {
    let kb = batches.len();
    if kb < 2 || !f.iter().any(|v| *v > 0.0) {
        return (f64::NAN, f64::NAN);
    }
    let win = |s: f64| PeakWindow::new(nx, ny, center_px, fwhm_px, s);
    let mut chosen = None;
    for &s in &PEAK_WINDOWS {
        let w = win(s);
        let (_, _, t) = w.fit(f, w.locate(f));
        // NaN (an exact plane) is not curved.
        if !(t > 3.0) {
            chosen = Some((w, false));
            break;
        }
    }
    let (w, curved) = chosen.unwrap_or_else(|| (win(PEAK_WINDOWS[0]), true));
    let vals: Vec<f64> = (0..kb)
        .map(|k| {
            let mut rest = vec![0.0; f.len()];
            for (q, b) in batches.iter().enumerate() {
                if q != k {
                    rest.iter_mut().zip(b).for_each(|(r, v)| *r += v);
                }
            }
            let (mean, c0, _) = w.fit(&batches[k], w.locate(&rest));
            if curved { c0 } else { mean }
        })
        .collect();
    let nb = kb as f64;
    let peak = vals.iter().sum::<f64>() / nb;
    let var = vals.iter().map(|v| (v - peak).powi(2)).sum::<f64>() / (nb - 1.0);
    (peak, (var / nb).sqrt())
}

/// One elliptical window of [`peak_estimate`].
struct PeakWindow {
    nx: usize,
    ny: usize,
    /// Semi-axes (pixels).
    a: [f64; 2],
    /// Allowed centre pixels per axis (inclusive).
    range: [(isize, isize); 2],
}

impl PeakWindow {
    fn new(nx: usize, ny: usize, center: [f64; 2], fwhm: [f64; 2], s: f64) -> Self {
        let n = [nx as isize, ny as isize];
        let mut a = [2.0; 2];
        let mut range = [(0, n[0] - 1), (0, n[1] - 1)];
        for k in 0..2 {
            if fwhm[k].is_finite() && fwhm[k] > 0.0 {
                a[k] = (s * fwhm[k]).max(2.0);
            }
            if center[k].is_finite() && fwhm[k].is_finite() {
                let d = ((PEAK_REACH - s).min(0.15) * fwhm[k]).max(0.5);
                // Pixel i's centre is i + ½.
                let lo = (center[k] - d - 0.5).ceil() as isize;
                let hi = (center[k] + d - 0.5).floor() as isize;
                let c = ((center[k] - 0.5).round() as isize).clamp(0, n[k] - 1);
                range[k] = if lo <= hi {
                    (lo.max(0).min(n[k] - 1), hi.max(0).min(n[k] - 1))
                } else {
                    (c, c)
                };
            }
        }
        PeakWindow { nx, ny, a, range }
    }

    fn pixel(&self, i: isize, j: isize) -> Option<usize> {
        (i >= 0 && j >= 0 && (i as usize) < self.nx && (j as usize) < self.ny)
            .then(|| j as usize * self.nx + i as usize)
    }

    /// The allowed centre where `m` smoothed by a box of half-widths a/2 is
    /// largest.
    fn locate(&self, m: &[f64]) -> (isize, isize) {
        let (nx, ny) = (self.nx, self.ny);
        let w = nx + 1;
        let mut sat = vec![0.0; w * (ny + 1)];
        for j in 0..ny {
            for i in 0..nx {
                sat[(j + 1) * w + i + 1] =
                    m[j * nx + i] + sat[j * w + i + 1] + sat[(j + 1) * w + i] - sat[j * w + i];
            }
        }
        let hx = (0.5 * self.a[0]).round().max(1.0) as isize;
        let hy = (0.5 * self.a[1]).round().max(1.0) as isize;
        let mut best = (f64::NEG_INFINITY, self.range[0].0, self.range[1].0);
        for j in self.range[1].0..=self.range[1].1 {
            for i in self.range[0].0..=self.range[0].1 {
                let (i0, i1) = (
                    (i - hx).max(0) as usize,
                    ((i + hx) as usize).min(nx - 1) + 1,
                );
                let (j0, j1) = (
                    (j - hy).max(0) as usize,
                    ((j + hy) as usize).min(ny - 1) + 1,
                );
                let s = sat[j1 * w + i1] - sat[j0 * w + i1] - sat[j1 * w + i0] + sat[j0 * w + i0];
                let v = s / ((i1 - i0) * (j1 - j0)) as f64;
                if v > best.0 {
                    best = (v, i, j);
                }
            }
        }
        (best.1, best.2)
    }

    /// Over the window at `(ic, jc)`: the mean of `m`, the fitted
    /// quadratic's value at the centre, and the larger curvature's
    /// |t|-value.
    fn fit(&self, m: &[f64], (ic, jc): (isize, isize)) -> (f64, f64, f64) {
        let basis = |x: f64, y: f64| [1.0, x, y, x * x, y * y, x * y];
        let [ax, ay] = self.a;
        let (rx, ry) = (ax.ceil() as isize, ay.ceil() as isize);
        let mut a = [[0.0f64; 6]; 6];
        let mut b = [0.0f64; 6];
        let mut pts = Vec::new();
        for dj in -ry..=ry {
            for di in -rx..=rx {
                let (x, y) = (di as f64, dj as f64);
                if (x / ax).powi(2) + (y / ay).powi(2) > 1.0 {
                    continue;
                }
                let Some(k) = self.pixel(ic + di, jc + dj) else {
                    continue;
                };
                let p = basis(x, y);
                for u in 0..6 {
                    b[u] += p[u] * m[k];
                    for v in 0..6 {
                        a[u][v] += p[u] * p[v];
                    }
                }
                pts.push((p, m[k]));
            }
        }
        let n = pts.len() as f64;
        let mean = pts.iter().map(|q| q.1).sum::<f64>() / n.max(1.0);
        let Some(c) = (pts.len() > 6).then(|| solve6(a, b)).flatten() else {
            return (mean, mean, f64::NAN);
        };
        let rss: f64 = pts
            .iter()
            .map(|(p, v)| (v - (0..6).map(|u| c[u] * p[u]).sum::<f64>()).powi(2))
            .sum();
        let s2 = rss / (n - 6.0);
        // Diagonal of (XᵀX)⁻¹ for the curvature terms.
        let inv = |u: usize| {
            let mut e = [0.0; 6];
            e[u] = 1.0;
            solve6(a, e).map_or(f64::INFINITY, |x| x[u])
        };
        let t = (c[3] / (s2 * inv(3)).sqrt())
            .abs()
            .max((c[4] / (s2 * inv(4)).sqrt()).abs());
        (mean, c[0], t)
    }
}

/// Solve `a·x = b` (6 × 6, Gaussian elimination with partial pivoting).
fn solve6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    for c in 0..6 {
        let p = (c..6).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-300 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..6 {
            let m = a[r][c] / a[c][c];
            let pivot = a[c];
            for (x, p) in a[r].iter_mut().zip(pivot).skip(c) {
                *x -= m * p;
            }
            b[r] -= m * b[c];
        }
    }
    let mut x = [0.0; 6];
    for c in (0..6).rev() {
        let s: f64 = (c + 1..6).map(|k| a[c][k] * x[k]).sum();
        x[c] = (b[c] - s) / a[c][c];
    }
    Some(x)
}

/// Size metrics against distance after a surface (module docs).
pub fn beam_caustic(
    tracer: &SequentialTracer,
    s: &BeamCausticSettings,
    ctx: &JobContext,
) -> MkResult<BeamCaustic> {
    let timer = RunTimer::start();
    let beam = system_beam(tracer)?;
    let sys = tracer.system();
    if !(s.start_mm.is_finite() && s.end_mm.is_finite()) {
        return Err(MkError::InvalidParam(
            "start_mm and end_mm must be finite".into(),
        ));
    }
    if s.steps == 0 {
        return Err(MkError::InvalidParam("steps must be ≥ 1".into()));
    }
    let rays = trace_beam(tracer, &beam, s.surface, s.rays, s.seed, ctx)?;
    let distances: Vec<f64> = (0..s.steps)
        .map(|k| {
            if s.steps == 1 {
                s.start_mm
            } else {
                s.start_mm + (s.end_mm - s.start_mm) * k as f64 / (s.steps - 1) as f64
            }
        })
        .collect();
    // Profile bins: about 40 rays per cell for a flat beam, 64 … 1024.
    let n = (rays.counts.arrived / 40).clamp(64, 1024);
    let points: Vec<MkResult<CausticPoint>> = distances
        .par_iter()
        .map(|&d| {
            ctx.check()?;
            let (px, py) = rays.on_plane(d);
            let (x, y) = plane_metrics(&px, &py, &rays.energy, n);
            Ok(CausticPoint {
                distance_mm: d,
                x,
                y,
            })
        })
        .collect();
    let points = points.into_iter().collect::<MkResult<Vec<_>>>()?;
    let mut warnings = Vec::new();
    if rays.counts.arrived == 0 {
        warnings.push("no ray reaches the surface".into());
    }
    if s.surface < sys.surfaces.len() - 1 {
        warnings.push(format!(
            "free propagation after surface {}: the surfaces after it are ignored",
            s.surface
        ));
    }
    let energy = rays.energy(&beam);
    ctx.report(1.0, "");
    Ok(BeamCaustic {
        run_info: run_info(timer, tracer, "beam_caustic", s, Some(s.seed), warnings),
        surface: s.surface,
        wavelength_um: sys.wavelengths_um[sys.primary_wavelength],
        rays: rays.counts,
        energy,
        points,
    })
}
