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
    /// Surface after which the beam propagates freely; `None` = the image,
    /// 0 = the near field.
    pub surface: Option<usize>,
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
            surface: None,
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
    /// The cell width (mm) each edge was measured on: the profile cell, or
    /// 1/32 of it for a sharp edge (narrower than 3 profile cells), which is
    /// measured again from the rays. An edge narrower than about twice its
    /// cell is resolution-limited: at most that value.
    #[serde(with = "nf::arr2")]
    pub edge_resolution: [f64; 2],
}

impl AxisMetrics {
    const NAN: AxisMetrics = AxisMetrics {
        centroid: f64::NAN,
        fwhm: f64::NAN,
        width_1e2: f64::NAN,
        width_90: f64::NAN,
        d4sigma: f64::NAN,
        edge_10_90: [f64::NAN; 2],
        edge_resolution: [f64::NAN; 2],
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
            edge_resolution: [0.0; 2],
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
    pub fn pitch(&self) -> [f64; 2] {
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
    /// Peak fluence (mJ/cm²), from the rays ([`separable_peak`]).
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
    /// Monte Carlo standard errors of `x` and `y`.
    pub sigma_x: AxisMetrics,
    pub sigma_y: AxisMetrics,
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
    // Refine a crossing `c` (cell index) of level `l` by a least-squares
    // quadratic through the cells around it: the window grows (up to 2 % of
    // the cells each side) while the smoothed profile at its ends stays
    // within ±15 % of the peak of the level, so it averages the cells' noise
    // where the profile is gently sloped and stays narrow on a steep edge;
    // the quadratic follows the edge's curvature.
    let refine = |c: f64, l: f64| -> f64 {
        let mmax = (n / 50).max(2);
        let near =
            |j: isize| j >= 0 && (j as usize) < n && (smooth[j as usize] - l).abs() <= 0.15 * peak;
        let (i0, i1) = (c.floor() as isize, c.ceil() as isize);
        let mut m = 0;
        while m < mmax && near(i0 - m as isize - 1) && near(i1 + m as isize + 1) {
            m += 1;
        }
        if m < 2 {
            return c;
        }
        let (a, b) = ((i0 - m as isize) as usize, (i1 + m as isize) as usize);
        let mut mm = [[0.0f64; 3]; 3];
        let mut rr = [0.0f64; 3];
        for (j, &y) in v.iter().enumerate().take(b + 1).skip(a) {
            let t = j as f64 - c;
            let p = [1.0, t, t * t];
            for u in 0..3 {
                rr[u] += p[u] * y;
                for w in 0..3 {
                    mm[u][w] += p[u] * p[w];
                }
            }
        }
        let Some([q0, q1, q2]) = solve3(mm, rr) else {
            return c;
        };
        // The root of q0 − l + q1 t + q2 t² nearest 0.
        let (aa, bb, cc) = (q2, q1, q0 - l);
        let t = if aa.abs() < 1e-12 * bb.abs() {
            -cc / bb
        } else {
            let d = bb * bb - 4.0 * aa * cc;
            if d < 0.0 {
                return c;
            }
            let sq = d.sqrt();
            let (r1, r2) = ((-bb + sq) / (2.0 * aa), (-bb - sq) / (2.0 * aa));
            if r1.abs() < r2.abs() { r1 } else { r2 }
        };
        if t.is_finite() && t.abs() <= m as f64 {
            c + t
        } else {
            c
        }
    };
    let left = |level: f64| -> f64 {
        let l = level * peak;
        let i = v.iter().position(|&y| y >= l).unwrap_or(n);
        if i == 0 || i == n {
            return f64::NAN;
        }
        let f = (l - v[i - 1]) / (v[i] - v[i - 1]);
        x(refine(i as f64 - 1.0 + f, l))
    };
    let right = |level: f64| -> f64 {
        let l = level * peak;
        let i = v.iter().rposition(|&y| y >= l).unwrap_or(n);
        if i == n - 1 || i == n {
            return f64::NAN;
        }
        let f = (v[i] - l) / (v[i] - v[i + 1]);
        x(refine(i as f64 + f, l))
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
    let mut m = AxisMetrics {
        centroid: c,
        fwhm: pw.fwhm,
        width_1e2: pw.width_1e2,
        width_90: central_width(p, w, 0.9),
        d4sigma: d4,
        edge_10_90: pw.edge_10_90,
        edge_resolution: [h; 2],
    };
    // Sharp edges: measured again from the rays on cells 1/32 as wide.
    let half = 0.5 * pw.fwhm;
    let ends = [pw.fwhm_center - half, pw.fwhm_center + half];
    let mut cross = [[f64::NAN; 3]; 2];
    for side in 0..2 {
        if !(pw.edge_10_90[side] < SHARP_EDGE_CELLS * h) || !ends[side].is_finite() {
            continue;
        }
        if let Some(e) = refine_edge(p, w, ends[side], h, pw.peak, side == 0) {
            m.edge_10_90[side] = e.edge_10_90;
            m.edge_resolution[side] = e.cell;
            cross[side] = [e.x50, e.x1e2, 0.0];
        }
    }
    let at = |side: usize, k: usize, coarse: f64| {
        let v = cross[side][k];
        if v.is_finite() { v } else { coarse }
    };
    if cross.iter().any(|c| c[0].is_finite()) {
        m.fwhm = at(1, 0, ends[1]) - at(0, 0, ends[0]);
    }
    if cross.iter().any(|c| c[1].is_finite()) {
        let (c1, w1) = (pw.fwhm_center, 0.5 * pw.width_1e2);
        m.width_1e2 = at(1, 1, c1 + w1) - at(0, 1, c1 - w1);
    }
    (m, prof)
}

/// Edges narrower than this many profile cells are measured again by
/// [`refine_edge`].
pub const SHARP_EDGE_CELLS: f64 = 3.0;

/// A sharp edge measured on fine cells.
struct FineEdge {
    edge_10_90: f64,
    x50: f64,
    x1e2: f64,
    cell: f64,
}

/// Re-measure a sharp edge whose half-maximum crossing is near `x`, from
/// the rays: a histogram within ±8 profile cells (`h`) of it on cells
/// h/32 wide, made monotone across the edge by isotonic regression (pool
/// adjacent violators: no smoothing kernel, so no blur of the edge), and
/// its outermost crossings of the levels (fractions of the profile's
/// `peak`, as for the coarse crossings), interpolated between the
/// neighbouring cells of the two pooled blocks either side. `None` when a level is not crossed in the window. The
/// fine cell is the resolution: an edge below about two cells is
/// resolution-limited (`edge_resolution`).
fn refine_edge(p: &[f64], w: &[f64], x: f64, h: f64, peak: f64, rising: bool) -> Option<FineEdge> {
    let cell = h / 32.0;
    let n = 512;
    let lo = x - 0.5 * n as f64 * cell;
    let mut v = histogram(p, w, lo, cell, n);
    // Outside → inside order: increasing across a rising edge.
    if !rising {
        v.reverse();
    }
    // Pool adjacent violators: blocks (sum, count, first cell).
    let mut blocks: Vec<(f64, f64, usize)> = Vec::with_capacity(n);
    for (i, &y) in v.iter().enumerate() {
        blocks.push((y, 1.0, i));
        while blocks.len() > 1 {
            let k = blocks.len();
            let (s1, c1, _) = blocks[k - 1];
            let (s0, c0, i0) = blocks[k - 2];
            if s0 / c0 > s1 / c1 {
                blocks.truncate(k - 2);
                blocks.push((s0 + s1, c0 + c1, i0));
            } else {
                break;
            }
        }
    }
    let crossing = |level: f64| -> Option<f64> {
        let l = level * peak;
        let k = blocks.iter().position(|&(s, c, _)| s / c >= l)?;
        if k == 0 {
            return None;
        }
        // Between the last cell of the block below and the first cell of
        // the block above (a pooled block is flat: its centre would pull
        // the crossing into it).
        let (s0, c0, i0) = blocks[k - 1];
        let (s1, c1, i1) = blocks[k];
        let (y0, y1) = (s0 / c0, s1 / c1);
        let (u0, u1) = (i0 as f64 + c0 - 1.0, i1 as f64);
        let u = u0 + (l - y0) / (y1 - y0) * (u1 - u0);
        // Back to x: cell centres lo + (i + ½)·cell, i counted from the
        // outside.
        let i = if rising { u } else { (n - 1) as f64 - u };
        Some(lo + (i + 0.5) * cell)
    };
    let (x10, x50, x90) = (crossing(0.1)?, crossing(0.5)?, crossing(0.9)?);
    Some(FineEdge {
        edge_10_90: (x90 - x10).abs(),
        x50,
        x1e2: crossing((-2.0f64).exp()).unwrap_or(f64::NAN),
        cell,
    })
}

/// The error function, from Numerical Recipes' Chebyshev `erfc`
/// (fractional error < 1.2e-7).
#[cfg(test)]
#[allow(clippy::excessive_precision)]
fn erf(x: f64) -> f64 {
    let z = x.abs();
    let t = 2.0 / (2.0 + z);
    let ty = 4.0 * t - 2.0;
    const C: [f64; 28] = [
        -1.3026537197817094,
        6.4196979235649026e-1,
        1.9476473204185836e-2,
        -9.561514786808631e-3,
        -9.46595344482036e-4,
        3.66839497852761e-4,
        4.2523324806907e-5,
        -2.0278578112534e-5,
        -1.624290004647e-6,
        1.303655835580e-6,
        1.5626441722e-8,
        -8.5238095915e-8,
        6.529054439e-9,
        5.059343495e-9,
        -9.91364156e-10,
        -2.27365122e-10,
        9.6467911e-11,
        2.394038e-12,
        -6.886027e-12,
        8.94487e-13,
        3.13092e-13,
        -1.12708e-13,
        3.81e-16,
        7.106e-15,
        -1.523e-15,
        -9.4e-17,
        1.21e-16,
        -2.8e-17,
    ];
    let (mut d, mut dd) = (0.0, 0.0);
    for &c in C[1..].iter().rev() {
        let tmp = d;
        d = ty * d - dd + c;
        dd = tmp;
    }
    let erfc = t * (-z * z + 0.5 * (C[0] + ty * d) - dd).exp();
    if x >= 0.0 { 1.0 - erfc } else { erfc - 1.0 }
}

/// The inverse of [`erf`] on (−1, 1), by Newton's method.
#[cfg(test)]
fn erf_inv(y: f64) -> f64 {
    let mut x = 0.0;
    for _ in 0..60 {
        let e = erf(x) - y;
        let d = std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp();
        let step = e / d;
        x -= step.clamp(-1.0, 1.0);
        if step.abs() < 1e-14 {
            break;
        }
    }
    x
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
/// Marginal-profile cells per axis for `rays` rays: `0.25·√rays`, 64 …
/// 1024 (250 cells for 10⁶ rays, about 4000 rays per cell on a flat top).
/// Far fewer rays per cell make the outermost level crossings lean outwards
/// on noise.
pub fn profile_cells(rays: usize) -> usize {
    ((0.25 * (rays as f64).sqrt()).round() as usize).clamp(64, 1024)
}

/// Per-axis metrics of `(px, py)` (weights `w`, ray indices `index`) on
/// auto-ranged profiles of `n` cells, and their batch standard errors.
fn plane_metrics(px: &[f64], py: &[f64], w: &[f64], index: &[u64], n: usize) -> [AxisMetrics; 4] {
    if px.is_empty() {
        return [AxisMetrics::NAN; 4];
    }
    let (rx, ry) = (auto_range(px, w), auto_range(py, w));
    let one = |p: &[f64], ww: &[f64], r: [f64; 2]| {
        axis_metrics(p, ww, r[0], (r[1] - r[0]) / n as f64, n).0
    };
    let batches: Vec<(AxisMetrics, AxisMetrics)> = (0..BATCHES)
        .map(|b| {
            let (mut bx, mut by, mut bw) = (Vec::new(), Vec::new(), Vec::new());
            for k in (0..px.len()).filter(|&k| index[k] as usize % BATCHES == b) {
                bx.push(px[k]);
                by.push(py[k]);
                bw.push(w[k]);
            }
            (one(&bx, &bw, rx), one(&by, &bw, ry))
        })
        .collect();
    [
        one(px, w, rx),
        one(py, w, ry),
        batch_sigma(batches.iter().map(|m| m.0)),
        batch_sigma(batches.iter().map(|m| m.1)),
    ]
}

/// Standard errors of the mean of batch metrics.
fn batch_sigma(batches: impl Iterator<Item = AxisMetrics>) -> AxisMetrics {
    let vals: Vec<[f64; 7]> = batches.map(|m| m.values()).collect();
    let nb = vals.len() as f64;
    let mut out = [0.0; 7];
    for (k, o) in out.iter_mut().enumerate() {
        let m = vals.iter().map(|v| v[k]).sum::<f64>() / nb;
        let var = vals.iter().map(|v| (v[k] - m).powi(2)).sum::<f64>() / (nb - 1.0);
        *o = (var / nb).sqrt();
    }
    AxisMetrics::from_values(out)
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
    let mut on_map = 0.0;
    for ((x, y), e) in px.iter().zip(&py).zip(w) {
        let i = ((x - map.x_range[0]) / pixel).floor();
        let j = ((y - map.y_range[0]) / pixel).floor();
        if i >= 0.0 && j >= 0.0 && (i as usize) < nx && (j as usize) < ny {
            let k = j as usize * nx + i as usize;
            sum[k] += e;
            sum2[k] += e * e;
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
    // Peak fluence: the whole sample, and each batch for the σ.
    let half = [PEAK_WINDOW * mx.fwhm, PEAK_WINDOW * my.fwhm];
    let (peak_fluence, peak_fluence_sigma) =
        peak_estimate(&px, &py, w, &rays.index, [ux, uy], half, &profiles);
    if rays.counts.arrived == 0 {
        warnings.push("no ray reaches the plane".into());
    }
    let energy = rays.energy(&beam);
    ctx.report(1.0, "");
    Ok(BeamProfile {
        run_info: beam_run_info(timer, tracer, "beam_profile", s, Some(s.seed), warnings),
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

/// |t| of a marginal profile's curvature up to which [`profile_peak`]
/// takes a soft-edged top as a plateau.
const PLATEAU_T: f64 = 2.0;

/// Degree of the polynomial fitted to a structured, sharp-edged top
/// ([`peak_estimate`]).
pub const MAX_TOP_DEGREE: usize = 4;

/// How [`profile_peak`] modelled a marginal profile's top. The batches of a
/// run reuse the full sample's model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopModel {
    /// The mean over cells `first..=last` (a soft-edged plateau).
    Plateau { first: usize, last: usize },
    /// The [`profile_widths`] peak (a peaked, soft-edged top).
    Quadratic,
    /// The maximum of the least-squares polynomial of `degree` over cells
    /// `first..=last` (a sharp-edged top).
    Polynomial {
        first: usize,
        last: usize,
        degree: usize,
    },
}

/// The peak of a marginal profile for [`separable_peak`] (the maximum of
/// its noise-free top), and the model it used.
///
/// The top is the span where a moving average (about 1 % of the cells)
/// stays above [`PEAK_FIT_LEVEL`] of its maximum, as in [`profile_widths`],
/// less its shoulders.
///
/// * Soft edges (a margin of 1.5 × the larger 10–90 % edge width would
///   leave less than the central 70 % of the span): where the central 70 %
///   shows a curvature within [`PLATEAU_T`] standard errors of zero, its
///   mean (a plateau: the lowest noise); otherwise the [`profile_widths`]
///   peak (a quadratic over the central half).
/// * Sharp edges: the span less that margin (and twice the averaging
///   window) at each end, so the top reaches close to the edges, where a
///   homogenised flat top can be highest (its marginal is a periodic sum
///   of the beam's profile: bowl-shaped, domed or rippled). The maximum of
///   the least-squares polynomial of degree [`MAX_TOP_DEGREE`] over it
///   ([`peak_estimate`] removes its noise bias).
///
/// `model` forces the model.
pub fn profile_peak(v: &[f64], lo: f64, h: f64, model: Option<TopModel>) -> (f64, TopModel) {
    let n = v.len();
    let quadratic = || (profile_widths(v, lo, h).peak, TopModel::Quadratic);
    let model = match model {
        Some(m) => m,
        None => match top_model(v, lo, h) {
            Some(m) => m,
            None => return quadratic(),
        },
    };
    match model {
        TopModel::Quadratic => quadratic(),
        TopModel::Plateau { first, last } if last < n && first < last => {
            let cells = &v[first..=last];
            (cells.iter().sum::<f64>() / cells.len() as f64, model)
        }
        TopModel::Polynomial {
            first,
            last,
            degree,
        } if last < n && last >= first + degree => {
            let top = &v[first..=last];
            let Some(c) = fit_polynomial(top, degree) else {
                return quadratic();
            };
            // The maximum over the top, at the cell centres and three
            // points between each two.
            let len = top.len();
            let peak = (0..=4 * (len - 1))
                .map(|i| eval_polynomial(&c, scaled(i as f64 / 4.0, len)))
                .fold(f64::NEG_INFINITY, f64::max);
            (peak, model)
        }
        _ => quadratic(),
    }
}

/// [`profile_peak`]'s choice of model for the profile `v`; `None` for the
/// quadratic.
fn top_model(v: &[f64], lo: f64, h: f64) -> Option<TopModel> {
    let n = v.len();
    if n < 8 {
        return None;
    }
    let k = (n / 100).max(1);
    let smooth: Vec<f64> = (0..n)
        .map(|i| {
            let (a, b) = (i.saturating_sub(k), (i + k).min(n - 1));
            v[a..=b].iter().sum::<f64>() / (b - a + 1) as f64
        })
        .collect();
    let smax = smooth.iter().copied().fold(0.0, f64::max);
    let thr = PEAK_FIT_LEVEL * smax;
    let a0 = smooth.iter().position(|&y| y >= thr)?;
    let b0 = smooth.iter().rposition(|&y| y >= thr)?;
    let q = 3 * (b0 - a0) / 20;
    let (a, b) = (a0 + q, b0 - q);
    // Sharp edges: the top reaches to within the margin of them.
    let edge = profile_widths(v, lo, h).edge_10_90;
    let e = edge[0].max(edge[1]) / h;
    if e.is_finite() {
        let margin = ((1.5 * e).ceil() as usize).max(2 * k + 2);
        if a0 + margin < a && b0 - margin > b {
            return Some(TopModel::Polynomial {
                first: a0 + margin,
                last: b0 - margin,
                degree: MAX_TOP_DEGREE,
            });
        }
    }
    if b < a + 8 {
        return None;
    }
    // Soft edges: a plateau unless the central 70 % is significantly
    // curved (least squares y = c0 + c1 u + c2 u², t of c2).
    let cells = (b - a + 1) as f64;
    let c = 0.5 * (a + b) as f64;
    let mut m = [[0.0f64; 3]; 3];
    let mut r = [0.0f64; 3];
    for (i, &y) in v.iter().enumerate().take(b + 1).skip(a) {
        let p = [1.0, i as f64 - c, (i as f64 - c).powi(2)];
        for u in 0..3 {
            r[u] += p[u] * y;
            for w in 0..3 {
                m[u][w] += p[u] * p[w];
            }
        }
    }
    let coef = solve(m.iter().map(|row| row.to_vec()).collect(), r.to_vec())?;
    let rss: f64 = v[a..=b]
        .iter()
        .enumerate()
        .map(|(j, y)| {
            let u = (a + j) as f64 - c;
            (y - coef[0] - coef[1] * u - coef[2] * u * u).powi(2)
        })
        .sum();
    let s2 = rss / (cells - 3.0);
    let d = solve(
        m.iter().map(|row| row.to_vec()).collect(),
        vec![0.0, 0.0, 1.0],
    )
    .map_or(f64::INFINITY, |x| x[2]);
    let t = coef[2].abs() / (s2 * d).sqrt();
    (t <= PLATEAU_T).then_some(TopModel::Plateau { first: a, last: b })
}

/// Cell position `i` (0…len−1) mapped onto [−1, 1].
fn scaled(i: f64, len: usize) -> f64 {
    if len < 2 {
        0.0
    } else {
        2.0 * i / (len - 1) as f64 - 1.0
    }
}

fn eval_polynomial(c: &[f64], s: f64) -> f64 {
    c.iter().rev().fold(0.0, |acc, a| acc * s + a)
}

/// Least-squares polynomial of `degree` through `y` at the scaled cell
/// positions (coefficients of s⁰, s¹, …).
fn fit_polynomial(y: &[f64], degree: usize) -> Option<Vec<f64>> {
    let len = y.len();
    let d = degree + 1;
    let mut a = vec![vec![0.0; d]; d];
    let mut r = vec![0.0; d];
    for (i, &yi) in y.iter().enumerate() {
        let s = scaled(i as f64, len);
        let mut p = vec![1.0; d];
        for j in 1..d {
            p[j] = p[j - 1] * s;
        }
        for u in 0..d {
            r[u] += p[u] * yi;
            for w in 0..d {
                a[u][w] += p[u] * p[w];
            }
        }
    }
    solve(a, r)
}

/// Half-widths of the window of [`separable_peak`], × FWHM per axis.
pub const PEAK_WINDOW: f64 = 0.35;

/// Peak fluence (mJ/cm²) of the points `(x, y)` with energies `e` (mJ),
/// from a rectangular window of half-widths `half` (mm) about `center` and
/// the marginal profiles on the cells of `profiles`.
///
/// The largest pixel of a Monte Carlo map is biased upwards by counting
/// noise (the maximum of many noisy values), and a local fit to the map is
/// either noisy (a quadratic's constant) or biased (a window mean, by the
/// curvature). This estimate uses every ray in the window and corrects the
/// window mean with the marginal profiles, which hold every ray:
///
/// ```text
/// F_peak = E_W / (Ex_W · Ey_W) · Px · Py
/// ```
///
/// with `E_W` the energy in the window, `Ex_W` (`Ey_W`) the energy whose x
/// (y) lies in the window's x (y) range, and `Px`, `Py` the peaks of the
/// marginal profiles (energy per length, [`profile_peak`]). For a separable beam
/// `F(x, y) = E·p(x)·q(y)` this is exact: `E_W = E·P_W·Q_W`, `Ex_W =
/// E·P_W`, `Ey_W = E·Q_W`, `Px = E·max p`, `Py = E·max q`, so
/// `F_peak = E·max p·max q`, whatever the profile and wherever the window.
/// No map pixels enter, so there is no pixel-averaging bias either.
///
/// For a beam that is not separable (rotated, or aberrated non-separably)
/// the window mean is still exact and only the correction from the window
/// mean to the peak assumes separability; the window (0.35 × FWHM) keeps
/// that correction small for flat tops. A hot spot is not the peak of a
/// separable model; `max_pixel_fluence` and the map show it.
pub fn separable_peak(
    x: &[f64],
    y: &[f64],
    e: &[f64],
    center: [f64; 2],
    half: [f64; 2],
    profiles: &Grid,
    models: Option<[TopModel; 2]>,
) -> (f64, Option<[TopModel; 2]>) {
    if !(center[0].is_finite() && center[1].is_finite() && half[0] > 0.0 && half[1] > 0.0) {
        return (f64::NAN, None);
    }
    let inside = |v: f64, k: usize| (v - center[k]).abs() <= half[k];
    let (mut ew, mut ex, mut ey) = (0.0, 0.0, 0.0);
    for ((&xi, &yi), &ei) in x.iter().zip(y).zip(e) {
        let (a, b) = (inside(xi, 0), inside(yi, 1));
        if a {
            ex += ei;
        }
        if b {
            ey += ei;
        }
        if a && b {
            ew += ei;
        }
    }
    let h = profiles.pitch();
    let pk = |p: &[f64], k: usize| {
        let lo = if k == 0 {
            profiles.x_range[0]
        } else {
            profiles.y_range[0]
        };
        profile_peak(
            &histogram(p, e, lo, h[k], profiles.n[k]),
            lo,
            h[k],
            models.map(|m| m[k]),
        )
    };
    if !(ex > 0.0 && ey > 0.0) {
        return (f64::NAN, None);
    }
    let ((px, mx), (py, my)) = (pk(x, 0), pk(y, 1));
    (ew / (ex * ey) * px * py * 100.0, Some([mx, my]))
}

/// Peak fluence (mJ/cm²) and its standard error: [`separable_peak`] of the
/// whole sample, from the window energies and marginal profiles of the
/// [`BATCHES`] batches of rays (ray index mod 8).
///
/// A sharp-edged top's peak is the maximum of a degree-[`MAX_TOP_DEGREE`]
/// polynomial over it. That maximum follows the noise upwards; the bias
/// falls as N^(−a) with the ray count, a = ½ where the maximum lies at an
/// end of the top or the top has no resolved structure (an F test,
/// [`top_has_structure`]), a = 1 at a smooth interior maximum. The batches
/// (N/8 rays) measure it against the whole sample, and it is removed:
/// `P − (P̄_batch − P)/(8^a − 1)`.
///
/// The σ is a bootstrap of the whole estimator over the batches
/// ([`PEAK_BOOTSTRAP`] resamples of the 8 batches with replacement, scaled
/// by √(8/7)), so the bias correction's own noise is in it.
pub fn peak_estimate(
    x: &[f64],
    y: &[f64],
    e: &[f64],
    index: &[u64],
    center: [f64; 2],
    half: [f64; 2],
    profiles: &Grid,
) -> (f64, f64) {
    let nan = (f64::NAN, f64::NAN);
    if !(center[0].is_finite() && center[1].is_finite() && half[0] > 0.0 && half[1] > 0.0) {
        return nan;
    }
    let h = profiles.pitch();
    let lo = [profiles.x_range[0], profiles.y_range[0]];
    // Window energies and marginal profiles of each batch (weights × 8).
    type Set = ([f64; 3], [Vec<f64>; 2]);
    let sets: Vec<Set> = (0..BATCHES)
        .into_par_iter()
        .map(|set| {
            let (mut px, mut py, mut pw) = (Vec::new(), Vec::new(), Vec::new());
            for k in 0..x.len() {
                if index[k] as usize % BATCHES == set {
                    px.push(x[k]);
                    py.push(y[k]);
                    pw.push(e[k] * BATCHES as f64);
                }
            }
            let inside = |v: f64, k: usize| (v - center[k]).abs() <= half[k];
            let (mut ew, mut ex, mut ey) = (0.0, 0.0, 0.0);
            for ((&xi, &yi), &wi) in px.iter().zip(&py).zip(&pw) {
                let (a, b) = (inside(xi, 0), inside(yi, 1));
                ex += if a { wi } else { 0.0 };
                ey += if b { wi } else { 0.0 };
                ew += if a && b { wi } else { 0.0 };
            }
            let hist = [0, 1].map(|k| {
                let p = if k == 0 { &px } else { &py };
                histogram(p, &pw, lo[k], h[k], profiles.n[k])
            });
            ([ew, ex, ey], hist)
        })
        .collect();
    let fluence = |s: &[f64; 3], px: f64, py: f64| {
        if s[1] > 0.0 && s[2] > 0.0 {
            s[0] / (s[1] * s[2]) * px * py * 100.0
        } else {
            f64::NAN
        }
    };
    // The estimator on the batches `pick` (repeats allowed): their mean is
    // the whole sample. Returns the peak and the relative excess of
    // unresolved structure.
    let estimate = |pick: &[usize]| -> f64 {
        let k_n = pick.len() as f64;
        let mut win = [0.0; 3];
        for &b in pick {
            for (w, v) in win.iter_mut().zip(sets[b].0) {
                *w += v / k_n;
            }
        }
        let mut px = [0.0; 2];
        for (k, out) in px.iter_mut().enumerate() {
            let mut full = vec![0.0; profiles.n[k]];
            for &b in pick {
                for (f, v) in full.iter_mut().zip(&sets[b].1[k]) {
                    *f += v / k_n;
                }
            }
            let peak = |v: &[f64], m: Option<TopModel>| profile_peak(v, lo[k], h[k], m);
            let (p_full, model) = peak(&full, None);
            *out = match model {
                TopModel::Polynomial { first, last, .. } => {
                    // The noise bias of the maximum falls as N^(−a): a = ½
                    // where the maximum lies at an end of the top (it
                    // follows the noise there), a = 1 at a smooth interior
                    // maximum (a second-order effect). The batches (N/8)
                    // against the whole sample measure it.
                    let top = &full[first..=last];
                    let a = if top_has_structure(top) && interior_maximum(top) {
                        1.0
                    } else {
                        0.5
                    };
                    let p_batch = pick
                        .iter()
                        .map(|&b| peak(&sets[b].1[k], Some(model)).0)
                        .sum::<f64>()
                        / k_n;
                    p_full - (p_batch - p_full) / (8f64.powf(a) - 1.0)
                }
                _ => p_full,
            };
        }
        fluence(&win, px[0], px[1])
    };
    let all: Vec<usize> = (0..BATCHES).collect();
    let peak = estimate(&all);
    // Bootstrap over the batches (deterministic resamples).
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % BATCHES as u64) as usize
    };
    let picks: Vec<Vec<usize>> = (0..PEAK_BOOTSTRAP)
        .map(|_| (0..BATCHES).map(|_| next()).collect())
        .collect();
    let boot: Vec<f64> = picks
        .par_iter()
        .map(|p| estimate(p))
        .filter(|v| v.is_finite())
        .collect();
    if boot.len() < 2 {
        return (peak, f64::NAN);
    }
    let m = boot.iter().sum::<f64>() / boot.len() as f64;
    let var = boot.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (boot.len() - 1) as f64;
    let sigma = (var * BATCHES as f64 / (BATCHES - 1) as f64).sqrt();
    (peak, sigma)
}

/// Whether the degree-[`MAX_TOP_DEGREE`] polynomial fits the top `v`
/// better than its mean: the F statistic of the extra terms against the
/// polynomial's residual variance above [`STRUCTURE_F`].
fn top_has_structure(v: &[f64]) -> bool {
    let n = v.len();
    let d = MAX_TOP_DEGREE;
    if n < d + 8 {
        return false;
    }
    let mean = v.iter().sum::<f64>() / n as f64;
    let rss0: f64 = v.iter().map(|y| (y - mean).powi(2)).sum();
    let Some(c) = fit_polynomial(v, d) else {
        return false;
    };
    let rss: f64 = v
        .iter()
        .enumerate()
        .map(|(i, y)| (y - eval_polynomial(&c, scaled(i as f64, n))).powi(2))
        .sum();
    ((rss0 - rss) / d as f64) / (rss / (n - d - 1) as f64) > STRUCTURE_F
}

/// The F statistic (4 extra terms, many cells) above which a top has
/// structure: its 25 % point, so weak structure counts.
pub const STRUCTURE_F: f64 = 1.35;

/// Whether the degree-[`MAX_TOP_DEGREE`] polynomial fitted to the top `v`
/// is highest inside it (more than 5 % of its length from either end).
fn interior_maximum(v: &[f64]) -> bool {
    let n = v.len();
    let Some(c) = fit_polynomial(v, MAX_TOP_DEGREE.min(n.saturating_sub(1))) else {
        return false;
    };
    let m = 4 * (n - 1);
    let best = (0..=m)
        .max_by(|&i, &j| {
            let f = |i: usize| eval_polynomial(&c, scaled(i as f64 / 4.0, n));
            f(i).total_cmp(&f(j))
        })
        .unwrap_or(0);
    let u = best as f64 / m.max(1) as f64;
    u > 0.05 && u < 0.95
}

/// Bootstrap resamples for the σ of [`peak_estimate`].
pub const PEAK_BOOTSTRAP: usize = 64;

/// Solve `a·x = b` (Gaussian elimination with partial pivoting).
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if !(a[p][c].abs() > 1e-300) {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let m = a[r][c] / a[c][c];
            let pivot = a[c].clone();
            for (x, q) in a[r].iter_mut().zip(pivot).skip(c) {
                *x -= m * q;
            }
            b[r] -= m * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|k| a[c][k] * x[k]).sum();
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
    let surface = s.surface.unwrap_or(sys.surfaces.len() - 1);
    let rays = trace_beam(tracer, &beam, surface, s.rays, s.seed, ctx)?;
    let distances: Vec<f64> = (0..s.steps)
        .map(|k| {
            if s.steps == 1 {
                s.start_mm
            } else {
                s.start_mm + (s.end_mm - s.start_mm) * k as f64 / (s.steps - 1) as f64
            }
        })
        .collect();
    let n = profile_cells(rays.counts.arrived);
    let points: Vec<MkResult<CausticPoint>> = distances
        .par_iter()
        .map(|&d| {
            ctx.check()?;
            let (px, py) = rays.on_plane(d);
            let [x, y, sigma_x, sigma_y] = plane_metrics(&px, &py, &rays.energy, &rays.index, n);
            Ok(CausticPoint {
                distance_mm: d,
                x,
                y,
                sigma_x,
                sigma_y,
            })
        })
        .collect();
    let points = points.into_iter().collect::<MkResult<Vec<_>>>()?;
    let mut warnings = Vec::new();
    if rays.counts.arrived == 0 {
        warnings.push("no ray reaches the surface".into());
    }
    if surface < sys.surfaces.len() - 1 {
        warnings.push(format!(
            "free propagation after surface {surface}: the surfaces after it are ignored"
        ));
    }
    let energy = rays.energy(&beam);
    ctx.report(1.0, "");
    Ok(BeamCaustic {
        run_info: beam_run_info(timer, tracer, "beam_caustic", s, Some(s.seed), warnings),
        surface,
        wavelength_um: sys.wavelengths_um[sys.primary_wavelength],
        rays: rays.counts,
        energy,
        points,
    })
}

/// [`run_info`] without the tracer's lens-array first-order note: the beam
/// analyses trace real rays through every lenslet, so the note ("first
/// order uses the axial lenslet") does not concern them.
fn beam_run_info(
    timer: RunTimer,
    tracer: &SequentialTracer,
    analysis: &str,
    settings: &impl Serialize,
    seed: Option<u64>,
    warnings: Vec<String>,
) -> RunInfo {
    let mut info = run_info(timer, tracer, analysis, settings, seed, warnings);
    info.warnings
        .retain(|w| !w.starts_with("lens arrays (surfaces "));
    info
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_and_its_inverse() {
        for (x, want) in [
            (0.0, 0.0),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (-2.0, -0.995_322_265_018_952_7),
        ] {
            assert!((erf(x) - want).abs() < 2e-7, "erf({x}) = {}", erf(x));
            assert!((erf_inv(want) - x).abs() < 1e-5);
        }
    }

    /// A step at ±5 mm blurred by a Gaussian of σ 4 µm, a million points on
    /// 35 µm profile cells: the edges are measured again on fine cells.
    #[test]
    fn sharp_edges_are_measured_on_fine_cells() {
        let s = 0.004;
        let n = 1_000_000;
        // Points uniform on [−5, 5] mm, each moved by a quasi-random
        // Gaussian offset (inverse normal of a golden-ratio sequence).
        let p: Vec<f64> = (0..n)
            .map(|i| {
                let u = (i as f64 + 0.5) / n as f64;
                let g = ((i as f64 * 0.618_033_988_749_895).fract() * 2.0 - 1.0) * 0.999_999;
                -5.0 + 10.0 * u + s * std::f64::consts::SQRT_2 * erf_inv(g)
            })
            .collect();
        let w = vec![1.0 / n as f64; n];
        let h = 0.035;
        let (m, _) = axis_metrics(&p, &w, -7.0, h, 400);
        // 10–90 % of a Gaussian-blurred step: 2·1.2816 σ.
        let want = 2.0 * 1.281_551_565_545 * s;
        for k in 0..2 {
            assert!((m.edge_10_90[k] - want).abs() < 0.1 * want, "{m:?}");
            assert!((m.edge_resolution[k] - h / 32.0).abs() < 1e-12);
        }
        assert!((m.fwhm - 10.0).abs() < 1e-3, "{}", m.fwhm);
    }
}
