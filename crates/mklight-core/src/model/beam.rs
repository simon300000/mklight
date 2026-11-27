//! Laser beam source (`docs/LASER_BEAM.md`): a rectangular, partially
//! coherent beam with M² ≫ 1 (excimer and similar multimode lasers),
//! modelled geometrically.
//!
//! The beam is described per transverse axis by a near-field intensity
//! profile and an angular (far-field) profile, independent of each other
//! and of the other axis. A ray's start point is drawn from the near field
//! and its direction from the angular profile ([`LaserBeam::sample`]), so the
//! ray bundle's transverse distribution after free propagation over `z` is
//! the near field convolved with the angular profile scaled by `z`.
//!
//! The near field lies on the *starting plane* of the sequential trace:
//! the object surface for a finite object, the plane through the first
//! surface's vertex for an object at infinity. The beam travels along +z.
//! The beam uses the system's primary wavelength.

use serde::{Deserialize, Serialize};

use crate::rng::Philox;

/// The super-Gaussian order of the `flat_top` near-field profile.
pub const FLAT_TOP_ORDER: f64 = 20.0;

/// `2·√(2 ln 2)`: FWHM of a Gaussian over its standard deviation.
pub const FWHM_PER_SIGMA: f64 = 2.354_820_045_030_949_3;

/// Near-field intensity profile of one axis. Every profile is centred and
/// has the axis' `width_mm` as its full width at half maximum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NearFieldProfile {
    /// Super-Gaussian of order [`FLAT_TOP_ORDER`]: a flat plateau with soft
    /// edges, the usual excimer near field.
    #[default]
    FlatTop,
    /// `exp(−ln 2·|2x/W|^order)` with the axis' `order`.
    SuperGaussian,
    /// Gaussian (super-Gaussian of order 2).
    Gaussian,
    /// Hard-edged uniform rectangle of full width `W`.
    Uniform,
}

/// Angular (far-field) profile of one axis, with the axis'
/// `divergence_mrad` as its full width at half maximum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AngularProfile {
    #[default]
    Gaussian,
    /// Uniform over the full angle.
    Uniform,
}

/// One transverse axis of a [`LaserBeam`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BeamAxis {
    /// Near-field full width at half maximum (mm).
    pub width_mm: f64,
    #[serde(default)]
    pub profile: NearFieldProfile,
    /// Super-Gaussian order (`super_gaussian` profile only).
    #[serde(default = "default_order")]
    pub order: f64,
    /// Full-angle divergence at half maximum (mrad); 0 is collimated.
    pub divergence_mrad: f64,
    #[serde(default)]
    pub angular_profile: AngularProfile,
    /// Decentre of the near field (mm).
    #[serde(default)]
    pub offset_mm: f64,
    /// Pointing: the beam axis' angle to z in this axis' plane (mrad).
    #[serde(default)]
    pub tilt_mrad: f64,
}

fn default_order() -> f64 {
    6.0
}

fn default_energy() -> f64 {
    500.0
}

/// A laser beam source (module docs). Optional in [`OpticalSystem`]
/// (`laser_beam`); the beam analyses read it, every other analysis keeps
/// using the aperture and fields.
///
/// [`OpticalSystem`]: crate::model::OpticalSystem
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LaserBeam {
    pub x: BeamAxis,
    pub y: BeamAxis,
    /// Energy of one pulse leaving the laser (mJ).
    #[serde(default = "default_energy")]
    pub pulse_energy_mj: f64,
    /// Pulse repetition rate (Hz) for the average power; 0 = not given.
    #[serde(default)]
    pub repetition_rate_hz: f64,
}

impl Default for LaserBeam {
    /// A KrF excimer laser: 24 × 12 mm flat-top near field, 1 × 3 mrad
    /// Gaussian divergence, 500 mJ.
    fn default() -> Self {
        LaserBeam {
            x: BeamAxis::new(24.0, 1.0),
            y: BeamAxis::new(12.0, 3.0),
            pulse_energy_mj: 500.0,
            repetition_rate_hz: 0.0,
        }
    }
}

impl BeamAxis {
    /// A flat-top near field of FWHM `width_mm` with Gaussian divergence of
    /// full angle `divergence_mrad` (FWHM), centred and on axis.
    pub fn new(width_mm: f64, divergence_mrad: f64) -> Self {
        BeamAxis {
            width_mm,
            profile: NearFieldProfile::FlatTop,
            order: default_order(),
            divergence_mrad,
            angular_profile: AngularProfile::Gaussian,
            offset_mm: 0.0,
            tilt_mrad: 0.0,
        }
    }

    /// The super-Gaussian order of the near field; `None` for `uniform`.
    pub fn near_field_order(&self) -> Option<f64> {
        match self.profile {
            NearFieldProfile::FlatTop => Some(FLAT_TOP_ORDER),
            NearFieldProfile::SuperGaussian => Some(self.order),
            NearFieldProfile::Gaussian => Some(2.0),
            NearFieldProfile::Uniform => None,
        }
    }

    /// Normalised near-field intensity at `x` (mm, about the offset): 1 on
    /// the axis, ½ at `±width/2`.
    pub fn near_field(&self, x: f64) -> f64 {
        let u = (2.0 * x / self.width_mm).abs();
        match self.near_field_order() {
            Some(n) => (-std::f64::consts::LN_2 * u.powf(n)).exp(),
            None if u < 1.0 => 1.0,
            None if u == 1.0 => 0.5,
            None => 0.0,
        }
    }

    /// One position (mm) and one direction angle (rad) of this axis.
    pub fn sample(&self, rng: &mut Philox) -> (f64, f64) {
        let w = self.width_mm;
        let x = match self.near_field_order() {
            None => (rng.uniform() - 0.5) * w,
            // |x| = (W/2)·(t/ln 2)^(1/n) with t ~ Gamma(1/n) has density
            // ∝ exp(−ln 2·|2x/W|ⁿ).
            Some(n) => {
                let t = gamma(1.0 / n, rng);
                let r = 0.5 * w * (t / std::f64::consts::LN_2).powf(1.0 / n);
                if rng.uniform() < 0.5 { -r } else { r }
            }
        };
        let full = self.divergence_mrad * 1e-3;
        let a = match self.angular_profile {
            AngularProfile::Gaussian => normal(rng) * full / FWHM_PER_SIGMA,
            AngularProfile::Uniform => (rng.uniform() - 0.5) * full,
        };
        (x + self.offset_mm, a + self.tilt_mrad * 1e-3)
    }
}

impl LaserBeam {
    /// One ray: start point `[x, y]` (mm) on the starting plane and unit
    /// direction `[dx, dy, dz]`. The per-axis angles are the angles of the
    /// direction's projections on the xz and yz planes:
    /// `dx/dz = tan θx`, `dy/dz = tan θy`.
    pub fn sample(&self, rng: &mut Philox) -> ([f64; 2], [f64; 3]) {
        let (x, ax) = self.x.sample(rng);
        let (y, ay) = self.y.sample(rng);
        let (tx, ty) = (ax.tan(), ay.tan());
        let k = 1.0 / (1.0 + tx * tx + ty * ty).sqrt();
        ([x, y], [tx * k, ty * k, k])
    }

    /// The fluence of the unclipped near field at its centre (mJ/cm²): the
    /// pulse energy over the near field's effective area
    /// `∫∫ I / I(0)`.
    pub fn near_field_peak_fluence(&self) -> f64 {
        let area_mm2 = self.x.effective_width() * self.y.effective_width();
        self.pulse_energy_mj / area_mm2 * 100.0
    }

    /// Average power (W) for the pulse energy and repetition rate; `None`
    /// when no rate is given.
    pub fn average_power_w(&self) -> Option<f64> {
        (self.repetition_rate_hz > 0.0)
            .then_some(self.pulse_energy_mj * 1e-3 * self.repetition_rate_hz)
    }
}

impl BeamAxis {
    /// `∫ I(x)/I(0) dx` (mm): `W` for the uniform profile,
    /// `W·Γ(1 + 1/n)/(ln 2)^(1/n)` for a super-Gaussian of order n.
    pub fn effective_width(&self) -> f64 {
        match self.near_field_order() {
            None => self.width_mm,
            Some(n) => {
                self.width_mm * gamma_fn(1.0 + 1.0 / n) / std::f64::consts::LN_2.powf(1.0 / n)
            }
        }
    }
}

/// A standard normal deviate (Box–Muller, two uniforms).
pub fn normal(rng: &mut Philox) -> f64 {
    let u1 = rng.uniform();
    let u2 = rng.uniform();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// A Gamma(`alpha`, 1) deviate (Marsaglia & Tsang 2000; for `alpha < 1`
/// the boost `Gamma(α + 1)·U^(1/α)`).
pub fn gamma(alpha: f64, rng: &mut Philox) -> f64 {
    if alpha < 1.0 {
        let g = gamma(alpha + 1.0, rng);
        // ln for accuracy when U^(1/α) underflows the product's scale.
        return g * (rng.uniform().ln() / alpha).exp();
    }
    let d = alpha - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let (x, v) = loop {
            let x = normal(rng);
            let v = 1.0 + c * x;
            if v > 0.0 {
                break (x, v * v * v);
            }
        };
        let u = rng.uniform();
        if u < 1.0 - 0.0331 * x.powi(4) || u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

/// The gamma function Γ(x) for `x > 0` (Lanczos, g = 7, n = 9; relative
/// error below 1e-14).
pub fn gamma_fn(x: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return std::f64::consts::PI / ((std::f64::consts::PI * x).sin() * gamma_fn(1.0 - x));
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + G + 0.5;
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    (std::f64::consts::TAU).sqrt() * t.powf(x + 0.5) * (-t).exp() * a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gamma_function() {
        assert!((gamma_fn(1.0) - 1.0).abs() < 1e-13);
        assert!((gamma_fn(0.5) - std::f64::consts::PI.sqrt()).abs() < 1e-13);
        assert!((gamma_fn(5.0) - 24.0).abs() < 1e-11);
        assert!((gamma_fn(1.05) - 0.973_504_265_562_775_6).abs() < 1e-13);
    }

    /// Mean and variance of the samplers against their distributions.
    #[test]
    fn sampler_moments() {
        let n = 200_000;
        let mut rng = Philox::new(7, 0);
        let (mut m, mut m2) = (0.0, 0.0);
        for _ in 0..n {
            let g = gamma(0.05, &mut rng);
            m += g;
            m2 += g * g;
        }
        let (m, v) = (m / n as f64, m2 / n as f64 - (m / n as f64).powi(2));
        assert!((m - 0.05).abs() < 0.003, "{m}");
        assert!((v - 0.05).abs() < 0.006, "{v}");

        // Super-Gaussian variance: (W/2)²·Γ(3/n)/(Γ(1/n)·(ln 2)^(2/n)).
        for order in [2.0, 6.0, 20.0] {
            let mut a = BeamAxis::new(10.0, 0.0);
            a.profile = NearFieldProfile::SuperGaussian;
            a.order = order;
            let mut rng = Philox::new(3, 1);
            let mut s2 = 0.0;
            for _ in 0..n {
                let (x, t) = a.sample(&mut rng);
                assert_eq!(t, 0.0);
                s2 += x * x;
            }
            let want = 25.0 * gamma_fn(3.0 / order)
                / (gamma_fn(1.0 / order) * std::f64::consts::LN_2.powf(2.0 / order));
            let got = s2 / n as f64;
            assert!(
                (got / want - 1.0).abs() < 0.01,
                "order {order}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn json_defaults() {
        let b: LaserBeam = serde_json::from_str(
            r#"{"x": {"width_mm": 24, "divergence_mrad": 1}, "y": {"width_mm": 12, "divergence_mrad": 3}}"#,
        )
        .unwrap();
        assert_eq!(b, LaserBeam::default());
        assert!(serde_json::from_str::<LaserBeam>(r#"{"x": {}, "y": {}, "z": 1}"#).is_err());
        // Flat top 24 × 12 mm at 500 mJ: 500/2.88 = 173.6 mJ/cm² over the
        // effective area, which for order 20 is 0.991 509² of W_x·W_y.
        let f = b.near_field_peak_fluence();
        assert!(
            (f - 500.0 / 2.88 / 0.991_509f64.powi(2)).abs() < 1e-3,
            "{f}"
        );
    }
}
