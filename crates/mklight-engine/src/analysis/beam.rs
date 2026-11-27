//! Laser beam analyses (`mklight_analysis::beam`, docs/LASER_BEAM.md):
//! geometric Monte-Carlo rays of the system's `laser_beam` source.
//!
//! * `beam_profile`: fluence map and per-axis size metrics on a plane.
//! * `beam_caustic`: size metrics against distance after a surface.

use serde_json::{Value, json};
use std::sync::Arc;

use mklight_analysis::beam::{
    BeamCausticSettings, BeamProfileSettings, beam_caustic, beam_profile,
};
use mklight_core::JobContext;

use super::geometric::{crate_json, output, parse};
use super::schema::*;
use super::{Analysis, AnalysisInput, AnalysisOutput, AnalysisRegistry};
use crate::buffer::{Buffer, BufferData};
use crate::error::EngineResult;

pub fn register_all(r: &mut AnalysisRegistry) {
    r.register(Arc::new(BeamProfile));
    r.register(Arc::new(BeamCaustic));
}

fn axis_metrics(description: &str) -> Value {
    let mut v = obj(&[
        ("centroid", nf_u("mm", "")),
        ("fwhm", nf_u("mm", "Full width at half maximum.")),
        (
            "width_1e2",
            nf_u("mm", "Full width at 1/e² of the maximum."),
        ),
        (
            "width_90",
            nf_u("mm", "Width holding the central 90 % of the energy."),
        ),
        (
            "d4sigma",
            nf_u("mm", "Four standard deviations (second-moment width)."),
        ),
        (
            "edge_10_90",
            tuple(nf(), 2, "10–90 % edge widths [low side, high side], mm."),
        ),
        (
            "edge_resolution",
            tuple(
                nf(),
                2,
                "Cell each edge was measured on [low side, high side], mm: the profile cell, or 1/32 of it for an edge narrower than 3 cells. An edge below twice its cell is resolution-limited.",
            ),
        ),
    ]);
    v["description"] = json!(description);
    v
}

fn ray_counts() -> Value {
    obj(&[
        ("launched", int("")),
        ("arrived", int("Rays reaching the plane.")),
        ("clipped", int("Rays stopped by an aperture.")),
        (
            "lost",
            int("Rays missing a surface, totally reflected or failing."),
        ),
    ])
}

fn energy() -> Value {
    obj(&[
        ("pulse_mj", num("mJ", "")),
        ("transmitted_mj", num("mJ", "")),
        ("transmitted_fraction", num("", "")),
        (
            "average_power_w",
            nf_u(
                "W",
                "Transmitted energy × repetition rate; null without a rate.",
            ),
        ),
    ])
}

fn seed_of(settings: &Value) -> Option<u64> {
    settings["seed"].as_u64()
}

// ---------------------------------------------------------------------------
// beam_profile

pub struct BeamProfile;

impl Analysis for BeamProfile {
    fn memoizable(&self) -> bool {
        true
    }
    fn name(&self) -> &str {
        "beam_profile"
    }
    fn title(&self) -> &str {
        "Beam profile"
    }
    fn category(&self) -> &str {
        "beam"
    }
    fn description(&self) -> &str {
        "Fluence map (mJ/cm²) of the laser beam source on a plane, traced as geometric \
         Monte-Carlo rays through the system, with X and Y profiles and their widths \
         (FWHM, 1/e², 90 % energy, D4σ, 10–90 % edges), plateau uniformity and the \
         transmitted energy."
    }
    fn settings_schema(&self) -> Value {
        settings_from_default::<BeamProfileSettings>(json!({
            "surface": {"type": ["integer", "null"], "minimum": 0, "description": "Surface of the plane; null = the image, 0 = the near field."},
            "distance_mm": {"unit": "mm", "description": "Free propagation after the surface along the beam."},
            "rays": {"minimum": 1000, "maximum": 100_000_000, "x-preview": 100_000, "x-advanced": true, "description": "Rays launched."},
            "bins": {"minimum": 4, "maximum": 1024, "x-advanced": true, "description": "Map pixels across the longer side."},
            "half_size_mm": {"type": ["array", "null"], "items": {"type": "number"}, "unit": "mm", "x-advanced": true, "description": "Map half-size [x, y] about the centroid; null fits the beam."},
            "seed": {"minimum": 0, "x-advanced": true, "description": "Random seed."}
        }))
    }
    fn seed(&self, settings: &Value) -> Option<u64> {
        seed_of(settings)
    }
    fn result_schema(&self) -> Value {
        let grid = |d: &str| {
            let mut v = obj(&[
                ("n", tuple(int(""), 2, "[nx, ny]")),
                ("x_range", tuple(num("mm", ""), 2, "")),
                ("y_range", tuple(num("mm", ""), 2, "")),
            ]);
            v["description"] = json!(d);
            v
        };
        result(
            &[
                (
                    "plane",
                    obj(&[
                        ("surface", int("")),
                        ("distance_mm", num("mm", "")),
                        ("wavelength_um", num("µm", "")),
                    ]),
                ),
                ("rays", ray_counts()),
                ("energy", energy()),
                ("x", axis_metrics("Metrics along x.")),
                ("y", axis_metrics("Metrics along y.")),
                ("sigma_x", axis_metrics("Monte Carlo standard errors of x.")),
                ("sigma_y", axis_metrics("Monte Carlo standard errors of y.")),
                (
                    "peak_fluence",
                    nf_u(
                        "mJ/cm²",
                        "Peak fluence from the rays: the energy in a window of ±0.35 FWHM about the beam centre, scaled by the marginal profiles' peak-to-window ratios (exact for separable beams, free of pixel noise bias).",
                    ),
                ),
                (
                    "peak_fluence_sigma",
                    nf_u("mJ/cm²", "Monte Carlo standard error of peak_fluence."),
                ),
                (
                    "max_pixel_fluence",
                    nf_u(
                        "mJ/cm²",
                        "Largest map pixel; biased up by sampling noise (several per cent at the defaults).",
                    ),
                ),
                (
                    "plateau_fluence",
                    nf_u(
                        "mJ/cm²",
                        "Mean over the uniformity region (pixels weighted by overlap); meant for flat tops.",
                    ),
                ),
                (
                    "uniformity",
                    obj(&[
                        ("peak_to_valley", nf_u("", "(max − min) / mean.")),
                        ("rms", nf_u("", "Standard deviation / mean.")),
                        (
                            "noise_rms",
                            nf_u("", "RMS expected from sampling noise alone."),
                        ),
                        ("pixels", int("")),
                    ]),
                ),
                ("map", grid("The fluence map's pixels and extent.")),
                ("profiles", grid("The marginal profiles' cells and extent.")),
            ],
            vec![
                buffer(
                    "fluence",
                    "f64",
                    &["ny", "nx"],
                    "mJ/cm²",
                    "Fluence map; row 0 at the low y, x fastest.",
                ),
                buffer(
                    "section_x",
                    "f64",
                    &["nx"],
                    "mJ/cm²",
                    "Map row through the centroid.",
                ),
                buffer(
                    "section_y",
                    "f64",
                    &["ny"],
                    "mJ/cm²",
                    "Map column through the centroid.",
                ),
                buffer(
                    "profile_x",
                    "f64",
                    &["profile_nx"],
                    "mJ/mm",
                    "Marginal energy per unit length along x.",
                ),
                buffer(
                    "profile_y",
                    "f64",
                    &["profile_ny"],
                    "mJ/mm",
                    "Marginal energy per unit length along y.",
                ),
            ],
        )
    }
    fn run(
        &self,
        input: &AnalysisInput<'_>,
        settings: &Value,
        ctx: &JobContext,
    ) -> EngineResult<AnalysisOutput> {
        let tracer = input.tracer(ctx)?;
        let s: BeamProfileSettings = parse(settings)?;
        let r = beam_profile(&tracer, &s, ctx)?;
        let (v, w) = crate_json(&r)?;
        let [nx, ny] = r.map.n;
        let buffers = vec![
            Buffer::new("fluence", vec![ny, nx], BufferData::F64(r.fluence)),
            Buffer::f64_1d("section_x", r.section_x),
            Buffer::f64_1d("section_y", r.section_y),
            Buffer::f64_1d("profile_x", r.profile_x),
            Buffer::f64_1d("profile_y", r.profile_y),
        ];
        Ok(output(v, buffers, w))
    }
}

// ---------------------------------------------------------------------------
// beam_caustic

pub struct BeamCaustic;

impl Analysis for BeamCaustic {
    fn memoizable(&self) -> bool {
        true
    }
    fn name(&self) -> &str {
        "beam_caustic"
    }
    fn title(&self) -> &str {
        "Beam caustic"
    }
    fn category(&self) -> &str {
        "beam"
    }
    fn description(&self) -> &str {
        "Beam size along x and y (FWHM, 1/e², 90 % energy, D4σ) and centroid against \
         distance after a surface, for the laser beam source traced as geometric \
         Monte-Carlo rays and propagated freely in the medium after that surface."
    }
    fn settings_schema(&self) -> Value {
        settings_from_default::<BeamCausticSettings>(json!({
            "surface": {"type": ["integer", "null"], "minimum": 0, "description": "Surface after which the beam propagates freely; null = the image, 0 = the near field."},
            "start_mm": {"unit": "mm", "description": "First distance after the surface."},
            "end_mm": {"unit": "mm", "description": "Last distance after the surface."},
            "steps": {"minimum": 1, "maximum": 1001, "x-advanced": true, "description": "Planes from start to end."},
            "rays": {"minimum": 1000, "maximum": 100_000_000, "x-preview": 50_000, "x-advanced": true, "description": "Rays launched."},
            "seed": {"minimum": 0, "x-advanced": true, "description": "Random seed."}
        }))
    }
    fn seed(&self, settings: &Value) -> Option<u64> {
        seed_of(settings)
    }
    fn result_schema(&self) -> Value {
        let point = obj(&[
            ("distance_mm", num("mm", "Distance after the surface.")),
            ("x", axis_metrics("Metrics along x.")),
            ("y", axis_metrics("Metrics along y.")),
            ("sigma_x", axis_metrics("Monte Carlo standard errors of x.")),
            ("sigma_y", axis_metrics("Monte Carlo standard errors of y.")),
        ]);
        result(
            &[
                ("surface", int("")),
                ("wavelength_um", num("µm", "")),
                ("rays", ray_counts()),
                ("energy", energy()),
                ("points", arr(point, "One entry per plane, by distance.")),
            ],
            vec![],
        )
    }
    fn run(
        &self,
        input: &AnalysisInput<'_>,
        settings: &Value,
        ctx: &JobContext,
    ) -> EngineResult<AnalysisOutput> {
        let tracer = input.tracer(ctx)?;
        let s: BeamCausticSettings = parse(settings)?;
        let r = beam_caustic(&tracer, &s, ctx)?;
        let (v, w) = crate_json(&r)?;
        Ok(output(v, vec![], w))
    }
}
