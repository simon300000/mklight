//! Lens arrays (SURFACES §11): sag, normal and intersection against the
//! analytic cylinder and sphere of each lenslet, rays at and near the
//! lenslet boundaries, and full traces against a single decentred lenslet
//! traced by the existing biconic code.
use crate::common::*;
use mklight_core::surface_math::{evaluate, lens_array_cell};
use mklight_core::{
    ApertureSpec, FieldKind, FieldSet, MaterialRef, OpticalSystem, Placement, SurfaceShape, Vec3,
};
use mklight_trace::surface::{IntersectSettings, intersect};
use mklight_trace::{Ray, TraceOptions, TraceStatus, trace_ray};

fn array(pitch: [f64; 2], radius: [f64; 2]) -> SurfaceShape {
    let c = |r: f64| if r.is_infinite() { 0.0 } else { 1.0 / r };
    SurfaceShape::LensArray {
        pitch_x: pitch[0],
        pitch_y: pitch[1],
        curvature_x: c(radius[0]),
        curvature_y: c(radius[1]),
    }
}

/// Deterministic uniform numbers in [0, 1).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
}

/// The analytic lenslet surface of cell `(i, j)`: a cylinder of radius `r`
/// along y (`ry` infinite) or a sphere (`rx = ry`), centred on the cell's
/// axis at `z = r`, vertex sheet only. Returns the first crossing (smallest
/// t) over every cell that lies inside its own cell, and that cell.
fn analytic_hit(p: Vec3, d: Vec3, pitch: [f64; 2], r: [f64; 2]) -> Option<(f64, [i64; 2])> {
    let sphere = r[1].is_finite();
    let rad = r[0];
    let mut best: Option<(f64, [i64; 2])> = None;
    let ny = if pitch[1] > 0.0 { 40 } else { 0 };
    for i in -40i64..=40 {
        for j in -ny..=ny {
            let cx = i as f64 * pitch[0];
            let cy = j as f64 * pitch[1];
            let o = Vec3::new(p.x - cx, if sphere { p.y - cy } else { 0.0 }, p.z - rad);
            let dd = Vec3::new(d.x, if sphere { d.y } else { 0.0 }, d.z);
            let a = dd.dot(dd);
            let b = o.dot(dd);
            let cc = o.dot(o) - rad * rad;
            let disc = b * b - a * cc;
            if disc < 0.0 {
                continue;
            }
            for t in [(-b - disc.sqrt()) / a, (-b + disc.sqrt()) / a] {
                let z = p.z + t * d.z;
                // Vertex sheet: on the vertex's side of the centre.
                if (z - rad) * rad.signum() > 0.0 {
                    continue;
                }
                let (u, v) = (p.x + t * d.x - cx, p.y + t * d.y - cy);
                let tol = 1e-12;
                if u.abs() > 0.5 * pitch[0] + tol
                    || (pitch[1] > 0.0 && v.abs() > 0.5 * pitch[1] + tol)
                {
                    continue;
                }
                if best.is_none_or(|(tb, _)| t < tb) {
                    best = Some((t, [i, j]));
                }
            }
        }
    }
    best
}

fn analytic_normal(pt: Vec3, cell: [i64; 2], pitch: [f64; 2], r: [f64; 2]) -> Vec3 {
    let sphere = r[1].is_finite();
    let c = Vec3::new(
        cell[0] as f64 * pitch[0],
        if sphere {
            cell[1] as f64 * pitch[1]
        } else {
            pt.y
        },
        r[0],
    );
    // Towards +z on the vertex sheet.
    let n = (c - pt).normalized();
    if r[0] > 0.0 { n } else { -n }
}

#[test]
fn sag_and_normal_match_each_lenslet() {
    let mut rng = Lcg(7);
    for (pitch, r) in [
        ([2.0, 0.0], [3.0, f64::INFINITY]),
        ([1.5, 1.5], [2.0, 2.0]),
        ([1.5, 1.5], [-2.0, -2.0]),
    ] {
        let shape = array(pitch, r);
        shape.validate_shape_for_tests();
        for _ in 0..2000 {
            let (x, y) = (rng.range(-10.0, 10.0), rng.range(-10.0, 10.0));
            let i = (x / pitch[0]).round();
            let j = if pitch[1] > 0.0 {
                (y / pitch[1]).round()
            } else {
                0.0
            };
            let (u, v) = (x - i * pitch[0], y - j * pitch[1]);
            let rho2 = if r[1].is_finite() {
                u * u + v * v
            } else {
                u * u
            };
            let exact = r[0] - r[0].signum() * (r[0] * r[0] - rho2).sqrt();
            let e = evaluate(&shape, x, y).unwrap();
            assert!((e.sag - exact).abs() < 1e-13, "{x} {y}: {} {exact}", e.sag);
            let n = mklight_core::surface_math::normal(&shape, x, y).unwrap();
            let na = analytic_normal(Vec3::new(x, y, exact), [i as i64, j as i64], pitch, r);
            assert!((n - na).norm() < 1e-12, "{n:?} {na:?}");
        }
        // Cells are half-open, [(i − ½)p, (i + ½)p): a boundary point
        // belongs to the cell on its positive side; sag is continuous there.
        assert_eq!(lens_array_cell(2.0, 1.0), (1.0, -1.0));
        assert_eq!(lens_array_cell(2.0, -1.0), (0.0, -1.0));
        let b = 0.5 * pitch[0];
        let left = evaluate(&shape, b * (1.0 - 1e-15), 0.0).unwrap().sag;
        let right = evaluate(&shape, b * (1.0 + 1e-15), 0.0).unwrap().sag;
        assert!((left - right).abs() < 1e-14);
    }
}

trait ValidateForTests {
    fn validate_shape_for_tests(&self);
}
impl ValidateForTests for SurfaceShape {
    fn validate_shape_for_tests(&self) {
        let mut sys = OpticalSystem::new_empty();
        sys.surfaces[1].shape = self.clone();
        sys.validate().expect("valid lens array");
    }
}

/// Every ray hits where the analytic lenslets say: random rays, steep rays
/// that cross several cells inside the sag slab, rays aimed at boundaries
/// and corners, concave lenslets and rays travelling towards −z.
#[test]
fn intersection_matches_the_analytic_lenslets() {
    let settings = IntersectSettings::default();
    let mut rng = Lcg(11);
    let mut boundary_hits = 0;
    for (pitch, r) in [
        // A weak cylindrical array (a homogeniser's) and strong ones whose
        // corner sag lets steep rays cross several cells in the slab.
        ([2.0, 0.0], [50.0, f64::INFINITY]),
        ([2.0, 0.0], [1.2, f64::INFINITY]),
        ([1.0, 1.0], [0.8, 0.8]),
        ([1.0, 1.0], [-0.8, -0.8]),
    ] {
        let shape = array(pitch, r);
        for k in 0..4000 {
            let back = k % 4 == 3;
            let (pt, d) = match k % 3 {
                // Aimed at a boundary (or a corner) at a random sag height.
                0 => {
                    let i = (rng.range(-5.0, 5.0)).round();
                    let x = (i + 0.5) * pitch[0];
                    let y = if pitch[1] > 0.0 && k % 2 == 0 {
                        (rng.range(-5.0, 5.0).round() + 0.5) * pitch[1]
                    } else {
                        rng.range(-3.0, 3.0)
                    };
                    let d = Vec3::new(rng.range(-0.3, 0.3), rng.range(-0.3, 0.3), 1.0).normalized();
                    let z = evaluate(&shape, x, y).unwrap().sag;
                    (Vec3::new(x, y, z), d)
                }
                // Steep rays.
                1 => {
                    let d = Vec3::new(rng.range(-2.0, 2.0), rng.range(-2.0, 2.0), 1.0).normalized();
                    (
                        Vec3::new(rng.range(-4.0, 4.0), rng.range(-4.0, 4.0), 0.0),
                        d,
                    )
                }
                _ => {
                    let d = Vec3::new(rng.range(-0.2, 0.2), rng.range(-0.2, 0.2), 1.0).normalized();
                    (
                        Vec3::new(rng.range(-6.0, 6.0), rng.range(-6.0, 6.0), 0.0),
                        d,
                    )
                }
            };
            let d = if back { -d } else { d };
            // Start well before the surface along the ray.
            let p = pt - d * 7.0;
            let hit = intersect(&shape, p, d, &settings).unwrap_or_else(|e| {
                panic!("{pitch:?} {r:?}: {e:?} for p {p:?} d {d:?}");
            });
            let (t, cell) = analytic_hit(p, d, pitch, r).expect("analytic hit");
            let t_hit = hit.t_transfer + hit.t_surface;
            assert!(
                (t_hit - t).abs() < 1e-9,
                "{pitch:?} {r:?} k {k}: t {t_hit} vs {t} (cell {cell:?})"
            );
            let pa = p + d * t;
            assert!((hit.point - pa).norm() < 1e-9);
            // The normal of the lenslet hit (on a boundary either side's).
            let na = analytic_normal(pa, cell, pitch, r);
            let on_boundary = {
                let u = pa.x / pitch[0] + 0.5;
                (u - u.round()).abs() < 1e-9
            };
            if on_boundary {
                boundary_hits += 1;
            } else {
                assert!((hit.normal - na).norm() < 1e-9, "{:?} {na:?}", hit.normal);
            }
        }
    }
    assert!(boundary_hits > 100, "{boundary_hits}");
}

/// A whole trace through a lens-array plate equals the trace through a
/// single biconic lenslet decentred onto the cell the ray hits (the
/// existing general-sag code), for rays across many cells.
#[test]
fn trace_equals_the_decentred_lenslet() {
    let silica = MaterialRef::Model {
        nd: 1.5,
        vd: 60.0,
        dpgf: 0.0,
    };
    let (pitch, r) = ([1.8, 1.2], [6.0, 9.0]);
    let system = |front: SurfaceShape, decenter: [f64; 2]| {
        let mut s = OpticalSystem::new_empty();
        s.wavelengths = mono();
        s.aperture = ApertureSpec::ObjectSpaceNa { value: 0.01 };
        s.fields = FieldSet {
            kind: FieldKind::ObjectHeight,
            fields: vec![mklight_core::Field::new(0.0, 0.0)],
        };
        let mut f = surf(1, front, 3.0, silica.clone());
        if decenter != [0.0; 2] {
            f.placement = Some(Placement {
                decenter_x: decenter[0],
                decenter_y: decenter[1],
                restore_after: true,
                ..Default::default()
            });
        }
        s.surfaces = vec![
            surf(0, SurfaceShape::Plane, 10.0, MaterialRef::Air),
            f,
            surf(2, SurfaceShape::Plane, 20.0, MaterialRef::Air),
            surf(3, SurfaceShape::Plane, 0.0, MaterialRef::Air),
        ];
        s.stop = 2;
        resolve(s)
    };
    let la = system(array(pitch, r), [0.0; 2]);
    let lenslet = SurfaceShape::Biconic {
        curvature_x: 1.0 / r[0],
        curvature_y: 1.0 / r[1],
        conic_x: 0.0,
        conic_y: 0.0,
        x_asphere: vec![],
        y_asphere: vec![],
    };
    let opts = TraceOptions::default();
    let mut rng = Lcg(3);
    let mut compared = 0;
    for _ in 0..500 {
        let p = Vec3::new(rng.range(-8.0, 8.0), rng.range(-5.0, 5.0), 0.0);
        let d = Vec3::new(rng.range(-0.1, 0.1), rng.range(-0.1, 0.1), 1.0).normalized();
        let ray = Ray::new(p, d);
        let a = trace_ray(&la, &ray, 0, &opts, None);
        assert!(matches!(a.status, TraceStatus::Ok), "{:?}", a.status);
        // The cell the ray hits, from where it crosses z = 0 at surface 1.
        let at1 = p + d * ((10.0 - p.z) / d.z);
        let cell = [
            lens_array_cell(pitch[0], at1.x).0,
            lens_array_cell(pitch[1], at1.y).0,
        ];
        let single = system(lenslet.clone(), [cell[0] * pitch[0], cell[1] * pitch[1]]);
        let b = trace_ray(&single, &ray, 0, &opts, None);
        // Skip the rare ray whose lenslet hit leaves the cell (near a
        // boundary the plane crossing and the sag crossing can differ).
        let (u, v) = (at1.x - cell[0] * pitch[0], at1.y - cell[1] * pitch[1]);
        if u.abs() > 0.45 * pitch[0] || v.abs() > 0.45 * pitch[1] {
            continue;
        }
        assert!(matches!(b.status, TraceStatus::Ok));
        assert!(
            (a.ray.pos - b.ray.pos).norm() < 1e-10,
            "{:?} {:?}",
            a.ray.pos,
            b.ray.pos
        );
        assert!((a.ray.dir - b.ray.dir).norm() < 1e-12);
        compared += 1;
    }
    assert!(compared > 300, "{compared}");
}

#[test]
fn validation_rejects_bad_lens_arrays() {
    let codes = |shape: SurfaceShape| {
        let mut sys = OpticalSystem::new_empty();
        sys.surfaces[1].shape = shape;
        sys.validate()
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default()
    };
    for (bad, why) in [
        (array([0.0, 0.0], [f64::INFINITY; 2]), "needs a pitch"),
        (array([-1.0, 0.0], [5.0, f64::INFINITY]), "≥ 0"),
        (array([0.0, 1.0], [5.0, 5.0]), "unsegmented"),
        (array([1.0, 1.0], [5.0, -5.0]), "saddle"),
        // Corner of a 2 × 2 mm cell beyond a 1.2 mm sphere.
        (array([2.0, 2.0], [1.2, 1.2]), "too strongly curved"),
    ] {
        let msg = codes(bad);
        assert!(
            msg.contains("invalid_lens_array") && msg.contains(why),
            "{msg}"
        );
    }
    assert_eq!(codes(array([2.0, 0.0], [1.2, f64::INFINITY])), "");
    // JSON: few keys, defaults zero.
    let s: SurfaceShape =
        serde_json::from_str(r#"{"type":"lens_array","pitch_x":2,"curvature_x":0.01}"#).unwrap();
    assert_eq!(s, array([2.0, 0.0], [100.0, f64::INFINITY]));
    assert_eq!(s.type_name(), "lens_array");
    assert!(s.cpu_only());
}
