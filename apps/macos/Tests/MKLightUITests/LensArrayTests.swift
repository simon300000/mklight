import Foundation
import MKLightModel
import Testing

@testable import MKLightUI

/// The lens array's display sag, profile sampling, inspector form and lens
/// table (SURFACES §11).
@Suite struct LensArrayTests {
    /// Cylindrical lenslets in x: pitch 2 mm, R_x 10 mm.
    static let cylindrical = SurfaceShape.lensArray(pitchX: 2, pitchY: 0, curvatureX: 0.1, curvatureY: 0)

    private func sag(_ shape: SurfaceShape, _ x: Double, _ y: Double = 0) -> Double {
        ShapeSag.sag(shape, x: x, y: y) ?? .nan
    }

    private func sag(_ x: Double, _ y: Double = 0) -> Double { sag(Self.cylindrical, x, y) }

    @Test func cellsAreHalfOpen() {
        #expect(ShapeSag.lensArrayCell(pitch: 2, 1) == (1, -1), "a boundary belongs to the cell above it")
        #expect(ShapeSag.lensArrayCell(pitch: 2, -1) == (0, -1))
        #expect(ShapeSag.lensArrayCell(pitch: 2, 2.3).index == 1)
        #expect(abs(ShapeSag.lensArrayCell(pitch: 2, 2.3).offset - 0.3) < 1e-15)
        #expect(ShapeSag.lensArrayCell(pitch: 0, 7.5) == (0, 7.5), "an unsegmented axis is one cell")
    }

    /// `(c u²)/(1 + √(1 − c²u²))` about each lenslet's centre, by hand.
    @Test func sagMatchesHandValues() {
        #expect(sag(0) == 0 && sag(2) == 0 && sag(-4) == 0, "every lenslet vertex is at z = 0")
        #expect(abs(sag(0.5) - 0.012507822280910541) < 1e-15)
        #expect(abs(sag(2.3) - 0.004501012955881451) < 1e-15, "lenslet 1, u = 0.3")
        #expect(abs(sag(-2.3) - 0.004501012955881451) < 1e-15)
        // On a boundary: the upper cell's u = −p/2, the same height as the
        // lower cell's edge (the cusp between lenslets).
        #expect(abs(sag(1) - 0.05012562893380046) < 1e-15)
        #expect(abs(sag(-1) - 0.05012562893380046) < 1e-15)
        #expect(abs(sag(0.999_999) - sag(1.000_001)) < 1e-12, "continuous across the cusp")
        #expect(sag(0.999) > sag(0.9) && sag(1.1) < sag(1.0), "rising to the cusp, falling after it")
        #expect(sag(0.5, 7) == sag(0.5), "flat and unsegmented in y")
        // Spherical concave lenslets on a 1 mm square grid.
        let spherical = SurfaceShape.lensArray(pitchX: 1, pitchY: 1, curvatureX: -0.05, curvatureY: -0.05)
        #expect(abs(sag(spherical, 0.3, -0.4) - -0.0062509768677950425) < 1e-15)
        #expect(abs(sag(spherical, 3.3, 1.6) - -0.0062509768677950425) < 1e-15, "lenslet (3, 2)")
    }

    /// Every lenslet centre and boundary is a profile sample, so the drawn
    /// profile shows each vertex and cusp, as the engine's layout does.
    @Test func profileSamplesEveryLensletVertexAndCusp() throws {
        let ts = ShapeSag.profilePositions(Self.cylindrical, halfWidth: 5, axis: .x, samples: 10)
        for t in [-4.0, -3, -2, -1, 0, 1, 2, 3, 4] {
            #expect(ts.contains(t), "\(t)")
        }
        #expect(ts == ts.sorted() && Set(ts).count == ts.count && ts.first == -5 && ts.last == 5)
        #expect(ts.count == 41, "every quarter millimetre (8 per 2 mm lenslet) inside ±5, and ±5")
        // The unsegmented y section is the plain even sampling.
        #expect(ShapeSag.profilePositions(Self.cylindrical, halfWidth: 5, axis: .y, samples: 10).count == 11)
        let profile = try #require(SurfaceTypes.profile(Self.cylindrical, semiDiameter: 5, axis: .x, samples: 10))
        let peak = try #require(profile.first { $0.0 == 1 })
        #expect(abs(peak.1 - 0.05012562893380046) < 1e-15)
    }

    @Test func convertingGivesAValidCylindricalArray() {
        var s = SampleSystems.singlet()
        s.surfaces[1].shape = .conic(curvature: 1 / 50.0, conic: 0)
        s.setShapeKind(.lensArray, at: 1)
        #expect(s.surfaces[1].shape == .lensArray(pitchX: 1, pitchY: 0, curvatureX: 0.02, curvatureY: 0))
        #expect(s.structuralIssues().isEmpty, "\(s.structuralIssues())")
        // A plane, or a radius out of range, gives 10 mm lenslets.
        s.surfaces[2].shape = .plane
        s.setShapeKind(.lensArray, at: 2)
        #expect(s.surfaces[2].shape == .lensArray(pitchX: 1, pitchY: 0, curvatureX: 0.1, curvatureY: 0))
        s.surfaces[2].shape = .conic(curvature: 1 / 500.0, conic: 0)
        s.setShapeKind(.lensArray, at: 2)
        #expect(s.surfaces[2].shape.shapeParameter(.curvatureX) == 0.1)
        #expect(SurfaceTypes.descriptor(for: s.surfaces[1].shape).id == "lens_array")
    }

    @Test func aZeroPitchFlattensItsAxis() throws {
        let square = SurfaceShape.lensArray(pitchX: 1, pitchY: 1, curvatureX: 0.1, curvatureY: 0.1)
        let edited = try #require(SurfaceTypes.shape(square, setting: "pitch_y", to: .number(0)))
        #expect(edited == .lensArray(pitchX: 1, pitchY: 0, curvatureX: 0.1, curvatureY: 0))
        let pitch = try #require(SurfaceTypes.descriptor(for: square).sections.first?.params.first)
        #expect(pitch.key == "pitch_x" && !pitch.zeroDetail.isEmpty)
    }

    @Test func lensTableShowsBothLensletRadii() throws {
        var s = SampleSystems.singlet()
        s.surfaces[1].shape = Self.cylindrical
        let row = LensRow.rows(for: s)[1]
        #expect(row.cells[.radius] == "∞" && row.cells[.radiusX] == "10")
        #expect(row.hints[.radius] == "y" && row.hints[.radiusX] == "x" && row.cells[.conic] == nil)
        #expect(row.poweredAxis == .x && row.isFlatSection(.radius), "the flat y section dims like a cylinder's")
        #expect(row.typeTitle == "Lens Array")
        let id = s.surfaces[1].id
        #expect(LensColumn.radius.param(for: s.surfaces[1]) == .shapeParam(surface: id, parameter: .curvatureY))
        #expect(LensColumn.radiusX.param(for: s.surfaces[1]) == .shapeParam(surface: id, parameter: .curvatureX))
        try #require(row.edit(.radiusX, text: "20")).get().apply(to: &s)
        #expect(s.surfaces[1].shape == .lensArray(pitchX: 2, pitchY: 0, curvatureX: 0.05, curvatureY: 0))
        #expect(s.hasNonRotationalSurfaces)
    }
}
