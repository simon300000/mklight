import Foundation
import Testing

@testable import MKLightModel

/// The lens array's JSON form and the mirror of the engine's
/// `invalid_lens_array` rules (SURFACES §11).
@Suite struct LensArrayModelTests {
    @Test func jsonDefaultsMissingKeysAndWritesAll() throws {
        let shape = try MKLightJSON.decode(
            SurfaceShape.self, from: Data(#"{"type":"lens_array","pitch_x":2.2,"curvature_x":0.0179}"#.utf8))
        #expect(shape == .lensArray(pitchX: 2.2, pitchY: 0, curvatureX: 0.0179, curvatureY: 0))
        #expect(shape.kind == .lensArray && shape.typeName == "lens_array" && !shape.isLegacy)
        #expect(
            try JSONValue.from(shape)
                == JSONValue.parse(
                    Data(#"{"type":"lens_array","pitch_x":2.2,"pitch_y":0,"curvature_x":0.0179,"curvature_y":0}"#.utf8)))
        #expect(throws: (any Error).self) {
            try MKLightJSON.decode(SurfaceShape.self, from: Data(#"{"type":"lens_array","pitch_x":1,"conic_x":0}"#.utf8))
        }
        // Lenslet radii are shape parameters; there is no `curvature` path.
        #expect(shape.shapeParameters == [.curvatureX, .curvatureY] && !shape.hasCurvature)
        var edited = shape
        let setY = edited.setShapeParameter(.curvatureY, 0.01)
        #expect(setY && edited.shapeParameter(.curvatureY) == 0.01)
        let setCurvature = edited.setCurvature(0.5)
        #expect(!setCurvature)
    }

    private func issues(_ shape: SurfaceShape) -> [String] {
        var s = SampleSystems.singlet()
        s.surfaces[1].shape = shape
        return s.structuralIssues().map(\.message)
    }

    @Test func validationMirrorsTheEngine() {
        let p = "surfaces[1].shape"
        #expect(issues(.lensArray(pitchX: 2.2, pitchY: 0, curvatureX: 0.0179, curvatureY: 0)).isEmpty)
        #expect(issues(.lensArray(pitchX: 1, pitchY: 1, curvatureX: -0.5, curvatureY: -0.5)).isEmpty)
        #expect(
            issues(.lensArray(pitchX: -1, pitchY: 0, curvatureX: 0.02, curvatureY: 0)).first?.hasPrefix(
                "[invalid_lens_array] \(p).pitch_x: must be ≥ 0") == true)
        #expect(
            issues(.lensArray(pitchX: 0, pitchY: 0, curvatureX: 0, curvatureY: 0)) == [
                "[invalid_lens_array] \(p).pitch_x: a lens array needs a pitch in x or y"
            ])
        #expect(
            issues(.lensArray(pitchX: 2, pitchY: 0, curvatureX: 0.02, curvatureY: 0.01)) == [
                "[invalid_lens_array] \(p).pitch_y: an unsegmented axis (pitch 0) must be flat: set curvature_y to 0"
            ])
        #expect(
            issues(.lensArray(pitchX: 1, pitchY: 1, curvatureX: 0.1, curvatureY: -0.1)).first?.hasPrefix(
                "[invalid_lens_array] \(p).curvature_y: lenslets must be convex or concave") == true)
        // Real out to the cell corner: 1 − (c_x p_x/2)² − (c_y p_y/2)² > 0.
        let tooCurved = "[invalid_lens_array] \(p).curvature_x: the lenslets are too strongly curved"
        #expect(issues(.lensArray(pitchX: 2, pitchY: 2, curvatureX: 0.8, curvatureY: 0.8)).first?.hasPrefix(tooCurved) == true)
        #expect(
            issues(.lensArray(pitchX: 2, pitchY: 0, curvatureX: 1, curvatureY: 0)).first?.hasPrefix(tooCurved) == true,
            "a sag root of zero at the edge is refused")
        #expect(issues(.lensArray(pitchX: 2, pitchY: 0, curvatureX: 0.99, curvatureY: 0)).isEmpty)
        let nan = issues(.lensArray(pitchX: .nan, pitchY: 0, curvatureX: 0.02, curvatureY: 0))
        #expect(nan.count == 1 && nan.first?.hasSuffix("is not a finite number") == true, "\(nan)")
    }
}
