import Foundation
import Testing

@testable import MKLightModel

@Suite struct LaserBeamTests {
    @Test func kitchenSinkBeamCoversTheVariants() throws {
        let s = try MKLightJSON.decode(OpticalSystem.self, from: Fixtures.data("kitchen_sink"))
        let b = try #require(s.laserBeam)
        #expect(
            b.x == BeamAxis(widthMM: 20, profile: .superGaussian, order: 4, divergenceMrad: 0.5, angularProfile: .uniform, offsetMM: 0.5, tiltMrad: -0.25))
        #expect(b.y == BeamAxis(widthMM: 10, divergenceMrad: 2))
        #expect(b.pulseEnergyMJ == 250 && b.repetitionRateHz == 100)
    }

    /// A system without a beam has no `laser_beam` key, so it encodes and
    /// hashes exactly as before the key existed; one with a beam writes
    /// every field, as the engine does.
    @Test func absentBeamStaysAbsent() throws {
        let plain = try MKLightJSON.decode(OpticalSystem.self, from: Fixtures.data("cooke_triplet"))
        #expect(plain.laserBeam == nil)
        let text = String(decoding: try MKLightJSON.encode(plain), as: UTF8.self)
        #expect(!text.contains("laser_beam"))
        var beam = plain
        beam.laserBeam = .default
        let beamText = String(decoding: try MKLightJSON.encode(beam), as: UTF8.self)
        for key in ["angular_profile", "divergence_mrad", "offset_mm", "order", "profile", "tilt_mrad", "width_mm", "pulse_energy_mj", "repetition_rate_hz"] {
            #expect(beamText.contains("\"\(key)\":"), "\(key)")
        }
        #expect(try MKLightJSON.decode(OpticalSystem.self, from: MKLightJSON.encode(beam)) == beam)
    }

    @Test func defaultedBeamFieldsMayBeMissing() throws {
        let b = try MKLightJSON.decode(
            LaserBeam.self, from: Data(#"{"x":{"width_mm":24,"divergence_mrad":1},"y":{"width_mm":12,"divergence_mrad":3}}"#.utf8))
        #expect(b == .default)
        #expect(b.x.order == 6 && b.x.profile == .flatTop && b.x.angularProfile == .gaussian)
        // An explicit null is no beam, as serde's `Option`.
        guard case .object(var s) = try JSONValue.parse(Fixtures.data("cooke_triplet")) else { Issue.record("not an object"); return }
        s["laser_beam"] = .null
        #expect(try MKLightJSON.decode(OpticalSystem.self, from: MKLightJSON.encode(JSONValue.object(s))).laserBeam == nil)
    }

    @Test func unknownBeamKeysAndProfilesAreRejected() {
        #expect(throws: (any Error).self) {
            try MKLightJSON.decode(
                LaserBeam.self, from: Data(#"{"x":{"width_mm":1,"divergence_mrad":1},"y":{"width_mm":1,"divergence_mrad":1},"m2":5}"#.utf8))
        }
        #expect(throws: (any Error).self) {
            try MKLightJSON.decode(BeamAxis.self, from: Data(#"{"width_mm":1,"divergence_mrad":1,"profile":"top_hat"}"#.utf8))
        }
        #expect(throws: (any Error).self) {
            try MKLightJSON.decode(BeamAxis.self, from: Data(#"{"width_mm":1}"#.utf8))
        }
    }

    /// The engine's verdicts on beams are in `validation_cases.json`; these
    /// check the messages and the non-finite path.
    @Test func beamRulesMatchTheEngine() {
        func issues(_ edit: (inout LaserBeam) -> Void) -> [String] {
            var s = SampleSystems.cookeTriplet()
            var b = LaserBeam.default
            edit(&b)
            s.laserBeam = b
            return s.structuralIssues().map(\.message)
        }
        #expect(issues { _ in }.isEmpty)
        #expect(issues { $0.x.widthMM = 0 } == ["[invalid_beam_width] laser_beam.x.width_mm: must be > 0 (got 0.0)"])
        #expect(issues { $0.y.tiltMrad = -999.5 }.first?.hasPrefix("[beam_angle_out_of_range] laser_beam.y.tilt_mrad") == true)
        #expect(issues { $0.repetitionRateHz = -1 }.first?.hasPrefix("[invalid_repetition_rate]") == true)
        #expect(issues { $0.x.offsetMM = .nan }.first?.contains("laser_beam.x.offset_mm") == true)
    }
}
