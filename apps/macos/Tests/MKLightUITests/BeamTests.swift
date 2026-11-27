import Foundation
import Testing

@testable import MKLightEngine
@testable import MKLightModel
@testable import MKLightUI

/// The laser beam analyses: advanced settings, the surface menu, the
/// result readers and the number formats.
@Suite struct BeamTests {
    static func metrics(_ fwhm: Double, edge: [Double] = [0.9, 0.92]) -> JSONValue {
        .object([
            "centroid": .number(0.01), "fwhm": .number(fwhm), "width_1e2": .number(fwhm * 1.05), "width_90": .number(fwhm * 0.9),
            "d4sigma": .number(fwhm * 1.15), "edge_10_90": .array(edge.map(JSONValue.number)),
        ])
    }

    static func profile(peak: JSONValue = .number(854.7), extra: [String: JSONValue] = [:]) -> AnalysisOutput {
        var j: [String: JSONValue] = [
            "plane": .object(["surface": .integer(6), "distance_mm": .number(0), "wavelength_um": .number(0.248)]),
            "x": metrics(12.0099), "y": metrics(5.9962, edge: [0.46, 0.45]),
            "sigma_x": metrics(0.0099, edge: [0.025, 0.027]), "sigma_y": metrics(0.0041, edge: [0.017, 0.013]),
            "peak_fluence": peak, "plateau_fluence": .number(705.3),
            "uniformity": .object(["rms": .number(0.047), "peak_to_valley": .number(0.367), "noise_rms": .number(0.045), "pixels": .integer(80)]),
            "energy": .object(["pulse_mj": .number(500), "transmitted_mj": .number(497.6), "transmitted_fraction": .number(0.9952), "average_power_w": .null]),
            "rays": .object(["launched": .integer(1000), "arrived": .integer(995), "clipped": .integer(5), "lost": .integer(0)]),
            "map": .object(["n": .array([.integer(4), .integer(2)]), "x_range": .array([.number(-8), .number(8)]), "y_range": .array([.number(-4), .number(4)])]),
        ]
        for (k, v) in extra { j[k] = v }
        return MapReaderTests.output(
            "beam_profile", json: .object(j),
            buffers: [
                ResultBuffer(name: "fluence", doubles: [0, 700, 710, 0, 0, 690, 705, 0], shape: [2, 4]),
                ResultBuffer(name: "section_x", doubles: [0, 700, 710, 0], shape: [4]),
                ResultBuffer(name: "section_y", doubles: [700, 705], shape: [2]),
            ])
    }

    @Test func advancedSettingsComeFromTheSchema() {
        let seed = SettingsField(name: "seed", schema: .object(["type": .string("integer"), "x-advanced": .bool(true)]), required: false)
        let rays = SettingsField(name: "rays", schema: .object(["type": .string("integer")]), required: false)
        let distance = SettingsField(name: "distance_mm", schema: .object(["type": .string("number")]), required: false)
        #expect(seed.advanced && !rays.advanced)
        #expect(AnalysisCatalog.isAdvanced(seed, analysis: "spot_diagram"))
        #expect(!AnalysisCatalog.isAdvanced(rays, analysis: "spot_diagram"))
        #expect(!AnalysisCatalog.isAdvanced(rays, analysis: "beam_profile"), "only the schema decides")
        #expect(!AnalysisCatalog.isAdvanced(distance, analysis: "beam_profile"))
        #expect(AnalysisCatalog.categoryTitles["beam"] != nil)
        #expect(AnalysisCatalog.usesLaserBeam("beam_caustic") && !AnalysisCatalog.usesLaserBeam("psf"))
    }

    @MainActor @Test func beamSurfaceMenuOffersTheNearField() throws {
        let relay = try #require(SampleSystems.bundled("excimer_relay"))
        let profile = SettingsBar.beamSurfaceOptions(relay, imageIsNull: true)
        #expect(profile.first?.0 == 0 && profile.map(\.0) == Array(0...5), "the image is the null entry")
        let caustic = SettingsBar.beamSurfaceOptions(relay, imageIsNull: false)
        #expect(caustic.map(\.0) == Array(0...6))
    }

    @Test func profileReaderAndMetricsTable() throws {
        let d = try #require(BeamProfileData(output: Self.profile()))
        #expect(d.map?.nx == 4 && d.map?.ny == 2 && d.map?.xRange == -8...8)
        #expect(d.sectionX.map(\.0) == [-6, -2, 2, 6] && d.sectionY.map(\.0) == [-2, 2])
        let rows = d.rows
        #expect(rows.map(\.metric) == BeamAxisMetrics.Width.allCases)
        #expect(rows[0].x == "12.010" && rows[0].sigmaX == "± 0.010")
        #expect(rows[0].y == "5.996" && rows[0].sigmaY == "± 0.004")
        // The edge is the mean of its two sides, with the error of the mean.
        #expect(rows.last?.x == "0.91" && rows.last?.sigmaX == "± 0.02")
        #expect(d.peakFluence == Estimate(value: 854.7) && d.plateauFluence?.value == 705.3)
        let summary = Dictionary(uniqueKeysWithValues: d.summary)
        #expect(summary["Plateau fluence"] == "705.3 mJ/cm²")
        #expect(summary["Transmitted energy"] == "497.6 mJ (99.5 %)")
        #expect(summary["Average power"] == nil)
        #expect(d.uniformityIsNoise)
    }

    /// An edge narrower than twice the cell it was measured on reads as at
    /// most that; a wider one as its value.
    @Test func resolutionLimitedEdge() throws {
        func with(_ edge: [Double]) -> JSONValue {
            guard case .object(var o) = Self.metrics(10, edge: edge) else { return .null }
            o["edge_resolution"] = .array([.number(0.0011), .number(0.0011)])
            return .object(o)
        }
        let (x, y) = (with([0.0012, 0.0014]), with([0.0062, 0.0060]))
        let d = try #require(BeamProfileData(output: Self.profile(extra: ["x": x, "y": y])))
        let edge = try #require(d.rows.last)
        #expect(edge.x.hasPrefix("≤ ") && edge.sigmaX == nil)
        #expect(!edge.y.hasPrefix("≤"))
    }

    /// The peak fluence may come as an estimate with its error, and the
    /// largest pixel beside it.
    @Test func peakFluenceReadsEitherForm() throws {
        let object = try #require(
            BeamProfileData(
                output: Self.profile(
                    peak: .object(["value": .number(712.4), "sigma": .number(1.3)]), extra: ["max_pixel_fluence": .number(860)])))
        #expect(object.peakFluence == Estimate(value: 712.4, sigma: 1.3) && object.maxPixelFluence == 860)
        let sibling = try #require(BeamProfileData(output: Self.profile(peak: .number(712.4), extra: ["peak_fluence_sigma": .number(1.3)])))
        #expect(Dictionary(uniqueKeysWithValues: sibling.summary)["Peak fluence"] == "712 ± 1 mJ/cm²")
        #expect(sibling.peakFluence == Estimate(value: 712.4, sigma: 1.3))
        #expect(BeamProfileData(output: Self.profile(extra: ["x": .string("?")])) == nil)
    }

    @Test func formats() {
        #expect(BeamFormat.number(12.0099, sigma: 0.0099) == "12.010")
        #expect(BeamFormat.number(24.02, sigma: 0.12) == "24.0")
        #expect(BeamFormat.number(705.3) == "705.3" && BeamFormat.number(5.9962) == "5.996")
        #expect(BeamFormat.fluence(14_830, sigma: 120) == "14.8 J/cm²")
        #expect(BeamFormat.fluence(705.3) == "705.3 mJ/cm²")
        #expect(BeamFormat.fluenceEstimate(Estimate(value: 712.43, sigma: 1.3)) == "712 ± 1 mJ/cm²")
        #expect(BeamFormat.fluenceEstimate(Estimate(value: 705.31, sigma: 0.42)) == "705.3 ± 0.4 mJ/cm²")
        #expect(BeamFormat.fluenceEstimate(Estimate(value: 14_830, sigma: 120)) == "14.8 ± 0.1 J/cm²")
        #expect(BeamFormat.distance(30_000) == "30 m" && BeamFormat.distance(500) == "500 mm")
        #expect(BeamFormat.sigma(.nan, of: 1) == nil)
    }

    @Test func causticReaderUsesMetresForLongPaths() throws {
        let points: [JSONValue] = [0, 25_000, 50_000].enumerated().map { k, d in
            .object(["distance_mm": .number(Double(d)), "x": Self.metrics([30, 20, 40][k]), "y": Self.metrics([12, 50, 90][k])])
        }
        let out = MapReaderTests.output("beam_caustic", json: .object(["surface": .integer(0), "points": .array(points)]), buffers: [])
        let c = try #require(BeamCausticData(output: out))
        #expect(c.usesMetres)
        #expect(c.curves(.fwhm).x.map(\.0) == [0, 25, 50] && c.curves(.fwhm).y.map(\.1) == [12, 50, 90])
        #expect(c.waist(.fwhm, axis: .x)?.distanceMM == 25_000)
        #expect(c.largestSigma(.fwhm) == nil)
        let withSigma: [JSONValue] = [0, 1000].map { d in
            .object(["distance_mm": .number(Double(d)), "x": Self.metrics(10), "y": Self.metrics(5), "sigma_x": Self.metrics(0.02), "sigma_y": Self.metrics(0.05)])
        }
        let cs = try #require(BeamCausticData(output: MapReaderTests.output("beam_caustic", json: .object(["points": .array(withSigma)]), buffers: [])))
        #expect(cs.largestSigma(.fwhm) == 0.05)
        #expect(c.waist(.fwhm, axis: .y) == nil, "a waist at an end of the range is not one")
        // A shallow dip (sampling noise) is not a waist either.
        let flat: [JSONValue] = [0, 8_000, 50_000].enumerated().map { k, d in
            .object(["distance_mm": .number(Double(d)), "x": Self.metrics([24, 23.8, 50][k]), "y": Self.metrics(12)])
        }
        let noisy = try #require(BeamCausticData(output: MapReaderTests.output("beam_caustic", json: .object(["points": .array(flat)]), buffers: [])))
        #expect(noisy.waist(.fwhm, axis: .x) == nil)
    }

    /// Adding, changing and removing the beam are ordinary undoable edits;
    /// undoing the addition leaves no `laser_beam` key behind.
    @MainActor @Test func beamEditsUndo() throws {
        let doc = DesignDocument(system: SampleSystems.cookeTriplet())
        let undo = UndoManager()
        undo.groupsByEvent = false
        let plain = doc.system
        undo.beginUndoGrouping()
        doc.edit("Add Laser Beam Source", undoManager: undo) { $0.laserBeam = .default }
        undo.endUndoGrouping()
        undo.beginUndoGrouping()
        doc.edit("Change Beam Width", undoManager: undo) { $0.laserBeam?[.x].widthMM = 20 }
        undo.endUndoGrouping()
        #expect(doc.system.laserBeam?.x.widthMM == 20)
        undo.undo()
        #expect(doc.system.laserBeam == .default)
        undo.undo()
        #expect(doc.system == plain)
        #expect(!String(decoding: try MKLightJSON.encode(doc.system), as: UTF8.self).contains("laser_beam"))
        undo.redo()
        #expect(doc.system.laserBeam == .default)
    }
}
