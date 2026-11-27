import Foundation
import MKLightEngine
import MKLightModel

// Readers of the laser beam analyses (`beam_profile`, `beam_caustic`;
// docs/LASER_BEAM.md, docs/RESULTS.md). Tolerant like every reader: a key
// that is missing or of another type reads as nil and its row is left out.

/// The size metrics of the beam along one axis (mm).
public struct BeamAxisMetrics: Sendable, Equatable {
    public var centroid: Double?
    public var fwhm: Double?
    public var width1e2: Double?
    public var width90: Double?
    public var d4sigma: Double?
    /// 10–90 % edge widths, low side and high side.
    public var edge: [Double]?
    /// The cell each edge was measured on (mm): an edge narrower than
    /// twice its cell is resolution-limited.
    public var edgeResolution: [Double]?

    public init?(_ j: JSONValue?) {
        guard let j, j.object != nil else { return nil }
        centroid = j["centroid"]?.nf
        fwhm = j["fwhm"]?.nf
        width1e2 = j["width_1e2"]?.nf
        width90 = j["width_90"]?.nf
        d4sigma = j["d4sigma"]?.nf
        edge = j["edge_10_90"]?.nfArray
        edgeResolution = j["edge_resolution"]?.nfArray
    }

    /// Twice the coarser edge cell when the mean edge is narrower than it
    /// (resolution-limited: the edge is at most this), else nil.
    public var edgeLimit: Double? {
        guard let r = edgeResolution, r.count == 2, let e = value(.edge), e.isFinite else { return nil }
        let limit = 2 * max(r[0], r[1])
        return limit > 0 && e < limit ? limit : nil
    }

    /// The width metrics the views offer, FWHM first.
    public enum Width: String, CaseIterable, Identifiable, Sendable {
        case fwhm, width1e2, width90, d4sigma, edge
        public var id: String { rawValue }

        public var title: String {
            switch self {
            case .fwhm: String(localized: "FWHM")
            case .width1e2: String(localized: "1/e²")
            case .width90: String(localized: "90 % energy")
            case .d4sigma: String(localized: "D4σ")
            case .edge: String(localized: "Edge 10–90")
            }
        }

        /// The metric's definition, for help tags.
        public var help: String {
            switch self {
            case .fwhm: String(localized: "Full width at half maximum of the profile.")
            case .width1e2: String(localized: "Full width at 1/e² (13.5 %) of the profile's maximum.")
            case .width90: String(localized: "Width holding the central 90 % of the energy.")
            case .d4sigma: String(localized: "Four standard deviations: the second-moment width.")
            case .edge: String(localized: "Distance from the 10 % to the 90 % level on the low and the high side.")
            }
        }

        /// The metrics plotted against distance (the edge has two sides).
        public static let caustic: [Width] = [.fwhm, .width1e2, .width90, .d4sigma]
    }

    /// One width; the edge as the mean of its two sides.
    public func value(_ w: Width) -> Double? {
        switch w {
        case .fwhm: fwhm
        case .width1e2: width1e2
        case .width90: width90
        case .d4sigma: d4sigma
        case .edge: edge.flatMap { $0.count == 2 ? ($0[0] + $0[1]) / 2 : nil }
        }
    }
}

/// A value with its Monte Carlo standard error, either of which may be
/// missing. The engine writes some estimates as a number and, with their
/// error, as an object (`{"value", "sigma"}`); both read here.
public struct Estimate: Sendable, Equatable {
    public var value: Double
    public var sigma: Double?

    public init(value: Double, sigma: Double? = nil) {
        self.value = value
        self.sigma = sigma
    }

    /// `key` of `j` as a number or an object with `value` (or `mean`,
    /// `estimate`) and `sigma`; a sibling `sigma_<key>` or `<key>_sigma`
    /// supplies the error of a plain number.
    init?(_ j: JSONValue, _ key: String) {
        guard let v = j[key] else { return nil }
        if let n = v.nf {
            value = n
            sigma = (j["sigma_" + key] ?? j[key + "_sigma"])?.nf
        } else if let o = v.object, let n = (o["value"] ?? o["mean"] ?? o["estimate"])?.nf {
            value = n
            sigma = (o["sigma"] ?? o["std_error"])?.nf
        } else {
            return nil
        }
    }
}

/// Formats of the beam analyses: lengths in mm with as many decimals as
/// their standard error supports, fluence in mJ/cm² (J/cm² from 10 J/cm²).
public enum BeamFormat {
    /// Decimals that show a value to the first significant digit of its
    /// error (0…3: a micrometre is the finest a beam width needs); without
    /// one, three significant decimals.
    static func decimals(_ v: Double, sigma: Double?) -> Int {
        if let s = sigma, s.isFinite, s > 0 { return min(max(Int(-floor(log10(s))), 0), 3) }
        let a = abs(v)
        return a >= 1000 ? 0 : a >= 100 ? 1 : a >= 10 ? 2 : 3
    }

    /// `12.001` (no unit), formatted for its error.
    public static func number(_ v: Double, sigma: Double? = nil) -> String {
        guard v.isFinite else { return "—" }
        return String(format: "%.\(decimals(v, sigma: sigma))f", v)
    }

    /// `± 0.012` at the value's decimals; nil without a finite error.
    public static func sigma(_ s: Double?, of v: Double) -> String? {
        guard let s, s.isFinite, v.isFinite else { return nil }
        return "± " + String(format: "%.\(decimals(v, sigma: s))f", s)
    }

    /// A fluence with its unit: `705 mJ/cm²`, `14.8 J/cm²`.
    public static func fluence(_ mJcm2: Double, sigma: Double? = nil) -> String {
        guard mJcm2.isFinite else { return "—" }
        if abs(mJcm2) >= 10_000 {
            return number(mJcm2 / 1000, sigma: sigma.map { $0 / 1000 }) + " J/cm²"
        }
        return number(mJcm2, sigma: sigma) + " mJ/cm²"
    }

    /// A fluence with its standard error: `705.3 ± 0.9 mJ/cm²`; without a
    /// finite error, the fluence alone.
    public static func fluenceEstimate(_ e: Estimate) -> String {
        guard e.value.isFinite, let s = e.sigma, s.isFinite else { return fluence(e.value, sigma: e.sigma) }
        let joules = abs(e.value) >= 10_000
        let (v, sv) = joules ? (e.value / 1000, s / 1000) : (e.value, s)
        return number(v, sigma: sv) + " " + (sigma(sv, of: v) ?? "") + (joules ? " J/cm²" : " mJ/cm²")
    }

    public static func energy(_ mJ: Double) -> String {
        guard mJ.isFinite else { return "—" }
        return number(mJ) + " mJ"
    }

    /// A distance along the beam: mm below 1 m, m from 1 m.
    public static func distance(_ mm: Double) -> String {
        guard mm.isFinite else { return "—" }
        return abs(mm) >= 1000 ? String(format: "%g m", (mm / 1000 * 1000).rounded() / 1000) : String(format: "%g mm", (mm * 1000).rounded() / 1000)
    }

    /// Whether distances from 0 to `maxMM` read better in metres.
    public static func usesMetres(_ maxMM: Double) -> Bool { maxMM >= 1000 }
}

/// `beam_profile`: the fluence map with its sections, profiles and metrics.
public struct BeamProfileData: Sendable {
    public var surface: Int?
    public var distanceMM: Double
    public var wavelengthUm: Double?
    public var x: BeamAxisMetrics
    public var y: BeamAxisMetrics
    public var sigmaX: BeamAxisMetrics?
    public var sigmaY: BeamAxisMetrics?
    public var peakFluence: Estimate?
    /// The largest pixel of the map, when the engine reports it beside a
    /// noise-robust peak.
    public var maxPixelFluence: Double?
    public var plateauFluence: Estimate?
    public var uniformityRMS: Double?
    public var uniformityPV: Double?
    public var noiseRMS: Double?
    public var pulseMJ: Double?
    public var transmittedMJ: Double?
    public var transmittedFraction: Double?
    public var averagePowerW: Double?
    public var raysLaunched: Int?
    public var raysArrived: Int?
    /// The map in mJ/cm² over its extent (mm), row 0 at the low y.
    var map: Grid2D?
    /// Map row and column through the centroid (mJ/cm²) against x and y (mm).
    public var sectionX: [(Double, Double)]
    public var sectionY: [(Double, Double)]

    public init?(output: AnalysisOutput) {
        let j = output.json
        guard let x = BeamAxisMetrics(j["x"]), let y = BeamAxisMetrics(j["y"]) else { return nil }
        self.x = x
        self.y = y
        sigmaX = BeamAxisMetrics(j["sigma_x"])
        sigmaY = BeamAxisMetrics(j["sigma_y"])
        surface = j[path: "plane", "surface"]?.int
        distanceMM = j[path: "plane", "distance_mm"]?.nf ?? 0
        wavelengthUm = j[path: "plane", "wavelength_um"]?.nf
        peakFluence = Estimate(j, "peak_fluence")
        maxPixelFluence = j["max_pixel_fluence"]?.nf
        plateauFluence = Estimate(j, "plateau_fluence")
        uniformityRMS = j[path: "uniformity", "rms"]?.nf
        uniformityPV = j[path: "uniformity", "peak_to_valley"]?.nf
        noiseRMS = j[path: "uniformity", "noise_rms"]?.nf
        pulseMJ = j[path: "energy", "pulse_mj"]?.nf
        transmittedMJ = j[path: "energy", "transmitted_mj"]?.nf
        transmittedFraction = j[path: "energy", "transmitted_fraction"]?.nf
        averagePowerW = j[path: "energy", "average_power_w"]?.nf
        raysLaunched = j[path: "rays", "launched"]?.int
        raysArrived = j[path: "rays", "arrived"]?.int
        let xr = Self.range(j[path: "map", "x_range"]), yr = Self.range(j[path: "map", "y_range"])
        map = xr.flatMap { xr in yr.flatMap { yr in Grid2D(output.buffer(named: "fluence"), xRange: xr, yRange: yr) } }
        sectionX = Self.centres(output.buffer(named: "section_x"), xr)
        sectionY = Self.centres(output.buffer(named: "section_y"), yr)
    }

    static func range(_ v: JSONValue?) -> ClosedRange<Double>? {
        guard let a = v?.nfArray, a.count == 2, a[0].isFinite, a[1].isFinite, a[0] < a[1] else { return nil }
        return a[0]...a[1]
    }

    /// Values of a buffer of cells over `range`, at the cells' centres.
    static func centres(_ b: ResultBuffer?, _ range: ClosedRange<Double>?) -> [(Double, Double)] {
        guard let b, let range, b.count > 0 else { return [] }
        let step = (range.upperBound - range.lowerBound) / Double(b.count)
        return (0..<b.count).map { (range.lowerBound + (Double($0) + 0.5) * step, b[$0]) }
    }

    /// The metrics table: one row per width, X and Y with their errors.
    public struct Row: Identifiable, Sendable, Equatable {
        public var metric: BeamAxisMetrics.Width
        public var x: String
        public var y: String
        public var sigmaX: String?
        public var sigmaY: String?
        public var id: String { metric.id }
    }

    public var rows: [Row] {
        BeamAxisMetrics.Width.allCases.compactMap { w in
            guard let vx = x.value(w), let vy = y.value(w), vx.isFinite || vy.isFinite else { return nil }
            let sx = Self.sigma(sigmaX, w), sy = Self.sigma(sigmaY, w)
            // A resolution-limited edge: at most twice its cell.
            let lx = w == .edge ? x.edgeLimit : nil, ly = w == .edge ? y.edgeLimit : nil
            return Row(
                metric: w,
                x: lx.map { "≤ " + BeamFormat.number($0) } ?? BeamFormat.number(vx, sigma: sx),
                y: ly.map { "≤ " + BeamFormat.number($0) } ?? BeamFormat.number(vy, sigma: sy),
                sigmaX: lx == nil ? BeamFormat.sigma(sx, of: vx) : nil,
                sigmaY: ly == nil ? BeamFormat.sigma(sy, of: vy) : nil)
        }
    }

    /// The standard error of a width; of the edge (the mean of its two
    /// sides) the error of that mean.
    static func sigma(_ m: BeamAxisMetrics?, _ w: BeamAxisMetrics.Width) -> Double? {
        guard w == .edge else { return m?.value(w) }
        guard let e = m?.edge, e.count == 2 else { return nil }
        return (e[0] * e[0] + e[1] * e[1]).squareRoot() / 2
    }

    /// The low- and high-side edges of each axis, for the edge row's help.
    public var edgeSides: String? {
        guard let ex = x.edge, let ey = y.edge, ex.count == 2, ey.count == 2 else { return nil }
        return String(
            localized: "Low / high side: X \(BeamFormat.number(ex[0])) / \(BeamFormat.number(ex[1])) mm, Y \(BeamFormat.number(ey[0])) / \(BeamFormat.number(ey[1])) mm",
            locale: NumberDisplay.locale)
    }

    /// Peak and plateau fluence, uniformity and energy, as label / value.
    public var summary: [(String, String)] {
        var out: [(String, String)] = []
        if let p = plateauFluence, p.value.isFinite {
            out.append((String(localized: "Plateau fluence"), BeamFormat.fluenceEstimate(p)))
        }
        if let p = peakFluence, p.value.isFinite {
            out.append((String(localized: "Peak fluence"), BeamFormat.fluenceEstimate(p)))
        }
        if let rms = uniformityRMS, rms.isFinite { out.append((String(localized: "Uniformity RMS"), Fmt.percent(rms))) }
        if let pv = uniformityPV, pv.isFinite { out.append((String(localized: "Uniformity P–V"), Fmt.percent(pv))) }
        if let e = transmittedMJ, e.isFinite {
            var t = BeamFormat.energy(e)
            if let f = transmittedFraction, f.isFinite { t += " (" + Fmt.percent(f) + ")" }
            out.append((String(localized: "Transmitted energy"), t))
        }
        if let w = averagePowerW, w.isFinite { out.append((String(localized: "Average power"), String(format: "%.3g W", w))) }
        return out
    }

    /// The uniformity is no more than counting noise: more rays or fewer
    /// bins are needed before it means anything.
    public var uniformityIsNoise: Bool {
        guard let rms = uniformityRMS, let noise = noiseRMS, rms.isFinite, noise.isFinite, noise > 0 else { return false }
        return rms < 1.5 * noise
    }
}

/// `beam_caustic`: the metrics against distance after a surface.
public struct BeamCausticData: Sendable {
    public struct Point: Sendable {
        public var distanceMM: Double
        public var x: BeamAxisMetrics
        public var y: BeamAxisMetrics
        /// Monte Carlo standard errors of the metrics, when given.
        public var sigmaX: BeamAxisMetrics?
        public var sigmaY: BeamAxisMetrics?
    }
    public var surface: Int?
    public var points: [Point]
    public var transmittedFraction: Double?

    public init?(output: AnalysisOutput) {
        let j = output.json
        guard let list = j["points"]?.array else { return nil }
        points = list.compactMap { p in
            guard let d = p["distance_mm"]?.nf, let x = BeamAxisMetrics(p["x"]), let y = BeamAxisMetrics(p["y"]) else { return nil }
            return Point(distanceMM: d, x: x, y: y, sigmaX: BeamAxisMetrics(p["sigma_x"]), sigmaY: BeamAxisMetrics(p["sigma_y"]))
        }
        guard !points.isEmpty else { return nil }
        surface = j["surface"]?.int
        transmittedFraction = j[path: "energy", "transmitted_fraction"]?.nf
    }

    /// The largest standard error of a width over the range (mm), if the
    /// engine gives them.
    public func largestSigma(_ w: BeamAxisMetrics.Width) -> Double? {
        let s = points.flatMap { [$0.sigmaX?.value(w), $0.sigmaY?.value(w)] }.compactMap { $0 }.filter(\.isFinite)
        return s.max()
    }

    public var usesMetres: Bool { BeamFormat.usesMetres(points.map { abs($0.distanceMM) }.max() ?? 0) }

    /// The width of each axis against distance (m or mm, see `usesMetres`).
    public func curves(_ w: BeamAxisMetrics.Width) -> (x: [(Double, Double)], y: [(Double, Double)]) {
        let scale = usesMetres ? 1e-3 : 1
        return (
            points.map { ($0.distanceMM * scale, $0.x.value(w) ?? .nan) },
            points.map { ($0.distanceMM * scale, $0.y.value(w) ?? .nan) }
        )
    }

    /// The smallest width of an axis and where it is (the waist), if inside
    /// the range and clearly (10 %) narrower than at both ends: a dip of
    /// sampling noise on a slowly growing beam is no waist.
    public func waist(_ w: BeamAxisMetrics.Width, axis: BeamAxis.Axis) -> (distanceMM: Double, width: Double)? {
        let v = points.compactMap { p -> (Double, Double)? in
            guard let m = (axis == .x ? p.x : p.y).value(w), m.isFinite else { return nil }
            return (p.distanceMM, m)
        }
        guard let k = v.indices.min(by: { v[$0].1 < v[$1].1 }), k > 0, k < v.count - 1,
            let first = v.first, let last = v.last, v[k].1 < 0.9 * min(first.1, last.1)
        else { return nil }
        return v[k]
    }
}
