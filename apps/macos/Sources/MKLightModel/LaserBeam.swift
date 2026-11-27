import Foundation

/// The optional laser beam source of a system (`laser_beam`,
/// docs/LASER_BEAM.md): a rectangular multimode beam described per
/// transverse axis. Only the beam analyses read it; every other analysis
/// keeps using the aperture and fields. The beam uses the system's primary
/// wavelength.
public struct LaserBeam: Codable, Sendable, Hashable {
    public var x: BeamAxis
    public var y: BeamAxis
    /// Energy of one pulse leaving the laser (mJ).
    public var pulseEnergyMJ: Double
    /// Pulse repetition rate (Hz) for the average power; 0 = not given.
    public var repetitionRateHz: Double

    public static let defaultPulseEnergyMJ = 500.0

    public init(x: BeamAxis, y: BeamAxis, pulseEnergyMJ: Double = LaserBeam.defaultPulseEnergyMJ, repetitionRateHz: Double = 0) {
        self.x = x
        self.y = y
        self.pulseEnergyMJ = pulseEnergyMJ
        self.repetitionRateHz = repetitionRateHz
    }

    /// The engine's default beam, a KrF excimer laser: 24 × 12 mm flat-top
    /// near field, 1 × 3 mrad Gaussian divergence, 500 mJ.
    public static let `default` = LaserBeam(x: BeamAxis(widthMM: 24, divergenceMrad: 1), y: BeamAxis(widthMM: 12, divergenceMrad: 3))

    public subscript(axis: BeamAxis.Axis) -> BeamAxis {
        get { axis == .x ? x : y }
        set { if axis == .x { x = newValue } else { y = newValue } }
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: AnyKey.self)
        try c.allowOnly("x", "y", "pulse_energy_mj", "repetition_rate_hz")
        x = try c.value("x")
        y = try c.value("y")
        pulseEnergyMJ = try c.value("pulse_energy_mj", default: LaserBeam.defaultPulseEnergyMJ)
        repetitionRateHz = try c.value("repetition_rate_hz", default: 0)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: AnyKey.self)
        try c.put(x, "x")
        try c.put(y, "y")
        try c.put(pulseEnergyMJ, "pulse_energy_mj")
        try c.put(repetitionRateHz, "repetition_rate_hz")
    }
}

/// One transverse axis of a `LaserBeam`.
public struct BeamAxis: Codable, Sendable, Hashable {
    public enum Axis: String, CaseIterable, Sendable { case x, y }

    /// Near-field intensity profile; `widthMM` is its FWHM for every profile.
    public enum Profile: String, Codable, CaseIterable, Sendable {
        /// Super-Gaussian of order 20: a plateau with soft edges.
        case flatTop = "flat_top"
        /// Super-Gaussian of the axis' `order`.
        case superGaussian = "super_gaussian"
        case gaussian
        /// Hard-edged rectangle.
        case uniform
    }

    /// Angular (far-field) profile, with `divergenceMrad` as its full width.
    public enum AngularProfile: String, Codable, CaseIterable, Sendable {
        case gaussian, uniform
    }

    public static let defaultOrder = 6.0

    /// Near-field full width at half maximum (mm).
    public var widthMM: Double
    public var profile: Profile
    /// Super-Gaussian order (`superGaussian` only).
    public var order: Double
    /// Full-angle divergence at half maximum (mrad); 0 is collimated.
    public var divergenceMrad: Double
    public var angularProfile: AngularProfile
    /// Decentre of the near field (mm).
    public var offsetMM: Double
    /// Pointing: the beam axis' angle in this axis' plane (mrad).
    public var tiltMrad: Double

    public init(
        widthMM: Double, profile: Profile = .flatTop, order: Double = BeamAxis.defaultOrder, divergenceMrad: Double,
        angularProfile: AngularProfile = .gaussian, offsetMM: Double = 0, tiltMrad: Double = 0
    ) {
        self.widthMM = widthMM
        self.profile = profile
        self.order = order
        self.divergenceMrad = divergenceMrad
        self.angularProfile = angularProfile
        self.offsetMM = offsetMM
        self.tiltMrad = tiltMrad
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: AnyKey.self)
        try c.allowOnly("width_mm", "profile", "order", "divergence_mrad", "angular_profile", "offset_mm", "tilt_mrad")
        widthMM = try c.value("width_mm")
        profile = try c.value("profile", default: .flatTop)
        order = try c.value("order", default: BeamAxis.defaultOrder)
        divergenceMrad = try c.value("divergence_mrad")
        angularProfile = try c.value("angular_profile", default: .gaussian)
        offsetMM = try c.value("offset_mm", default: 0)
        tiltMrad = try c.value("tilt_mrad", default: 0)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: AnyKey.self)
        try c.put(widthMM, "width_mm")
        try c.put(profile, "profile")
        try c.put(order, "order")
        try c.put(divergenceMrad, "divergence_mrad")
        try c.put(angularProfile, "angular_profile")
        try c.put(offsetMM, "offset_mm")
        try c.put(tiltMrad, "tilt_mrad")
    }
}

extension RuleIssues {
    /// The engine's laser beam rules (`validate.rs`, "Laser beam").
    mutating func laserBeam(_ b: LaserBeam) {
        for axis in BeamAxis.Axis.allCases {
            let a = b[axis]
            let p = "laser_beam.\(axis.rawValue)"
            positive("invalid_beam_width", "\(p).width_mm", a.widthMM)
            positive("invalid_beam_order", "\(p).order", a.order)
            nonNegative("invalid_divergence", "\(p).divergence_mrad", a.divergenceMrad)
            if a.tiltMrad.isFinite && a.divergenceMrad.isFinite && abs(a.tiltMrad) + a.divergenceMrad >= 1000 {
                add("beam_angle_out_of_range", "\(p).tilt_mrad", "pointing plus divergence must stay below 1000 mrad")
            }
        }
        positive("invalid_pulse_energy", "laser_beam.pulse_energy_mj", b.pulseEnergyMJ)
        nonNegative("invalid_repetition_rate", "laser_beam.repetition_rate_hz", b.repetitionRateHz)
    }
}
