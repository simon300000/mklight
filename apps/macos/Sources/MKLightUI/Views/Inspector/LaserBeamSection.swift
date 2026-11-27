import MKLightModel
import SwiftUI

/// The system's optional laser beam source (docs/LASER_BEAM.md), for the
/// beam analyses: off until added. The settings most beams need (width,
/// divergence and profile per axis, the pulse energy) are up front; the
/// rest waits in a collapsed Advanced group.
struct LaserBeamSection: View {
    let system: OpticalSystem
    /// Applies an undoable change to the system.
    let edit: (String, (inout OpticalSystem) -> Void) -> Void
    /// The Advanced group is open (a button, not a DisclosureGroup: inside
    /// the grouped form a DisclosureGroup did not open from VoiceOver).
    @State private var showsAdvanced = false

    var body: some View {
        Section {
            if let beam = system.laserBeam {
                axisGrid(beam)
                NumberField(
                    title: String(localized: "Pulse energy"), value: beam.pulseEnergyMJ, unit: "mJ", parse: LensValueParser.positive
                ) { v in change(String(localized: "Change Pulse Energy")) { $0.pulseEnergyMJ = v } }
                Button {
                    withAnimation(.snappy(duration: 0.2)) { showsAdvanced.toggle() }
                } label: {
                    HStack(spacing: Space.xs) {
                        Image(systemName: "chevron.right")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.secondary)
                            .rotationEffect(.degrees(showsAdvanced ? 90 : 0))
                        Text("Advanced")
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityValue(showsAdvanced ? String(localized: "expanded") : String(localized: "collapsed"))
                if showsAdvanced {
                    advancedGrid(beam)
                    NumberField(
                        title: String(localized: "Repetition rate"), value: beam.repetitionRateHz, unit: "Hz",
                        help: String(localized: "Pulses per second, for the average power; 0 when not given."),
                        parse: Self.nonNegative
                    ) { v in change(String(localized: "Change Repetition Rate")) { $0.repetitionRateHz = v } }
                }
                Button("Remove Laser Beam Source", role: .destructive) {
                    edit(String(localized: "Remove Laser Beam Source")) { $0.laserBeam = nil }
                }
                .buttonStyle(.borderless)
            } else {
                Button {
                    edit(String(localized: "Add Laser Beam Source")) { $0.laserBeam = .default }
                } label: {
                    Label("Add Laser Beam Source", systemImage: "plus")
                }
                .buttonStyle(.borderless)
            }
        } header: {
            Text("Laser Beam")
        } footer: {
            Text(footer).font(.caption).foregroundStyle(.secondary)
        }
    }

    private var footer: String {
        guard system.laserBeam != nil else {
            return String(localized: "A rectangular multimode beam, such as an excimer laser's, for the Beam Profile and Beam Caustic analyses.")
        }
        let w = system.wavelengths.wavelengths
        let um = w.indices.contains(system.wavelengths.primary) ? w[system.wavelengths.primary].um : .nan
        return String(
            localized: "Widths are FWHM, divergence the full angle. The beam uses the primary wavelength, \(NumberDisplay.format(um * 1000, decimals: 1)) nm.",
            locale: NumberDisplay.locale)
    }

    // MARK: Grids

    private func axisGrid(_ beam: LaserBeam) -> some View {
        Grid(alignment: .trailing, horizontalSpacing: Space.m, verticalSpacing: Space.xs) {
            header
            GridRow {
                label(String(localized: "Width (mm)"), help: String(localized: "Near-field full width at half maximum."))
                ForEach(BeamAxis.Axis.allCases, id: \.self) { a in
                    CompactNumber(value: beam[a].widthMM, parse: LensValueParser.positive) { v in
                        change(String(localized: "Change Beam Width")) { $0[a].widthMM = v }
                    }
                }
            }
            GridRow {
                label(String(localized: "Divergence (mrad)"), help: String(localized: "Full-angle divergence at half maximum; 0 is collimated."))
                ForEach(BeamAxis.Axis.allCases, id: \.self) { a in
                    CompactNumber(value: beam[a].divergenceMrad, parse: Self.nonNegative) { v in
                        change(String(localized: "Change Beam Divergence")) { $0[a].divergenceMrad = v }
                    }
                }
            }
            GridRow {
                label(String(localized: "Profile"), help: String(localized: "The near field's intensity profile."))
                ForEach(BeamAxis.Axis.allCases, id: \.self) { a in
                    picker(beam[a].profile, title: Self.title) { p in change(String(localized: "Change Beam Profile")) { $0[a].profile = p } }
                }
            }
        }
    }

    private func advancedGrid(_ beam: LaserBeam) -> some View {
        Grid(alignment: .trailing, horizontalSpacing: Space.m, verticalSpacing: Space.xs) {
            header
            if BeamAxis.Axis.allCases.contains(where: { beam[$0].profile == .superGaussian }) {
                GridRow {
                    label(String(localized: "Order"), help: String(localized: "Order of the super-Gaussian profile: 2 is a Gaussian, higher is flatter."))
                    ForEach(BeamAxis.Axis.allCases, id: \.self) { a in
                        if beam[a].profile == .superGaussian {
                            CompactNumber(value: beam[a].order, parse: LensValueParser.positive) { v in
                                change(String(localized: "Change Beam Order")) { $0[a].order = v }
                            }
                        } else {
                            Text("—").foregroundStyle(.tertiary).frame(minWidth: 52, alignment: .trailing)
                        }
                    }
                }
            }
            GridRow {
                label(String(localized: "Divergence profile"), help: String(localized: "The far field's angular profile."))
                ForEach(BeamAxis.Axis.allCases, id: \.self) { a in
                    picker(beam[a].angularProfile, title: Self.title) { p in
                        change(String(localized: "Change Divergence Profile")) { $0[a].angularProfile = p }
                    }
                }
            }
            GridRow {
                label(String(localized: "Offset (mm)"), help: String(localized: "Decentre of the near field."))
                ForEach(BeamAxis.Axis.allCases, id: \.self) { a in
                    CompactNumber(value: beam[a].offsetMM) { v in change(String(localized: "Change Beam Offset")) { $0[a].offsetMM = v } }
                }
            }
            GridRow {
                label(String(localized: "Tilt (mrad)"), help: String(localized: "Pointing: the beam axis' angle in this axis' plane."))
                ForEach(BeamAxis.Axis.allCases, id: \.self) { a in
                    CompactNumber(value: beam[a].tiltMrad) { v in change(String(localized: "Change Beam Tilt")) { $0[a].tiltMrad = v } }
                }
            }
        }
        .padding(.top, Space.xs)
    }

    private var header: some View {
        GridRow {
            Text("")
            Text("X")
            Text("Y")
        }
        .font(.caption)
        .foregroundStyle(.secondary)
    }

    private func label(_ text: String, help: String) -> some View {
        Text(text).foregroundStyle(.secondary).gridColumnAlignment(.leading).lineLimit(1).help(help)
    }

    private func picker<V: Hashable & CaseIterable>(_ value: V, title: @escaping (V) -> String, set: @escaping (V) -> Void) -> some View
    where V.AllCases: RandomAccessCollection {
        Picker("", selection: Binding(get: { value }, set: set)) {
            ForEach(Array(V.allCases), id: \.self) { Text(title($0)).tag($0) }
        }
        .pickerStyle(.menu)
        .labelsHidden()
        .fixedSize()
    }

    private func change(_ name: String, _ f: @escaping (inout LaserBeam) -> Void) {
        edit(name) { s in
            guard var b = s.laserBeam else { return }
            f(&b)
            s.laserBeam = b
        }
    }

    // MARK: Text

    static func title(_ p: BeamAxis.Profile) -> String {
        switch p {
        case .flatTop: String(localized: "Flat top")
        case .superGaussian: String(localized: "Super-Gaussian")
        case .gaussian: String(localized: "Gaussian")
        case .uniform: String(localized: "Uniform")
        }
    }

    static func title(_ p: BeamAxis.AngularProfile) -> String {
        switch p {
        case .gaussian: String(localized: "Gaussian")
        case .uniform: String(localized: "Uniform")
        }
    }

    /// A finite value ≥ 0.
    static func nonNegative(_ text: String) -> Result<Double, LensValueParser.Failure> {
        switch LensValueParser.finite(text) {
        case .success(let v): v >= 0 ? .success(v) : .failure(.outOfRange(String(localized: "Value must not be negative")))
        case .failure(let f): .failure(f)
        }
    }
}

