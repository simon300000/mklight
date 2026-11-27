import Charts
import MKLightEngine
import MKLightModel
import SwiftUI

// The laser beam analyses (docs/LASER_BEAM.md): the beam profile's fluence
// map, sections and metrics, and the caustic's widths against distance.

/// The colours of the two axes, the same in every beam view.
enum BeamAxisColor {
    static let x = Palette.fieldColor(0)
    static let y = Palette.fieldColor(1)
}

// MARK: - Beam profile

struct BeamProfileView: View {
    let data: BeamProfileData
    let map: Grid2D

    init?(output: AnalysisOutput) {
        guard let d = BeamProfileData(output: output), let m = d.map else { return nil }
        data = d
        map = m
    }

    var body: some View {
        GeometryReader { geo in
            let wide = geo.size.width > 620
            if wide {
                // Map and metrics side by side, the sections below.
                VStack(alignment: .leading, spacing: Space.m) {
                    HStack(alignment: .top, spacing: Space.l) {
                        mapWithBar
                        ScrollView { BeamMetricsPanel(data: data) }.frame(width: 270)
                    }
                    sections.frame(height: min(max(geo.size.height * 0.3, 110), 170))
                }
                .padding(Space.m)
            } else {
                // A narrow pane scrolls: map, sections, metrics.
                ScrollView {
                    VStack(alignment: .leading, spacing: Space.m) {
                        mapWithBar.frame(height: min(max((geo.size.width - 90) / aspect + 50, 220), 360))
                        sections.frame(height: 150)
                        BeamMetricsPanel(data: data)
                    }
                    .padding(Space.m)
                }
            }
        }
    }

    private var aspect: CGFloat {
        CGFloat((map.xRange.upperBound - map.xRange.lowerBound) / max(map.yRange.upperBound - map.yRange.lowerBound, 1e-9))
    }

    private var mapWithBar: some View {
        HStack(alignment: .center, spacing: Space.s) {
            BeamMapPlot(grid: map, centroid: (data.x.centroid, data.y.centroid))
            ColorBar(scale: .sequential(log: false), range: 0...max(map.range.upperBound, 1e-12), unit: "mJ/cm²")
                .frame(maxHeight: 240)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var sections: some View {
        HStack(spacing: Space.l) {
            section(data.sectionX, title: String(localized: "X section"), axis: "x (mm)", color: BeamAxisColor.x)
            section(data.sectionY, title: String(localized: "Y section"), axis: "y (mm)", color: BeamAxisColor.y)
        }
    }

    private func section(_ points: [(Double, Double)], title: String, axis: String, color: Color) -> some View {
        VStack(alignment: .leading, spacing: Space.xxs) {
            Text(title).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            LineChart(
                series: [Series(id: title, label: title, color: color, points: points)], xLabel: axis, yLabel: "mJ/cm²", zeroLine: true)
        }
        .accessibilityElement(children: .contain)
    }
}

/// The fluence map in mm on equal axes, with a cross at the centroid.
struct BeamMapPlot: View {
    let grid: Grid2D
    var centroid: (Double?, Double?) = (nil, nil)

    private var aspect: CGFloat {
        CGFloat((grid.xRange.upperBound - grid.xRange.lowerBound) / max(grid.yRange.upperBound - grid.yRange.lowerBound, 1e-9))
    }

    var body: some View {
        Chart {
            PointMark(x: .value("x", grid.xRange.lowerBound), y: .value("y", grid.yRange.lowerBound)).opacity(0)
            if let cx = centroid.0, let cy = centroid.1, cx.isFinite, cy.isFinite {
                PointMark(x: .value("x", cx), y: .value("y", cy))
                    .symbol(.cross)
                    .symbolSize(60)
                    .foregroundStyle(.white.opacity(0.85))
            }
        }
        .chartXScale(domain: grid.xRange)
        .chartYScale(domain: grid.yRange)
        .environment(\.locale, NumberDisplay.locale)
        .chartXAxis {
            AxisMarks(preset: .aligned, values: Self.ticks(grid.xRange, sparse: aspect < 0.7)) { _ in
                AxisTick(length: 4, stroke: StrokeStyle(lineWidth: 0.6))
                AxisValueLabel()
            }
        }
        .chartYAxis {
            AxisMarks(preset: .aligned, position: .leading, values: Self.ticks(grid.yRange, sparse: false)) { _ in
                AxisTick(length: 4, stroke: StrokeStyle(lineWidth: 0.6))
                AxisValueLabel()
            }
        }
        .chartXAxisLabel("x (mm)", alignment: .center)
        .chartYAxisLabel("y (mm)")
        // Equal scales: a millimetre is as long in x as in y.
        .chartPlotStyle { $0.aspectRatio(aspect, contentMode: .fit) }
        .chartBackground { proxy in
            GeometryReader { geo in
                if let f = proxy.plotFrame {
                    let r = geo[f]
                    // Pixels are cells: the image spans the map's extent exactly.
                    HeatMapImage(grid: grid, scale: .sequential(log: false), range: 0...max(grid.range.upperBound, 1e-12))
                        .frame(width: r.width, height: r.height)
                        .position(x: r.midX, y: r.midY)
                        .overlay(Rectangle().strokeBorder(.separator).frame(width: r.width, height: r.height).position(x: r.midX, y: r.midY))
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(
            String(
                localized: "Fluence map, \(BeamFormat.number(grid.xRange.upperBound - grid.xRange.lowerBound)) by \(BeamFormat.number(grid.yRange.upperBound - grid.yRange.lowerBound)) mm",
                locale: NumberDisplay.locale))
        .accessibilityValue(String(localized: "Up to \(BeamFormat.fluence(grid.range.upperBound))", locale: NumberDisplay.locale))
    }
}

extension BeamMapPlot {
    /// Round ticks; about three across a tall, narrow map, so the x labels
    /// do not run into each other.
    static func ticks(_ r: ClosedRange<Double>, sparse: Bool) -> [Double] {
        guard sparse else { return FieldMapPlot.ticks(r) }
        let step = Nice.length((r.upperBound - r.lowerBound) / 3)
        guard step > 0, step.isFinite else { return [r.lowerBound, r.upperBound] }
        return stride(from: (r.lowerBound / step).rounded(.up) * step, through: r.upperBound + step * 1e-9, by: step).map { ($0 * 1e9).rounded() / 1e9 + 0 }
    }
}

/// The widths along X and Y (mm, with their Monte Carlo errors set small
/// and quiet), then peak and plateau fluence, uniformity and energy.
struct BeamMetricsPanel: View {
    let data: BeamProfileData

    var body: some View {
        VStack(alignment: .leading, spacing: Space.m) {
            Grid(alignment: .trailing, horizontalSpacing: Space.m, verticalSpacing: Space.xs) {
                GridRow {
                    Text("mm").gridColumnAlignment(.leading)
                    Text("X").foregroundStyle(BeamAxisColor.x)
                    Text("Y").foregroundStyle(BeamAxisColor.y)
                }
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                Divider().gridCellUnsizedAxes(.horizontal)
                ForEach(data.rows) { r in
                    GridRow(alignment: .firstTextBaseline) {
                        Text(r.metric.title).foregroundStyle(.secondary).lineLimit(1)
                            .help(r.metric == .edge ? r.metric.help + "\n" + (data.edgeSides ?? "") : r.metric.help)
                        cell(r.x, r.sigmaX)
                        cell(r.y, r.sigmaY)
                    }
                    .accessibilityElement(children: .combine)
                }
            }
            .font(.callout)
            KeyValueGrid(rows: data.summary)
            if data.uniformityIsNoise {
                Label("The uniformity is at the ray noise level: trace more rays or use fewer bins.", systemImage: "info.circle")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
        .textSelection(.enabled)
    }

    private func cell(_ value: String, _ sigma: String?) -> some View {
        VStack(alignment: .trailing, spacing: 0) {
            Text(value).numeric()
            if let sigma {
                Text(sigma).font(.caption2).numeric().foregroundStyle(.tertiary)
                    .help(String(localized: "Monte Carlo standard error"))
            }
        }
        .lineLimit(1)
        .fixedSize()
    }
}

// MARK: - Beam caustic

struct BeamCausticView: View {
    let data: BeamCausticData
    @State private var metric = BeamAxisMetrics.Width.fwhm

    init?(output: AnalysisOutput) {
        guard let d = BeamCausticData(output: output) else { return nil }
        data = d
    }

    var body: some View {
        let curves = data.curves(metric)
        let unit = data.usesMetres ? "m" : "mm"
        VStack(alignment: .leading, spacing: Space.s) {
            HStack(spacing: Space.l) {
                Picker("Width", selection: $metric) {
                    ForEach(BeamAxisMetrics.Width.caustic) { Text($0.title).tag($0) }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .fixedSize()
                .help(metric.help)
                LegendItem(color: BeamAxisColor.x, label: "X").fixedSize()
                LegendItem(color: BeamAxisColor.y, label: "Y").fixedSize()
                Spacer(minLength: 0)
                if let s = data.largestSigma(metric) {
                    Text(String(localized: "σ ≤ \(BeamFormat.number(s, sigma: s)) mm", locale: NumberDisplay.locale))
                        .font(.caption2).foregroundStyle(.tertiary).lineLimit(1)
                        .help(String(localized: "Largest Monte Carlo standard error of the widths shown"))
                }
            }
            LineChart(
                series: [
                    Series(id: "x", label: "X", color: BeamAxisColor.x, points: curves.x),
                    Series(id: "y", label: "Y", color: BeamAxisColor.y, points: curves.y),
                ],
                xLabel: String(localized: "Distance (\(unit))", locale: NumberDisplay.locale),
                yLabel: String(localized: "\(metric.title) (mm)", locale: NumberDisplay.locale), zeroLine: true)
            // The narrowest point of each axis inside the range, if any.
            let waists = BeamAxis.Axis.allCases.compactMap { a in
                data.waist(metric, axis: a).map {
                    String(localized: "\(a.rawValue.uppercased()) waist \(BeamFormat.number($0.width)) mm at \(BeamFormat.distance($0.distanceMM))", locale: NumberDisplay.locale)
                }
            }
            if !waists.isEmpty {
                Text(waists.joined(separator: " · ")).font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.tail)
            }
        }
        .padding(Space.m)
    }
}

// MARK: - No beam

/// Shown by a beam analysis of a design without a laser beam source, in
/// place of the engine's refusal.
struct NoLaserBeamView: View {
    @Environment(\.designSession) private var session

    var body: some View {
        ContentUnavailableView {
            Label("No Laser Beam Source", systemImage: "light.beacon.max")
        } description: {
            Text("Beam analyses trace the design's laser beam. Add one to the system to see its profile.")
        } actions: {
            Button("Add Laser Beam Source") { session?.addLaserBeam() }
                .buttonStyle(.glassProminent)
                .disabled(session == nil)
        }
    }
}

extension DesignSession {
    /// Adds the default laser beam source (undoable) and shows it in the
    /// System inspector.
    func addLaserBeam() {
        design.edit(String(localized: "Add Laser Beam Source"), undoManager: undoManager) { s in
            if s.laserBeam == nil { s.laserBeam = .default }
        }
        window.showInspector = true
        window.inspectorTab = .system
    }
}
