import Foundation
import MKLightEngine
import MKLightModel

/// How a stored shape parameter is shown and entered.
public enum ParamDisplay: Sendable, Equatable {
    /// The stored value as is.
    case value
    /// A stored curvature shown and entered as a radius (∞ for 0).
    case radiusOfCurvature
    /// A signed integer (diffraction orders).
    case integer
}

/// One scalar parameter of a surface type, addressed by its key path in the
/// shape's JSON object (the engine's model form), e.g. `curvature` or
/// `phase.norm_radius`.
public struct ShapeParam: Identifiable, Sendable {
    public var key: String
    public var title: String
    public var unit: String
    public var display: ParamDisplay = .value
    public var help: String = ""
    /// The `ParamPath` that makes it a variable, if it may be one.
    public var path: (@Sendable (SurfaceID) -> ParamPath)?
    /// Shown after the title while the value is 0 (e.g. an unsegmented
    /// lens-array axis).
    public var zeroDetail: String = ""
    public var id: String { key }
}

/// A parameter with a fixed set of values (e.g. the Zernike ordering).
public struct ShapeChoice: Identifiable, Sendable {
    public var key: String
    public var title: String
    public var options: [(value: String, title: String)]
    public var help: String = ""
    public var id: String { key }
}

/// A list of coefficients (polynomial terms) with add and remove.
public struct CoefficientList: Sendable {
    public var key: String
    public var title: String
    /// Symbol of term `i` on a shape, e.g. `A₄`, `β₃`, `Q₂`, `C(x²y)`, `Z₇`.
    public var term: @Sendable (Int, SurfaceShape) -> String
    /// What term `i` multiplies or means, e.g. `r⁴`, `u⁴Q₂ᶜᵒⁿ`, `coma x`.
    public var meaning: @Sendable (Int, SurfaceShape) -> String
    /// Unit of term `i`, e.g. `mm⁻³`.
    public var unit: @Sendable (Int) -> String
    public var path: (@Sendable (SurfaceID, Int) -> ParamPath)?
    public var maxCount: @Sendable (SurfaceShape) -> Int
    /// Long term lists (XY, Zernike): add any term from a menu and hide
    /// zero terms by default.
    public var sparse = false
}

public struct ParamSection: Identifiable, Sendable {
    public var title: String
    public var params: [ShapeParam] = []
    public var choices: [ShapeChoice] = []
    public var coefficients: CoefficientList?
    public var footer: String = ""
    /// Whether the section applies to this shape (e.g. a DOE's base conic
    /// only when the base is not a plane).
    public var applies: @Sendable (SurfaceShape) -> Bool = { _ in true }
    public var id: String { title }
}

/// Groups of the type menus.
public enum SurfaceTypeGroup: String, CaseIterable, Sendable, Identifiable {
    case spherical, aspheric, freeform, anamorphic, diffractive, special
    public var id: String { rawValue }
    public var title: String {
        switch self {
        case .spherical: String(localized: "Spherical")
        case .aspheric: String(localized: "Aspheric")
        case .freeform: String(localized: "Freeform")
        case .anamorphic: String(localized: "Anamorphic")
        case .diffractive: String(localized: "Diffractive")
        case .special: String(localized: "Special")
        }
    }
}

/// How the inspector previews a type.
public enum ShapePreviewKind: Sendable {
    /// One meridional profile (rotationally symmetric shapes).
    case radial
    /// x and y profiles.
    case anamorphic
    /// x and y profiles and a false-colour departure map.
    case freeform
    /// The base profile plus the phase profile, power and zone period.
    case diffractive
    case idealLens, coordinateBreak
}

/// A surface type described as data: its sections of parameters and its
/// preview. The inspector builds its form from this, so a new surface type
/// needs a model case (its JSON form) and one descriptor here, not a new
/// view. Sags for the previews come from `ShapeSag`.
public struct SurfaceTypeDescriptor: Identifiable, Sendable {
    /// The shape's `type` tag in the model JSON.
    public var id: String
    public var kind: SurfaceShape.Kind
    public var title: String
    public var symbol: String
    public var group: SurfaceTypeGroup
    public var summary: String
    public var sections: [ParamSection]
    /// Placement (decenters, tilts) is the type's main content.
    public var placementFirst = false
    public var preview = ShapePreviewKind.radial
    /// The surface's diffraction order efficiency model (ideal, kinoform,
    /// multilevel) applies: a property of the surface, not of its shape.
    public var orderEfficiency = false
}

/// An entry of the type menus: a model type, or a preset of one (a
/// cylinder is a biconic with one plane axis).
public enum SurfaceTypeChoice: Hashable, Sendable, Identifiable {
    case kind(SurfaceShape.Kind)
    case cylinder(SurfaceShape.CylinderAxis)

    public var id: String {
        switch self {
        case .kind(let k): k.rawValue
        case .cylinder(let a): "cylinder-\(a.rawValue)"
        }
    }
}

public enum SurfaceTypes {
    // MARK: Building blocks

    static func radius(_ key: String = "curvature", _ title: String = String(localized: "Radius"), path: (@Sendable (SurfaceID) -> ParamPath)?) -> ShapeParam {
        ShapeParam(
            key: key, title: title, unit: "mm", display: .radiusOfCurvature,
            help: String(localized: "Radius of curvature; ∞ for a plane. Stored as curvature c = 1/R."), path: path)
    }
    static let radius = radius(path: { .curvature(surface: $0) })
    static let conic = ShapeParam(
        key: "conic", title: String(localized: "Conic"), unit: "", help: String(localized: "Conic constant k: 0 sphere, −1 paraboloid, < −1 hyperboloid."),
        path: { .conic(surface: $0) })
    static func normRadius(_ key: String = "norm_radius") -> ShapeParam {
        ShapeParam(
            key: key, title: String(localized: "Norm radius"), unit: "mm",
            help: String(localized: "Normalization radius r_norm: the polynomial is defined for r ≤ r_norm. Usually the clear semi-diameter."),
            path: { .shapeParam(surface: $0, parameter: .normRadius) })
    }

    static func shapeCoefficient(_ set: CoefficientSet) -> @Sendable (SurfaceID, Int) -> ParamPath {
        { .shapeCoefficient(surface: $0, set: set, index: $1) }
    }
    static func limit(_ set: CoefficientSet) -> @Sendable (SurfaceShape) -> Int {
        { set.maxCount(for: $0) ?? 0 }
    }

    /// Unicode subscript and superscript digits, with a sign.
    static func sub(_ n: Int) -> String { script(n, digits: ["₀", "₁", "₂", "₃", "₄", "₅", "₆", "₇", "₈", "₉"], minus: "₋") }
    static func superscript(_ n: Int) -> String { script(n, digits: ["⁰", "¹", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹"], minus: "⁻") }
    static func script(_ n: Int, digits: [String], minus: String) -> String {
        (n < 0 ? minus : "") + String(abs(n)).compactMap { $0.wholeNumberValue.map { digits[$0] } }.joined()
    }
    static func mmPower(_ p: Int) -> String { p == 0 ? "" : p == 1 ? "mm" : "mm" + superscript(p) }

    /// Even axis polynomial of a toroid or biconic: `A₄ x⁴`, `B₆ y⁶`, …
    static func axisList(_ axis: String, set: CoefficientSet, letter: String) -> CoefficientList {
        CoefficientList(
            key: set.rawValue, title: String(localized: "\(axis.uppercased()) Polynomial", locale: NumberDisplay.locale), term: { k, _ in "\(letter)\(sub(2 * k + 4))" },
            meaning: { k, _ in axis + superscript(2 * k + 4) }, unit: { mmPower(-(2 * $0 + 3)) },
            path: shapeCoefficient(set), maxCount: limit(set))
    }

    /// A name for Zernike term `(n, m)`.
    public static func zernikeName(_ t: ZernikeTerm) -> String {
        let m = abs(t.m)
        let axis = t.m > 0 ? " x" : t.m < 0 ? " y" : ""
        let name: String? =
            switch (t.n, m) {
            case (0, 0): String(localized: "piston")
            case (1, 1): String(localized: "tilt")
            case (2, 0): String(localized: "defocus")
            case (2, 2): String(localized: "astigmatism")
            case (3, 1): String(localized: "coma")
            case (3, 3): String(localized: "trefoil")
            case (4, 0): String(localized: "spherical")
            case (4, 2): String(localized: "2nd astigmatism")
            case (4, 4): String(localized: "tetrafoil")
            case (5, 1): String(localized: "2nd coma")
            case (5, 3): String(localized: "2nd trefoil")
            case (5, 5): String(localized: "pentafoil")
            case (6, 0): String(localized: "2nd spherical")
            case (8, 0): String(localized: "3rd spherical")
            default: nil
            }
        if let name { return name + (m == 0 ? "" : (t.n == 1 || t.n == 3 || t.n == 5 ? axis : t.m > 0 ? " 0°" : " 45°")) }
        return "n\(t.n) m\(t.m)"
    }

    // MARK: Descriptors

    public static let all: [SurfaceTypeDescriptor] = [
        SurfaceTypeDescriptor(
            id: "plane", kind: .plane, title: String(localized: "Plane"), symbol: "rectangle.portrait", group: .spherical,
            summary: String(localized: "A flat surface."), sections: []),
        SurfaceTypeDescriptor(
            id: "conic", kind: .conic, title: String(localized: "Sphere / Conic"), symbol: "circle.lefthalf.filled", group: .spherical,
            summary: String(localized: "Sphere or conic of revolution."),
            sections: [ParamSection(title: String(localized: "Shape"), params: [radius, conic])]),
        SurfaceTypeDescriptor(
            id: "even_asphere", kind: .evenAsphere, title: String(localized: "Even Asphere"), symbol: "waveform.path", group: .aspheric,
            summary: String(localized: "Conic plus even polynomial terms A₄r⁴ + A₆r⁶ + …"),
            sections: [
                ParamSection(title: String(localized: "Base Conic"), params: [radius, conic]),
                ParamSection(
                    title: String(localized: "Polynomial"),
                    coefficients: CoefficientList(
                        key: "coefficients", title: String(localized: "Coefficients"), term: { k, _ in "A\(sub(2 * k + 4))" },
                        meaning: { k, _ in "r" + superscript(2 * k + 4) }, unit: { mmPower(-(2 * $0 + 3)) },
                        path: { .asphere(surface: $0, index: $1) }, maxCount: { _ in 10 })),
            ]),
        SurfaceTypeDescriptor(
            id: "odd_asphere", kind: .oddAsphere, title: String(localized: "Odd Asphere"), symbol: "waveform.path.ecg", group: .aspheric,
            summary: String(localized: "Conic plus all powers of r: β₁r + β₂r² + β₃r³ + … A nonzero β₁ is a cone at the vertex."),
            sections: [
                ParamSection(title: String(localized: "Base Conic"), params: [radius, conic]),
                ParamSection(
                    title: String(localized: "Polynomial"),
                    coefficients: CoefficientList(
                        key: "coefficients", title: String(localized: "Coefficients"), term: { k, _ in "β\(sub(k + 1))" },
                        meaning: { k, _ in k == 0 ? "r" : "r" + superscript(k + 1) }, unit: { mmPower(-$0) },
                        path: shapeCoefficient(.odd), maxCount: limit(.odd)),
                    footer: String(localized: "The paraxial curvature is c + 2β₂; β₁ has no first-order meaning.")),
            ]),
        SurfaceTypeDescriptor(
            id: "q_con", kind: .qCon, title: String(localized: "Q-Type (Conic)"), symbol: "q.circle", group: .aspheric,
            summary: String(localized: "Forbes conic-based asphere: conic plus u⁴ Σ aₘ Qₘᶜᵒⁿ(u²), u = r/r_norm. Keeps the vertex curvature."),
            sections: [
                ParamSection(title: String(localized: "Base Conic"), params: [radius, conic, normRadius()]),
                ParamSection(
                    title: String(localized: "Q Polynomial"),
                    coefficients: CoefficientList(
                        key: "coefficients", title: String(localized: "Coefficients"), term: { k, _ in "a\(sub(k))" },
                        meaning: { k, _ in "u⁴Q\(sub(k))ᶜᵒⁿ" }, unit: { _ in "mm" }, path: shapeCoefficient(.q),
                        maxCount: limit(.q))),
            ]),
        SurfaceTypeDescriptor(
            id: "q_bfs", kind: .qBfs, title: String(localized: "Q-Type (Best-Fit Sphere)"), symbol: "q.square", group: .aspheric,
            summary: String(localized: "Forbes slope-orthogonal departure from a best-fit sphere: u²(1−u²) Σ aₘ Qₘᵇᶠˢ(u²) / √(1−c²r²)."),
            sections: [
                ParamSection(title: String(localized: "Best-Fit Sphere"), params: [radius, normRadius()]),
                ParamSection(
                    title: String(localized: "Q Polynomial"),
                    coefficients: CoefficientList(
                        key: "coefficients", title: String(localized: "Coefficients"), term: { k, _ in "a\(sub(k))" },
                        meaning: { k, _ in "Q\(sub(k))ᵇᶠˢ" }, unit: { _ in "mm" }, path: shapeCoefficient(.q),
                        maxCount: limit(.q)),
                    footer: String(localized: "Vertex curvature c_bfs + 2Σaₘ Qₘ(0)/r_norm².")),
            ]),
        SurfaceTypeDescriptor(
            id: "xy_polynomial", kind: .xyPolynomial, title: String(localized: "XY Polynomial"), symbol: "square.grid.3x3", group: .freeform,
            summary: String(localized: "Freeform: conic plus Σ C(xᵐyⁿ) Xᵐ Yⁿ with X = x/r_norm, Y = y/r_norm; degrees 1 to 10."),
            sections: [
                ParamSection(title: String(localized: "Base Conic"), params: [radius, conic, normRadius()]),
                ParamSection(
                    title: String(localized: "XY Terms"),
                    coefficients: CoefficientList(
                        key: "coefficients", title: String(localized: "Coefficients"),
                        term: { k, _ in XYTerm(index: k).map { "C(\($0.monomial))" } ?? "C\(k)" },
                        meaning: { k, _ in XYTerm(index: k).map { String(localized: "degree \($0.degree)", locale: NumberDisplay.locale) } ?? "" }, unit: { _ in "mm" },
                        path: shapeCoefficient(.xy), maxCount: limit(.xy), sparse: true)),
            ],
            preview: .freeform),
        SurfaceTypeDescriptor(
            id: "zernike_sag", kind: .zernikeSag, title: String(localized: "Zernike Sag"), symbol: "circle.hexagongrid", group: .freeform,
            summary: String(localized: "Freeform: conic plus Σ cⱼ Zⱼ(ρ, θ), ρ = r/r_norm, θ from +x. Sag coefficients in mm, piston and tilt kept."),
            sections: [
                ParamSection(
                    title: String(localized: "Base Conic"), params: [radius, conic, normRadius()],
                    choices: [
                        ShapeChoice(
                            key: "ordering", title: String(localized: "Ordering"),
                            options: [("fringe", String(localized: "Fringe (37 terms)")), ("standard", String(localized: "Standard / Noll (45 terms)"))],
                            help: String(localized: "Fringe terms are unnormalized; Standard (Noll) terms are normalized."))
                    ]),
                ParamSection(
                    title: String(localized: "Zernike Terms"),
                    coefficients: CoefficientList(
                        key: "coefficients", title: String(localized: "Coefficients"), term: { k, _ in "Z\(sub(k + 1))" },
                        meaning: { k, shape in
                            guard case .zernikeSag(_, _, _, let o, _) = shape, let t = ZernikeTerm(j: k + 1, ordering: o) else { return "" }
                            return zernikeName(t)
                        },
                        unit: { _ in "mm" }, path: shapeCoefficient(.zernike), maxCount: limit(.zernike), sparse: true)),
            ],
            preview: .freeform),
        SurfaceTypeDescriptor(
            id: "toroid", kind: .toroid, title: String(localized: "Toroid"), symbol: "capsule", group: .anamorphic,
            summary: String(localized: "The y profile (conic plus even terms) rotated about an axis parallel to y at the distance R_x."),
            sections: [
                ParamSection(
                    title: String(localized: "Y Profile"),
                    params: [
                        radius("curvature_y", String(localized: "Radius y"), path: { .curvature(surface: $0) }),
                        ShapeParam(
                            key: "conic_y", title: String(localized: "Conic y"), unit: "", help: String(localized: "Conic constant of the y profile."),
                            path: { .shapeParam(surface: $0, parameter: .conicY) }),
                    ],
                    coefficients: axisList("y", set: .yAsphere, letter: "B")),
                ParamSection(
                    title: String(localized: "Rotation"),
                    params: [radius("curvature_x", String(localized: "Radius x"), path: { .shapeParam(surface: $0, parameter: .curvatureX) })],
                    footer: String(localized: "Radius x is the distance from the vertex to the axis of rotation; ∞ makes a y cylinder.")),
            ],
            preview: .anamorphic),
        SurfaceTypeDescriptor(
            id: "biconic", kind: .biconic, title: String(localized: "Biconic"), symbol: "oval", group: .anamorphic,
            summary: String(localized: "Independent conics in x and y with even axis polynomials. A cylinder is a biconic with one plane axis."),
            sections: [
                ParamSection(
                    title: String(localized: "X Section"),
                    params: [
                        radius("curvature_x", String(localized: "Radius x"), path: { .shapeParam(surface: $0, parameter: .curvatureX) }),
                        ShapeParam(
                            key: "conic_x", title: String(localized: "Conic x"), unit: "", help: String(localized: "Conic constant in x."),
                            path: { .shapeParam(surface: $0, parameter: .conicX) }),
                    ],
                    coefficients: axisList("x", set: .xAsphere, letter: "A")),
                ParamSection(
                    title: String(localized: "Y Section"),
                    params: [
                        radius("curvature_y", String(localized: "Radius y"), path: { .curvature(surface: $0) }),
                        ShapeParam(
                            key: "conic_y", title: String(localized: "Conic y"), unit: "", help: String(localized: "Conic constant in y."),
                            path: { .shapeParam(surface: $0, parameter: .conicY) }),
                    ],
                    coefficients: axisList("y", set: .yAsphere, letter: "B")),
            ],
            preview: .anamorphic),
        SurfaceTypeDescriptor(
            id: "diffractive", kind: .diffractive, title: String(localized: "Diffractive"), symbol: "rainbow", group: .diffractive,
            summary: String(localized: "A fixed-period phase Φ = Σ Aᵢ ρ²ⁱ (order +1, radians) on a plane, conic or even-asphere base."),
            sections: [
                ParamSection(
                    title: String(localized: "Base Shape"), params: [radius("base.curvature", path: { .curvature(surface: $0) }), conicAt("base.conic")],
                    applies: { if case .diffractive(let b, _) = $0 { return b.kind != .plane }; return false }),
                ParamSection(
                    title: String(localized: "Base Polynomial"),
                    coefficients: CoefficientList(
                        key: "base.coefficients", title: String(localized: "Coefficients"), term: { k, _ in "A\(sub(2 * k + 4))" },
                        meaning: { k, _ in "r" + superscript(2 * k + 4) }, unit: { mmPower(-(2 * $0 + 3)) },
                        path: { .asphere(surface: $0, index: $1) }, maxCount: { _ in 10 }),
                    applies: { if case .diffractive(let b, _) = $0 { return b.kind == .evenAsphere }; return false }),
                ParamSection(
                    title: String(localized: "Phase"),
                    params: [normRadius("phase.norm_radius")],
                    coefficients: CoefficientList(
                        key: "phase.coefficients", title: String(localized: "Coefficients"), term: { k, _ in "A\(sub(k + 1))" },
                        meaning: { k, _ in "ρ" + superscript(2 * (k + 1)) }, unit: { _ in "rad" },
                        path: shapeCoefficient(.phase), maxCount: limit(.phase)),
                    footer: String(localized: "A focusing phase has negative A₁. Coefficients describe order +1 and stay fixed when the wavelength or order changes.")),
                ParamSection(
                    title: String(localized: "Orders"),
                    params: [
                        ShapeParam(
                            key: "phase.design_order", title: String(localized: "Design order"), unit: "", display: .integer,
                            help: String(localized: "The order the structure is designed for (nonzero). Metadata: it does not rescale the phase.")),
                        ShapeParam(
                            key: "phase.design_wavelength_um", title: String(localized: "Design λ"), unit: "µm",
                            help: String(localized: "Design wavelength λ₀. Metadata: it does not rescale the phase.")),
                        ShapeParam(
                            key: "phase.trace_order", title: String(localized: "Trace order"), unit: "", display: .integer,
                            help: String(localized: "The order rays follow; 0 is ordinary refraction or reflection.")),
                    ],
                    footer: String(localized: "Orders are discrete and never optimization variables.")),
            ],
            preview: .diffractive, orderEfficiency: true),
        SurfaceTypeDescriptor(
            id: "lens_array", kind: .lensArray, title: String(localized: "Lens Array"), symbol: "circle.grid.3x3", group: .special,
            summary: String(localized: "A rectangular grid of identical lenslets, the central one on the vertex. A cylindrical array has a pitch and radius in one axis only."),
            sections: [
                ParamSection(
                    title: String(localized: "Lenslets"),
                    params: [
                        pitch("x"), pitch("y"),
                        lensletRadius("x", .curvatureX), lensletRadius("y", .curvatureY),
                    ],
                    footer: String(localized: "A pitch of 0 leaves that axis unsegmented, and it is then flat (radius ∞)."))
            ],
            preview: .anamorphic),
        SurfaceTypeDescriptor(
            id: "paraxial", kind: .paraxial, title: String(localized: "Ideal Lens"), symbol: "lines.measurement.horizontal", group: .special,
            summary: String(localized: "A thin, aberration-free lens of the given focal length."),
            sections: [
                ParamSection(
                    title: String(localized: "Ideal Lens"),
                    params: [
                        ShapeParam(
                            key: "focal_length", title: String(localized: "Focal length"), unit: "mm", help: String(localized: "Focal length of the ideal lens."),
                            path: { .paraxialFocalLength(surface: $0) })
                    ])
            ],
            preview: .idealLens),
        SurfaceTypeDescriptor(
            id: "coordinate_break", kind: .coordinateBreak, title: String(localized: "Coordinate Break"), symbol: "move.3d", group: .special,
            summary: String(localized: "Changes the coordinate frame only: decenters, then tilts (or the reverse)."), sections: [],
            placementFirst: true, preview: .coordinateBreak),
    ]

    /// Lenslet spacing along `axis` ("x" or "y"); 0 = unsegmented.
    static func pitch(_ axis: String) -> ShapeParam {
        ShapeParam(
            key: "pitch_\(axis)",
            title: axis == "x" ? String(localized: "Pitch x") : String(localized: "Pitch y"), unit: "mm",
            help: axis == "x"
                ? String(localized: "Lenslet spacing along x; 0 leaves x unsegmented and flat.")
                : String(localized: "Lenslet spacing along y; 0 leaves y unsegmented and flat."),
            zeroDetail: String(localized: "unsegmented", comment: "a lens-array axis with pitch 0"))
    }

    /// Lenslet radius of curvature along `axis` (stored as curvature).
    static func lensletRadius(_ axis: String, _ p: ShapeParameter) -> ShapeParam {
        var r = radius(
            "curvature_\(axis)", axis == "x" ? String(localized: "Radius x") : String(localized: "Radius y"),
            path: { .shapeParam(surface: $0, parameter: p) })
        r.help = String(localized: "Lenslet radius of curvature; ∞ for flat. Stored as curvature c = 1/R.")
        return r
    }

    static func conicAt(_ key: String) -> ShapeParam {
        var c = conic
        c.key = key
        return c
    }

    public static func descriptor(for shape: SurfaceShape) -> SurfaceTypeDescriptor { descriptor(for: shape.kind) }

    public static func descriptor(for kind: SurfaceShape.Kind) -> SurfaceTypeDescriptor {
        all.first { $0.kind == kind } ?? all[0]
    }

    /// The type menu: groups in order, each with its types and presets.
    public static var menu: [(group: SurfaceTypeGroup, choices: [SurfaceTypeChoice])] {
        SurfaceTypeGroup.allCases.map { g in
            var choices = all.filter { $0.group == g }.map { SurfaceTypeChoice.kind($0.kind) }
            if g == .anamorphic { choices += [.cylinder(.x), .cylinder(.y)] }
            return (g, choices)
        }
    }

    public static func title(of choice: SurfaceTypeChoice) -> String {
        switch choice {
        case .kind(let k): descriptor(for: k).title
        case .cylinder(.x): String(localized: "Cylinder (power in x)")
        case .cylinder(.y): String(localized: "Cylinder (power in y)")
        }
    }

    public static func symbol(of choice: SurfaceTypeChoice) -> String {
        switch choice {
        case .kind(let k): descriptor(for: k).symbol
        case .cylinder: "cylinder"
        }
    }

    /// The menu entry a shape is: a cylinder shows as its preset.
    public static func choice(for shape: SurfaceShape) -> SurfaceTypeChoice {
        shape.cylinderAxis.map(SurfaceTypeChoice.cylinder) ?? .kind(shape.kind)
    }

    // MARK: JSON access

    /// The shape in its model JSON form.
    public static func json(_ shape: SurfaceShape) -> JSONValue { (try? JSONValue.from(shape)) ?? .null }

    /// The JSON value at a dotted key path (`phase.norm_radius`).
    public static func value(_ shape: SurfaceShape, at key: String) -> JSONValue? {
        key.split(separator: ".").reduce(Optional(json(shape))) { j, k in j?[String(k)] }
    }

    /// The shape with the value at a dotted key path replaced, or `nil` when
    /// the model does not accept the result (unknown key, wrong type).
    public static func shape(_ shape: SurfaceShape, setting key: String, to value: JSONValue) -> SurfaceShape? {
        func set(_ j: JSONValue, _ path: ArraySlice<Substring>) -> JSONValue? {
            guard case .object(var o) = j, let first = path.first else { return nil }
            if path.count == 1 {
                o[String(first)] = value
            } else {
                guard let inner = o[String(first)], let changed = set(inner, path.dropFirst()) else { return nil }
                o[String(first)] = changed
            }
            return .object(o)
        }
        guard let changed = set(json(shape), key.split(separator: ".")[...]) else { return nil }
        guard let new = try? changed.decode(SurfaceShape.self) else { return nil }
        // An unsegmented lens-array axis must be flat: a pitch of 0 flattens it.
        if case .lensArray(let px, let py, let cx, let cy) = new, key == "pitch_x" || key == "pitch_y" {
            return .lensArray(pitchX: px, pitchY: py, curvatureX: px == 0 ? 0 : cx, curvatureY: py == 0 ? 0 : cy)
        }
        return new
    }

    /// Display value of a parameter (a radius for a curvature).
    public static func displayValue(_ p: ShapeParam, in shape: SurfaceShape) -> Double? {
        guard let v = value(shape, at: p.key)?.nf else { return nil }
        return p.display == .radiusOfCurvature ? RadiusDisplay.radius(fromCurvature: v) : v
    }

    /// Parses entered text for a parameter into its stored JSON value.
    public static func storedValue(_ p: ShapeParam, text: String) -> Result<JSONValue, LensValueParser.Failure> {
        switch p.display {
        case .radiusOfCurvature: LensValueParser.curvature(fromRadiusText: text).map { .number($0) }
        case .value: LensValueParser.finite(text).map { .number($0) }
        case .integer:
            LensValueParser.finite(text).flatMap { v in
                v.rounded() == v && abs(v) <= Double(Int32.max)
                    ? .success(.integer(Int64(v))) : .failure(.mustBeWhole)
            }
        }
    }

    /// Coefficients of a list on a shape.
    public static func coefficients(_ list: CoefficientList, in shape: SurfaceShape) -> [Double] {
        value(shape, at: list.key)?.nfArray ?? []
    }

    // MARK: Previews

    /// The half-width a preview covers: the clear semi-diameter, else the
    /// normalisation radius, else 10 mm.
    public static func previewRadius(_ shape: SurfaceShape, semiDiameter: Double?) -> Double {
        if let h = semiDiameter, h > 0, h.isFinite { return h }
        if let r = shape.normRadius, r > 0 { return r }
        if case .diffractive(_, let p) = shape, p.normRadius > 0 { return p.normRadius }
        return 10
    }

    /// Sag profile points `(t, z)` from −h to h along x or y, or `nil`.
    public static func profile(
        _ shape: SurfaceShape, semiDiameter h: Double, axis: SurfaceShape.CylinderAxis = .y, samples: Int = 64
    ) -> [(Double, Double)]? {
        guard h > 0, h.isFinite else { return nil }
        var out: [(Double, Double)] = []
        for t in ShapeSag.profilePositions(shape, halfWidth: h, axis: axis, samples: samples) {
            let z = axis == .y ? ShapeSag.sag(shape, x: 0, y: t) : ShapeSag.sag(shape, x: t, y: 0)
            guard let z, z.isFinite else { continue }
            out.append((t, z))
        }
        return out.count > 2 ? out : nil
    }

    /// A `n × n` grid of the departure from the base conic over the disk of
    /// radius `h` (row-major, y up from the last row); `nil` outside.
    public static func departureMap(_ shape: SurfaceShape, semiDiameter h: Double, n: Int = 40) -> [Double?] {
        (0..<(n * n)).map { k in
            let i = k % n, j = k / n
            let x = -h + 2 * h * (Double(i) + 0.5) / Double(n)
            let y = h - 2 * h * (Double(j) + 0.5) / Double(n)
            guard x * x + y * y <= h * h else { return nil }
            return ShapeSag.departure(shape, x: x, y: y)
        }
    }
}

extension SurfaceShape {
    /// Toroids and biconics: different x and y sections.
    public var isAnamorphic: Bool { kind == .toroid || kind == .biconic }

    /// The curved axis of a lens array whose lenslets are cylindrical (the
    /// other axis flat), shown like a cylinder's; `nil` otherwise.
    public var lensArrayPoweredAxis: CylinderAxis? {
        guard case .lensArray(_, _, let cx, let cy) = geometry else { return nil }
        if cy == 0 && cx != 0 { return .x }
        if cx == 0 && cy != 0 { return .y }
        return nil
    }
}
