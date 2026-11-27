// Reading the beam analyses' results (docs/LASER_BEAM.md §3–4, docs/RESULTS.md)
// for the views: per-axis metrics with their Monte Carlo σ, the fluence map,
// the sections and the caustic series. Every key is read defensively: a
// missing or null value shows as "—".

import type { AnalysisResult, Json, JsonObject } from '@/engine/types'
import { t } from '@/i18n'
import { nf, sig } from '@/model/format'
import { arr, buffer, isObj, obj } from '@/views/results/common'
import type { Grid } from '../maps/heatScale'

export type MetricKey = 'fwhm' | 'width_1e2' | 'width_90' | 'd4sigma' | 'edge_10_90'
/** The table's rows, in order. */
export const METRIC_ROWS: MetricKey[] = ['fwhm', 'width_1e2', 'width_90', 'd4sigma', 'edge_10_90']
/** The caustic's selectable widths. */
export const WIDTH_METRICS: Exclude<MetricKey, 'edge_10_90'>[] = ['fwhm', 'width_1e2', 'width_90', 'd4sigma']

const num = (v: Json | undefined): number | null => {
  const x = nf(v)
  return Number.isFinite(x) ? x : null
}

/** A value and its σ: a number with the σ in `sigma_<axis>`, or (newer
 *  engines) an object `{value, sigma}`. */
export interface Estimate {
  value: number | null
  sigma: number | null
  /** The cell an edge was measured on (mm); below twice it the edge is
   *  resolution-limited and shows as "≤ 2 × cell". */
  resolution?: number | null
}

/** A scalar result key that may be a number, `{value|estimate, sigma}`, or a
 *  number with `<key>_sigma` / `sigma_<key>` beside it. */
export function estimate(j: JsonObject, key: string): Estimate {
  const v = j[key]
  const o = obj(v)
  if (o) return { value: num(o.value ?? o.estimate ?? o.mean), sigma: num(o.sigma) }
  return { value: num(v), sigma: num(j[`${key}_sigma`] ?? j[`sigma_${key}`]) }
}

export interface AxisMetrics {
  centroid: Estimate
  fwhm: Estimate
  width_1e2: Estimate
  width_90: Estimate
  d4sigma: Estimate
  /** [low side, high side]. */
  edge: [Estimate, Estimate]
}

export function axisMetrics(m: Json | undefined, s: Json | undefined): AxisMetrics {
  const mo = obj(m) ?? {}, so = obj(s) ?? {}
  const e = (k: string): Estimate => ({ value: num(mo[k]), sigma: num(so[k]) })
  const ev = arr(mo.edge_10_90), es = arr(so.edge_10_90), er = arr(mo.edge_resolution)
  return {
    centroid: e('centroid'),
    fwhm: e('fwhm'),
    width_1e2: e('width_1e2'),
    width_90: e('width_90'),
    d4sigma: e('d4sigma'),
    edge: [
      { value: num(ev[0]), sigma: num(es[0]), resolution: num(er[0]) },
      { value: num(ev[1]), sigma: num(es[1]), resolution: num(er[1]) },
    ],
  }
}

/** A length in mm with digits that fit its σ (at most 4 significant). */
export function mmText(v: number | null): string {
  if (v === null) return '—'
  const a = Math.abs(v)
  const d = a >= 100 ? 1 : a >= 10 ? 2 : a >= 0.1 ? 3 : 4
  return v.toFixed(d).replace(/^-/, '−')
}

/** An edge width: "≤ 2 × cell" when it is narrower than twice the cell it
 *  was measured on (resolution-limited), else its value. */
export function edgeText(e: Estimate): string {
  const r = e.resolution
  if (e.value !== null && r != null && r > 0 && e.value < 2 * r) return `≤ ${mmText(2 * r)}`
  return mmText(e.value)
}
/** "± 0.012" for a σ (two significant digits), or "". */
export const sigmaText = (s: number | null) => (s === null || !(s > 0) ? '' : `± ${sig(s, 2)}`)

export interface BeamProfileData {
  x: AxisMetrics
  y: AxisMetrics
  peak: Estimate
  plateau: Estimate
  uniformityRms: number | null
  noiseRms: number | null
  pulseMj: number | null
  transmittedMj: number | null
  transmittedFraction: number | null
  averagePowerW: number | null
  clipped: number | null
  plane: { surface: number | null; distanceMm: number | null }
  map: Grid | null
  sectionX: { x: number[]; y: ArrayLike<number> } | null
  sectionY: { x: number[]; y: ArrayLike<number> } | null
  profileX: { x: number[]; y: ArrayLike<number> } | null
  profileY: { x: number[]; y: ArrayLike<number> } | null
}

const range = (v: Json | undefined): [number, number] | null => {
  const a = arr(v).map(num)
  return a.length === 2 && a[0] !== null && a[1] !== null && a[1] > a[0] ? [a[0], a[1]] : null
}

/** Cell centres of n cells spanning `r`. */
export function centres(r: [number, number], n: number): number[] {
  const w = (r[1] - r[0]) / n
  return Array.from({ length: n }, (_, i) => r[0] + (i + 0.5) * w)
}

function line(r: AnalysisResult, name: string, span: [number, number] | null) {
  const b = buffer(r, name)
  if (!b || !span || b.length < 2) return null
  return { x: centres(span, b.length), y: b }
}

export const acceptsBeamProfile = (j: JsonObject) => isObj(j.x) && isObj(j.y)
export const acceptsBeamCaustic = (j: JsonObject) => Array.isArray(j.points)

export function readBeamProfile(r: AnalysisResult): BeamProfileData {
  const j = r.json
  const m = obj(j.map) ?? {}
  const p = obj(j.profiles) ?? {}
  const u = obj(j.uniformity) ?? {}
  const en = obj(j.energy) ?? {}
  const rays = obj(j.rays) ?? {}
  const plane = obj(j.plane) ?? {}
  const xr = range(m.x_range), yr = range(m.y_range)
  const [nx, ny] = arr(m.n).map(nf)
  const fl = buffer(r, 'fluence')
  const map: Grid | null =
    fl && xr && yr && nx > 0 && ny > 0 && fl.length >= nx * ny ? { nx, ny, values: Array.from({ length: nx * ny }, (_, k) => fl[k]), x: xr, y: yr } : null
  return {
    x: axisMetrics(j.x, j.sigma_x),
    y: axisMetrics(j.y, j.sigma_y),
    peak: estimate(j, 'peak_fluence'),
    plateau: estimate(j, 'plateau_fluence'),
    uniformityRms: num(u.rms),
    noiseRms: num(u.noise_rms),
    pulseMj: num(en.pulse_mj),
    transmittedMj: num(en.transmitted_mj),
    transmittedFraction: num(en.transmitted_fraction),
    averagePowerW: num(en.average_power_w),
    clipped: num(rays.clipped),
    plane: { surface: num(plane.surface), distanceMm: num(plane.distance_mm) },
    map,
    sectionX: line(r, 'section_x', xr),
    sectionY: line(r, 'section_y', yr),
    profileX: line(r, 'profile_x', range(p.x_range) ?? xr),
    profileY: line(r, 'profile_y', range(p.y_range) ?? yr),
  }
}

/** "the image", "surface 3", "the image + 300 mm". */
export function planeText(plane: { surface: number | null; distanceMm: number | null }, imageIndex: number): string {
  const s = plane.surface
  const base = s === null || s === imageIndex ? t('beam.profile.image') : s === 0 ? t('beam.profile.nearField') : t('beam.profile.surface', { n: s })
  const d = plane.distanceMm
  return d ? t('beam.profile.after', { plane: base, distance: distanceText(d) }) : base
}

/** A distance in mm, in m from 1 m. */
export function distanceText(mm: number): string {
  return Math.abs(mm) >= 1000 ? `${sig(mm / 1000, 4)} m` : `${sig(mm, 4)} mm`
}

/** Fluence in mJ/cm², in J/cm² from 10 J/cm². */
export function fluenceText(v: number | null): string {
  if (v === null) return '—'
  return Math.abs(v) >= 10000 ? `${sig(v / 1000, 3)} J/cm²` : `${sig(v, 4)} mJ/cm²`
}

/** Scales the integrated profile (mJ/mm) to the section's peak, so both share one axis. */
export function scaledTo(profile: ArrayLike<number>, section: ArrayLike<number>): number[] {
  let pm = 0, sm = 0
  for (let i = 0; i < profile.length; i++) if (Number.isFinite(profile[i])) pm = Math.max(pm, profile[i])
  for (let i = 0; i < section.length; i++) if (Number.isFinite(section[i])) sm = Math.max(sm, section[i])
  const k = pm > 0 ? sm / pm : 0
  return Array.from(profile, (v) => v * k)
}

// MARK: Caustic

export interface CausticSeries {
  /** Distances in the axis unit (m when the end is at least 1 m). */
  d: number[]
  unit: 'mm' | 'm'
  x: number[]
  y: number[]
}

export function readCaustic(r: AnalysisResult, metric: Exclude<MetricKey, 'edge_10_90'>): CausticSeries {
  const pts = arr(r.json.points).filter(isObj)
  const dmm = pts.map((p) => nf(p.distance_mm))
  const far = Math.max(0, ...dmm.filter(Number.isFinite).map(Math.abs))
  const unit = far >= 1000 ? 'm' : 'mm'
  const get = (p: JsonObject, ax: 'x' | 'y') => num(obj(p[ax])?.[metric]) ?? NaN
  return {
    d: dmm.map((v) => (unit === 'm' ? v / 1000 : v)),
    unit,
    x: pts.map((p) => get(p, 'x')),
    y: pts.map((p) => get(p, 'y')),
  }
}

/** The smallest finite value and its index, or null. */
export function minimum(vs: number[]): { k: number; v: number } | null {
  let best: { k: number; v: number } | null = null
  vs.forEach((v, k) => Number.isFinite(v) && (!best || v < best.v) && (best = { k, v }))
  return best
}
