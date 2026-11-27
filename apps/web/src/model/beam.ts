// The optional laser beam source of a system (`system.laser_beam`,
// docs/LASER_BEAM.md §1): plain JSON edits, like the rest of the model.
// Only the beam analyses read it; a system without it stays unchanged.

import type { Json, JsonObject } from '@/engine/types'
import type { System } from './system'

export type BeamAxisName = 'x' | 'y'
export type NearFieldProfile = 'flat_top' | 'super_gaussian' | 'gaussian' | 'uniform'
export type AngularProfile = 'gaussian' | 'uniform'

export interface BeamAxis extends JsonObject {
  width_mm: number
  profile: NearFieldProfile
  order: number
  divergence_mrad: number
  angular_profile: AngularProfile
  offset_mm: number
  tilt_mrad: number
}

export interface LaserBeam extends JsonObject {
  x: BeamAxis
  y: BeamAxis
  pulse_energy_mj: number
  repetition_rate_hz: number
}

export const NEAR_FIELD_PROFILES: NearFieldProfile[] = ['flat_top', 'super_gaussian', 'gaussian', 'uniform']
export const ANGULAR_PROFILES: AngularProfile[] = ['gaussian', 'uniform']

/** The analyses that read the beam (category `beam`). */
export const BEAM_ANALYSES = new Set(['beam_profile', 'beam_caustic'])
export const isBeamAnalysis = (name: string) => BEAM_ANALYSES.has(name)

const axis = (width_mm: number, divergence_mrad: number): BeamAxis => ({
  width_mm,
  profile: 'flat_top',
  order: 6,
  divergence_mrad,
  angular_profile: 'gaussian',
  offset_mm: 0,
  tilt_mrad: 0,
})

/** The engine's default beam: a KrF excimer, 24 × 12 mm flat top,
 *  1 × 3 mrad full-angle Gaussian divergence, 500 mJ. */
export const defaultLaserBeam = (): LaserBeam => ({ x: axis(24, 1), y: axis(12, 3), pulse_energy_mj: 500, repetition_rate_hz: 0 })

const num = (v: Json | undefined, d: number) => (typeof v === 'number' && Number.isFinite(v) ? v : d)

function readAxis(v: Json | undefined, d: BeamAxis): BeamAxis {
  const o = v && typeof v === 'object' && !Array.isArray(v) ? v : {}
  return {
    ...o,
    width_mm: num(o.width_mm, d.width_mm),
    profile: NEAR_FIELD_PROFILES.includes(o.profile as NearFieldProfile) ? (o.profile as NearFieldProfile) : 'flat_top',
    order: num(o.order, 6),
    divergence_mrad: num(o.divergence_mrad, d.divergence_mrad),
    angular_profile: ANGULAR_PROFILES.includes(o.angular_profile as AngularProfile) ? (o.angular_profile as AngularProfile) : 'gaussian',
    offset_mm: num(o.offset_mm, 0),
    tilt_mrad: num(o.tilt_mrad, 0),
  }
}

/** The system's beam with the engine's defaults filled in, or null without one. */
export function laserBeamOf(system: System | null | undefined): LaserBeam | null {
  const b = system?.laser_beam
  if (!b || typeof b !== 'object' || Array.isArray(b)) return null
  const d = defaultLaserBeam()
  return {
    ...b,
    x: readAxis(b.x, d.x),
    y: readAxis(b.y, d.y),
    pulse_energy_mj: num(b.pulse_energy_mj, 500),
    repetition_rate_hz: num(b.repetition_rate_hz, 0),
  }
}

export const hasLaserBeam = (system: System | null | undefined) => laserBeamOf(system) !== null

/** Adds the default beam (no-op when the system has one). */
export function addLaserBeam(s: System) {
  if (!hasLaserBeam(s)) s.laser_beam = defaultLaserBeam()
}

export function removeLaserBeam(s: System) {
  delete s.laser_beam
}

/** Sets one key of the beam (`pulse_energy_mj`, `repetition_rate_hz`) or of
 *  one axis, writing the whole beam with its defaults filled in. */
export function setBeamValue(s: System, key: 'pulse_energy_mj' | 'repetition_rate_hz', value: number): void
export function setBeamValue<K extends keyof BeamAxis>(s: System, key: K, value: BeamAxis[K], ax: BeamAxisName): void
export function setBeamValue(s: System, key: string, value: Json, ax?: BeamAxisName) {
  const b = laserBeamOf(s) ?? defaultLaserBeam()
  if (ax) b[ax] = { ...b[ax], [key]: value } as BeamAxis
  else (b as JsonObject)[key] = value
  s.laser_beam = b
}
