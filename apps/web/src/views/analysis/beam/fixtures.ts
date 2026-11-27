// Hand-made beam results shaped by docs/LASER_BEAM.md §3 (the metrics are the
// excimer_relay sample's at the image, rounded), for beam.test.tsx and
// results.test.tsx.
import type { AnalysisResult, JsonObject, TypedArray } from '@/engine/types'
import type { System } from '@/model/system'
import { defaultLaserBeam } from '@/model/beam'

export const system = {
  name: 'beam',
  notes: '',
  aperture: { type: 'object_space_na', value: 0.0015 },
  fields: { kind: 'object_height', fields: [{ x: 0, y: 0, weight: 1 }] },
  wavelengths: { wavelengths: [{ um: 0.248, weight: 1 }], primary: 0 },
  surfaces: [{}, {}, {}],
  stop: 1,
  laser_beam: defaultLaserBeam(),
} as unknown as System

function result(analysis: string, json: JsonObject, buffers: Record<string, TypedArray> = {}, shapes?: Record<string, number[]>): AnalysisResult {
  return { json, buffers, shapes, runInfo: { snapshot_hash: 'h', analysis, settings: {}, backend: 'cpu_reference', warnings: [] } }
}

const axis = (fwhm: number) => ({ centroid: 0, fwhm, width_1e2: fwhm * 1.053, width_90: fwhm * 0.895, d4sigma: fwhm * 1.15, edge_10_90: [0.89, 0.92] })
const sigma = { centroid: 0.005, fwhm: 0.0099, width_1e2: 0.0056, width_90: 0.0031, d4sigma: 0.0037, edge_10_90: [0.025, 0.027] }

const nx = 20, ny = 10
const flat = (n: number, w: number) => Float64Array.from({ length: n }, (_, i) => (Math.abs(i + 0.5 - n / 2) < w / 2 ? 705 : 0))
const fluence = new Float64Array(nx * ny)
for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) fluence[j * nx + i] = Math.abs(i + 0.5 - nx / 2) < 7 && Math.abs(j + 0.5 - ny / 2) < 3.5 ? 705 : 0

export const beamProfile = result(
  'beam_profile',
  {
    plane: { surface: 2, distance_mm: 0, wavelength_um: 0.248 },
    rays: { launched: 1000000, arrived: 1000000, clipped: 0, lost: 0 },
    energy: { pulse_mj: 500, transmitted_mj: 499.99, transmitted_fraction: 0.99998, average_power_w: null },
    x: axis(12.0099),
    y: axis(5.9962),
    sigma_x: sigma,
    sigma_y: sigma,
    peak_fluence: 712.4,
    peak_fluence_sigma: 1.3,
    max_pixel_fluence: 854.65,
    plateau_fluence: 705.34,
    uniformity: { peak_to_valley: 0.367, rms: 0.0471, noise_rms: 0.0468, pixels: 1404 },
    map: { n: [nx, ny], x_range: [-9, 9], y_range: [-4.5, 4.5] },
    profiles: { n: [2 * nx, 2 * ny], x_range: [-9, 9], y_range: [-4.5, 4.5] },
  },
  { fluence, section_x: flat(nx, 14), section_y: flat(ny, 7), profile_x: flat(2 * nx, 28), profile_y: flat(2 * ny, 14) },
  { fluence: [ny, nx] },
)

export const beamCaustic = result('beam_caustic', {
  surface: 0,
  wavelength_um: 0.248,
  rays: { launched: 200000, arrived: 200000, clipped: 0, lost: 0 },
  energy: { pulse_mj: 500, transmitted_mj: 500, transmitted_fraction: 1, average_power_w: null },
  points: [0, 10000, 20000, 30000].map((d) => ({ distance_mm: d, x: axis(Math.hypot(24, d * 0.001)), y: axis(Math.hypot(12, d * 0.003)) })),
})

export const FIXTURES: [string, AnalysisResult][] = [
  ['beam_profile', beamProfile],
  ['beam_caustic', beamCaustic],
]
