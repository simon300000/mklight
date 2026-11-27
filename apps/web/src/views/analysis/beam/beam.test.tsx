import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { describe, expect, it } from 'vitest'
import type { JsonObject } from '@/engine/types'
import { addLaserBeam, defaultLaserBeam, hasLaserBeam, laserBeamOf, removeLaserBeam, setBeamValue } from '@/model/beam'
import { projectFromSystem, SAMPLES, isBeamSample, isSurfaceTypeSample } from '@/model/project'
import { clone, type System } from '@/model/system'
import { useDocument } from '@/state/document'
import { LaserBeamSection } from '@/views/inspector/LaserBeamSection'
import { SettingsForm, isAdvanced } from '@/views/SettingsForm'
import { BeamMetricsTable } from './BeamProfile'
import { distanceText, edgeText, estimate, fluenceText, readBeamProfile, readCaustic } from './beam'
import { beamCaustic, beamProfile, system as beamSystem } from './fixtures'

;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const lens = () => clone(SAMPLES.find((s) => s.id === 'singlet')!.system)

async function mount(node: React.ReactNode) {
  const el = document.createElement('div')
  document.body.appendChild(el)
  const root = createRoot(el)
  await act(async () => root.render(node))
  return { el, unmount: async () => (await act(async () => root.unmount()), el.remove()) }
}

describe('laser beam model', () => {
  it('a system has no beam until one is added, with the engine defaults', () => {
    const s = lens()
    expect(hasLaserBeam(s)).toBe(false)
    addLaserBeam(s)
    expect(s.laser_beam).toEqual({
      x: { width_mm: 24, profile: 'flat_top', order: 6, divergence_mrad: 1, angular_profile: 'gaussian', offset_mm: 0, tilt_mrad: 0 },
      y: { width_mm: 12, profile: 'flat_top', order: 6, divergence_mrad: 3, angular_profile: 'gaussian', offset_mm: 0, tilt_mrad: 0 },
      pulse_energy_mj: 500,
      repetition_rate_hz: 0,
    })
  })

  it('edits one axis and round-trips through JSON', () => {
    const s = lens()
    addLaserBeam(s)
    setBeamValue(s, 'width_mm', 30, 'x')
    setBeamValue(s, 'profile', 'super_gaussian', 'y')
    setBeamValue(s, 'pulse_energy_mj', 250)
    const back = JSON.parse(JSON.stringify(s)) as System
    expect(laserBeamOf(back)).toMatchObject({ x: { width_mm: 30, divergence_mrad: 1 }, y: { width_mm: 12, profile: 'super_gaussian' }, pulse_energy_mj: 250 })
  })

  it('fills the engine defaults of a sparse beam and keeps it when re-reading', () => {
    const s = { ...lens(), laser_beam: { x: { width_mm: 10, divergence_mrad: 2 }, y: { width_mm: 5, divergence_mrad: 0 } } } as System
    const b = laserBeamOf(s)!
    expect(b.x).toMatchObject({ profile: 'flat_top', order: 6, angular_profile: 'gaussian', offset_mm: 0 })
    expect(b.pulse_energy_mj).toBe(500)
  })

  it('removing leaves the system as it was', () => {
    const s = lens()
    const before = JSON.stringify(s)
    addLaserBeam(s)
    removeLaserBeam(s)
    expect(JSON.stringify(s)).toBe(before)
  })

  it('the beam samples are listed apart, with their English names', () => {
    const beams = SAMPLES.filter(isBeamSample)
    expect(beams.map((s) => s.id)).toEqual(['excimer_30m', 'excimer_relay', 'excimer_homogeniser'])
    // Each sample once: samples.json carries the beam samples too.
    expect(new Set(SAMPLES.map((s) => s.id)).size).toBe(SAMPLES.length)
    expect(beams.some(isSurfaceTypeSample)).toBe(false)
    expect(beams[1].system.name).toBe('Excimer beam delivery, 4f relay')
    expect(laserBeamOf(beams[1].system)).toEqual(defaultLaserBeam())
  })
})

describe('laser beam section', () => {
  it('adds the beam, shows the compact grid and removes it', async () => {
    useDocument.getState().open(projectFromSystem(lens()), null)
    const { el, unmount } = await mount(<LaserBeamSection />)
    const button = (name: string) => [...el.querySelectorAll('button')].find((b) => b.textContent?.trim() === name || b.getAttribute('aria-label') === name)!
    expect(el.querySelector('input')).toBeNull()
    await act(async () => button('Add Laser Beam Source').click())
    expect(useDocument.getState().project.system.laser_beam).toEqual(defaultLaserBeam())
    // Width, divergence (two each) and pulse energy up front; the rest is collapsed.
    expect(el.querySelectorAll('input')).toHaveLength(5)
    expect(el.querySelector('[aria-label="Width x"]')).not.toBeNull()
    expect(el.textContent).toMatch(/Uses the primary wavelength, 587\.6 nm\./)
    expect(el.textContent).not.toMatch(/Tilt|Far field/)
    await act(async () => button('Advanced').click())
    expect(el.textContent).toMatch(/Tilt/)
    expect(el.textContent).not.toMatch(/Order/)
    await act(async () => button('Remove Laser Beam Source').click())
    expect(hasLaserBeam(useDocument.getState().project.system)).toBe(false)
    await unmount()
  })
})

describe('advanced settings', () => {
  const schema = {
    type: 'object',
    properties: {
      surface: { type: ['integer', 'null'], minimum: 0, default: null, description: 'Surface of the plane; null = the image, 0 = the near field.' },
      distance_mm: { type: 'number', default: 0, unit: 'mm' },
      rays: { type: 'integer', default: 1000000, 'x-advanced': true },
      bins: { type: 'integer', default: 100, 'x-advanced': true },
      half_size_mm: { type: ['array', 'null'], items: { type: 'number' }, default: null, unit: 'mm', 'x-advanced': true },
      seed: { type: 'integer', minimum: 0, default: 0, 'x-advanced': true },
    },
  } as JsonObject

  it('takes the keys the engine marks x-advanced', () => {
    const p = schema.properties as Record<string, JsonObject>
    expect(Object.keys(p).filter((k) => isAdvanced(p[k]))).toEqual(['rays', 'bins', 'half_size_mm', 'seed'])
  })

  it('collapses them under Advanced', async () => {
    const { el, unmount } = await mount(
      <SettingsForm analysis="beam_profile" schema={schema} defaults={{ surface: null, distance_mm: 0, rays: 1000000, bins: 100, half_size_mm: null, seed: 0 }} value={{}} system={beamSystem} onChange={() => {}} onDone={() => {}} />,
    )
    const form = el.querySelector('[data-testid="settings-form"]')!
    const adv = el.querySelector('[data-testid="settings-advanced"]')!
    expect(form.textContent).toMatch(/Surface/)
    expect(form.textContent).toMatch(/Distance/)
    expect(el.querySelector('select[aria-label="Surface"] option')?.textContent).toBe('Image')
    expect(adv.textContent).toBe('Advanced')
    expect(form.textContent).not.toMatch(/Rays|Seed|Bins/)
    await act(async () => adv.querySelector('button')!.click())
    expect(adv.textContent).toMatch(/Rays/)
    expect(adv.textContent).toMatch(/Seed/)
    await unmount()
  })
})

describe('beam results', () => {
  it('the metrics table shows X and Y in mm with σ, and the fluence', async () => {
    const { el, unmount } = await mount(<BeamMetricsTable d={readBeamProfile(beamProfile)} />)
    const cell = (id: string) => el.querySelector(`[data-testid="${id}"]`)!.textContent
    expect(cell('beam-fwhm-x')).toBe('12.01± 0.0099')
    expect(cell('beam-fwhm-y')).toBe('5.996± 0.0099')
    expect(cell('beam-edge_10_90-x')).toBe('0.890 / 0.920')
    const rows = [...el.querySelectorAll('tbody th')].map((th) => th.textContent)
    expect(rows).toEqual(['FWHM', '1/e²', '90 % energy', 'D4σ', 'Edge 10–90 %', 'Peak fluence', 'Plateau fluence', 'Uniformity (RMS)', 'Transmitted'])
    expect(el.textContent).toMatch(/705\.3 mJ\/cm²/)
    expect(el.textContent).toMatch(/712\.4 mJ\/cm²± 1\.3/)
    expect(el.textContent).not.toMatch(/854/)
    expect(el.textContent).toMatch(/4\.71 % ≈ σ/)
    expect(el.textContent).toMatch(/500 mJ \(100\.0 %\)/)
    await unmount()
  })

  it('reads a peak with its σ in either shape', () => {
    expect(estimate({ peak_fluence: 850, peak_fluence_sigma: 3 }, 'peak_fluence')).toEqual({ value: 850, sigma: 3 })
    expect(estimate({ peak_fluence: { value: 850, sigma: 3 } }, 'peak_fluence')).toEqual({ value: 850, sigma: 3 })
    expect(estimate({ peak_fluence: null }, 'peak_fluence')).toEqual({ value: null, sigma: null })
    expect(fluenceText(15234)).toBe('15.2 J/cm²')
  })

  it('the caustic switches to metres from 1 m', () => {
    const c = readCaustic(beamCaustic, 'fwhm')
    expect(c.unit).toBe('m')
    expect(c.d).toEqual([0, 10, 20, 30])
    expect(c.x[0]).toBeCloseTo(24)
    expect(distanceText(300)).toBe('300 mm')
    expect(distanceText(30000)).toBe('30 m')
  })
})

describe('edge text', () => {
  it('shows a resolution-limited edge as at most twice its cell', () => {
    expect(edgeText({ value: 0.0012, sigma: null, resolution: 0.0011 })).toBe('≤ 0.0022')
    expect(edgeText({ value: 0.0062, sigma: null, resolution: 0.0011 })).toBe('0.0062')
    expect(edgeText({ value: 0.89, sigma: null })).toBe('0.890')
  })
})
