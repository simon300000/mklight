import { MinusCircle, Plus } from 'lucide-react'
import type { ReactNode } from 'react'
import { Button } from '@/components/ui/button'
import { Disclosure } from '@/components/ui/disclosure'
import { Select } from '@/components/ui/select'
import { useT } from '@/i18n'
import { sig } from '@/model/format'
import {
  ANGULAR_PROFILES,
  NEAR_FIELD_PROFILES,
  addLaserBeam,
  laserBeamOf,
  removeLaserBeam,
  setBeamValue,
  type BeamAxis,
  type BeamAxisName,
  type LaserBeam,
} from '@/model/beam'
import type { System } from '@/model/system'
import { useDocument } from '@/state/document'
import { useView } from '@/state/view'
import { NumberInput } from '../SettingsForm'
import { Section } from './Form'

const AXES: BeamAxisName[] = ['x', 'y']

/** The primary wavelength as the beam uses it: nm below 10 µm. */
export function beamWavelengthText(system: System): string {
  const w = system.wavelengths?.wavelengths?.[system.wavelengths.primary]?.um
  if (typeof w !== 'number') return '—'
  return w < 10 ? `${sig(w * 1000, 4)} nm` : `${sig(w, 4)} µm`
}

/** One row of the X / Y grid: a label, two controls (or one spanning both) and a unit. */
function Row({ label, help, unit, children }: { label: string; help?: string; unit?: string; children: ReactNode }) {
  return (
    <div className="contents">
      <span className="truncate text-secondary" title={help}>
        {label}
      </span>
      {children}
      <span className="truncate text-[11px] text-secondary">{unit}</span>
    </div>
  )
}

const GRID = 'grid grid-cols-[6.5rem_minmax(0,1fr)_minmax(0,1fr)_2.2rem] items-center gap-x-1.5 gap-y-1 text-[13px]'

/** The optional laser beam source (`system.laser_beam`, docs/LASER_BEAM.md):
 *  off by default; when on, width, divergence and profile per axis and the
 *  pulse energy, with the rest under Advanced. */
export function LaserBeamSection() {
  const t = useT()
  const system = useDocument((s) => s.project.system)
  const edit = useDocument((s) => s.edit)
  const beam = laserBeamOf(system)
  const warn = (text: string) => useView.getState().toast(text, 'warning')

  if (!beam)
    return (
      <Section
        title={t('beam.source.title')}
        testId="laser-beam"
        accessory={
          <Button variant="ghost" size="sm" onClick={() => edit(t('beam.source.undoAdd'), addLaserBeam)}>
            <Plus /> {t('beam.source.add')}
          </Button>
        }
      />
    )

  type Check = 'positive' | 'nonNegative'
  const valid = (v: number | null, check: Check): v is number => {
    if (v == null || !Number.isFinite(v)) return false
    if (check === 'positive' && !(v > 0)) return warn(t('beam.source.mustBePositive')), false
    if (check === 'nonNegative' && v < 0) return warn(t('beam.source.mustNotBeNegative')), false
    return true
  }
  const axisNumber = (key: 'width_mm' | 'divergence_mrad' | 'order' | 'offset_mm' | 'tilt_mrad', label: string, check: Check | null, show: (a: BeamAxis) => boolean = () => true) =>
    AXES.map((ax) =>
      show(beam[ax]) ? (
        <NumberInput
          key={ax}
          ariaLabel={t('beam.source.axisValue', { label, axis: ax })}
          value={beam[ax][key]}
          min={check ? 0 : undefined}
          onCommit={(v) => {
            if (check ? !valid(v, check) : v == null || !Number.isFinite(v)) return
            edit(t('beam.source.undoEdit'), (s) => setBeamValue(s, key, v as number, ax))
          }}
        />
      ) : (
        <span key={ax} className="text-right text-tertiary">
          —
        </span>
      ),
    )
  const axisSelect = <K extends 'profile' | 'angular_profile'>(key: K, label: string, values: readonly LaserBeam['x'][K][], title: (v: string) => string) =>
    AXES.map((ax) => (
      <Select
        key={ax}
        aria-label={t('beam.source.axisValue', { label, axis: ax })}
        // Compact, so the profile names fit a half-width column.
        className="w-full [&>select]:pl-1 [&>select]:pr-[18px] [&>select]:text-[12px]"
        value={beam[ax][key]}
        onChange={(e) => edit(t('beam.source.undoEdit'), (s) => setBeamValue(s, key, e.target.value as LaserBeam['x'][K], ax))}
      >
        {values.map((v) => (
          <option key={v} value={v}>
            {title(v)}
          </option>
        ))}
      </Select>
    ))
  const beamNumber = (key: 'pulse_energy_mj' | 'repetition_rate_hz', label: string, check: Check) => (
    <div className="col-span-2">
      <NumberInput
        ariaLabel={label}
        value={beam[key]}
        min={0}
        onCommit={(v) => valid(v, check) && edit(t('beam.source.undoEdit'), (s) => setBeamValue(s, key, v))}
      />
    </div>
  )
  const profileTitle = (v: string) => t(`beam.source.profiles.${v as LaserBeam['x']['profile']}`)
  const angularTitle = (v: string) => t(`beam.source.angularProfiles.${v as LaserBeam['x']['angular_profile']}`)
  const superGaussian = (a: BeamAxis) => a.profile === 'super_gaussian'

  return (
    <Section
      title={t('beam.source.title')}
      testId="laser-beam"
      footer={t('beam.source.wavelength', { wavelength: beamWavelengthText(system) })}
      accessory={
        <Button variant="ghost" size="iconSm" aria-label={t('beam.source.remove')} title={t('beam.source.remove')} onClick={() => edit(t('beam.source.undoRemove'), removeLaserBeam)}>
          <MinusCircle />
        </Button>
      }
    >
      <div className={GRID}>
        <span />
        <span className="text-right text-[11px] text-secondary">X</span>
        <span className="text-right text-[11px] text-secondary">Y</span>
        <span />
        <Row label={t('beam.source.width')} help={t('beam.source.widthHelp')} unit="mm">
          {axisNumber('width_mm', t('beam.source.width'), 'positive')}
        </Row>
        <Row label={t('beam.source.divergence')} help={t('beam.source.divergenceHelp')} unit="mrad">
          {axisNumber('divergence_mrad', t('beam.source.divergence'), 'nonNegative')}
        </Row>
        <Row label={t('beam.source.profile')}>{axisSelect('profile', t('beam.source.profile'), NEAR_FIELD_PROFILES, profileTitle)}</Row>
        <Row label={t('beam.source.pulseEnergy')} unit="mJ">
          {beamNumber('pulse_energy_mj', t('beam.source.pulseEnergy'), 'positive')}
        </Row>
      </div>
      <Disclosure label={t('beam.source.advanced')} className="mt-0.5" testId="laser-beam-advanced">
        <div className={GRID + ' pb-1'}>
          {(superGaussian(beam.x) || superGaussian(beam.y)) && (
            <Row label={t('beam.source.order')} help={t('beam.source.orderHelp')}>
              {axisNumber('order', t('beam.source.order'), 'positive', superGaussian)}
            </Row>
          )}
          <Row label={t('beam.source.angularProfile')} help={t('beam.source.angularProfileHelp')}>{axisSelect('angular_profile', t('beam.source.angularProfile'), ANGULAR_PROFILES, angularTitle)}</Row>
          <Row label={t('beam.source.offset')} help={t('beam.source.offsetHelp')} unit="mm">
            {axisNumber('offset_mm', t('beam.source.offset'), null)}
          </Row>
          <Row label={t('beam.source.tilt')} help={t('beam.source.tiltHelp')} unit="mrad">
            {axisNumber('tilt_mrad', t('beam.source.tilt'), null)}
          </Row>
          <Row label={t('beam.source.repetitionRate')} help={t('beam.source.repetitionRateHelp')} unit="Hz">
            {beamNumber('repetition_rate_hz', t('beam.source.repetitionRate'), 'nonNegative')}
          </Row>
        </div>
      </Disclosure>
    </Section>
  )
}
