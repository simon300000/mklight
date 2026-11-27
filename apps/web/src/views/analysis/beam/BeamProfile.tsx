// Beam profile (`beam_profile`): the fluence map with a colour bar and mm
// axes, the X / Y sections (or the integrated profiles) and a compact metrics
// table with the Monte Carlo σ beside each value.
import { useMemo } from 'react'
import type { AnalysisResult } from '@/engine/types'
import { t, useT } from '@/i18n'
import { seriesColor, useDark } from '@/lib/theme'
import { cn } from '@/lib/utils'
import { sig } from '@/model/format'
import type { KeyNumber, RendererProps } from '../registry'
import { Empty, Key, XYPlot } from '../curves/kit'
import { SegmentedOrMenu } from '../maps/Controls'
import { finiteRange, heatColor } from '../maps/heatScale'
import { MapCanvas } from '../maps/MapCanvas'
import { METRIC_ROWS, fluenceText, mmText, planeText, readBeamProfile, scaledTo, sigmaText, type AxisMetrics, type BeamProfileData, type Estimate, type MetricKey } from './beam'

type Sections = 'section' | 'integrated'

function Value({ e, testId }: { e: Estimate; testId?: string }) {
  return (
    <td className="whitespace-nowrap py-[1px] pl-3 text-right" data-testid={testId}>
      {mmText(e.value)}
      {sigmaText(e.sigma) && <span className="ml-1 text-[10px] text-tertiary @max-[360px]:hidden">{sigmaText(e.sigma)}</span>}
    </td>
  )
}

function EdgeValue({ m, testId }: { m: AxisMetrics; testId?: string }) {
  const [lo, hi] = m.edge
  const sigma = [lo.sigma, hi.sigma].filter((s): s is number => s !== null)
  return (
    <td className="whitespace-nowrap py-[1px] pl-3 text-right" data-testid={testId} title={sigma.length ? `${t('beam.metrics.edgeHelp')} ${t('beam.metrics.sigmaHelp')} ${sigma.map((s) => sig(s, 2)).join(' / ')}` : t('beam.metrics.edgeHelp')}>
      {mmText(lo.value)}
      <span className="@max-[360px]:hidden"> / </span>
      <span className="@max-[360px]:block">{mmText(hi.value)}</span>
    </td>
  )
}

/** Rows FWHM, 1/e², 90 % energy, D4σ, edge 10–90 % × columns X, Y (mm),
 *  then the fluence, uniformity and energy. */
export function BeamMetricsTable({ d, className }: { d: BeamProfileData; className?: string }) {
  const t = useT()
  const noisy = d.uniformityRms !== null && d.noiseRms !== null && d.uniformityRms < 1.5 * d.noiseRms
  const pct = (v: number | null, digits = 1) => (v === null ? '—' : `${(v * 100).toFixed(digits)} %`)
  const extra: [string, string, string | undefined, string?][] = [
    [t('beam.profile.peak'), fluenceText(d.peak.value), [t('beam.profile.peakHelp'), d.maxPixel !== null ? t('beam.profile.maxPixel', { value: fluenceText(d.maxPixel) }) : ''].filter(Boolean).join(' '), sigmaText(d.peak.sigma)],
    [t('beam.profile.plateau'), fluenceText(d.plateau.value), t('beam.profile.plateauHelp'), sigmaText(d.plateau.sigma)],
    [
      t('beam.profile.uniformity'),
      pct(d.uniformityRms, 2) + (noisy ? ' ≈ σ' : ''),
      t('beam.profile.uniformityHelp', { noise: pct(d.noiseRms, 2) }) + (noisy ? ' ' + t('beam.profile.uniformityNoisy') : ''),
    ],
    [
      t('beam.profile.energy'),
      d.transmittedMj === null ? '—' : `${sig(d.transmittedMj, 4)} mJ (${pct(d.transmittedFraction)})`,
      t('beam.profile.energyHelp', { pulse: d.pulseMj === null ? '—' : `${sig(d.pulseMj, 4)} mJ` }),
    ],
  ]
  if (d.averagePowerW !== null) extra.push([t('beam.profile.averagePower'), `${sig(d.averagePowerW, 4)} W`, undefined])
  const label = (k: MetricKey) => t(`beam.metrics.${k}`)
  return (
    <table className={cn('num text-[12px] select-text', className)} data-testid="beam-metrics">
      <thead>
        <tr className="text-[11px] text-secondary">
          <th className="pb-0.5 text-left font-normal">mm</th>
          <th className="pb-0.5 pl-3 text-right font-medium">X</th>
          <th className="pb-0.5 pl-3 text-right font-medium">Y</th>
        </tr>
      </thead>
      <tbody>
        {METRIC_ROWS.map((k) => (
          <tr key={k} title={k === 'edge_10_90' ? undefined : t('beam.metrics.sigmaHelp')}>
            <th scope="row" className="whitespace-nowrap py-[1px] pr-1 text-left font-normal text-secondary">
              {label(k)}
            </th>
            {k === 'edge_10_90' ? (
              <>
                <EdgeValue m={d.x} testId={`beam-${k}-x`} />
                <EdgeValue m={d.y} testId={`beam-${k}-y`} />
              </>
            ) : (
              <>
                <Value e={d.x[k]} testId={`beam-${k}-x`} />
                <Value e={d.y[k]} testId={`beam-${k}-y`} />
              </>
            )}
          </tr>
        ))}
        {extra.map(([k, v, help, sigma], i) => (
          <tr key={k} title={help} className={cn(i === 0 && 'border-t border-separator/60')}>
            <th scope="row" className={cn('whitespace-nowrap pr-1 text-left font-normal text-secondary', i === 0 ? 'pt-1' : 'py-[1px]')}>
              {k}
            </th>
            <td colSpan={2} className={cn('whitespace-nowrap pl-3 text-right', i === 0 ? 'pt-1' : 'py-[1px]')}>
              {v}
              {sigma && <span className="ml-1 text-[10px] text-tertiary">{sigma}</span>}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export function BeamProfileView(p: RendererProps) {
  const t = useT()
  const dark = useDark()
  const d = useMemo(() => readBeamProfile(p.result), [p.result])
  const sections: Sections = p.ui?.sections === 'integrated' ? 'integrated' : 'section'
  const range = useMemo(() => {
    const f = d.map ? finiteRange(d.map.values) : null
    return f && f.max > 0 ? { min: 0, max: f.max } : { min: 0, max: 1 }
  }, [d.map])
  const color = heatColor('magnitude', range, dark)
  const cx = seriesColor(0, dark), cy = seriesColor(1, dark)
  const series = useMemo(() => {
    const out = []
    const pick = (sec: BeamProfileData['sectionX'], prof: BeamProfileData['profileX']) =>
      sections === 'integrated' && prof && sec ? { x: prof.x, y: scaledTo(prof.y, sec.y) } : sec
    const sx = pick(d.sectionX, d.profileX), sy = pick(d.sectionY, d.profileY)
    if (sx) out.push({ x: sx.x, y: sx.y, color: cx, label: 'X' })
    if (sy) out.push({ x: sy.x, y: sy.y, color: cy, label: 'Y' })
    return out
  }, [d, sections, cx, cy])
  const plane = planeText(d.plane, (p.system.surfaces?.length ?? 1) - 1)
  if (!d.map) return <Empty title={t('beam.profile.noMap')} />
  return (
    <div className="absolute inset-0 flex flex-col gap-1.5 overflow-y-auto p-2.5" data-testid="beam-profile">
      <div className="flex flex-[3_0_auto] gap-3 @max-[520px]:flex-col">
        <div className="min-h-[170px] min-w-0 flex-1 @max-[520px]:h-[140px] @max-[520px]:flex-none">
          <MapCanvas
            grid={d.map}
            cells
            color={color}
            bar={{ range, color, unit: 'mJ/cm²' }}
            xLabel={t('beam.profile.xAxis')}
            yLabel={t('beam.profile.yAxis')}
            dark={dark}
            label={t('beam.profile.map', { plane })}
          />
        </div>
        <div className="shrink-0 self-start overflow-x-auto @max-[520px]:self-stretch">
          <BeamMetricsTable d={d} />
        </div>
      </div>
      <div className="flex flex-[2_0_150px] flex-col">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-secondary">
          <SegmentedOrMenu<Sections>
            label={t('beam.profile.sections')}
            value={sections}
            options={[
              { value: 'section', title: t('beam.profile.section'), help: t('beam.profile.sectionHelp') },
              { value: 'integrated', title: t('beam.profile.integrated'), help: t('beam.profile.integratedHelp') },
            ]}
            onChange={(v) => p.onUiChange?.({ sections: v === 'section' ? null : v })}
          />
          <Key color={cx} label="X" />
          <Key color={cy} label="Y" />
          <span className="ml-auto truncate">{plane}</span>
        </div>
        <div className="min-h-0 flex-1">
          <XYPlot series={series} xLabel={t('beam.profile.position')} yLabel={`${t('beam.profile.fluence')} (mJ/cm²)`} yDomain={[0, Math.max(range.max * 1.05, 1e-12)]} label={t('beam.profile.sections')} />
        </div>
      </div>
    </div>
  )
}

export function beamProfileKeyNumbers(r: AnalysisResult): KeyNumber[] {
  const d = readBeamProfile(r)
  const out: KeyNumber[] = []
  if (d.x.fwhm.value !== null && d.y.fwhm.value !== null) out.push({ label: t('beam.profile.keyFwhm'), value: `${mmText(d.x.fwhm.value)} × ${mmText(d.y.fwhm.value)} mm` })
  if (d.plateau.value !== null) out.push({ label: t('beam.profile.keyPlateau'), value: fluenceText(d.plateau.value), help: t('beam.profile.plateauHelp') })
  return out
}
