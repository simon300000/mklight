// Beam caustic (`beam_caustic`): the X and Y widths against the distance
// after the surface, one width metric at a time (FWHM by default).
import { useMemo } from 'react'
import type { AnalysisResult } from '@/engine/types'
import { t, useT } from '@/i18n'
import { seriesColor, useDark } from '@/lib/theme'
import { sig } from '@/model/format'
import type { KeyNumber, RendererProps } from '../registry'
import { Empty, Key, PlotPane, XYPlot } from '../curves/kit'
import { SegmentedOrMenu } from '../maps/Controls'
import { WIDTH_METRICS, minimum, mmText, readCaustic } from './beam'

type Width = (typeof WIDTH_METRICS)[number]
const metricOf = (v: unknown): Width => (WIDTH_METRICS.includes(v as Width) ? (v as Width) : 'fwhm')

export function BeamCausticView(p: RendererProps) {
  const t = useT()
  const dark = useDark()
  const metric = metricOf(p.ui?.metric)
  const c = useMemo(() => readCaustic(p.result, metric), [p.result, metric])
  const cx = seriesColor(0, dark), cy = seriesColor(1, dark)
  if (!c.d.length) return <Empty title={t('beam.caustic.none')} />
  const name = t(`beam.metrics.${metric}`)
  return (
    <PlotPane
      legend={
        <>
          <SegmentedOrMenu<Width>
            label={t('beam.caustic.metric')}
            value={metric}
            options={WIDTH_METRICS.map((m) => ({ value: m, title: t(`beam.metrics.${m}`) }))}
            onChange={(v) => p.onUiChange?.({ metric: v === 'fwhm' ? null : v })}
          />
          <Key color={cx} label="X" />
          <Key color={cy} label="Y" />
        </>
      }
    >
      <XYPlot
        series={[
          { x: c.d, y: c.x, color: cx, label: 'X' },
          { x: c.d, y: c.y, color: cy, label: 'Y' },
        ]}
        xLabel={t('beam.caustic.distance', { unit: c.unit })}
        yLabel={t('beam.caustic.width', { metric: name })}
        label={t('beam.caustic.label', { metric: name })}
      />
    </PlotPane>
  )
}

export function beamCausticKeyNumbers(r: AnalysisResult, metric: Width = 'fwhm'): KeyNumber[] {
  const c = readCaustic(r, metric)
  const name = t(`beam.metrics.${metric}`)
  const out: KeyNumber[] = []
  for (const [axis, vs] of [['X', c.x], ['Y', c.y]] as const) {
    const m = minimum(vs)
    if (m) out.push({ label: t('beam.caustic.keyMin', { axis }), value: `${mmText(m.v)} mm @ ${sig(c.d[m.k], 4)} ${c.unit}`, help: t('beam.caustic.keyMinHelp', { metric: name, axis }) })
  }
  return out
}
