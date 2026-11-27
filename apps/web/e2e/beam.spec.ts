import { expect, test } from '@playwright/test'

// The laser beam source and the beam analyses on the real engine
// (docs/LASER_BEAM.md): the 4f relay sample images its 24 × 12 mm flat top
// at −0.5× onto the workpiece, 12 × 6 mm at about 705 mJ/cm².

test('beam profile of the excimer relay sample', async ({ page }) => {
  await page.goto('./?fresh&sample=excimer_relay')
  await expect(page.getByTestId('status-capsule')).toContainText('EFL', { timeout: 60_000 })

  // The source is in the system settings, compact, with the rest collapsed.
  await page.getByRole('tab', { name: 'System' }).click()
  const source = page.getByTestId('laser-beam')
  await expect(source.getByLabel('Width x')).toHaveValue('24')
  await expect(source.getByLabel('Divergence y')).toHaveValue('3')
  await expect(source).toContainText('Uses the primary wavelength, 248 nm.')
  await expect(source.getByLabel('Tilt x')).toHaveCount(0)

  // A design with a laser beam opens with its beam profile.
  const pane = page.getByTestId('pane-beam_profile')
  const metrics = pane.getByTestId('beam-metrics')
  await expect(metrics).toBeVisible({ timeout: 90_000 })
  const value = async (id: string) => parseFloat((await metrics.getByTestId(id).textContent())!.replace('−', '-'))
  expect(await value('beam-fwhm-x')).toBeCloseTo(12.0, 1)
  expect(await value('beam-fwhm-y')).toBeCloseTo(6.0, 1)
  await expect(metrics).toContainText('Plateau fluence')
  const plateau = parseFloat((await metrics.locator('tr', { hasText: 'Plateau fluence' }).locator('td').textContent())!)
  expect(plateau).toBeGreaterThan(690)
  expect(plateau).toBeLessThan(720)
  await expect(pane.getByTestId('key-numbers')).toContainText('FWHM')

  // Removing the source leaves the pane asking for one instead of failing.
  await source.getByRole('button', { name: 'Remove Laser Beam Source' }).click()
  await expect(pane.getByTestId('no-laser-beam')).toBeVisible()
  await pane.getByRole('button', { name: 'Add Laser Beam Source' }).click()
  await expect(metrics).toBeVisible({ timeout: 90_000 })
})

test('beam caustic of the free-propagation sample', async ({ page }) => {
  await page.goto('./?fresh&sample=excimer_30m')
  await expect(page.getByTestId('status-capsule')).toContainText('EFL', { timeout: 60_000 })
  // A beam design opens with its profile and caustic.
  await expect(page.getByTestId('pane-beam_profile')).toBeVisible()
  const pane = page.getByTestId('pane-beam_caustic')
  await expect(pane.getByTestId('key-numbers')).toContainText('Smallest X', { timeout: 90_000 })
  // FWHM by default (a segmented control, or a pop-up in a narrow pane).
  await expect(pane.locator('select[aria-label="Width"]')).toHaveValue('fwhm')
})

test('the homogeniser sample makes a 10 × 10 mm flat top', async ({ page }) => {
  // Two pairs of cylindrical lens arrays and a condenser.
  await page.goto('./?fresh&sample=excimer_homogeniser')
  await expect(page.getByTestId('status-capsule')).toContainText('EFL', { timeout: 60_000 })
  const metrics = page.getByTestId('pane-beam_profile').getByTestId('beam-metrics')
  await expect(metrics).toBeVisible({ timeout: 120_000 })
  const value = async (id: string) => parseFloat((await metrics.getByTestId(id).textContent())!.replace('−', '-'))
  expect(Math.abs((await value('beam-fwhm-x')) - 10)).toBeLessThan(0.3)
  expect(Math.abs((await value('beam-fwhm-y')) - 10)).toBeLessThan(0.3)
  await expect(page.getByTestId('pane-beam_caustic')).toBeVisible()

  // A lens array's inspector: its pitches and lenslet radii, y unsegmented.
  await page.evaluate(() => (window as unknown as { mklight: { view: { getState(): { select(i: number): void } } } }).mklight.view.getState().select(1))
  await page.getByRole('tab', { name: 'Surface', exact: true }).click()
  const inspector = page.getByTestId('surface-page')
  await expect(inspector.getByLabel('Surface type')).toHaveValue('lens_array')
  await expect(inspector.getByLabel('Pitch x')).toHaveValue('2.2')
  // Pitch 0: an empty field reading "unsegmented".
  await expect(inspector.getByLabel('Pitch y')).toHaveValue('')
  await expect(inspector.getByLabel('Pitch y')).toHaveAttribute('placeholder', 'unsegmented')
  await expect(inspector.getByTestId('sag-profile')).toBeVisible()
})
