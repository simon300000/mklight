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
  await page.getByRole('button', { name: 'Add Analysis' }).click()
  await page.getByRole('menuitem', { name: 'Laser Beam' }).click()
  await page.getByRole('menuitem', { name: 'Beam Caustic' }).click()
  const pane = page.getByTestId('pane-beam_caustic')
  await expect(pane.getByTestId('key-numbers')).toContainText('Smallest X', { timeout: 90_000 })
  // FWHM by default (a segmented control, or a pop-up in a narrow pane).
  await expect(pane.locator('select[aria-label="Width"]')).toHaveValue('fwhm')
})
