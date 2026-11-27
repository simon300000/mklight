// beamSamples.json is a copy of the engine's beam samples (samples::beams()),
// which the shared samples.json does not carry yet. This test keeps the copy
// equal to `mklight new --sample <id>` when a CLI build is at hand
// (cargo build -p mklight-cli); without one it is skipped.
import { execFileSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import beamSamples from './beamSamples.json'

const root = resolve(__dirname, '../../../..')
const exe = process.platform === 'win32' ? 'mklight.exe' : 'mklight'
const cli = ['release', 'debug'].map((p) => join(root, 'target', p, exe)).find(existsSync)

describe('beam samples', () => {
  it.skipIf(!cli).each(beamSamples.map((s) => [s.id, s.system] as const))('%s equals the engine sample', (id, system) => {
    const dir = mkdtempSync(join(tmpdir(), 'mklight-sample-'))
    try {
      const file = join(dir, `${id}.mklight`)
      execFileSync(cli!, ['new', file, '--sample', id, '--force'])
      expect(JSON.parse(readFileSync(file, 'utf8')).system).toEqual(system)
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })
})
