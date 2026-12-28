// Getting OpenCV itself, which is by far the largest file of the library.
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { afterEach, test } from 'node:test'
import { gzipSync } from 'node:zlib'
import { downloads, fetchFile } from './files.ts'
import { Engine } from '../src/engine.ts'

const works = async (engine: Engine) => {
  const picture = { pixels: new Blob([new Uint8Array(16).fill(8)]), width: 2, height: 2 }
  const steps = [{ id: 1, fn: 'imread', args: [picture] }, { id: 2, fn: 'gray', args: [{ step: 1, out: 0 }] }]
  assert.deepEqual(await engine.run({ id: 1, want: 'numbers', ref: { step: 2, out: 0 }, steps, optimized: true }), [[8, 8], [8, 8]])
}
afterEach(() => { globalThis.fetch = fetchFile as typeof fetch })

test('a failed download says what went wrong, and the next try can work', async () => {
  globalThis.fetch = async () => new Response('Not here', { status: 404 })
  await assert.rejects(Engine.start(), /OpenCV could not be downloaded.*opencv\.wasm.*404/)
  globalThis.fetch = async () => { throw new TypeError('Failed to fetch') }
  await assert.rejects(Engine.start(), /OpenCV could not be downloaded.*opencv\.wasm.*Failed to fetch/)
  globalThis.fetch = fetchFile as typeof fetch
  await works(await Engine.start())
})

test('starting over after an error does not download it again', async () => {
  await works(await Engine.start())
  await works(await Engine.start())
  assert.equal(downloads, 1)
})

test('the larger file, for models, is only downloaded when one is used', async () => {
  const asked: string[] = []
  globalThis.fetch = ((url: URL) => { asked.push(url.pathname.split('/').at(-1)!); return fetchFile(url) }) as typeof fetch
  await works(await Engine.start({ withModels: true }))
  await works(await Engine.start({ withModels: true }))
  await works(await Engine.start())
  assert.deepEqual(asked, ['opencv-models.wasm'])
})

test('the download stays small', async () => {
  const file = await readFile(new URL('../src/generated/opencv.wasm', import.meta.url))
  assert.ok(gzipSync(file).length < 2_500_000)
})
