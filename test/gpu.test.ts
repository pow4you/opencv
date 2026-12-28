// What happens when the GPU can't help. The GPU itself is compared and timed on gpu.html, since Node has none.
import './browser.ts'
import assert from 'node:assert/strict'
import { beforeEach, test } from 'node:test'
import * as cv from '../src/index.ts'
import { Engine } from '../src/engine.ts'

let asked = 0
let requestAdapter: () => Promise<unknown>
Object.defineProperty(navigator, 'gpu', { value: { requestAdapter: () => { asked++; return requestAdapter() } } })
beforeEach(() => { asked = 0 })

/** Filter a picture with an engine in this thread, where the fake GPU is. */
async function filter(size: number, optimized = true): Promise<number[][]> {
  const engine = await Engine.start()
  const pixels = Uint8ClampedArray.from({ length: size * size * 4 }, (_, i) => (i * 7919) % 251)
  return engine.run({
    id: 1, want: 'numbers', ref: { step: 2, out: 0 }, optimized,
    steps: [
      { id: 1, fn: 'imread', args: [{ pixels: new Blob([pixels]), width: size, height: size }] },
      { id: 2, fn: 'bilateralFilter', args: [{ step: 1, out: 0 }, 9, 75, 75] },
    ],
  }) as Promise<number[][]>
}

const problems: Record<string, () => Promise<unknown>> = {
  'there is no graphics card': async () => null,
  'the driver fails': async () => { throw new Error('driver crashed') },
  'the card can not be opened': async () => ({ limits: {}, requestDevice: async () => { throw new Error('no device') } }),
}
for (const [problem, answer] of Object.entries(problems)) {
  test(`the normal version takes over when ${problem}`, async () => {
    requestAdapter = answer
    const result = await filter(1000)
    assert.equal(asked, 1)
    assert.deepEqual(result, await filter(1000, false))
  })
}

test('small pictures and setUseOptimized(false) stay off the GPU', async () => {
  requestAdapter = async () => null
  await filter(50)
  await filter(1000, false)
  assert.equal(asked, 0)
})

test('setUseOptimized can be called at any time, and gives the same pixels here', async () => {
  const image = await cv.imread(new ImageData(new Uint8ClampedArray(400).map((_, i) => i % 200), 10))
  const before = await image.bilateralFilter(5, 50, 50).toArray()
  cv.setUseOptimized(false)
  assert.deepEqual(await image.bilateralFilter(5, 50, 50).toArray(), before)
  cv.setUseOptimized(true)
})
