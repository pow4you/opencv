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

type Call = [fn: string, ...args: unknown[]]
const bilateral: Call = ['bilateralFilter', 9, 75, 75]

/** Filter a picture with an engine in this thread, where the fake GPU is. */
async function filter(size: number, optimized = true, chain = [bilateral]): Promise<ImageData> {
  const engine = await Engine.start()
  const pixels = new Uint8ClampedArray(size * size * 4).map((_, i) => (i * 7919) % 251)
  return engine.run({
    id: 1, want: 'pixels', ref: { step: chain.length, out: 0 }, optimized,
    steps: [
      { id: 0, fn: 'imread', args: [{ pixels: new Blob([pixels]), width: size, height: size }] },
      ...chain.map(([fn, ...args], i) => ({ id: i + 1, fn, args: [{ step: i, out: 0 }, ...args] })),
    ],
  }) as Promise<ImageData>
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

test('steps that the GPU is not much faster at stay off it', async () => {
  requestAdapter = async () => null
  await filter(3000, true, [['blur', 15]])
  await filter(500, true, [['medianBlur', 21]])
  assert.equal(asked, 0)
})

test('steps that are too quick for the trip on their own can be worth it together', async () => {
  requestAdapter = async () => null
  const round = Array.from({ length: 9 }, (_, y) => Array.from({ length: 9 }, (_, x) => Number(Math.hypot(x - 4, y - 4) < 4.5)))
  await filter(300, true, [['dilate', round]])
  assert.equal(asked, 0)
  await filter(300, true, [['dilate', round], ['erode', round], ['dilate', round]])
  assert.equal(asked, 1)
})

test('a slow step goes to the GPU, whatever comes after it', async () => {
  requestAdapter = async () => null
  await filter(700, true, [bilateral, ['medianBlur', 31]])
  assert.equal(asked, 1)
})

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
