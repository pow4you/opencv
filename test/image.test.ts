import { workersStarted } from './browser.ts'
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Engine } from '../src/engine.ts'
import * as cv from '../src/index.ts'

const pixels = (...rgba: number[]) => new ImageData(Uint8ClampedArray.from(rgba), rgba.length / 4)
const plain = (width: number, height: number, level: number) => new ImageData(new Uint8ClampedArray(width * height * 4).fill(level), width)

test('importing the library starts nothing', () => {
  assert.equal(workersStarted, 0)
})

test('gray turns colors into their brightness', async () => {
  const image = await cv.imread(pixels(255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255))
  const { data, width, height } = await image.gray().toImageData()
  assert.deepEqual([...data], [76, 76, 76, 255, 150, 150, 150, 255, 29, 29, 29, 255])
  assert.deepEqual([width, height], [3, 1])
})

test('the example from the README works', async () => {
  const square = plain(20, 20, 0)
  for (let y = 6; y < 14; y++) square.data.fill(255, (y * 20 + 6) * 4, (y * 20 + 14) * 4)
  const edges = await cv.imread(square).then((img) => img.gray().blur(5).canny(50, 150).toImageData())
  const row = (y: number) => Array.from({ length: 20 }, (_, x) => (edges.data[(y * 20 + x) * 4] ? '#' : '.')).join('')
  assert.equal(row(10), '....#.......#.......') // what Python gives for the same steps
  assert.equal(row(1), '.'.repeat(20))
})

test('colors survive a round trip', async () => {
  const image = await cv.imread(pixels(10, 20, 30, 255, 200, 100, 0, 255))
  assert.deepEqual([...(await image.toImageData()).data], [10, 20, 30, 255, 200, 100, 0, 255])
})

test('shape gives height, width and channels, like Python', async () => {
  const image = await cv.imread(plain(30, 20, 9))
  assert.deepEqual(await image.shape(), [20, 30, 3])
  assert.deepEqual(await image.gray().shape(), [20, 30])
  assert.deepEqual(await image.cvtColor(cv.COLOR_BGR2BGRA).resize([7, 5]).shape(), [5, 7, 4])
  await assert.rejects(image.gray().cvtColor(cv.COLOR_BGR2GRAY).shape(), /cvtColor: this conversion starts from a color image/)
})

test('steps chain, also in the middle of a threshold', async () => {
  const image = await cv.imread(pixels(10, 10, 10, 255, 200, 200, 200, 255))
  const result = image.gray().blur(1).threshold(100, 255, cv.THRESH_BINARY).bitwise_not()
  assert.deepEqual(await result.toArray(), [[255, 0]])
})

test('threshold as a function returns its value too, like Python', async () => {
  const image = await cv.imread(pixels(10, 10, 10, 255, 200, 200, 200, 255))
  const [value, result] = await cv.threshold(image.gray(), 100, 255, cv.THRESH_BINARY)
  assert.equal(value, 100)
  assert.deepEqual(await result.toArray(), [[0, 255]])
})

test('contours come back as lists of points', async () => {
  const image = await cv.imread(plain(20, 20, 0))
  const [contours] = await image.gray().rectangle([4, 5], [10, 12], 255, -1).findContours(cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
  assert.deepEqual(contours, [[{ x: 4, y: 5 }, { x: 4, y: 12 }, { x: 10, y: 12 }, { x: 10, y: 5 }]])
  assert.equal(await cv.contourArea(contours[0]), 42)
})

test('drawing leaves the original alone', async () => {
  const original = (await cv.imread(plain(4, 4, 0))).gray()
  const drawn = original.rectangle([0, 0], [3, 3], 255, -1)
  assert.equal(await drawn.countNonZero(), 16)
  assert.equal(await original.countNonZero(), 0)
})

test('changing a list afterwards does not change the image', async () => {
  const corners: [number, number][] = [[0, 0], [3, 0], [3, 3], [0, 3]]
  const drawn = (await cv.imread(plain(4, 4, 0))).gray().fillPoly([corners], 255)
  corners.length = 1
  assert.equal(await drawn.countNonZero(), 16)
})

test('an image used twice is worked out once', async () => {
  const noise = cv.randu((await cv.imread(plain(8, 8, 0))).gray(), 0, 255)
  assert.deepEqual(await noise.toArray(), await noise.toArray())
})

test('calls made at the same time get their own answers', async () => {
  const images = await Promise.all([10, 20, 30, 40].map((level) => cv.imread(plain(5, 5, level))))
  const levels = await Promise.all(images.map(async (image) => (await cv.mean(image.gray()))[0]))
  assert.deepEqual(levels, [10, 20, 30, 40])
})

test('a drawing can take thousands of steps', async () => {
  let drawing = (await cv.imread(plain(50, 100, 0))).gray()
  for (let i = 0; i < 5000; i++) drawing = drawing.rectangle([i % 50, Math.floor(i / 50)], [i % 50, Math.floor(i / 50)], 255, -1)
  assert.equal(await drawing.countNonZero(), 5000)
})

test('the page keeps running during slow work', async () => {
  const image = await cv.imread(plain(1200, 1200, 90))
  let turns = 0
  const ticking = setInterval(() => turns++, 1)
  await image.bilateralFilter(9, 75, 75).toImageData()
  clearInterval(ticking)
  assert.ok(turns > 5, `the page only got ${turns} turns`)
})

test('a wrong call explains itself, and the next call works', async () => {
  const image = await cv.imread(plain(4, 4, 120))
  await assert.rejects(image.gray().cvtColor(cv.COLOR_BGR2GRAY).toArray(), /^Error: cvtColor: this conversion starts from a color image, but the image is gray/)
  await assert.rejects(image.blur('big' as never).toArray(), /^Error: blur: .*ksize/)
  assert.equal(await image.gray().countNonZero(), 16)
})

test('memory never runs out, and nothing has to be freed', async () => {
  // Together these hold about 1.5 GB of pixels. The OpenCV build can hold 1 GB.
  const images = []
  for (let level = 1; level <= 30; level++) {
    const image = await cv.imread(plain(3000, 3000, level))
    await image.gray().blur(3).countNonZero()
    images.push(image)
  }
  assert.deepEqual(await cv.minMaxLoc(images[0].gray()).then((r) => r.maxVal), 1)
})

test('a huge image still fits after many small ones', async () => {
  // It takes nearly all of the memory, so it only fits without the small ones that OpenCV remembers.
  const dot = await cv.imread(plain(1, 1, 7))
  const small = Array.from({ length: 125 }, () => dot.resize([1024, 340]))
  await Promise.all(small.map((image) => image.shape()))
  assert.deepEqual(await dot.resize([17800, 17800]).shape(), [17800, 17800, 3])
  assert.deepEqual(await small[0].at(0, 0).toArray(), [[7, 7, 7]])
})

test('working on many photos takes little memory', async () => {
  // Phones close a page that takes too much.
  let memory: WebAssembly.Memory | undefined
  const { instantiate } = WebAssembly
  WebAssembly.instantiate = (async (module: WebAssembly.Module, imports: WebAssembly.Imports) => {
    const instance = await instantiate(module, imports)
    memory = Object.values(instance.exports).find((value) => value instanceof WebAssembly.Memory)
    return instance
  }) as typeof instantiate
  const engine = await Engine.start().finally(() => { WebAssembly.instantiate = instantiate })
  const [width, height] = [4032, 3024], photo = { pixels: new Blob([new Uint8Array(width * height * 4)]), width, height }
  for (let id = 0; id < 60; id += 3) {
    const steps = [{ id, fn: 'imread', args: [photo] }, { id: id + 1, fn: 'gray', args: [{ step: id, out: 0 }] }, { id: id + 2, fn: 'GaussianBlur', args: [{ step: id + 1, out: 0 }, [5, 5], 0] }]
    assert.deepEqual(await engine.run({ id, want: 'shape', ref: { step: id + 2, out: 0 }, steps, optimized: false }), [height, width])
  }
  const used = memory!.buffer.byteLength / 2 ** 20
  assert.ok(used < 400, `OpenCV takes ${used} MB`)
})

test('an image that can never fit gives an error, and the next call works', async () => {
  const dot = await cv.imread(plain(1, 1, 7))
  await assert.rejects(dot.resize([30000, 30000]).shape(), { message: 'resize: OpenCV ran out of memory' })
  assert.deepEqual(await dot.resize([2, 2]).shape(), [2, 2, 3])
})
