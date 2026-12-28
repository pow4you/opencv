import { workersStarted } from './browser.ts'
import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as cv from '../src/index.ts'

/** Gray squares on black, for something to find. */
function squares(count = 4, level = 200): ImageData {
  const image = new ImageData(new Uint8ClampedArray(120 * 120 * 4).fill(0), 120)
  for (let y = 0; y < 120; y++) for (let x = 0; x < 120; x++) {
    const inside = x % 30 > 8 && x % 30 < 24 && y % 30 > 8 && y % 30 < 24 && Math.floor(y / 30) < count
    image.data.set(inside ? [level, level, level, 255] : [0, 0, 0, 255], (y * 120 + x) * 4)
  }
  return image
}

test('making and changing something starts nothing', () => {
  cv.createCLAHE(2, [8, 8]).setClipLimit(4)
  assert.equal(workersStarted, 0)
})

test('a setting only counts for what comes after it', async () => {
  const image = (await cv.imread(squares())).gray()
  const clahe = cv.createCLAHE(1)
  const before = clahe.apply(image)
  clahe.setClipLimit(40)
  const after = clahe.apply(image)
  // Ask for them in the other order, so that the first one has to be worked out with the old setting.
  const [high, low] = [await after.toArray(), await before.toArray()]
  assert.notDeepEqual(high, low)
  assert.deepEqual(low, await cv.createCLAHE(1).apply(image).toArray())
})

test('settings are plain objects, and a typo is explained', async () => {
  const image = await cv.imread(squares())
  const found = await cv.FastFeatureDetector_create(10, false).detect(image)
  assert.ok(found.length > 0 && typeof found[0].pt.x === 'number')
  await assert.rejects(cv.SimpleBlobDetector_create({ minSize: 3 } as never).detect(image), /SimpleBlobDetector.*no setting called minSize/)
})

test('an image made by a class goes on in a chain', async () => {
  const image = (await cv.imread(squares())).gray()
  const count = await cv.createCLAHE().apply(image).threshold(100, 255, cv.THRESH_BINARY).countNonZero()
  assert.ok(count > 0)
})

test('the background remover learns from every frame, also when they are sent at once', async () => {
  const background = cv.createBackgroundSubtractorMOG2(10, 16, false)
  const empty = (await cv.imread(squares(0))).gray(), full = (await cv.imread(squares(4))).gray()
  await Promise.all(Array.from({ length: 10 }, () => background.apply(empty)))
  const mask = await background.apply(full)
  assert.ok(await mask.countNonZero() > 1000)
  assert.equal(await (await background.apply(empty)).countNonZero(), 0)
})

test('its pictures outlive an OpenCV error, and it says that it forgot what it learned', async () => {
  const background = cv.createBackgroundSubtractorMOG2()
  const image = await cv.imread(squares())
  const mask = await background.apply(image)
  await assert.rejects(image.gray().cvtColor(cv.COLOR_BGR2GRAY).toArray())
  assert.equal((await mask.toArray()).length, 120)
  await assert.rejects(background.apply(image), /BackgroundSubtractorMOG2.apply: .*forgot what it had learned.*new one/)
})

test('a video of any length does not fill the memory', async () => {
  const background = cv.createBackgroundSubtractorMOG2()
  const frame = await cv.imread(new ImageData(new Uint8ClampedArray(1500 * 1000 * 4).fill(90), 1500))
  for (let i = 0; i < 300; i++) await background.apply(frame.blur(1 + (i % 9)))
  const mask = await background.apply(frame)
  assert.equal((await mask.toArray()).length, 1000)
})

test('what is no longer used is cleaned up in the worker', async () => {
  const { setFlagsFromString } = await import('node:v8')
  const { runInNewContext } = await import('node:vm')
  setFlagsFromString('--expose-gc')
  const collect = runInNewContext('gc') as () => void
  const frame = await cv.imread(new ImageData(new Uint8ClampedArray(1500 * 1000 * 4).fill(90), 1500))
  // Each of these holds more than 100 MB in the worker, which has room for 1 GB.
  for (let i = 0; i < 25; i++) {
    await cv.createBackgroundSubtractorMOG2().apply(frame)
    collect()
    await new Promise((resolve) => setTimeout(resolve, 5))
  }
})
