// Neural networks. Their answers are compared with Python's in parity.test.ts.
import './browser.ts'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { Engine } from '../src/engine.ts'
import * as cv from '../src/index.ts'
import type { Step } from '../src/types.ts'

const model = (name: string) => new Blob([readFileSync(new URL(`./parity/models/${name}`, import.meta.url))])
const image = await cv.imread(new ImageData(new Uint8ClampedArray(80 * 60 * 4).map((_, i) => (i * 31) % 251), 80))
const blob = image.blobFromImage(1 / 255, [16, 16])
const small = async () => (await cv.readNetFromONNX(model('small.onnx'))).setInput(blob)

const shapeOf = (list: unknown): number[] => (Array.isArray(list) ? [list.length, ...shapeOf(list[0])] : [])

test('arrays keep all of their dimensions', async () => {
  assert.deepEqual(shapeOf(await blob.toArray()), [1, 3, 16, 16])
  assert.deepEqual(shapeOf(await (await small()).forward().toArray()), [1, 4, 8, 8])
  assert.deepEqual(await blob.shape(), [1, 3, 16, 16])
})

test('at() picks a part, like square brackets in Python', async () => {
  const mask = (await small()).forward('mask')
  const all = await mask.toArray<number[][][][]>()
  assert.deepEqual(await mask.at(0, 2).toArray(), all[0][2])
  assert.deepEqual(await mask.at(0, -1).toArray(), all[0][3])
  assert.deepEqual(await mask.at(0, 2, 5).toArray(), [all[0][2][5]])
  assert.deepEqual(await mask.at(0, 2, 5, 1).toArray(), [[all[0][2][5][1]]])
  assert.deepEqual(await image.at(7).toArray(), [(await image.toArray())[7]])
  await assert.rejects(mask.at(0).toArray(), { message: 'at: this picks 4 × 8 × 8 numbers, but a picture has 2 dimensions. Give 1 more number' })
  await assert.rejects(mask.at(0, 4).toArray(), { message: 'at: there is no 4 here, only 0 to 3' })
  await assert.rejects(mask.at(0, 0, 0, 0, 0).toArray(), { message: 'at: this has only 4 dimensions: 1 × 4 × 8 × 8' })
})

test('a part of a result is a picture like any other', async () => {
  const { width, height, data } = await (await small()).forward('mask').at(0, 0).resize([80, 60]).toImageData()
  assert.deepEqual([width, height], [80, 60])
  assert.ok(data[0] > 100)
  await assert.rejects((await small()).forward('mask').toImageData(), { message: 'toImageData: this is not a picture, but 1 × 4 × 8 × 8 numbers. Pick a part of it with at(), like at(0, 0)' })
})

test('a list of names gives a list of results, in that order', async () => {
  const net = await small()
  const [scores, mask, again] = await net.forward(['scores', 'mask', 'scores'])
  assert.deepEqual(shapeOf(await scores.toArray()), [1, 4])
  assert.deepEqual(await mask.toArray(), await net.forward('mask').toArray())
  assert.deepEqual(await again.toArray(), await scores.toArray())
})

test('changing a list of numbers after setInput does not change the input', async () => {
  const numbers = [[1, 2, 3]]
  const net = (await cv.readNetFromONNX(model('two-inputs.onnx'))).setInput(numbers, 'left').setInput([[4, 5]], 'right')
  const before = await net.forward().toArray()
  numbers[0][0] = 100
  assert.deepEqual(await net.forward().toArray(), before)
})

test('giving an input again replaces it', async () => {
  const net = await small()
  const other = image.blobFromImage(1 / 255, [32, 32])
  assert.deepEqual(shapeOf(await net.setInput(other).forward('mask').toArray()), [1, 4, 16, 16])
  assert.deepEqual(shapeOf(await net.setInput(blob, 'image').forward('mask').toArray()), [1, 4, 8, 8])
  assert.deepEqual(shapeOf(await net.setInput(other).forward('mask').toArray()), [1, 4, 16, 16])
})

test('a new input leaves earlier results alone', async () => {
  const net = await small()
  const before = net.forward('scores')
  net.setInput(image.gray().cvtColor(cv.COLOR_GRAY2BGR).blobFromImage(1 / 255, [16, 16]))
  const after = net.forward('scores')
  assert.notDeepEqual(await before.toArray(), await after.toArray())
  assert.deepEqual(await before.toArray(), await (await small()).forward('scores').toArray())
})

test('a model still works after an OpenCV error', async () => {
  const net = await small()
  const before = await net.forward('scores').toArray()
  await assert.rejects(net.forward('scores').cvtColor(cv.COLOR_BGR2GRAY).toArray())
  assert.deepEqual(await net.forward('scores').toArray(), before)
})

test('something that learns can use the result of a model', async () => {
  const background = cv.createBackgroundSubtractorMOG2()
  const picture = (await small()).forward('mask').at(0, 0).convertScaleAbs(255)
  const empty = cv.convertScaleAbs(Array.from({ length: 8 }, () => Array(8).fill(0)))
  for (let i = 0; i < 5; i++) await background.apply(empty)
  assert.equal(await (await background.apply(picture)).countNonZero(), await picture.countNonZero())
  // It still knows what it had learned before it saw the result of the model.
  assert.equal(await (await background.apply(empty)).countNonZero(), 0)
})

test('older results make room for a large model', async () => {
  const engine = await Engine.start({ withModels: true })
  const run = (step: Step) => engine.run({ id: 1, want: 'image', ref: { step: step.id, out: 0 }, steps: [step], optimized: true })
  const pixels = new Blob([new Uint8Array(4000 * 3000 * 4)])
  for (let id = 1; id < 16; id++) await run({ id, fn: 'imread', args: [{ pixels, width: 4000, height: 3000 }] })
  // The small model, with 300 MB of notes: a field with number 6, as long as the next bytes say.
  const length = 300 * 2 ** 20
  const header = [0x32, ...[0, 7, 14, 21, 28].map((shift) => ((length >> shift) & 127) | (shift < 28 ? 128 : 0))]
  await run({ id: 20, fn: 'readNetFromONNX', args: [new Blob([model('small.onnx'), new Uint8Array(header), new Uint8Array(length)])] })
})

const mistakes: [what: string, call: () => Promise<unknown>, says: string | RegExp][] = [
  ['a file that is not a model', () => cv.readNetFromONNX(new Blob(['<html>Not found</html>'])), 'readNetFromONNX: this file is not an ONNX model, or it is damaged'],
  ['an empty file', () => cv.readNetFromONNX(new Blob([])), 'readNetFromONNX: this file is empty'],
  ['a file of another kind', () => cv.readNetFromTFLite(model('small.onnx')), 'readNetFromTFLite: this file is not a TensorFlow Lite model, or it is damaged'],
  ['a file that is not a TensorFlow model', () => cv.readNetFromTensorflow(new Blob(['<html>Not found</html>'])), 'readNetFromTensorflow: this file is not a TensorFlow model, or it is damaged'],
  ['a path', () => cv.readNetFromONNX('model.onnx' as never), 'readNetFromONNX: model should be a file or another Blob, like the one from fetch(url).then((r) => r.blob())'],
  ['a step that OpenCV does not know', () => cv.readNetFromONNX(model('unknown-step.onnx')), "readNetFromONNX: OpenCV can't run this model, because it doesn't know its step Teleport"],
  ['no input', async () => (await cv.readNetFromONNX(model('small.onnx'))).forward().toArray(), 'Net.forward: this needs an input first. Give it one with setInput()'],
  ['an output that is not there', async () => (await small()).forward('msk').toArray(), 'Net.forward: there is no output called msk, only mask and scores'],
  ['an output in a list that is not there', async () => (await small()).forward(['mask', 'msk']), 'Net.forward: there is no output called msk, only mask and scores'],
  ['an input that is not there', async () => (await small()).setInput(blob, 'img').forward().toArray(), 'Net.forward: this model has no input called img'],
  ['a picture as it is', async () => (await small()).setInput(image).forward().toArray(), 'Net.forward: the input image needs 32-bit floats (CV_32F), but it has 8-bit numbers (CV_8U). Turn a picture into an input with blobFromImage()'],
  ['an input of the wrong size', async () => (await cv.readNetFromONNX(model('faces.onnx'))).setInput(blob).forward().toArray(), "Net.forward: this model can't work with an input of 1 × 3 × 16 × 16 numbers. It was made for another size"],
  ['a path for the face detector', async () => cv.FaceDetectorYN_create('model.onnx' as never, '', [64, 64]).detect(image), 'FaceDetectorYN: model should be a file or another Blob, like the one from fetch(url).then((r) => r.blob())'],
  ['a file for the face detector that is not a model', async () => cv.FaceDetectorYN_create(new Blob(['<html>Not found</html>']), '', [64, 64]).detect(image), 'FaceDetectorYN: this file is not an ONNX model, or it is damaged'],
  ['a result with more dimensions for a picture function', async () => (await small()).forward('mask').canny(50, 100).toArray(), 'Canny: this works on a picture, but the image has 1 × 4 × 8 × 8 numbers. Pick a part of it with at(), like at(0, 0)'],
  ['a result with more dimensions for something that learns', async () => cv.createBackgroundSubtractorMOG2().apply((await small()).forward('mask')), 'BackgroundSubtractorMOG2.apply: this works on a picture, but the image has 1 × 4 × 8 × 8 numbers. Pick a part of it with at(), like at(0, 0)'],
]
for (const [what, call, says] of mistakes) {
  test(`${what} is explained`, () => assert.rejects(call, typeof says === 'string' ? { message: says } : says))
}
