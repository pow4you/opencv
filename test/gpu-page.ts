// Compares the GPU with the normal version on real pixels, and times both. Open it with `npm run dev` at /test/gpu.html.
import * as cv from '../src/index.ts'
import { Engine } from '../src/engine.ts'
import { planFor } from '../src/gpu-steps.ts'
import { GPU, GPUProblem } from '../src/gpu.ts'
import { startOpenCV } from '../src/opencv.ts'
import type { SavedArray, Step } from '../src/types.ts'

const status = document.getElementById('status')!
const addRow = (table: string, cells: (string | number)[]) => {
  const row = (document.getElementById(table) as HTMLTableElement).insertRow()
  for (const cell of cells) row.insertCell().textContent = String(cell)
}

/** Smooth areas, hard edges and noise: the things that filters treat differently. */
function picture(width: number, height: number): ImageData {
  const image = new ImageData(width, height)
  let seed = 7
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    seed = (Math.imul(seed, 1103515245) + 12345) >>> 0
    const paper = (x >> 5) + (y >> 5) & 1 ? 150 : 40
    image.data.set([paper + (seed >>> 27), paper + (x & 63), 220 - (y & 127) + (seed >>> 28), 255], (y * width + x) * 4)
  }
  return image
}

type Call = [fn: string, ...args: unknown[]]
const ellipse = (size: number) => Array.from({ length: size }, (_, y) => Array.from({ length: size }, (_, x) => Number(Math.hypot(x - (size >> 1), y - (size >> 1)) <= size / 2)))
const { THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV, MORPH_OPEN, MORPH_CLOSE, COLOR_BGR2GRAY } = cv

const calls: Call[] = [
  ['gray'], ['cvtColor', COLOR_BGR2GRAY],
  ['threshold', 100, 255, THRESH_BINARY], ['threshold', 99.7, 200.5, THRESH_BINARY_INV], ['threshold', 120, 0, THRESH_TRUNC], ['threshold', 80, 0, THRESH_TOZERO], ['threshold', -5, 255, THRESH_TOZERO_INV],
  ['blur', 5], ['blur', [3, 9]], ['blur', 1], ['blur', 55],
  ['GaussianBlur', 3, 0], ['GaussianBlur', 5, 0], ['GaussianBlur', [7, 1], 0], ['GaussianBlur', [9, 5], 2, 0.7], ['GaussianBlur', 0, 3.5], ['GaussianBlur', 51, 0], ['GaussianBlur', 15, 40],
  ['medianBlur', 3], ['medianBlur', 5], ['medianBlur', 7], ['medianBlur', 21],
  ['adaptiveThreshold', 255, cv.ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY, 11, 2], ['adaptiveThreshold', 200, cv.ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY_INV, 31, -3.5], ['adaptiveThreshold', 300, cv.ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY, 101, 0.5],
  ['dilate', null], ['erode', null], ['dilate', ellipse(9)], ['erode', ellipse(7), [-1, -1], 3], ['erode', [[1, 1, 1, 1, 1, 1]], [-1, -1], 2], ['dilate', [[0, 1], [1, 1]]],
  ['morphologyEx', MORPH_CLOSE, ellipse(5)], ['morphologyEx', MORPH_OPEN, null, [-1, -1], 2],
  ['bilateralFilter', 9, 75, 75], ['bilateralFilter', 5, 30, 10], ['bilateralFilter', 15, 120, 40], ['bilateralFilter', 0, 50, 3], ['bilateralFilter', 1, 10, 10], ['bilateralFilter', 25, 200, 100],
]
// Odd sizes, because four numbers go into each piece of memory. The smallest is smaller than many of the filters.
const sizes: [number, number][] = [[641, 479], [64, 65], [333, 10], [31, 9], [1, 50]]

let lastId = 0
/** The steps for a chain of calls, starting from a picture. Results of `threshold` come after a number. */
function stepsFor(image: ImageData, chain: Call[]): Step[] {
  const steps: Step[] = [{ id: ++lastId, fn: 'imread', args: [{ pixels: new Blob([image.data]), width: image.width, height: image.height }] }]
  for (const [fn, ...args] of chain) {
    const before = steps.at(-1)!
    steps.push({ id: ++lastId, fn, args: [{ step: before.id, out: before.fn === 'threshold' ? 1 : 0 }, ...args] })
  }
  return steps
}

async function run(engine: Engine, steps: Step[], optimized: boolean): Promise<{ bytes: Uint8Array; about: SavedArray }> {
  const saved = await engine.run({ id: 1, want: 'saved', ref: { step: steps.at(-1)!.id, out: 0 }, steps, optimized }) as SavedArray[]
  const about = saved.at(-1)!
  return { bytes: new Uint8Array(await about.pixels.arrayBuffer()), about }
}

function difference(want: Uint8Array, got: Uint8Array): { count: number; largest: number } {
  if (want.length !== got.length) return { count: Infinity, largest: Infinity }
  let count = 0, largest = 0
  want.forEach((n, i) => {
    if (n === got[i]) return
    count++
    largest = Math.max(largest, Math.abs(n - got[i]))
  })
  return { count, largest }
}

async function compare(gpu: GPU): Promise<boolean> {
  const engine = await Engine.start()
  const { cv: build } = await startOpenCV()
  let good = true
  for (const [fn, ...args] of calls) {
    let count = 0, largest = 0, total = 0, compared = 0, problem = ''
    for (const [width, height] of sizes) for (const channels of [3, 1]) {
      const start: Call[] = channels === 1 ? [['gray']] : []
      const image = picture(width, height)
      const plan = planFor(build, fn, { width, height, channels }, args)
      // Straight to the GPU, so that a quiet switch to the normal version can't pass for a match.
      if (!plan) continue
      try {
        const { bytes: data } = await run(engine, stepsFor(image, start), false)
        const { bytes: want } = await run(engine, stepsFor(image, [...start, [fn, ...args]]), false)
        const result = await gpu.run(plan.passes, gpu.upload({ data, width, height, channels }))
        let got = new Uint8Array()
        await gpu.download(result, (bytes) => { got = bytes.slice() })
        const off = difference(want, got)
        count += off.count
        largest = Math.max(largest, off.largest)
        total += want.length
        compared++
      } catch (error) {
        problem = (error as Error).message
        break
      }
    }
    // Only the bilateral filter calculates with fractions.
    const passed = !problem && compared > 0 && (fn === 'bilateralFilter' ? largest <= 1 && count <= total / 1000 : count === 0)
    good &&= passed
    addRow('checks', [`${fn}(${args.map((arg) => (Array.isArray(arg) && Array.isArray(arg[0]) ? `${arg[0].length} × ${arg.length}` : JSON.stringify(arg))).join(', ')})`, compared, problem || `${count} of ${total}`, largest, passed ? '✓' : '✗'])
  }
  return good
}

const say = (id: string, passed: boolean, good: string, bad: string): boolean => {
  document.getElementById(id)!.textContent = passed ? `✓ ${good}` : `✗ ${bad}`
  return passed
}

const scan: Call[] = [['medianBlur', 5], ['gray'], ['GaussianBlur', 15, 0], ['adaptiveThreshold', 255, cv.ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY, 31, 5], ['morphologyEx', MORPH_CLOSE, ellipse(5)]]

/** Count how often images go to the GPU and back while something runs. */
async function countTrips<T>(work: () => Promise<T>): Promise<{ result: T; up: number; down: number }> {
  const { upload, download } = GPU.prototype
  let up = 0, down = 0
  GPU.prototype.upload = function (...args) { up++; return upload.apply(this, args) }
  GPU.prototype.download = function (...args) { down++; return download.apply(this, args) }
  try {
    return { result: await work(), up, down }
  } finally {
    Object.assign(GPU.prototype, { upload, download })
  }
}

/** A chain of steps should only go to the GPU once, and come back once. */
async function staysThere(): Promise<boolean> {
  const engine = await Engine.start()
  const steps = stepsFor(picture(1500, 1001), scan)
  const { bytes: want } = await run(await Engine.start(), steps, false)
  // The size alone should not bring anything back.
  const size = await countTrips(() => engine.run({ id: 1, want: 'shape', ref: { step: steps.at(-1)!.id, out: 0 }, steps, optimized: true }))
  const { result, up: later, down } = await countTrips(() => run(engine, steps, true))
  const { count } = difference(want, result.bytes)
  // Two results of the same image, of which the second step can use what is already there.
  const again = await countTrips(() => run(engine, [...steps, { id: ++lastId, fn: 'medianBlur', args: [{ step: steps[0].id, out: 0 }, 7] }], true))
  const up = size.up + later
  return say('chain', size.down === 0 && String(size.result) === '1001,1500' && up === 1 && down === 1 && count === 0 && again.up === 0,
    'A chain of 5 steps went to the GPU once and came back once, with the same pixels as the normal version.',
    `A chain of 5 steps went to the GPU ${up} times and came back ${size.down + down} times, its size was ${size.result}, and ${count} pixels differ. Using the picture again sent it ${again.up} more times.`)
}

/** The last part of the way, to a canvas, for gray, color, and color with transparency. */
async function drawsTheSame(): Promise<boolean> {
  const image = picture(1001, 999)
  let count = 0, down = 0
  const chains: Call[][] = [[['medianBlur', 5], ['gray']], [['medianBlur', 5]], [['cvtColor', cv.COLOR_BGR2BGRA], ['medianBlur', 5]], [['gray'], ['GaussianBlur', 25, 0], ['threshold', 90, 255, THRESH_BINARY]]]
  for (const chain of chains) {
    const steps = stepsFor(image, chain), last = steps.at(-1)!
    const draw = async (optimized: boolean) => await (await Engine.start()).run({ id: 1, want: 'pixels', ref: { step: last.id, out: last.fn === 'threshold' ? 1 : 0 }, steps, optimized }) as ImageData
    const want = await draw(false), got = await countTrips(() => draw(true))
    count += difference(new Uint8Array(want.data), new Uint8Array(got.result.data)).count
    down += got.down
  }
  return say('canvas', count === 0 && down === chains.length, 'Results look the same on a canvas.', `On a canvas, ${count} numbers differ after ${down} trips.`)
}

/** The memory of many large pictures has to be freed, also on the GPU. */
async function freesMemory(): Promise<boolean> {
  const { createBuffer } = GPUDevice.prototype, { destroy } = GPUBuffer.prototype
  const sizes = new Map<GPUBuffer, number>()
  let most = 0, all = 0
  GPUDevice.prototype.createBuffer = function (about) {
    const buffer = createBuffer.call(this, about)
    sizes.set(buffer, about.size)
    all += about.size
    most = Math.max(most, [...sizes.values()].reduce((a, b) => a + b, 0))
    return buffer
  }
  GPUBuffer.prototype.destroy = function () { sizes.delete(this); return destroy.call(this) }
  try {
    const engine = await Engine.start(), image = picture(3000, 2000)
    for (let i = 0; i < 25; i++) await run(engine, stepsFor(image, scan), true)
    const mb = (bytes: number) => `${Math.round(bytes / 2 ** 20)} MB`
    return say('memory', most < 600 * 2 ** 20 && all > 2 * most, `Working on 25 large pictures used ${mb(all)} on the GPU in total, and never more than ${mb(most)} at once.`, `25 large pictures took ${mb(most)} of ${mb(all)} on the GPU at once.`)
  } finally {
    Object.assign(GPUDevice.prototype, { createBuffer })
    Object.assign(GPUBuffer.prototype, { destroy })
  }
}

/** Losing the GPU halfway through a chain has to give the right pixels, and not a black picture. */
async function survivesLoss(): Promise<boolean> {
  const steps = stepsFor(picture(1500, 1001), scan)
  const { bytes: want } = await run(await Engine.start(), steps, false)
  const { run: runPasses } = GPU.prototype
  let lost = 0
  GPU.prototype.run = function (...args) {
    if (++lost === 3) this.device.destroy()
    return runPasses.apply(this, args)
  }
  try {
    const { bytes } = await run(await Engine.start(), steps, true)
    const { count } = difference(want, bytes)
    return say('loss', lost >= 3 && count === 0, 'After losing the GPU halfway, the normal version took over.', `After losing the GPU halfway, ${count} pixels were wrong.`)
  } finally {
    GPU.prototype.run = runPasses
  }
}

/** A result that got lost on the way back is an error. */
async function noticesLoss(gpu: GPU): Promise<boolean> {
  const image = gpu.upload({ data: new Uint8Array(1_000_000).fill(9), width: 1000, height: 1000, channels: 1 })
  gpu.device.destroy()
  const passed = await gpu.download(image, () => {}).then(() => false, (error) => error instanceof GPUProblem)
  return passed || say('loss', false, '', 'Losing the GPU went unnoticed.')
}

/** The middle one of a few runs through the whole library, with fresh steps each time. */
async function time(image: cv.Image, work: (image: cv.Image, run: number) => cv.Image | Promise<unknown>, optimized: boolean): Promise<number> {
  cv.setUseOptimized(optimized)
  const runs = []
  for (let i = 0; i < 5; i++) {
    const started = performance.now()
    const result = work(image, i)
    await (result instanceof cv.Image ? result.mean() : result)
    runs.push(performance.now() - started)
  }
  return runs.sort((a, b) => a - b)[2]
}

async function timings(): Promise<void> {
  const round = await cv.getStructuringElement(cv.MORPH_ELLIPSE, 9)
  const chain = (image: cv.Image) => image.medianBlur(5).gray().gaussianBlur(15, 0).adaptiveThreshold(255, cv.ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY, 31, 5)
  const works: Record<string, (image: cv.Image, run: number) => cv.Image | Promise<unknown>> = {
    'bilateralFilter(9, 75, 75)': (image, i) => image.bilateralFilter(9, 75, 75 + i),
    'GaussianBlur(5, 0)': (image) => image.gaussianBlur(5, 0),
    'GaussianBlur(15, 0)': (image) => image.gaussianBlur(15, 0),
    'GaussianBlur(51, 0)': (image) => image.gaussianBlur(51, 0),
    'medianBlur(3)': (image) => image.medianBlur(3),
    'medianBlur(5)': (image) => image.medianBlur(5),
    'medianBlur(15)': (image) => image.medianBlur(15),
    'dilate(9 × 9 ellipse)': (image) => image.dilate(round),
    'blur(15)': (image) => image.blur(15),
    'a chain of 4': chain,
    'a chain of 4, to a canvas': (image) => chain(image).toImageData(),
  }
  for (const [width, height] of [[640, 480], [1920, 1080], [4000, 3000]]) {
    const image = await cv.imread(picture(width, height))
    for (const [name, work] of Object.entries(works)) {
      const normal = await time(image, work, false), gpu = await time(image, work, true)
      addRow('times', [`${name}, ${width} × ${height}`, normal.toFixed(1), gpu.toFixed(1), `${(normal / gpu).toFixed(1)}×`])
    }
  }
}

/** The GPU draws the page too, so a long job on it would freeze everything on the screen. */
async function staysSmooth(): Promise<boolean> {
  const image = await cv.imread(picture(4000, 3000))
  cv.setUseOptimized(true)
  await image.bilateralFilter(9, 75, 75).mean()
  let longest = 0, frames = 0, last = performance.now(), busy = true
  const frame = () => {
    longest = Math.max(longest, performance.now() - last)
    last = performance.now()
    frames++
    if (busy) requestAnimationFrame(frame)
  }
  requestAnimationFrame(frame)
  const started = performance.now()
  await image.bilateralFilter(61, 75, 75).gaussianBlur(101, 0).medianBlur(5).mean()
  busy = false
  frame()
  if (document.hidden) return say('smooth', false, '', 'Browsers draw nothing on a hidden page. Keep this one in view and reload it.')
  const took = `Huge filters took ${Math.round(performance.now() - started)} ms. The longest gap between two frames was ${Math.round(longest)} ms.`
  return say('smooth', frames > 10 && longest < 60, took, took)
}

const gpu = await GPU.start()
if (!gpu) status.textContent = 'This browser has no WebGPU, so everything runs the normal way.'
else {
  const passed = [await compare(gpu), await staysThere(), await drawsTheSame(), await freesMemory(), await survivesLoss(), await noticesLoss(gpu), await staysSmooth()]
  status.textContent = 'Timing…'
  await timings()
  status.textContent = passed.every(Boolean) ? 'Everything passed.' : 'Something failed, see ✗ below.'
}
