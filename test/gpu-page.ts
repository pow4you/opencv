// Compares the GPU with the normal version on real pixels, and times both. Open it with `npm run dev` at /test/gpu.html.
import * as cv from '../src/index.ts'
import { GPU } from '../src/gpu.ts'

const status = document.getElementById('status')!
const addRow = (table: string, cells: (string | number)[]) => {
  const row = (document.getElementById(table) as HTMLTableElement).insertRow()
  for (const cell of cells) row.insertCell().textContent = String(cell)
}

/** Smooth areas, hard edges and noise: the things this filter treats differently. */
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

const settings: { size: [width: number, height: number]; filter: [d: number, sigmaColor: number, sigmaSpace: number] }[] = [
  { size: [640, 480], filter: [9, 75, 75] },
  { size: [641, 479], filter: [5, 30, 10] },
  { size: [333, 777], filter: [15, 120, 40] },
  { size: [500, 301], filter: [0, 50, 3] }, // the size of the window follows from the last number
  { size: [257, 100], filter: [1, 10, 10] },
  { size: [64, 65], filter: [25, 200, 100] },
  { size: [31, 9], filter: [9, 5, 2] },
]

async function compare(gpu: GPU): Promise<boolean> {
  let good = true
  cv.setUseOptimized(false)
  for (const { size: [width, height], filter } of settings) {
    const color = await cv.imread(picture(width, height))
    for (const [name, image, channels] of [['color', color, 3], ['gray', color.gray(), 1]] as const) {
      const source = Uint8Array.from((await image.toArray()).flat())
      const want = (await image.bilateralFilter(...filter).toArray()).flat()
      // Straight to the GPU, so that a quiet switch to the normal version can't pass for a match.
      const got = await gpu.bilateralFilter({ data: source, width, height, channels }, ...filter)
      const off = want.map((n, i) => Math.abs(n - got[i]))
      const largest = off.reduce((a, b) => Math.max(a, b), 0)
      const share = off.filter(Boolean).length / off.length
      const passed = got.length === want.length && largest <= 1 && share < 0.01
      good &&= passed
      addRow('checks', [`${width} × ${height} ${name}, ${filter.join(', ')}`, `${(share * 100).toFixed(3)}%`, largest, passed ? '✓' : '✗'])
    }
  }
  return good
}

/** The middle one of a few runs through the whole library, with a fresh step each time. */
async function time(image: cv.Image, optimized: boolean): Promise<number> {
  cv.setUseOptimized(optimized)
  const runs = []
  for (let i = 0; i < 5; i++) {
    const started = performance.now()
    await image.bilateralFilter(9, 75, 75 + i).mean()
    runs.push(performance.now() - started)
  }
  return runs.sort((a, b) => a - b)[2]
}

async function timings(): Promise<void> {
  for (const [width, height] of [[100, 100], [320, 240], [640, 480], [1280, 720], [1920, 1080], [4000, 3000]]) {
    const color = await cv.imread(picture(width, height))
    for (const [name, image] of [['color', color], ['gray', color.gray()]] as const) {
      const normal = await time(image, false), gpu = await time(image, true)
      addRow('times', [`${width} × ${height} ${name}`, normal.toFixed(1), gpu.toFixed(1), `${(normal / gpu).toFixed(1)}×`])
    }
  }
}

const gpu = await GPU.start()
if (!gpu) status.textContent = 'This browser has no WebGPU, so everything runs the normal way.'
else {
  const good = await compare(gpu)
  status.textContent = good ? 'The GPU matches. Timing…' : 'The GPU does not match.'
  await timings()
  if (good) status.textContent = 'The GPU matches the normal version.'
}
