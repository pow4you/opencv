// The steps that can run on the GPU, and when. Each gives the same pixels as OpenCV. Only
// bilateralFilter calculates with fractions, so it can round a number one level differently.
import { fits, toOpenCV, type Disposables } from './convert.ts'
import type { Pass, Shape } from './gpu.ts'
import type { Mat, OpenCV } from './opencv.ts'
import { signaturesOf } from './signature.ts'

export interface Plan {
  passes: Pass[]
  /** The size of the result. */
  shape: Shape
  /** About how many milliseconds the normal version takes. */
  normal: number
  /** About how many milliseconds the GPU takes. */
  fast: number
  /** Results that come before the image. */
  values?: unknown[]
}

type Planner = (cv: OpenCV, image: Shape, args: any[]) => Omit<Plan, 'shape' | 'fast'> | undefined

/** How to do a step on the GPU. Nothing if the normal version has to do it, for example because of an unusual setting. */
export function planFor(cv: OpenCV, fn: string, image: Shape, args: unknown[]): Plan | undefined {
  const planner = Object.hasOwn(planners, fn) ? planners[fn] : undefined
  if (!planner || image.channels > 4) return
  const inputs = fn === 'gray' ? [] : signaturesOf(fn)[0].inputs.slice(1)
  // Leave wrong arguments to the normal version, which explains what is wrong.
  if (args.length > inputs.length || !inputs.every((param, i) => fits(cv, param, args[i]))) return
  const plan = planner(cv, image, args)
  if (!plan) return
  const { width, height } = image
  const channels = plan.passes.at(-1)!.channels ?? image.channels
  // It looks at about 30 million numbers each millisecond. Starting a pass, and each number in it, takes time as well.
  const fast = plan.passes.reduce((sum, { reads }) => sum + 0.3 + (width * height * channels * (reads + 5)) / 30e6, 0)
  return { ...plan, fast, shape: { width, height, channels } }
}

export const canRunOnGPU = (fn: string): boolean => Object.hasOwn(planners, fn)

const planners: Record<string, Planner> = {
  gray: (_, image) => (image.channels === 3 ? { passes: [grayPass], normal: ms(image, 0.15) } : undefined),

  cvtColor: (cv, image, [code]) => (code === cv.COLOR_BGR2GRAY ? planners.gray(cv, image, []) : undefined),

  threshold: (cv, image, [threshold, maxValue, type]) => {
    // The other types look at the whole image first.
    if (![cv.THRESH_BINARY, cv.THRESH_BINARY_INV, cv.THRESH_TRUNC, cv.THRESH_TOZERO, cv.THRESH_TOZERO_INV].includes(type)) return
    // OpenCV itself says what becomes of each of the 256 levels.
    const { returned, bytes } = tryOut(cv, Uint8Array.from({ length: 256 }, (_, i) => i), (from, to) => cv.threshold(from, to, threshold, maxValue, type))
    return { passes: [{ code: lookUp, numbers: Int32Array.from(bytes), reads: 1 }], normal: ms(image, 0.2), values: [returned] }
  },

  blur: (cv, image, [ksize, anchor, borderType = cv.BORDER_DEFAULT]) => {
    const [width, height] = sizeOf(cv, ksize)
    if (!isCentered(anchor) || borderType !== cv.BORDER_DEFAULT || !isOdd(width) || !isOdd(height) || Math.max(width, height) > 255) return
    if (!isWithin(image, width >> 1, height >> 1)) return
    return { passes: weighted(ones(width), ones(height), width * height, 'mirror'), normal: ms(image, 1) }
  },

  GaussianBlur: (cv, image, [ksize, sigmaX, sigmaY = 0, borderType = cv.BORDER_DEFAULT]) => {
    let [width, height] = sizeOf(cv, ksize)
    const sigmaDown = sigmaY > 0 ? sigmaY : sigmaX
    if (width <= 0 && sigmaX > 0) width = roundToEven(sigmaX * 6 + 1) | 1
    if (height <= 0 && sigmaDown > 0) height = roundToEven(sigmaDown * 6 + 1) | 1
    if (borderType !== cv.BORDER_DEFAULT || !isOdd(width) || !isOdd(height) || !isWithin(image, width >> 1, height >> 1)) return
    const [across, down] = [gaussianWeights(cv, width, sigmaX), gaussianWeights(cv, height, sigmaDown)]
    return { passes: weighted(across, down, 256 * 256, 'mirror'), normal: ms(image, Math.max(width, height) > 5 ? 0.44 * (width + height) : 1.4) }
  },

  medianBlur: (_, image, [ksize]) => {
    if (!isOdd(ksize) || ksize < 3) return
    return { passes: [{ code: median, numbers: Int32Array.of(ksize >> 1), reads: 3 * ksize * ksize }], normal: ms(image, ksize === 3 ? 6 : 17) }
  },

  adaptiveThreshold: (cv, image, [maxValue, method, type, blockSize, C]) => {
    // With Gaussian weights OpenCV calculates in fractions, and a tiny difference would turn black into white.
    if (method !== cv.ADAPTIVE_THRESH_MEAN_C || image.channels !== 1 || !isOdd(blockSize) || blockSize < 3 || blockSize > 255) return
    if (![cv.THRESH_BINARY, cv.THRESH_BINARY_INV].includes(type) || !Number.isFinite(C)) return
    const [across, down] = weighted(ones(blockSize), ones(blockSize), blockSize * blockSize, 'repeatEdge')
    const high = Math.min(255, roundToEven(maxValue))
    if (!(high >= 0)) return
    const inverse = type === cv.THRESH_BINARY_INV
    const compare = Int32Array.of(-(inverse ? Math.floor(C) : Math.ceil(C)), inverse ? 0 : high, inverse ? high : 0)
    return {
      passes: [across, { ...down, code: `${down.code.replace('fn valueAt', 'fn meanAt')}${aboveMean}`, numbers: concat(down.numbers!, compare) }],
      normal: ms(image, 1.2),
    }
  },

  erode: (cv, image, [kernel, ...how]) => morphology(cv, image, [cv.MORPH_ERODE], kernel, how),
  dilate: (cv, image, [kernel, ...how]) => morphology(cv, image, [cv.MORPH_DILATE], kernel, how),
  morphologyEx: (cv, image, [op, kernel, ...how]) => {
    const { MORPH_ERODE: erode, MORPH_DILATE: dilate } = cv
    const steps = { [erode]: [erode], [dilate]: [dilate], [cv.MORPH_OPEN]: [erode, dilate], [cv.MORPH_CLOSE]: [dilate, erode] }[op]
    return steps && morphology(cv, image, steps, kernel, how)
  },

  bilateralFilter: (cv, image, [d, sigmaColor, sigmaSpace, borderType = cv.BORDER_DEFAULT]) => {
    if (image.channels === 4 || borderType !== cv.BORDER_DEFAULT || !Number.isInteger(d) || !(sigmaColor > 0.01) || !(sigmaSpace > 0.01)) return
    const radius = Math.max(1, d > 0 ? Math.trunc(d / 2) : roundToEven(sigmaSpace * 1.5))
    if (!isWithin(image, radius, radius)) return
    const neighbors = neighborsOf(radius, sigmaSpace), count = neighbors.length / 3
    const numbers = concat(Int32Array.of(count), bitsOf(neighbors), bitsOf(colorWeights(image.channels, sigmaColor)))
    return { passes: [{ code: bilateral, numbers, reads: count }], normal: ms(image, 0.45 * count) }
  },
}

/** Milliseconds for the normal version, from the nanoseconds it takes for each number in the image. */
const ms = ({ width, height, channels }: Shape, nanoseconds: number): number => (width * height * channels * nanoseconds) / 1e6

const isOdd = (n: number): boolean => Number.isInteger(n) && n > 0 && n % 2 === 1
const isCentered = (anchor: any): boolean => anchor === undefined || (Array.isArray(anchor) ? anchor : [anchor.x, anchor.y]).every((n: number) => n === -1)
/** A mirror image is only as large as the image. */
const isWithin = ({ width, height }: Shape, across: number, down: number): boolean => across < width && down < height
const sizeOf = (cv: OpenCV, size: unknown): number[] => { const { width, height } = toOpenCV(cv, 'Size', size, []) as any; return [width, height] }
/** Like OpenCV, round a half to the even side. */
const roundToEven = (n: number): number => (Math.abs(n % 1) === 0.5 ? 2 * Math.round(n / 2) : Math.round(n))
const ones = (length: number): number[] => Array(length).fill(1)
const bitsOf = (fractions: Float32Array<ArrayBuffer>): Int32Array<ArrayBuffer> => new Int32Array(fractions.buffer)
const concat = (...lists: Int32Array[]): Int32Array<ArrayBuffer> => Int32Array.from(lists.flatMap((list) => [...list]))

/** Let OpenCV do something to a single row of bytes. */
function tryOut(cv: OpenCV, row: Uint8Array, call: (from: Mat, to: Mat) => unknown): { returned: unknown; bytes: Uint8Array } {
  const from = new cv.Mat(1, row.length, cv.CV_8UC1), to = new cv.Mat()
  try {
    from.data.set(row)
    const returned = call(from, to)
    return { returned, bytes: to.data.slice() }
  } finally {
    from.delete()
    to.delete()
  }
}

/** A blur first goes across, and then down. The numbers in between are whole, so nothing is lost. */
function weighted(across: number[], down: number[], divisor: number, edge: 'mirror' | 'repeatEdge'): [Pass, Pass] {
  const code = weightedSum.replaceAll('EDGE', edge)
  return [
    { code, numbers: Int32Array.of(across.length, 1, 1, 0, ...across), reads: across.length, bits: 16 },
    { code, numbers: Int32Array.of(down.length, divisor, 0, 1, ...down), reads: down.length },
  ]
}

/**
 * OpenCV rounds the weights of a Gaussian blur to 256ths in its own way. To get the same ones,
 * this blurs a single white dot: what is around it then shows the weights.
 */
function gaussianWeights(cv: OpenCV, length: number, sigma: number): number[] {
  if (length === 1) return [256]
  const dot = new Uint8Array(2 * length + 1)
  dot[length] = 255
  const { bytes } = tryOut(cv, dot, (from, to) => cv.GaussianBlur(from, to, { width: length, height: 1 }, sigma, sigma))
  const half = length >> 1
  const weights = [...bytes.subarray(length - half, length + half + 1)]
  // White is 255 and not 256, which only changes numbers above 127. That can only be the middle one.
  weights[half] = 256 - weights.reduce((sum, weight, i) => (i === half ? sum : sum + weight), 0)
  return weights
}

function morphology(cv: OpenCV, image: Shape, steps: number[], kernel: unknown, [anchor, iterations = 1, borderType = cv.BORDER_CONSTANT, borderValue]: any[]): ReturnType<Planner> {
  if (!isCentered(anchor) || borderType !== cv.BORDER_CONSTANT || borderValue !== undefined || !Number.isInteger(iterations) || iterations < 1) return
  const shape = offsetsOf(cv, kernel)
  if (!shape) return
  const { rounds, count } = shape
  const passes = steps.flatMap((step) => Array.from({ length: iterations }, () => rounds.map((offsets): Pass => (
    { code: extreme, numbers: Int32Array.of(offsets.length, step === cv.MORPH_ERODE ? 1 : 0, ...offsets.flat()), reads: offsets.length }
  ))).flat())
  if (passes.length > 16) return
  return { passes, normal: ms(image, steps.length * iterations * (rounds.length === 2 ? 0.23 * Math.sqrt(count) : 0.19 * count)) }
}

/** Where a kernel looks, as steps right and down. A rectangle goes across first and then down, which is less work. */
function offsetsOf(cv: OpenCV, kernel: unknown): { rounds: number[][][]; count: number } | undefined {
  const used: Disposables = []
  try {
    const mat = toOpenCV(cv, 'ByteMat', kernel, used) as Mat
    if (mat.total() === 0) return offsetsIn(3, 3, () => true)
    if (mat.type() !== cv.CV_8UC1) return
    const bytes = mat.data.slice()
    return offsetsIn(mat.cols, mat.rows, (x, y) => bytes[y * mat.cols + x] !== 0)
  } finally {
    for (const item of used) item.delete()
  }
}

function offsetsIn(width: number, height: number, isSet: (x: number, y: number) => boolean): { rounds: number[][][]; count: number } | undefined {
  const across = Array.from({ length: width }, (_, x) => [x - (width >> 1), 0])
  const down = Array.from({ length: height }, (_, y) => [0, y - (height >> 1)])
  const all = down.flatMap(([, y]) => across.map(([x]) => [x, y])).filter(([x, y]) => isSet(x + (width >> 1), y + (height >> 1)))
  if (all.length === 0 || all.length > 2000) return
  return { rounds: all.length === width * height ? [across, down] : [all], count: all.length }
}

/** The pixels around the middle one, in a circle: how far right, how far down, and how much each counts. */
function neighborsOf(radius: number, sigmaSpace: number): Float32Array<ArrayBuffer> {
  const scale = Math.fround(-0.5 / sigmaSpace ** 2)
  const found = []
  for (let y = -radius; y <= radius; y++) for (let x = -radius; x <= radius; x++) {
    const squared = x * x + y * y
    if (squared <= radius * radius) found.push(x, y, Math.exp(squared * scale))
  }
  return Float32Array.from(found)
}

/** How much a pixel counts for each difference in color. */
function colorWeights(channels: number, sigmaColor: number): Float32Array<ArrayBuffer> {
  const scale = Math.fround(-0.5 / sigmaColor ** 2)
  return Float32Array.from({ length: 256 * channels }, (_, difference) => Math.exp(Math.fround(difference * difference * scale)))
}

const grayPass: Pass = {
  channels: 1, reads: 1,
  code: /* wgsl */ `
fn valueAt(x: i32, y: i32, channel: u32) -> u32 {
  // How bright blue, green and red look, in 32768ths.
  return u32(sourceAt(x, y, 0) * 3735 + sourceAt(x, y, 1) * 19235 + sourceAt(x, y, 2) * 9798 + 16384) >> 15;
}
`,
}

/** Turns a result into red, green, blue and alpha, which is what a canvas needs. */
export const canvasPass: Pass = {
  channels: 4, reads: 1,
  code: /* wgsl */ `
fn valueAt(x: i32, y: i32, channel: u32) -> u32 {
  if (channel == 3) { return select(255u, u32(sourceAt(x, y, 3)), SOURCE_CHANNELS == 4); }
  return u32(sourceAt(x, y, select(2 - channel, 0u, SOURCE_CHANNELS == 1)));
}
`,
}

const lookUp = /* wgsl */ `
fn valueAt(x: i32, y: i32, channel: u32) -> u32 {
  return u32(numbers[sourceAt(x, y, channel)]);
}
`

// The numbers are: how many weights, what to divide by, a step right, a step down, and the weights.
const weightedSum = /* wgsl */ `
fn valueAt(x: i32, y: i32, channel: u32) -> u32 {
  let count = numbers[0];
  let divisor = u32(numbers[1]);
  var sum = 0u;
  for (var i = 0; i < count; i++) {
    let away = i - count / 2;
    let there = sourceAt(EDGE(x + away * numbers[2], settings.width), EDGE(y + away * numbers[3], settings.height), channel);
    sum += u32(there) * u32(numbers[4 + i]);
  }
  return (sum + divisor / 2) / divisor;
}
`

// After the weights come: how far above the mean is enough, and the numbers for yes and no.
const aboveMean = /* wgsl */ `
fn valueAt(x: i32, y: i32, channel: u32) -> u32 {
  let more = 4 + numbers[0];
  let at = u32(y) * settings.width + u32(x);
  let pixel = i32(extractBits(original[at / 4], (at % 4) * 8, 8));
  let above = pixel - i32(meanAt(x, y, channel)) > numbers[more];
  return u32(select(numbers[more + 2], numbers[more + 1], above));
}
`

// The numbers are: how many places to look, whether to take the smallest, and the places. Nothing counts past the edge.
const extreme = /* wgsl */ `
fn valueAt(x: i32, y: i32, channel: u32) -> u32 {
  let smallest = numbers[1] == 1;
  var found = select(0, 255, smallest);
  for (var i = 0; i < numbers[0]; i++) {
    let there = vec2i(x + numbers[2 + i * 2], y + numbers[3 + i * 2]);
    if (any(there < vec2i()) || there.x >= i32(settings.width) || there.y >= i32(settings.height)) { continue; }
    let value = sourceAt(there.x, there.y, channel);
    found = select(max(found, value), min(found, value), smallest);
  }
  return u32(found);
}
`

// Count how often each level is there, first in 16 groups of 16 levels, and then in the group that has the middle one.
const median = /* wgsl */ `
fn valueAt(x: i32, y: i32, channel: u32) -> u32 {
  let radius = numbers[0];
  var left = (2 * radius + 1) * (2 * radius + 1) / 2;
  var group = 0;
  for (var round = 0; round < 2; round++) {
    var counts = array<i32, 16>();
    for (var down = -radius; down <= radius; down++) {
      let row = repeatEdge(y + down, settings.height);
      for (var across = -radius; across <= radius; across++) {
        let level = sourceAt(repeatEdge(x + across, settings.width), row, channel);
        if (round == 0) { counts[level >> 4]++; }
        else if (level >> 4 == group) { counts[level & 15]++; }
      }
    }
    var i = 0;
    while (left >= counts[i]) {
      left -= counts[i];
      i++;
    }
    group = group * 16 + i;
  }
  return u32(group);
}
`

// The numbers are: how many neighbors, for each how far right, how far down and its weight, and then the weight of each difference in color.
const bilateral = /* wgsl */ `
fn number(i: i32) -> f32 { return bitcast<f32>(numbers[i]); }

fn colorAt(x: i32, y: i32) -> vec3i {
  if (CHANNELS == 1) { return vec3i(sourceAt(x, y, 0), 0, 0); }
  return vec3i(sourceAt(x, y, 0), sourceAt(x, y, 1), sourceAt(x, y, 2));
}

fn pixelAt(x: i32, y: i32) -> vec3u {
  let count = numbers[0];
  let middle = colorAt(x, y);
  var sum = vec3f();
  var total = 0.0;
  for (var i = 0; i < count; i++) {
    let at = 1 + i * 3;
    let color = colorAt(mirror(x + i32(number(at)), settings.width), mirror(y + i32(number(at + 1)), settings.height));
    let difference = abs(color - middle);
    let weight = number(at + 2) * number(1 + count * 3 + difference.x + difference.y + difference.z);
    sum += vec3f(color) * weight;
    total += weight;
  }
  return vec3u(round(sum / total));
}
`
