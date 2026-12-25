import type { Mat, OpenCV } from './opencv.ts'
import type { Param } from './signature.ts'

/** Things to free once a call is done. */
export type Disposables = { delete(): void }[]

type Fields = Record<string, any>
const isObject = (v: unknown): v is Fields => typeof v === 'object' && v !== null && !Array.isArray(v)
const isNumbers = (v: unknown, length?: number): v is number[] =>
  Array.isArray(v) && (length === undefined || v.length === length) && v.every((n) => typeof n === 'number')
const isPoint = (v: unknown) => isNumbers(v, 2) || (isObject(v) && 'x' in v && !('width' in v))
const isSize = (v: unknown) => typeof v === 'number' || isNumbers(v, 2) || (isObject(v) && 'width' in v && !('x' in v))
const isList = (v: unknown) => Array.isArray(v)
// By the time these run, images have been swapped for the Mats they stand for.
const isMatrix = (v: unknown) => typeof v !== 'string' && typeof v !== 'boolean' && v !== undefined

/** What each type accepts, both as a check and in words. */
const accepts: Record<string, [check: (v: unknown) => boolean, words: string]> = {
  int: [(v) => typeof v === 'number' || typeof v === 'boolean', 'a number'],
  double: [(v) => typeof v === 'number', 'a number'],
  Flags: [(v) => typeof v === 'number', 'a number'],
  bool: [(v) => typeof v === 'boolean' || typeof v === 'number', 'true or false'],
  string: [(v) => typeof v === 'string', 'text'],
  Point: [isPoint, 'a point like [x, y]'],
  Size: [isSize, 'a size like [width, height]'],
  Rect: [(v) => isNumbers(v, 4) || (isObject(v) && 'x' in v && 'width' in v), 'a rectangle like [x, y, width, height]'],
  RotatedRect: [(v) => (isObject(v) && 'center' in v) || (isList(v) && isPoint((v as unknown[])[0])), 'a rotated rectangle like [[x, y], [width, height], angle]'],
  Scalar: [(v) => typeof v === 'number' || (isNumbers(v) && v.length <= 4), 'a color like [blue, green, red]'],
  TermCriteria: [(v) => isNumbers(v, 3), 'criteria like [type, maxCount, epsilon]'],
  Moments: [(v) => isObject(v) && 'm00' in v, 'the result of moments()'],
  Numbers: [(v) => isNumbers(v), 'a list of numbers'],
  Mat: [isMatrix, 'an image or numbers'],
  IntMat: [isMatrix, 'an image or numbers'],
  ByteMat: [isMatrix, 'an image or numbers'],
  MatVector: [isList, 'a list of images'],
  IntMatVector: [isList, 'a list of images or points'],
  KeyPointVector: [isList, 'a list of keypoints'],
  DMatchVector: [isList, 'a list of matches'],
  DMatchVectorVector: [isList, 'a list of lists of matches'],
  CharVectorVector: [isList, 'a list of lists of numbers'],
}

export const fits = ({ type, optional }: Param, value: unknown): boolean => (value === undefined ? optional : accepts[type][0](value))

export function checkArgument(param: Param, value: unknown): void {
  if (!fits(param, value)) throw new Error(`${param.name} ${value === undefined ? 'is missing. It' : ''} should be ${accepts[param.type][1]}`.replace('  ', ' '))
}

const toPoint = (v: any) => (Array.isArray(v) ? { x: v[0], y: v[1] } : v)
const toSize = (v: any) => (typeof v === 'number' ? { width: v, height: v } : Array.isArray(v) ? { width: v[0], height: v[1] } : v)
const toScalar = (v: any) => [...(typeof v === 'number' ? [v] : v), 0, 0, 0, 0].slice(0, 4)

/** Turn a JavaScript value into what the OpenCV build expects. */
export function toOpenCV(cv: OpenCV, type: string, value: any, used: Disposables): unknown {
  const keep = <T extends { delete(): void }>(made: T): T => { used.push(made); return made }
  const list = (name: string, items: unknown[]) => {
    const vector = keep(new cv[name]())
    for (const item of items) vector.push_back(item)
    return vector
  }
  switch (type) {
    case 'Point': return toPoint(value)
    case 'Size': return toSize(value)
    case 'Rect': return Array.isArray(value) ? { x: value[0], y: value[1], width: value[2], height: value[3] } : value
    case 'RotatedRect': return Array.isArray(value) ? { center: toPoint(value[0]), size: toSize(value[1]), angle: value[2] } : value
    case 'Scalar': return toScalar(value)
    case 'TermCriteria': return { type: value[0], maxCount: value[1], epsilon: value[2] }
    case 'bool': return Boolean(value)
    case 'int': return Number(value)
    // The build wants an enum object here. It quietly takes a plain number for 0.
    case 'Flags': return { value }
    case 'Mat': case 'IntMat': case 'ByteMat': return value instanceof cv.Mat ? value : keep(toMat(cv, value, type))
    case 'MatVector': case 'IntMatVector': return list('MatVector', value.map((item: unknown) => toOpenCV(cv, type.replace('Vector', ''), item, used)))
    case 'KeyPointVector': return list(type, value.map((k: Fields) => ({ angle: -1, response: 0, octave: 0, class_id: -1, ...k, pt: toPoint(k.pt) })))
    case 'DMatchVector': return list(type, value.map((m: Fields) => ({ imgIdx: -1, ...m })))
    case 'DMatchVectorVector': return list(type, value.map((item: unknown) => toOpenCV(cv, 'DMatchVector', item, used)))
    case 'CharVectorVector': return list(type, value.map((item: number[]) => list('CharVector', item)))
    default: return value
  }
}

/** Plain numbers become a matrix the way they do in numpy: rows, then columns, then channels. */
function toMat(cv: OpenCV, value: any, type: string): Mat {
  if (value === null || value.length === 0) return new cv.Mat()
  if (typeof value === 'number') return filled(cv, 4, 1, 1, cv.CV_64F, [value, 0, 0, 0])
  if (ArrayBuffer.isView(value)) return filled(cv, 1, (value as Uint8Array).length, 1, depthOf(cv, value), value as Uint8Array)

  const depth = type === 'IntMat' ? cv.CV_32S : type === 'ByteMat' ? cv.CV_8U : cv.CV_32F
  if (isObject(value[0])) return filled(cv, value.length, 1, 2, depth, value.flatMap(({ x, y }: Fields) => [x, y]))
  if (!Array.isArray(value[0])) return filled(cv, 1, value.length, 1, depth, value)
  const [row] = value
  if (value.some((other: unknown[]) => other.length !== row.length)) throw new Error('every row of a matrix needs the same length')
  return filled(cv, value.length, row.length, Array.isArray(row[0]) ? row[0].length : 1, depth, value.flat(2))
}

function filled(cv: OpenCV, rows: number, cols: number, channels: number, depth: number, numbers: ArrayLike<number>): Mat {
  const mat = new cv.Mat(rows, cols, depth + (channels - 1) * (cv.CV_8UC2 - cv.CV_8UC1))
  numbersOf(cv, mat).set(numbers)
  return mat
}

function depthOf(cv: OpenCV, array: ArrayBufferView): number {
  if (array instanceof Uint8Array || array instanceof Uint8ClampedArray) return cv.CV_8U
  if (array instanceof Int8Array) return cv.CV_8S
  if (array instanceof Uint16Array) return cv.CV_16U
  if (array instanceof Int16Array) return cv.CV_16S
  if (array instanceof Int32Array) return cv.CV_32S
  if (array instanceof Float32Array) return cv.CV_32F
  if (array instanceof Float64Array) return cv.CV_64F
  throw new Error(`${array.constructor.name} can't be used as a matrix`)
}

/** A view of a Mat's numbers, valid until OpenCV next allocates memory. */
function numbersOf(cv: OpenCV, mat: Mat) {
  switch (mat.depth()) {
    case cv.CV_8U: return mat.data
    case cv.CV_8S: return mat.data8S
    case cv.CV_16U: return mat.data16U
    case cv.CV_16S: return mat.data16S
    case cv.CV_32S: return mat.data32S
    case cv.CV_32F: return mat.data32F
    case cv.CV_64F: return mat.data64F
    default: throw new Error('this kind of number is not supported yet')
  }
}

export function toRows(cv: OpenCV, mat: Mat): number[][] {
  if (mat.rows * mat.cols === 0) return []
  const whole = mat.isContinuous() ? mat : mat.mat_clone()
  const numbers = numbersOf(cv, whole)
  const width = mat.cols * mat.channels()
  const rows = Array.from({ length: mat.rows }, (_, y) => Array.from(numbers.subarray(y * width, (y + 1) * width)))
  if (whole !== mat) whole.delete()
  return rows
}

/** Pixels for a canvas. Numbers other than bytes are scaled the way OpenCV's imshow does it. */
export function toPixels(cv: OpenCV, mat: Mat): { data: Uint8ClampedArray; width: number; height: number } {
  const colors: Record<number, number> = { 1: cv.COLOR_GRAY2RGBA, 3: cv.COLOR_BGR2RGBA, 4: cv.COLOR_BGRA2RGBA }
  const code = colors[mat.channels()]
  if (code === undefined || mat.rows * mat.cols === 0) throw new Error(`this is not a picture (${mat.rows} rows, ${mat.cols} columns, ${mat.channels()} channels)`)
  const bytes = new cv.Mat(), rgba = new cv.Mat()
  try {
    const depth = mat.depth()
    const scale = depth <= cv.CV_8S ? 1 : depth <= cv.CV_32S ? 1 / 256 : 255
    const shift = depth === cv.CV_8S || depth === cv.CV_16S ? 128 : 0
    if (depth !== cv.CV_8U) mat.convertTo(bytes, cv.CV_8U, scale, shift)
    cv.cvtColor(depth === cv.CV_8U ? mat : bytes, rgba, code)
    return { data: new Uint8ClampedArray(rgba.data), width: rgba.cols, height: rgba.rows }
  } finally {
    bytes.delete()
    rgba.delete()
  }
}

/** Turn anything that is not an image into plain JavaScript values. */
export function fromOpenCV(cv: OpenCV, type: string, value: any): unknown {
  if (type === 'Contours') return items(value).map((mat) => {
    const points = toRows(cv, mat as Mat).map(([x, y]) => ({ x, y }))
    ;(mat as Mat).delete()
    return points
  })
  if (type === 'PointVector') return items(value)
  return value
}

export const items = (vector: { size(): number; get(i: number): unknown }): unknown[] =>
  Array.from({ length: vector.size() }, (_, i) => vector.get(i))
