import { classes, settings } from './generated/signatures.ts'
import { howToPick } from './errors.ts'
import { fileFor } from './files.ts'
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
export const isMat = (v: unknown): v is Mat => isObject(v) && 'mat_clone' in v
const isMatrix = (v: unknown) => typeof v !== 'string' && typeof v !== 'boolean' && v !== undefined && !(Array.isArray(v) && v.some(isMat))
const isListOfLists = (v: unknown) => Array.isArray(v) && v.every(Array.isArray)

/** What each type accepts, both as a check and in words. */
const accepts: Record<string, [check: (v: unknown) => boolean, words: string]> = {
  int: [(v) => typeof v === 'number' || typeof v === 'boolean', 'a number'],
  double: [(v) => typeof v === 'number', 'a number'],
  Flags: [(v) => typeof v === 'number', 'a number'],
  bool: [(v) => typeof v === 'boolean' || typeof v === 'number', 'true or false'],
  string: [(v) => typeof v === 'string', 'text'],
  // The worker has read the file before it checks this.
  Model: [(v) => v instanceof Uint8Array, 'a file or another Blob, like the one from fetch(url).then((r) => r.blob())'],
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
  Contours: [isList, 'a list of lists of points'],
  KeyPointVector: [isList, 'a list of keypoints'],
  KeyPointVectorVector: [isListOfLists, 'a list of lists of keypoints'],
  DMatchVector: [isList, 'a list of matches'],
  DMatchVectorVector: [isList, 'a list of lists of matches'],
  CharVectorVector: [isList, 'a list of lists of numbers'],
}

for (const name of Object.keys(settings)) accepts[name] = [(v) => isObject(v), `settings like { ${name === 'UsacParams' ? 'threshold: 2' : 'name: value'} }`]

export function fits(cv: OpenCV, { type, optional }: Param, value: unknown): boolean {
  if (value === undefined) return optional
  return type in classes ? value instanceof cv[classes[type]] : accepts[type][0](value)
}

export function checkArgument(cv: OpenCV, param: Param, value: unknown): void {
  if (fits(cv, param, value)) return
  const wanted = param.type in classes ? `a ${param.type}` : accepts[param.type][1]
  throw new Error(value === undefined ? `${param.name} is missing. It should be ${wanted}` : `${param.name} should be ${wanted}`)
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
  if (type in settings) return keep(toSettings(cv, type, value, used))
  switch (type) {
    case 'Point': return toPoint(value)
    case 'Size': return toSize(value)
    case 'Rect': return Array.isArray(value) ? { x: value[0], y: value[1], width: value[2], height: value[3] } : value
    case 'RotatedRect': return Array.isArray(value) ? { center: toPoint(value[0]), size: toSize(value[1]), angle: value[2] } : value
    case 'Scalar': return toScalar(value)
    case 'TermCriteria': return { type: value[0], maxCount: value[1], epsilon: value[2] }
    case 'Model': return fileFor(cv, value, 'onnx', used)
    case 'bool': return Boolean(value)
    case 'int': return Number(value)
    // The build wants an enum object here. It quietly takes a plain number for 0.
    case 'Flags': return { value }
    case 'Mat': case 'IntMat': case 'ByteMat': return value instanceof cv.Mat ? value : keep(toMat(cv, value, type))
    case 'MatVector': case 'IntMatVector': return list('MatVector', value.map((item: unknown) => toOpenCV(cv, type.replace('Vector', ''), item, used)))
    case 'Contours': return toOpenCV(cv, 'MatVector', value, used)
    case 'KeyPointVector': return list(type, value.map((k: Fields) => ({ angle: -1, response: 0, octave: 0, class_id: -1, ...k, pt: toPoint(k.pt) })))
    case 'KeyPointVectorVector': return list(type, value.map((item: unknown) => toOpenCV(cv, 'KeyPointVector', item, used)))
    case 'DMatchVector': return list(type, value.map((m: Fields) => ({ imgIdx: -1, ...m })))
    case 'DMatchVectorVector': return list(type, value.map((item: unknown) => toOpenCV(cv, 'DMatchVector', item, used)))
    case 'CharVectorVector': return list(type, value.map((item: number[]) => list('CharVector', item)))
    default: return value
  }
}

/** OpenCV's own choice for every setting, for the groups that can't be made from nothing. */
const defaults: Record<string, (cv: OpenCV) => unknown> = {
  RefineParameters: (cv) => new cv.aruco_RefineParameters(10, 3, true),
  SimpleBlobDetector_Params: (cv) => {
    const detector = new cv.SimpleBlobDetector()
    try { return detector.getParams() } finally { detector.delete() }
  },
}

function toSettings(cv: OpenCV, type: string, chosen: Fields, used: Disposables): { delete(): void } {
  const made: any = type in defaults ? defaults[type](cv) : new cv[settings[type]]()
  const names = settingsIn(made)
  for (const [name, value] of Object.entries(chosen)) {
    if (value === undefined) continue
    if (!names.includes(name)) {
      made.delete()
      throw new Error(`there is no setting called ${name}, only ${names.join(', ')}`)
    }
    const matrix = isMat(made[name])
    const kind = typeof made[name]
    if (matrix ? !isMatrix(value) : typeof value !== kind) {
      made.delete()
      throw new Error(`${name} should be ${matrix ? 'an image or numbers' : kind === 'boolean' ? 'true or false' : 'a number'}`)
    }
    made[name] = matrix ? toOpenCV(cv, 'Mat', value, used) : value
  }
  return made
}

const settingsIn = (made: object): string[] =>
  Object.entries(Object.getOwnPropertyDescriptors(Object.getPrototypeOf(made))).filter(([, { get }]) => get).map(([name]) => name)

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

/** The numbers as a list of rows, or as lists in lists for an array with more dimensions. */
export function toLists(cv: OpenCV, mat: Mat): any[] {
  if (mat.total() === 0) return []
  // Some models answer in 64-bit whole numbers. Those become ordinary numbers, like they would be in Python.
  const isKnown = mat.depth() <= cv.CV_64F
  const whole = mat.isContinuous() && isKnown ? mat : new cv.Mat()
  if (whole !== mat) mat.convertTo(whole, isKnown ? -1 : cv.CV_64F)
  const numbers = numbersOf(cv, whole)
  const sizes = mat.matSize.length > 2 ? mat.matSize : [mat.rows, mat.cols]
  const split = (from: number, [count, ...rest]: number[]): any[] => {
    const size = rest.reduce((product, n) => product * n, mat.channels())
    return rest.length ? Array.from({ length: count }, (_, i) => split(from + i * size, rest)) : Array.from(numbers.subarray(from, from + count * size))
  }
  const lists = split(0, sizes)
  if (whole !== mat) whole.delete()
  return lists
}

/** A part of an array as a new image, picked like `array[0, 2]` in Python. */
export function partOf(cv: OpenCV, mat: Mat, indexes: number[]): Mat {
  const sizes = mat.matSize, left = sizes.slice(indexes.length)
  if (indexes.length > sizes.length) throw new Error(`this has only ${sizes.length} dimensions: ${sizes.join(' × ')}`)
  if (left.length > 2) throw new Error(`this picks ${left.join(' × ')} numbers, but a picture has 2 dimensions. Give ${left.length - 2} more number${left.length > 3 ? 's' : ''}`)
  let start = 0
  indexes.forEach((index, i) => {
    if (!Number.isInteger(index) || index < -sizes[i] || index >= sizes[i]) throw new Error(`there is no ${index} here, only 0 to ${sizes[i] - 1}`)
    start = start * sizes[i] + (index < 0 ? index + sizes[i] : index)
  })
  const [cols, rows = 1] = left.length ? left.toReversed() : [1]
  const whole = mat.isContinuous() ? mat : mat.mat_clone()
  const part = new cv.Mat(rows, cols, mat.type())
  const size = rows * cols * mat.elemSize()
  part.data.set(whole.data.subarray(start * size, (start + 1) * size))
  if (whole !== mat) whole.delete()
  return part
}

/** Pixels for a canvas. Numbers other than bytes are scaled the way OpenCV's imshow does it. */
export function toPixels(cv: OpenCV, mat: Mat): { data: Uint8ClampedArray; width: number; height: number } {
  const colors: Record<number, number> = { 1: cv.COLOR_GRAY2RGBA, 3: cv.COLOR_BGR2RGBA, 4: cv.COLOR_BGRA2RGBA }
  if (mat.matSize.length > 2) throw new Error(`this is not a picture, but ${mat.matSize.join(' × ')} numbers. ${howToPick(mat)}`)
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

/** Turn a result into plain JavaScript values. Images stay as they are, and so do objects with methods. */
export function fromOpenCV(cv: OpenCV, type: string, value: any): unknown {
  if (type in settings) return Object.fromEntries(settingsIn(value).map((name) => [name, value[name]]))
  if (type === 'Flags') return value.value
  if (type === 'MatVector') return items(value)
  // The points of a contour are below each other, but the corners of a marker are next to each other.
  if (type === 'Contours') return items(value).map((mat) => {
    const numbers = toLists(cv, mat as Mat).flat()
    ;(mat as Mat).delete()
    return Array.from({ length: numbers.length / 2 }, (_, i) => ({ x: numbers[i * 2], y: numbers[i * 2 + 1] }))
  })
  if (type.endsWith('VectorVector')) return items(value).map((list: any) => {
    const inside = items(list)
    list.delete()
    return inside
  })
  // The build leaves out z. Only the corners of a flat board use this type, and there it is 0.
  if (type === 'Point3fVector') return items(value).map((point) => ({ ...(point as object), z: 0 }))
  return type.endsWith('Vector') ? items(value) : value
}

export const items = (vector: { size(): number; get(i: number): unknown }): unknown[] =>
  Array.from({ length: vector.size() }, (_, i) => vector.get(i))
