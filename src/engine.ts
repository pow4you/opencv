import { checkArgument, fits, fromOpenCV, items, toOpenCV, toPixels, toRows, type Disposables } from './convert.ts'
import { bilateralRadius, GPU, type Bytes } from './gpu.ts'
import { startOpenCV, type Mat, type OpenCV } from './opencv.ts'
import { signaturesOf, type Signature } from './signature.ts'
import type { RawPixels, Ref, Request, Step } from './types.ts'

/** What one step returned: images as Mats, lists of images as lists of Mats, the rest as plain values. */
interface Result { values: unknown[]; bytes: number }

/** OpenCV can hold 1 GB. Remembering at most half of it leaves room for the step being run. */
const MEMORY = 512 * 2 ** 20

/** How many pixels a step has to look at before sending it to the GPU and back is worth it. */
const WORTH_THE_TRIP = 10_000_000

/**
 * Runs steps with OpenCV.
 *
 * It remembers the results of recent steps, so what several images have in common runs once. When
 * they take up too much memory the oldest are freed, and made again if they are needed later.
 */
export class Engine {
  healthy = true
  #cv: OpenCV
  #lastError: () => string | undefined
  /** From least to most recently used. */
  #results = new Map<number, Result>()
  #bytes = 0
  /** How often the current request still needs each result. Those are never freed. */
  #uses = new Map<number, number>()
  /** Starts when it is first needed. Nothing if there is no GPU, or once it has failed. */
  #gpu?: Promise<GPU | undefined>

  static async start(): Promise<Engine> {
    return new Engine(await startOpenCV())
  }

  private constructor({ cv, lastError }: Awaited<ReturnType<typeof startOpenCV>>) {
    this.#cv = cv
    this.#lastError = lastError
  }

  async run({ want, ref, steps, optimized }: Request): Promise<unknown> {
    let current = ''
    try {
      for (const step of this.#missing(ref, steps)) {
        current = step.fn
        this.#remember(step.id, await this.#perform(step, optimized))
        for (const { step: id } of refsIn(step.args)) this.#uses.set(id, this.#uses.get(id)! - 1)
      }
      current = want === 'pixels' ? 'toImageData' : 'toArray'
      return this.#answer(want, ref)
    } catch (error) {
      const stopped = error instanceof WebAssembly.RuntimeError
      if (stopped) {
        this.healthy = false
        this.#gpu?.then((gpu) => gpu?.device.destroy())
      }
      throw new Error(`${current}: ${stopped ? explain(this.#lastError()) : (error as Error).message}`)
    }
  }

  /** The steps to run for a result, leaving out everything that is still in memory. */
  #missing(ref: Ref, steps: Step[]): Step[] {
    this.#uses = new Map([[ref.step, 1]])
    const missing = steps.toReversed().filter((step) => {
      if (!this.#uses.has(step.id) || this.#results.has(step.id)) return false
      for (const { step: id } of refsIn(step.args)) this.#uses.set(id, (this.#uses.get(id) ?? 0) + 1)
      return true
    })
    return missing.reverse()
  }

  async #perform({ fn, args }: Step, optimized: boolean): Promise<unknown[]> {
    if (fn === 'imread') return [this.#read(await open(args[0] as Blob | RawPixels))]
    const values = args.map((arg) => (isRef(arg) ? this.#result(arg) : Array.isArray(arg) ? arg.map((item) => (isRef(item) ? this.#result(item) : item)) : arg))
    if (fn === 'gray') return [this.#gray(values[0] as Mat)]
    const fast = optimized && fn === 'bilateralFilter' && await this.#bilateralOnGPU(values)
    return fast ? [fast] : this.#call(fn, values)
  }

  /** Nothing when the normal version should do it: for small images, unusual settings, or without a GPU. */
  async #bilateralOnGPU(args: unknown[]): Promise<Mat | undefined> {
    const cv = this.#cv
    const [image, d, sigmaColor, sigmaSpace, borderType = cv.BORDER_DEFAULT] = args as [Mat, ...number[]]
    if (!(image instanceof cv.Mat) || ![cv.CV_8UC1, cv.CV_8UC3].includes(image.type())) return
    if (args.length > 5 || borderType !== cv.BORDER_DEFAULT || !Number.isInteger(d) || !(sigmaColor > 0.01) || !(sigmaSpace > 0.01)) return
    const { cols: width, rows: height } = image
    const radius = bilateralRadius(d, sigmaSpace)
    if (radius >= Math.min(width, height) || width * height * Math.PI * radius ** 2 < WORTH_THE_TRIP) return

    this.#gpu ??= GPU.start().catch(() => undefined)
    const gpu = await this.#gpu
    const bytes: Bytes = { data: image.data, width, height, channels: image.channels() }
    if (!gpu?.fits(bytes)) return
    try {
      const filtered = await gpu.bilateralFilter(bytes, d, sigmaColor, sigmaSpace)
      const result = new cv.Mat(height, width, image.type())
      result.data.set(filtered)
      return result
    } catch {
      this.#gpu = Promise.resolve(undefined)
    }
  }

  #result({ step, out, index }: Ref): unknown {
    const result = this.#results.get(step)!
    this.#results.delete(step)
    this.#results.set(step, result)
    return index === undefined ? result.values[out] : (result.values[out] as unknown[])[index]
  }

  #remember(id: number, values: unknown[]): void {
    const bytes = this.#mats(values).reduce((sum, mat) => sum + mat.total() * mat.elemSize(), 0)
    this.#results.set(id, { values, bytes })
    this.#bytes += bytes
    for (const [oldId, old] of this.#results) {
      if (this.#bytes <= MEMORY) break
      if (this.#uses.get(oldId)) continue
      for (const mat of this.#mats(old.values)) mat.delete()
      this.#results.delete(oldId)
      this.#bytes -= old.bytes
    }
  }

  #answer(want: Request['want'], ref: Ref): unknown {
    if (want === 'image') return undefined
    if (want === 'pixels') return toPixels(this.#cv, this.#result(ref) as Mat)
    if (want === 'numbers') return toRows(this.#cv, this.#result(ref) as Mat)
    // Images stay here. The page only needs to know how many there are.
    const isMat = (value: unknown) => value instanceof this.#cv.Mat
    return this.#results.get(ref.step)!.values.map((value) => (isMat(value) ? null : Array.isArray(value) && value.some(isMat) ? value.length : value))
  }

  #mats(values: unknown[]): Mat[] {
    return values.flat().filter((value): value is Mat => value instanceof this.#cv.Mat)
  }

  #call(fn: string, args: unknown[]): unknown[] {
    const cv = this.#cv
    const all = signaturesOf(fn)
    const matches = ({ inputs }: Signature) => args.length <= inputs.length && inputs.every((param, i) => fits(param, args[i]))
    const { call, inputs, params, returns, outputs } = all.find(matches) ?? all[0]
    if (args.length > inputs.length) throw new Error(`takes at most ${inputs.length} arguments, not ${args.length}`)
    inputs.forEach((param, i) => checkArgument(param, args[i]))

    const used: Disposables = []
    const made: unknown[] = []
    let finished = false
    try {
      const given = new Map(inputs.map((param, i) => [param, args[i]]))
      // Leave out optional arguments at the end, so that OpenCV fills in its own defaults.
      const last = params.findLastIndex((param) => param.way !== 'in' || given.get(param) !== undefined)
      const passed = params.slice(0, last + 1).map((param) => {
        if (param.way === 'in') {
          const value = given.get(param) ?? (given.get(param) === null ? null : param.fallback)
          if (value === undefined) throw new Error(`${param.name} is needed when a later argument is given`)
          return toOpenCV(cv, param.type, value, used)
        }
        const result = param.way === 'out' ? emptyOutput(cv, param.type) : copyOf(cv, toOpenCV(cv, param.type, given.get(param), used))
        made.push(result)
        return result
      })
      const returned = cv[call](...passed)
      const results = (returns ? [returned, ...made] : made).map((value, i) => {
        if (outputs[i] !== 'MatVector') return value instanceof cv.Mat ? value : fromOpenCV(cv, outputs[i], value)
        return items(value as never)
      })
      finished = true
      return results
    } finally {
      const vectors = made.filter((value): value is { delete(): void } => value instanceof Object && 'push_back' in value && !(value instanceof cv.Mat))
      for (const item of [...used, ...(finished ? vectors : made.filter((v): v is { delete(): void } => typeof (v as Mat)?.delete === 'function'))]) item.delete()
    }
  }

  #gray(image: Mat): Mat {
    const cv = this.#cv
    if (image.channels() === 1) return image.mat_clone()
    const gray = new cv.Mat()
    cv.cvtColor(image, gray, image.channels() === 4 ? cv.COLOR_BGRA2GRAY : cv.COLOR_BGR2GRAY)
    return gray
  }

  #read({ data, width, height }: ImageData): Mat {
    const cv = this.#cv
    const rgba = new cv.Mat(height, width, cv.CV_8UC4), image = new cv.Mat()
    rgba.data.set(data)
    cv.cvtColor(rgba, image, cv.COLOR_RGBA2BGR)
    rgba.delete()
    return image
  }
}

const isRef = (arg: unknown): arg is Ref => typeof arg === 'object' && arg !== null && 'step' in arg
const refsIn = (args: unknown[]): Ref[] => args.flat().filter(isRef)

function emptyOutput(cv: OpenCV, type: string): unknown {
  if (type.endsWith('Mat')) return new cv.Mat()
  if (type === 'Rect') return { x: 0, y: 0, width: 0, height: 0 }
  return new cv[type === 'PointVector' ? type : 'MatVector']()
}

/** Arguments that OpenCV changes in place are copied first, because images never change. */
function copyOf(cv: OpenCV, value: any): unknown {
  if (value instanceof cv.Mat) return value.mat_clone()
  const copy = new cv.MatVector()
  for (const mat of items(value) as Mat[]) {
    const own = mat.mat_clone()
    copy.push_back(own)
    own.delete()
    mat.delete()
  }
  return copy
}

/** "OpenCV(5.0.0) /src/color.cpp:92: error: (-15:Bad number) in function 'f'\n> Details" → "Bad number: Details" */
function explain(message = 'OpenCV ran out of memory'): string {
  const [, code, before, after] = message.match(/error: \(-?\d+:(.*?)\) ?([\s\S]*?) ?in function '[^\n]*'\n?([\s\S]*)/) ?? []
  if (code === undefined) return message.trim()
  const details = `${before}\n${after}`.replace(/^>\s*/gm, '').replace(/\s+/g, ' ').trim()
  return details ? `${code}: ${details}` : code
}

async function open(source: Blob | RawPixels): Promise<ImageData> {
  if (!(source instanceof Blob)) {
    const { pixels, width, height } = source
    return { data: new Uint8ClampedArray(await pixels.arrayBuffer()), width, height } as ImageData
  }
  const bitmap = await createImageBitmap(source).catch(() => { throw new Error('this file is not a picture the browser can open') })
  const { width, height } = bitmap
  const context = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true })!
  context.drawImage(bitmap, 0, 0)
  bitmap.close()
  return context.getImageData(0, 0, width, height)
}
