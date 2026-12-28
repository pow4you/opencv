import { checkArgument, fits, fromOpenCV, items, partOf, toLists, toOpenCV, toPixels } from './convert.ts'
import { canRunOnGPU, canvasPass, planFor, type Plan } from './gpu-steps.ts'
import { GPU, GPUProblem, OnGPU, type Shape } from './gpu.ts'
import { classes } from './generated/signatures.ts'
import { explain, howToPick, outOfMemory, type Given } from './errors.ts'
import { explainModel, needsModels, runModelStep } from './models.ts'
import { startOpenCV, type Mat, type OpenCV } from './opencv.ts'
import { isPlainObject } from './plain-object.ts'
import { signaturesOf } from './signature.ts'
import type { Call, Kept, RawPixels, Ref, Request, SavedArray, Step } from './types.ts'

/** What one step returned: images as Mats or on the GPU, lists of images as lists of Mats, objects as they are, the rest as plain values. */
interface Result { values: unknown[]; bytes: number; learns?: boolean }

interface Disposable { delete(): void }
const isDisposable = (value: unknown): value is Disposable => typeof (value as Disposable | undefined)?.delete === 'function'

/**
 * How much to remember. This is enough for a few steps with a photo of 12 megapixels. OpenCV can hold 1 GB,
 * but its memory never shrinks, and phones close a page that takes too much.
 */
const MEMORY = 128 * 2 ** 20

/** The objects that have learned something. If one of them isn't in the engine, it was lost in an error. */
const taught = new Set<number>()

/** About how many milliseconds it takes to send an image to the GPU, or to get it back. */
const tripFor = ({ width, height, channels }: Shape): number => 0.5 + (width * height * channels) / 5e6

/**
 * Runs steps with OpenCV.
 *
 * It remembers the results of recent steps, so what several images have in common runs once. When
 * they take up too much memory the oldest are freed, and made again if they are needed later.
 */
export class Engine {
  healthy = true
  /** It stopped because there was no room for something. */
  full = false
  #cv: OpenCV
  #lastError: () => string | undefined
  /** From least to most recently used. */
  #results = new Map<number, Result>()
  #bytes = 0
  /** How often the current request still needs each result. Those are never freed. */
  #uses = new Map<number, number>()
  /** Starts when it is first needed. Nothing if there is no GPU, or once it has failed. */
  #gpu?: Promise<GPU | undefined>
  /** What the current step was given, to explain what is wrong with it. */
  #given: Given = []
  /** The same, for steps about models. */
  #args: unknown[] = []
  /** Images that are in OpenCV's memory as well as on the GPU. */
  #copies = new Map<Mat, OnGPU>()

  static async start(options?: { withModels: boolean }): Promise<Engine> {
    return new Engine(await startOpenCV(options))
  }

  private constructor({ cv, lastError }: Awaited<ReturnType<typeof startOpenCV>>) {
    this.#cv = cv
    this.#lastError = lastError
  }

  async run(request: Request): Promise<unknown> {
    const { want, ref, steps, optimized } = request
    const learner = steps.find((step) => step.learns)
    let current = ''
    try {
      const missing = this.#missing(ref, steps)
      for (const [i, step] of missing.entries()) {
        current = step === learner ? steps.at(-1)!.fn : step.fn
        const values = (optimized && await this.#performOnGPU(step, missing.slice(i + 1))) || await this.#perform(step)
        if (learner && step.fn.startsWith(`${learner.fn}.`)) this.#learned(learner, step)
        this.#remember(step, values)
        for (const { step: id } of refsIn(step)) this.#uses.set(id, this.#uses.get(id)! - 1)
      }
      // This could be the whole file of a model.
      this.#args = []
      current = want === 'pixels' ? 'toImageData' : want === 'saved' ? steps.at(-1)!.fn : 'toArray'
      return await this.#answer(want, ref)
    } catch (error) {
      if (error instanceof GPUProblem) {
        // What was only on the GPU is lost. The request has all the steps to make it again.
        this.#stopUsingGPU()
        return this.run(request)
      }
      const stopped = error instanceof WebAssembly.RuntimeError
      if (stopped) {
        this.healthy = false
        this.#gpu?.then((gpu) => gpu?.device.destroy())
      }
      if (!stopped) throw new Error(`${current}: ${(error as Error).message}`)
      const cause = this.#lastError() ?? reasonFor(error)
      const problem = explainModel(current, cause, this.#args) ?? explain(this.#cv, cause, this.#given)
      this.full = problem === outOfMemory
      throw new Error(`${current}: ${problem}`, { cause })
    }
  }

  /** Free an object that the page no longer uses. */
  forget(id: number): void {
    taught.delete(id)
    this.#free(id)
  }

  /** The steps to run for a result, leaving out everything that is still in memory. */
  #missing(ref: Ref, steps: Step[]): Step[] {
    this.#uses = new Map([[ref.step, 1]])
    const missing = steps.toReversed().filter((step) => {
      if (!this.#uses.has(step.id) || (this.#results.has(step.id) && !step.learns)) return false
      for (const { step: id } of refsIn(step)) this.#uses.set(id, (this.#uses.get(id) ?? 0) + 1)
      return true
    })
    return missing.reverse()
  }

  async #perform({ id, fn, args, calls = [], learns }: Step): Promise<unknown[]> {
    if (fn === 'imread') return [this.#read(await open(args[0] as Blob | RawPixels))]
    if (fn === 'saved') return Promise.all(args.map((value) => this.#restore(value)))
    const known = learns && this.#results.get(id)?.values
    if (learns && !known && taught.has(id)) throw new Error('it forgot what it had learned, because an error made OpenCV start over. Make a new one')

    this.#given = []
    await this.#bringBack(refsIn({ id, fn, args, calls }))
    // While it opens a model, OpenCV needs about five times the size of the file.
    this.#makeRoom(MEMORY - 5 * modelSize({ fn, args }))
    const values = this.#args = await Promise.all(args.map(async (arg) => (arg instanceof Blob ? new Uint8Array(await arg.arrayBuffer()) : this.#resolve(arg))))
    if (fn === 'gray') return [this.#gray(values[0] as Mat)]
    if (fn === 'at') return [partOf(this.#cv, values[0] as Mat, values.slice(1) as number[])]
    const results = known || runModelStep(this.#cv, fn, values) || this.#call(fn, values)
    try {
      for (const call of calls) this.#call(call.fn, [results[0], ...call.args.map((arg) => this.#resolve(arg))])
    } catch (error) {
      if (!known && !(error instanceof WebAssembly.RuntimeError)) (results[0] as Disposable).delete()
      throw error
    }
    return results
  }

  /** Swap the references in an argument for what they stand for. */
  #resolve(arg: unknown): unknown {
    if (isRef(arg)) return this.#result(arg)
    const inside = partsOf(arg)
    if (!inside.some(isRef)) return arg
    if (Array.isArray(arg)) return arg.map((item) => this.#resolve(item))
    return Object.fromEntries(Object.entries(arg as object).map(([key, value]) => [key, this.#resolve(value)]))
  }

  /**
   * Nothing when the normal version should do this step: for small images, unusual settings, or
   * without a GPU. The steps after it matter as well, because an image can stay on the GPU for them.
   */
  async #performOnGPU(step: Step, later: Step[]): Promise<unknown[] | undefined> {
    const [first, ...rest] = step.args
    if (!canRunOnGPU(step.fn) || !isRef(first)) return
    await this.#bringBack(refsIn({ ...step, args: rest }))
    const image = this.#result(first)
    const shape = this.#shapeOf(image)
    const plan = shape && planFor(this.#cv, step.fn, shape, rest.map((arg) => this.#resolve(arg)))
    if (!plan) return

    const plans = [plan, ...this.#plansAfter(step, plan.shape, later)]
    if (!isFaster(plans, image instanceof OnGPU ? 'only there' : this.#copies.has(image as Mat) ? 'there too' : 'not there', shape)) return
    this.#gpu ??= GPU.start().catch(() => undefined)
    const gpu = await this.#gpu
    if (!gpu?.fits(shape)) return
    // The browser can work on the code for the next steps while the first ones run.
    plans.forEach(({ passes }, i) => gpu.prepare(passes, i ? plans[i - 1].shape : shape).catch(() => undefined))
    return [...(plan.values ?? []), await gpu.run(plan.passes, this.#upload(gpu, first))]
  }

  /** What the GPU can do after a step, as far as that is known before the step has run. */
  #plansAfter({ id }: Step, shape: Shape, later: Step[]): Plan[] {
    const plans: Plan[] = []
    for (const { id: nextId, fn, args: [image, ...rest] } of later) {
      if (!isRef(image) || image.step !== id || !refsIn({ id, fn, args: rest }).every(({ step }) => this.#results.has(step))) continue
      const args = rest.map((arg) => this.#resolve(arg))
      const plan = args.some((arg) => arg instanceof OnGPU) ? undefined : planFor(this.#cv, fn, shape, args)
      if (!plan) continue
      plans.push(plan)
      id = nextId
      shape = plan.shape
    }
    return plans
  }

  /** The size of an image that the GPU can work with, which are the ones made of bytes. */
  #shapeOf(image: unknown): Shape | undefined {
    if (image instanceof OnGPU) return image
    if (!(image instanceof this.#cv.Mat)) return
    const { cols: width, rows: height } = image
    if (image.depth() === this.#cv.CV_8U && width > 0 && height > 0 && image.isContinuous()) return { width, height, channels: image.channels() }
  }

  #upload(gpu: GPU, ref: Ref): OnGPU {
    const image = this.#result(ref) as Mat | OnGPU
    if (image instanceof OnGPU) return image
    let copy = this.#copies.get(image)
    if (!copy) {
      copy = gpu.upload({ data: image.data, width: image.cols, height: image.rows, channels: image.channels() })
      this.#copies.set(image, copy)
      this.#grow(ref.step, copy.bytes)
    }
    return copy
  }

  /** Get images from the GPU into OpenCV's memory. */
  async #bringBack(refs: Ref[]): Promise<void> {
    for (const { step, out } of refs) {
      const { values } = this.#results.get(step)!
      const image = values[out]
      if (!(image instanceof OnGPU)) continue
      const mat = new this.#cv.Mat(image.height, image.width, this.#cv[`CV_8UC${image.channels}`])
      try {
        await (await this.#gpu)!.download(image, (bytes) => mat.data.set(bytes))
      } catch (error) {
        mat.delete()
        throw error
      }
      values[out] = mat
      this.#copies.set(mat, image)
      this.#grow(step, image.bytes)
    }
  }

  /** The same as `toPixels`, for an image that is only on the GPU. */
  async #pixelsOnGPU(image: OnGPU): Promise<ReturnType<typeof toPixels>> {
    const gpu = (await this.#gpu)!
    let data = new Uint8ClampedArray()
    const colors = await gpu.run([canvasPass], image)
    try {
      await gpu.download(colors, (bytes) => { data = new Uint8ClampedArray(bytes) })
    } finally {
      colors.delete()
    }
    return { data, width: image.width, height: image.height }
  }

  #stopUsingGPU(): void {
    this.#gpu?.then((gpu) => gpu?.device.destroy())
    this.#gpu = Promise.resolve(undefined)
    for (const [id, { values }] of this.#results) if (values.some((value) => value instanceof OnGPU)) this.#free(id)
    this.#copies.clear()
  }

  #grow(id: number, bytes: number): void {
    this.#results.get(id)!.bytes += bytes
    this.#bytes += bytes
  }

  #result({ step, out, index }: Ref): unknown {
    const result = this.#results.get(step)!
    this.#results.delete(step)
    this.#results.set(step, result)
    return index === undefined ? result.values[out] : (result.values[out] as unknown[])[index]
  }

  #remember({ id, fn, args, calls = [], learns }: Step, values: unknown[]): void {
    if (learns && this.#results.has(id)) return
    // An object also keeps some things about the images it was given. How much is a guess, because OpenCV doesn't tell.
    // Later on, a model takes up to twice the size of its file.
    const bytes = 2 * modelSize({ fn, args }) + (fn in classes
      ? 2 ** 20 + 5 * this.#sizeOf(refsIn({ id, fn, args, calls }).map((ref) => this.#result(ref)))
      : this.#sizeOf(values.flat()))
    this.#results.set(id, { values, bytes, learns })
    this.#bytes += bytes
    this.#makeRoom(MEMORY)
  }

  /** Free the oldest results until the rest is small enough, except for what the current request needs. */
  #makeRoom(limit: number): void {
    for (const [id, { learns }] of this.#results) {
      if (this.#bytes <= limit) break
      if (!learns && !this.#uses.get(id)) this.#free(id)
    }
  }

  /** Bytes in images. */
  #sizeOf(values: unknown[]): number {
    const bytesIn = (value: unknown) => (value instanceof OnGPU ? value.bytes : value instanceof this.#cv.Mat ? value.total() * value.elemSize() : 0)
    return values.reduce((sum: number, value) => sum + bytesIn(value), 0)
  }

  /** Note that an object has learned from an image. */
  #learned({ id, fn }: Step, { args: [, image] }: Step): void {
    if (image === undefined) return
    taught.add(id)
    if (fn !== 'BackgroundSubtractorMOG2' || !isRef(image)) return
    // It keeps up to 100 bytes about every pixel.
    const result = this.#results.get(id)!
    this.#grow(id, 100 * (this.#result(image) as Mat).total() - result.bytes)
  }

  #free(id: number): void {
    const result = this.#results.get(id)
    if (!result) return
    for (const value of result.values.flat()) {
      this.#copies.get(value as Mat)?.delete()
      this.#copies.delete(value as Mat)
      if (isDisposable(value)) value.delete()
    }
    this.#results.delete(id)
    this.#bytes -= result.bytes
  }

  async #answer(want: Request['want'], ref: Ref): Promise<unknown> {
    if (want === 'image') return undefined
    if (want === 'shape') return shapeOf(this.#result(ref) as Mat | OnGPU)
    const { values } = this.#results.get(ref.step)!
    const image = values[ref.out]
    if (want === 'pixels' && image instanceof OnGPU) return this.#pixelsOnGPU(image)
    if (want !== 'values') await this.#bringBack(want === 'saved' ? values.map((_, out) => ({ step: ref.step, out })) : [ref])
    if (want === 'pixels') return toPixels(this.#cv, this.#result(ref) as Mat)
    if (want === 'numbers') return toLists(this.#cv, this.#result(ref) as Mat)
    const isMat = (value: unknown): value is Mat => value instanceof this.#cv.Mat
    if (want === 'saved') return values.map((value) => (isMat(value) ? save(value) : Array.isArray(value) ? value.map((item) => (isMat(item) ? save(item) : item)) : value))
    return values.map((value): unknown => {
      if (isMat(value) || value instanceof OnGPU) return { images: null } satisfies Kept
      return Array.isArray(value) && value.some(isMat) ? { images: value.length } satisfies Kept : value
    })
  }

  /** Call a function, make an object, or call a method, whose object is then the first argument. */
  #call(fn: string, args: unknown[]): unknown[] {
    const cv = this.#cv
    const all = signaturesOf(fn)
    const { call, inputs, params, returns, outputs } =
      all.find(({ inputs }) => args.length <= inputs.length && inputs.every((param, i) => fits(cv, param, args[i])))
      ?? all.find(({ inputs }) => args.length <= inputs.length)
      ?? all.at(-1)!
    const own = call[0] === '.' ? 1 : 0
    if (args.length > inputs.length) throw new Error(`takes at most ${inputs.length - own} arguments, not ${args.length - own}`)
    inputs.forEach((param, i) => checkArgument(cv, param, args[i]))
    this.#given = inputs.slice(own).map(({ name }, i) => [name, args[i + own]])

    const used: Disposable[] = []
    const made: unknown[] = []
    let kept: unknown[] = []
    try {
      const given = new Map(inputs.map((param, i) => [param, args[i]]))
      // Leave out optional arguments at the end, so that OpenCV fills in its own defaults.
      const last = params.findLastIndex((param) => param.way !== 'in' || given.get(param) !== undefined || param.fallback !== undefined)
      const passed = params.slice(0, last + 1).map((param) => {
        if (param.way === 'in') {
          const value = given.get(param) === undefined ? param.fallback : given.get(param)
          if (value === undefined) throw new Error(`${param.name} is needed when a later argument is given`)
          return param.type in classes ? value : toOpenCV(cv, param.type, value, used)
        }
        // What OpenCV wants to write over, but wasn't given, starts as a copy of the input.
        const start = given.get(param) === undefined ? given.get(params.find(({ way, type }) => way === 'in' && type === param.type)!) : given.get(param)
        const result = param.way === 'out' ? emptyOutput(cv, param.type) : copyOf(cv, toOpenCV(cv, param.type, start, used))
        made.push(result)
        return result
      })
      const [self, ...rest] = passed as [any, ...unknown[]]
      const returned = call[0] === '+' ? new cv[classes[call.slice(1)]](...passed) : own ? self[call.slice(1)](...rest) : cv[call](...passed)
      const results = returns ? [returned, ...made] : [...made]
      // Some methods return the object they change, as a new one that has to be freed as well.
      made.push(returned)
      kept = results.map((value, i) => fromOpenCV(cv, outputs[i], value))
      return kept
    } finally {
      const keep = new Set(kept.flat())
      for (const item of new Set([...used, ...made])) if (isDisposable(item) && !keep.has(item)) item.delete()
    }
  }

  /** The opposite of `saved`: images become images again, and anything else stays as it is. */
  async #restore(value: unknown): Promise<unknown> {
    if (Array.isArray(value)) return Promise.all(value.map((item) => this.#restore(item)))
    if (!isPlainObject(value) || !('pixels' in value)) return value
    const { pixels, rows, cols, type } = value as unknown as SavedArray
    const data = new Uint8Array(await pixels.arrayBuffer())
    const mat = new this.#cv.Mat(rows, cols, type)
    if (data.length) mat.data.set(data)
    return mat
  }

  #gray(image: Mat): Mat {
    const cv = this.#cv
    if (image.channels() === 1) return image.mat_clone()
    this.#given = [['src', image]]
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

/** Whether the GPU is faster for at least the first few of these steps, given where the image is now. */
function isFaster(plans: Plan[], where: 'only there' | 'there too' | 'not there', from: Shape): boolean {
  let normal = where === 'only there' ? tripFor(from) : 0, fast = where === 'not there' ? tripFor(from) : 0
  // Not every GPU is as fast as the one this was measured on, so it has to be a clear win.
  const margin = where === 'only there' ? 1 : 2
  return plans.some((plan) => {
    normal += plan.normal
    fast += plan.fast
    return normal > margin * (fast + tripFor(plan.shape))
  })
}

const isRef = (arg: unknown): arg is Ref => typeof arg === 'object' && arg !== null && 'step' in arg

/** What is in a list, or in a group of settings. */
const partsOf = (arg: unknown): unknown[] => (Array.isArray(arg) ? arg : isPlainObject(arg) ? Object.values(arg) : [])
/** Bytes in the files of a model, if this step opens one. */
const modelSize = ({ fn, args }: Call): number => (needsModels(fn) ? args.reduce((sum: number, arg) => sum + (arg instanceof Blob ? arg.size : 0), 0) : 0)

export const refsIn = ({ args, calls = [] }: Step): Ref[] =>
  [args, ...calls.map((call) => call.args)].flat().flatMap((arg) => (isRef(arg) ? arg : partsOf(arg).filter(isRef)))

/** Height, width and channels. Like in Python, a gray image has no number for its one channel. */
function shapeOf(image: Mat | OnGPU): number[] {
  const [sizes, channels] = image instanceof OnGPU ? [[image.height, image.width], image.channels]
    : [image.matSize.length > 2 ? image.matSize : [image.rows, image.cols], image.channels()]
  return channels > 1 ? [...sizes, channels] : sizes
}

function save(mat: Mat): SavedArray {
  if (mat.matSize.length > 2) throw new Error(`this works on a picture, but the image has ${mat.matSize.join(' × ')} numbers. ${howToPick(mat)}`)
  return { pixels: new Blob([mat.data as Uint8Array<ArrayBuffer>]), rows: mat.rows, cols: mat.cols, type: mat.type() }
}

function emptyOutput(cv: OpenCV, type: string): unknown {
  if (type.endsWith('Mat')) return new cv.Mat()
  if (type === 'Rect') return { x: 0, y: 0, width: 0, height: 0 }
  return new cv[type === 'Contours' ? 'MatVector' : type]()
}

/** Arguments that OpenCV changes in place are copied first, because images never change. */
function copyOf(cv: OpenCV, value: any): unknown {
  if (value instanceof cv.Mat) return value.mat_clone()
  if (!(value instanceof cv.MatVector)) return value
  const copy = new cv.MatVector()
  for (const mat of items(value) as Mat[]) {
    const own = mat.mat_clone()
    copy.push_back(own)
    own.delete()
    mat.delete()
  }
  return copy
}

/** Why OpenCV stopped, if it didn't say so itself. The parts that scripts/shrink.mjs leaves out stop at an "unreachable" instruction. */
const reasonFor = ({ message }: WebAssembly.RuntimeError): string =>
  /unreachable/i.test(message) ? 'this needs a part of OpenCV that is left out of our build' : outOfMemory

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
