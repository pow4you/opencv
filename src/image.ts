import type { ImageMethods } from './generated/functions.ts'
import { signatures } from './generated/signatures.ts'
import { methodName } from './method-name.ts'
import { signaturesOf } from './signature.ts'
import type { InputArray, RawPixels, Ref, Step, Want } from './types.ts'
import { ask } from './worker-client.ts'

/** A step, and the steps that make the images it uses. */
interface Recipe extends Step { needs: Recipe[] }

let lastId = 0
let optimized = true

/**
 * A picture, or any other array OpenCV works with, such as a 3×3 matrix.
 *
 * An image is only the recipe for making it, and it never changes: every function returns a new
 * one. The worker follows the recipe once you ask for a result, and frees the memory by itself.
 */
export class Image {
  /** @internal */
  readonly recipe: Recipe
  /** @internal */
  readonly ref: Ref

  /** @internal */
  constructor(recipe: Recipe, out = 0, index?: number) {
    this.recipe = recipe
    this.ref = { step: recipe.id, out, index }
  }

  /** Grayscale, whatever the image was before. */
  gray(): Image {
    return new Image(newRecipe('gray', [this]))
  }

  /** The pixels, ready for a canvas. */
  async toImageData(): Promise<ImageData> {
    const { data, width, height } = await askFor('pixels', this) as ImageData
    return new ImageData(data, width, height)
  }

  /** The numbers, one list per row. Colors are in blue, green, red order. */
  toArray(): Promise<number[][]> {
    return askFor('numbers', this) as Promise<number[][]>
  }
}
export interface Image extends ImageMethods {}

/** Open a picture file, or pixels from a canvas. Like in Python, colors are in blue, green, red order. */
export async function imread(source: Blob | ImageData): Promise<Image> {
  const picture: Blob | RawPixels = source instanceof Blob
    ? source
    : { pixels: new Blob([source.data as Uint8ClampedArray<ArrayBuffer>]), width: source.width, height: source.height }
  const image = new Image({ id: ++lastId, fn: 'imread', args: [picture], needs: [] })
  await askFor('image', image)
  return image
}

/**
 * Choose whether steps may run on the GPU, which is on to begin with. The GPU can round a pixel one
 * level differently, so turn it off if you need exactly the same pixels on every computer.
 */
export function setUseOptimized(onoff: boolean): void {
  optimized = onoff
}

/** Make the page's version of an OpenCV function. */
export function wrap(fn: string): (...args: any[]) => unknown {
  return (...args) => {
    const { outputs } = signaturesOf(fn)[0]
    const recipe = newRecipe(fn, args)
    if (outputs.length === 1 && isImage(outputs[0])) return new Image(recipe)

    return askFor('values', new Image(recipe)).then((values) => {
      const results = (values as unknown[]).map((value, out) => {
        if (isImage(outputs[out])) return new Image(recipe, out)
        // The worker answers with the number of images in the list.
        if (outputs[out] === 'MatVector') return Array.from({ length: value as number }, (_, index) => new Image(recipe, out, index))
        return value
      })
      return results.length > 1 ? results : results[0]
    })
  }
}

// Every function that starts with an image also works as a method of that image.
for (const fn of Object.keys(signatures)) {
  if (!signaturesOf(fn).some(({ inputs }) => isImage(inputs[0]?.type))) continue
  const call = fn === 'threshold'
    // In a chain only the image is useful. Python's extra return value is on cv.threshold.
    ? (...args: InputArray[]) => new Image(newRecipe(fn, args), 1)
    : wrap(fn)
  Object.defineProperty(Image.prototype, methodName(fn), { value(this: Image, ...args: any[]) { return call(this, ...args) } })
}

function isImage(type = ''): boolean {
  return type.endsWith('Mat')
}

function newRecipe(fn: string, args: unknown[]): Recipe {
  const needs: Recipe[] = []
  const prepare = (arg: unknown): unknown => {
    if (arg instanceof Image) {
      needs.push(arg.recipe)
      return arg.ref
    }
    if (Array.isArray(arg) && arg.some((item) => item instanceof Image)) return arg.map(prepare)
    // The step may run much later, so keep the values as they are now.
    return structuredClone(arg)
  }
  return { id: ++lastId, fn, args: args.map(prepare), needs }
}

function askFor(want: Want, { recipe, ref }: Image): Promise<unknown> {
  const all = new Set([recipe])
  for (const { needs } of all) for (const needed of needs) all.add(needed) // the loop also visits what it adds
  // A step is always newer than the ones it uses.
  const steps = [...all].sort((a, b) => a.id - b.id).map(({ id, fn, args }): Step => ({ id, fn, args }))
  return ask({ want, ref, steps, optimized })
}
