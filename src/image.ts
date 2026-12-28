import type { ImageMethods } from './generated/functions.ts'
import { signatures } from './generated/signatures.ts'
import { methodName } from './method-name.ts'
import { isPlainObject } from './plain-object.ts'
import { askFor, Made, newRecipe, type Recipe } from './recipe.ts'
import { signaturesOf } from './signature.ts'
import type { InputArray, Kept, RawPixels, Ref } from './types.ts'

/**
 * A picture, or any other array OpenCV works with, such as a 3×3 matrix.
 *
 * An image is only the recipe for making it, and it never changes: every function returns a new
 * one. The worker follows the recipe once you ask for a result, and frees the memory by itself.
 */
export class Image extends Made {
  /** @internal */
  readonly recipe: Recipe
  /** @internal */
  readonly ref: Ref

  /** @internal */
  constructor(recipe: Recipe, out = 0, index?: number) {
    super()
    this.recipe = recipe
    this.ref = { step: recipe.id, out, index }
  }

  /** Grayscale, whatever the image was before. */
  gray(): Image {
    return new Image(newRecipe('gray', [this]))
  }

  /** The pixels, ready for a canvas. */
  async toImageData(): Promise<ImageData> {
    const { data, width, height } = await askFor('pixels', this.recipe, this.ref) as ImageData
    return new ImageData(data, width, height)
  }

  /** The size, like in Python: height, width, and the number of channels if there are several. */
  shape(): Promise<number[]> {
    return askFor('shape', this.recipe, this.ref) as Promise<number[]>
  }

  /**
   * The numbers, one list per row. Colors are in blue, green, red order. The result of a model can
   * have more dimensions. Then it is lists in lists, like `toArray<number[][][]>()`.
   */
  toArray<T = number[][]>(): Promise<T> {
    return askFor('numbers', this.recipe, this.ref) as Promise<T>
  }

  /**
   * A part of the image, like square brackets in Python: `at(5)` is a row, and `at(0, 2)` is the
   * third picture in the result of a model with 4 dimensions. Negative numbers count from the end.
   */
  at(...indexes: number[]): Image {
    return new Image(newRecipe('at', [this, ...indexes]))
  }
}
export interface Image extends ImageMethods {}

/** Open a picture file, or pixels from a canvas. Like in Python, colors are in blue, green, red order. */
export async function imread(source: Blob | ImageData): Promise<Image> {
  const picture: Blob | RawPixels = source instanceof Blob
    ? source
    : { pixels: new Blob([source.data as Uint8ClampedArray<ArrayBuffer>]), width: source.width, height: source.height }
  const recipe = newRecipe('imread', [picture])
  await askFor('image', recipe)
  return new Image(recipe)
}

/** The page's version of an OpenCV function. */
export const wrap = (fn: string) => (...args: any[]): unknown => run(fn, args)

/** Call a function or a method. A single image is returned right away, and anything else once it is known. */
export function run(fn: string, args: unknown[]): any {
  const { outputs } = signaturesOf(fn)[0]
  const recipe = newRecipe(fn, args)
  return outputs.length === 1 && isImage(outputs[0]) ? new Image(recipe) : resultsOf(recipe)
}

/** Everything a step returns, once it is known. Images themselves stay in the worker. */
export async function resultsOf(recipe: Recipe): Promise<any> {
  const values = await askFor('values', recipe) as unknown[]
  const results = values.map((value, out) => {
    if (!isPlainObject(value) || !('images' in value)) return value
    const { images } = value as unknown as Kept
    return images === null ? new Image(recipe, out) : Array.from({ length: images }, (_, index) => new Image(recipe, out, index))
  })
  return results.length > 1 ? results : results[0]
}

// Every function that starts with an image also works as a method of that image.
for (const fn of Object.keys(signatures)) {
  if (!signaturesOf(fn).some(({ call, inputs }) => /^\w/.test(call) && isImage(inputs[0]?.type))) continue
  const call = fn === 'threshold'
    // In a chain only the image is useful. Python's extra return value is on cv.threshold.
    ? (...args: InputArray[]) => new Image(newRecipe(fn, args), 1)
    : wrap(fn)
  Object.defineProperty(Image.prototype, methodName(fn), { value(this: Image, ...args: any[]) { return call(this, ...args) } })
}

export function isImage(type = ''): boolean {
  return type.endsWith('Mat')
}
