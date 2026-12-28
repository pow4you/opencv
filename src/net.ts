import { Image, resultsOf } from './image.ts'
import { askFor, Made, newRecipe, type Recipe } from './recipe.ts'
import type { InputArray, Ref } from './types.ts'

/**
 * A neural network from a file, such as an ONNX model.
 *
 * The first one makes the worker download a larger version of OpenCV, which can run them.
 */
export class Net extends Made {
  /** @internal */
  readonly recipe: Recipe
  /** @internal */
  readonly ref: Ref
  #inputs: [name: string, blob: InputArray][] = []

  /** @internal */
  constructor(recipe: Recipe) {
    super()
    this.recipe = recipe
    this.ref = { step: recipe.id, out: 0 }
  }

  /** Choose what the model looks at next, which is usually a picture from `blobFromImage`. Only a model with several inputs needs their names. */
  setInput(blob: InputArray, name = ''): this {
    // Images never change, but a list of numbers can.
    const own = blob instanceof Image ? blob : structuredClone(blob)
    this.#inputs = [...this.#inputs.filter(([other]) => other !== name), [name, own]]
    return this
  }

  /** Run the model. Without a name this gives its first output, and with a list of names it gives a list. */
  forward(outputName?: string): Image
  forward(outBlobNames: string[]): Promise<Image[]>
  forward(wanted?: string | string[]): Image | Promise<Image[]> {
    const recipe = newRecipe('Net.forward', [this, wanted, this.#inputs.map(([name]) => name), ...this.#inputs.map(([, blob]) => blob)])
    return Array.isArray(wanted) ? resultsOf(recipe) : new Image(recipe)
  }

  /** The names of the outputs. */
  getUnconnectedOutLayersNames(): Promise<string[]> {
    return resultsOf(newRecipe('Net.getUnconnectedOutLayersNames', [this]))
  }
}

async function readNet(fn: string, files: (Blob | undefined)[]): Promise<Net> {
  const recipe = newRecipe(fn, files)
  await askFor('image', recipe)
  return new Net(recipe)
}

/** Open an ONNX model, which most tools can make. */
export const readNetFromONNX = (model: Blob): Promise<Net> => readNet('readNetFromONNX', [model])

/** Open a TensorFlow Lite model. */
export const readNetFromTFLite = (model: Blob): Promise<Net> => readNet('readNetFromTFLite', [model])

/** Open a frozen TensorFlow model (.pb), with its description (.pbtxt) if it has one. */
export const readNetFromTensorflow = (model: Blob, config?: Blob): Promise<Net> => readNet('readNetFromTensorflow', [model, config])
