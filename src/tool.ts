import { Image, isImage, run } from './image.ts'
import { addCall, askFor, Made, newCall, newRecipe, withCalls, type Recipe } from './recipe.ts'
import { signaturesOf } from './signature.ts'
import type { Ref } from './types.ts'
import { forget } from './worker-client.ts'

/**
 * An OpenCV object with settings, such as ORB.
 *
 * Like an image it is only a recipe, which the worker follows when it needs the object. Changing a
 * setting starts a new recipe, so images that were made before keep the old setting.
 */
export abstract class Tool extends Made {
  /** @internal */
  recipe: Recipe

  constructor(fn: string, args: unknown[]) {
    super()
    this.recipe = newRecipe(fn, args)
  }

  /** @internal */
  get ref(): Ref {
    return { step: this.recipe.id, out: 0 }
  }

  /** An object that a function returns, such as a ready-made dictionary. @internal */
  static from<T extends Tool>(this: { prototype: T }, fn: string, args: unknown[]): T {
    return Object.assign(Object.create(this.prototype), { recipe: newRecipe(fn, args) })
  }

  /** @internal */
  protected call(method: string, args: unknown[]): any {
    return run(method, [this, ...args])
  }

  /** @internal */
  protected change(method: string, args: unknown[], undoes?: string[]): this {
    this.recipe = withCalls(this.recipe, addCall(this.recipe.calls, newCall(method, args), undoes))
    return this
  }
}

// The worker can't know when the page stops using an object, so the browser's own cleanup tells it.
const unused = new FinalizationRegistry<number>(forget)

/**
 * An OpenCV object that learns from every image it sees, such as a background subtractor.
 *
 * It can't be made again from a recipe, so it stays in the worker for as long as the page uses it.
 * Every method runs right away, in the order of the calls.
 */
export abstract class Learner extends Tool {
  constructor(fn: string, args: unknown[]) {
    super(fn, args)
    this.recipe.learns = true
    unused.register(this, this.recipe.id)
  }

  /** @internal */
  protected override async call(method: string, args: unknown[]): Promise<any> {
    const { outputs } = signaturesOf(method)[0]
    const recipe = newRecipe(method, [this, ...args])
    const values = await askFor('saved', recipe) as unknown[]
    // The image has to come with its pixels, because running this step again would give another one.
    const results = values.map((value, out) => (isImage(outputs[out]) ? new Image({ id: recipe.id, fn: 'saved', args: values, needs: [] }, out) : value))
    return results.length > 1 ? results : results[0]
  }

  /** @internal */
  protected override change(method: string, args: unknown[]): this {
    // The recipe stays the same one. The worker applies its settings before every method.
    this.recipe.calls = addCall(this.recipe.calls, newCall(method, args))
    return this
  }
}
