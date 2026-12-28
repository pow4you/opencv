import { isPlainObject } from './plain-object.ts'
import type { Call, Ref, Step, Want } from './types.ts'
import { ask } from './worker-client.ts'

/** A step, and the steps that make what it uses. */
export interface Recipe extends Step { needs: Recipe[]; calls?: Change[] }
/** A changed setting, and the steps that make what it uses. */
export interface Change extends Call { needs: Recipe[] }

let lastId = 0
let optimized = true

/** Something the worker makes when it is needed: an image, or an object such as ORB. */
export abstract class Made {
  /** @internal */
  abstract readonly recipe: Recipe
  /** @internal */
  abstract readonly ref: Ref
}

/**
 * Choose whether steps may run on the GPU, which is on to begin with. The GPU can round a pixel one
 * level differently, so turn it off if you need exactly the same pixels on every computer.
 */
export function setUseOptimized(onoff: boolean): void {
  optimized = onoff
}

/** Prepare a call so that it can be sent to the worker, now or much later. */
export function newCall(fn: string, args: unknown[]): Change {
  const needs: Recipe[] = []
  const isMade = (value: unknown) => value instanceof Made
  const swap = (arg: unknown): unknown => {
    if (arg instanceof Made) {
      needs.push(arg.recipe)
      return arg.ref
    }
    if (Array.isArray(arg) && arg.some(isMade)) return arg.map(swap)
    // Settings can have an image in them, such as a camera matrix.
    if (isPlainObject(arg) && Object.values(arg).some(isMade)) return Object.fromEntries(Object.entries(arg).map(([key, value]) => [key, swap(value)]))
    // Keep the values as they are now, whatever the page does with them afterwards.
    return structuredClone(arg)
  }
  return { fn, args: args.map(swap), needs }
}

export const newRecipe = (fn: string, args: unknown[]): Recipe => ({ id: ++lastId, ...newCall(fn, args) })

/** The same step with other settings, which makes something new. */
export const withCalls = (recipe: Recipe, calls: Change[]): Recipe => ({ ...recipe, id: ++lastId, calls })

export function askFor(want: Want, recipe: Recipe, ref: Ref = { step: recipe.id, out: 0 }): Promise<unknown> {
  const all = new Set([recipe])
  // This loop also visits what it adds.
  for (const { needs, calls = [] } of all) for (const needed of [needs, ...calls.map((call) => call.needs)].flat()) all.add(needed)
  // A step is always newer than the ones it uses.
  const steps = [...all].sort((a, b) => a.id - b.id).map(({ needs, calls, ...step }): Step => ({ ...step, calls: calls?.map(({ fn, args }) => ({ fn, args })) }))
  return ask({ want, ref, steps, optimized })
}

/** Add a change to the ones made before, leaving out those that no longer matter. */
export function addCall(calls: Change[] = [], call: Change, undoes: string[] = []): Change[] {
  const method = ({ fn }: Call) => fn.split('.')[1]
  const kept = calls.filter((earlier) => !undoes.includes(method(earlier)))
  // A setting replaces its earlier value, unless something in between has used that.
  const last = kept.findLastIndex((earlier) => earlier.fn === call.fn || !method(earlier).startsWith('set'))
  if (kept[last]?.fn === call.fn && method(call) !== 'add') kept.splice(last, 1)
  return [...kept, call]
}
