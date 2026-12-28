import { Engine, refsIn } from './engine.ts'
import { needsModels } from './models.ts'
import type { Forget, Reply, Request } from './types.ts'

/** OpenCV, and the larger version of it that can run models. Each one starts when it is first needed. */
const engines: { normal?: Promise<Engine>; models?: Promise<Engine> } = {}
let queue = Promise.resolve()

// One request at a time, so that no other work can free memory an unfinished one is using.
self.onmessage = ({ data }: MessageEvent<Request | Forget>) => {
  queue = queue.then(() => ('forget' in data ? forget(data) : answer(data)))
}

async function forget({ forget: id }: Forget): Promise<void> {
  // Everything that learns is in the normal one.
  (await engines.normal?.catch(() => undefined))?.forget(id)
}

async function answer(request: Request): Promise<void> {
  const { id, want } = request
  try {
    const value = await run(request)
    const pixels = want === 'pixels' ? (value as ImageData).data.buffer as ArrayBuffer : undefined
    self.postMessage({ id, value } satisfies Reply, { transfer: pixels ? [pixels] : [] })
  } catch (error) {
    const { message, cause } = error instanceof Error ? error : new Error(String(error))
    self.postMessage({ id, error: message, cause } satisfies Reply)
  }
}

/** Follow the steps with the OpenCV that can do them. The larger one can do all of them, so only things that learn need both. */
async function run(request: Request): Promise<unknown> {
  const { steps } = request
  const withModels = new Set<number>()
  for (const step of steps) if (needsModels(step.fn) || refsIn(step).some(({ step: id }) => withModels.has(id))) withModels.add(step.id)
  if (withModels.size === 0) return runWith('normal', request)
  if (!steps.some((step) => step.learns)) return runWith('models', request)

  const saved = new Map<number, unknown[]>()
  for (const { step } of refsIn(steps.at(-1)!)) {
    if (withModels.has(step)) saved.set(step, await runWith('models', { ...request, want: 'saved', ref: { step, out: 0 } }) as unknown[])
  }
  return runWith('normal', { ...request, steps: steps.map((step) => (saved.has(step.id) ? { id: step.id, fn: 'saved', args: saved.get(step.id)! } : step)) })
}

async function runWith(kind: 'normal' | 'models', request: Request): Promise<unknown> {
  const isNew = !engines[kind]
  engines[kind] ??= Engine.start({ withModels: kind === 'models' })
  let engine: Engine | undefined
  try {
    engine = await engines[kind]
    return await engine.run(request)
  } catch (error) {
    // Earlier images can leave the free memory in pieces that are too small for a large one. It may fit in a fresh copy.
    if (isNew || !engine?.full || request.steps.some((step) => step.learns)) throw error
  } finally {
    // An error inside OpenCV leaves its memory in an unknown state. Every request
    // has all the steps to start over, so the next one simply gets a fresh copy of OpenCV.
    if (!engine?.healthy) engines[kind] = undefined
  }
  return runWith(kind, request)
}
