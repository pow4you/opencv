import { Engine } from './engine.ts'
import type { Forget, Reply, Request } from './types.ts'

let engine: Promise<Engine> | undefined
let queue = Promise.resolve()

// One request at a time, so that no other work can free memory an unfinished one is using.
self.onmessage = ({ data }: MessageEvent<Request | Forget>) => {
  queue = queue.then(() => ('forget' in data ? forget(data) : answer(data)))
}

async function forget({ forget: id }: Forget): Promise<void> {
  (await engine?.catch(() => undefined))?.forget(id)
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

async function run(request: Request): Promise<unknown> {
  engine ??= Engine.start()
  let current: Engine | undefined
  try {
    current = await engine
    return await current.run(request)
  } finally {
    // An error inside OpenCV leaves its memory in an unknown state. Every request
    // has all the steps to start over, so the next one simply gets a fresh copy of OpenCV.
    if (!current?.healthy) engine = undefined
  }
}
