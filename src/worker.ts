import { Engine } from './engine.ts'
import type { Reply, Request } from './types.ts'

let engine: Promise<Engine> | undefined
let queue = Promise.resolve()

// One request at a time, so that no other work can free memory an unfinished one is using.
self.onmessage = ({ data }: MessageEvent<Request>) => {
  queue = queue.then(() => answer(data))
}

async function answer(request: Request): Promise<void> {
  const { id, want } = request
  try {
    engine ??= Engine.start()
    const value = await (await engine).run(request)
    const pixels = want === 'pixels' ? (value as ImageData).data.buffer as ArrayBuffer : undefined
    self.postMessage({ id, value } satisfies Reply, { transfer: pixels ? [pixels] : [] })
  } catch (error) {
    // An error inside OpenCV leaves its memory in an unknown state. Every request
    // has all the steps to start over, so the next one simply gets a fresh copy of OpenCV.
    if (!(await engine?.catch(() => undefined))?.healthy) engine = undefined
    self.postMessage({ id, error: error instanceof Error ? error.message : String(error) } satisfies Reply)
  }
}
