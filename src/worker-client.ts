import type { Forget, Reply, Request } from './types.ts'

const waiting = new Map<number, { resolve(value: unknown): void; reject(error: Error): void }>()
let worker: Worker | undefined
let lastId = 0

export function ask(question: Omit<Request, 'id'>): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const id = ++lastId
    start().postMessage({ id, ...question } satisfies Request)
    waiting.set(id, { resolve, reject })
  })
}

/** Let the worker free an object that the page no longer uses. */
export function forget(id: number): void {
  worker?.postMessage({ forget: id } satisfies Forget)
}

// The worker, and OpenCV with it, loads when it is first needed.
function start(): Worker {
  if (worker) return worker
  worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
  worker.onmessage = ({ data }: MessageEvent<Reply>) => {
    const { resolve, reject } = waiting.get(data.id)!
    waiting.delete(data.id)
    if ('error' in data) reject(new Error(data.error, { cause: data.cause }))
    else resolve(data.value)
  }
  worker.onerror = ({ message }) => {
    worker = undefined
    for (const { reject } of waiting.values()) reject(new Error(`The OpenCV worker stopped: ${message ?? 'it could not be loaded'}`))
    waiting.clear()
  }
  return worker
}
