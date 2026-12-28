// Runs a browser worker script inside a Node thread.
import { parentPort, workerData } from 'node:worker_threads'
import './files.ts'

const scope = globalThis as unknown as { onmessage?: (event: { data: unknown }) => void }
Object.assign(globalThis, {
  self: globalThis,
  postMessage: (message: unknown, options?: { transfer?: ArrayBuffer[] }) => parentPort!.postMessage(message, options?.transfer ?? []),
})
await import(workerData)
parentPort!.on('message', (data) => scope.onmessage?.({ data }))
