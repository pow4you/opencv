// Gives Node the two browser features the library needs: a real worker thread and ImageData.
import { Worker as Thread } from 'node:worker_threads'
import './files.ts'

export let workersStarted = 0

class NodeWorker {
  onmessage?: (event: { data: unknown }) => void
  onerror?: (event: { message: string }) => void
  #thread: Thread
  #waiting = 0

  constructor(url: URL) {
    workersStarted++
    this.#thread = new Thread(new URL('./browser-worker.ts', import.meta.url), { workerData: url.href })
    this.#thread.on('message', (data) => {
      if (--this.#waiting === 0) this.#thread.unref()
      this.onmessage?.({ data })
    })
    this.#thread.on('error', (error: Error) => this.onerror?.(error))
    this.#thread.unref()
  }

  postMessage(message: object): void {
    // Keep Node alive only while an answer is on its way.
    if ('id' in message) {
      this.#waiting++
      this.#thread.ref()
    }
    this.#thread.postMessage(message)
  }
}

class NodeImageData {
  data: Uint8ClampedArray
  width: number
  height: number

  constructor(data: Uint8ClampedArray, width: number, height = data.length / 4 / width) {
    if (data.length !== width * height * 4) throw new Error('ImageData: size does not match its pixels')
    this.data = data
    this.width = width
    this.height = height
  }
}

Object.assign(globalThis, { Worker: NodeWorker, ImageData: NodeImageData })
