import createOpenCV from './generated/opencv.js'

export interface Mat {
  rows: number
  cols: number
  /** The size of every dimension. With more than two of them, rows and cols are -1. */
  matSize: number[]
  data: Uint8Array
  data8S: Int8Array
  data16U: Uint16Array
  data16S: Int16Array
  data32S: Int32Array
  data32F: Float32Array
  data64F: Float64Array
  channels(): number
  convertTo(target: Mat, type: number, scale?: number, shift?: number): void
  delete(): void
  depth(): number
  elemSize(): number
  isContinuous(): boolean
  /** A real copy. Mat also has a `clone()`, but that returns the same pixels again. */
  mat_clone(): Mat
  total(): number
  type(): number
}

/** The parts of OpenCV's JavaScript build used by name. Its other functions are called through their signatures. */
export interface OpenCV {
  Mat: new (rows?: number, cols?: number, type?: number) => Mat
  /** OpenCV's own small file system, in memory. */
  FS: { writeFile(path: string, data: Uint8Array): void; unlink(path: string): void }
  exceptionFromPtr(pointer: number): { msg: string }
  [name: string]: any
}

const programs = new Map<string, Promise<WebAssembly.Module>>()

/** Get a program once, and use it again for every new start. */
function programFrom(url: URL): Promise<WebAssembly.Module> {
  const program = programs.get(url.href) ?? download(url)
  programs.set(url.href, program)
  program.catch(() => programs.delete(url.href))
  return program
}

/**
 * Start a new copy of OpenCV. `lastError` tells why it stopped, which its own error doesn't say.
 * The one with models can also run neural networks, and is a larger download.
 */
export async function startOpenCV({ withModels = false } = {}): Promise<{ cv: OpenCV; lastError(): string | undefined }> {
  const module = await programFrom(withModels
    ? new URL('./generated/opencv-models.wasm', import.meta.url)
    : new URL('./generated/opencv.wasm', import.meta.url))
  let thrown = 0
  const cv = await new Promise<OpenCV>((resolve, reject) => {
    const instantiateWasm = (imports: Record<string, Record<string, Function>>, use: (instance: WebAssembly.Instance) => void) => {
      // OpenCV reports a problem by throwing a C++ exception, but this build turns every one into
      // "Aborted(undefined)". Listening in on the throw gives us the exception and its message.
      for (const group of Object.values(imports)) for (const [key, original] of Object.entries(group)) {
        if (original.name === '___cxa_throw') group[key] = (pointer: number, ...rest: unknown[]) => { thrown = pointer; return original(pointer, ...rest) }
      }
      WebAssembly.instantiate(module, imports as WebAssembly.Imports).then(use).catch(reject)
    }
    createOpenCV({ printErr() {}, instantiateWasm }).then(resolve, reject)
  })
  return { cv, lastError: () => (thrown ? cv.exceptionFromPtr(thrown).msg : undefined) }
}

async function download(url: URL): Promise<WebAssembly.Module> {
  try {
    const response = await fetch(url)
    if (!response.ok) throw new Error(`the server answered ${response.status}`)
    // Browsers can compile while they download, but only if the server knows what kind of file this is.
    if (response.headers.get('content-type') === 'application/wasm') return await WebAssembly.compileStreaming(response)
    return await WebAssembly.compile(await response.arrayBuffer())
  } catch (error) {
    throw new Error(`OpenCV could not be downloaded from ${url.href}: ${(error as Error).message}`)
  }
}
