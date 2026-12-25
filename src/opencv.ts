import createOpenCV from '@opencvjs/web/lib/opencv_js.js'

export interface Mat {
  rows: number
  cols: number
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
  exceptionFromPtr(pointer: number): { msg: string }
  [name: string]: any
}

/** Start a new copy of OpenCV. `lastError` tells why it stopped, which its own error doesn't say. */
export async function startOpenCV(): Promise<{ cv: OpenCV; lastError(): string | undefined }> {
  let thrown = 0
  // OpenCV reports a problem by throwing a C++ exception, but this build turns every one into
  // "Aborted(undefined)". Listening in on the throw gives us the exception and its message.
  const { instantiate } = WebAssembly
  WebAssembly.instantiate = ((bytes: BufferSource, imports: Record<string, Record<string, Function>>) => {
    for (const group of Object.values(imports)) for (const [key, original] of Object.entries(group)) {
      if (original.name === '___cxa_throw') group[key] = (pointer: number, ...rest: unknown[]) => { thrown = pointer; return original(pointer, ...rest) }
    }
    return instantiate(bytes, imports as WebAssembly.Imports)
  }) as typeof WebAssembly.instantiate
  try {
    const cv = await createOpenCV({ printErr() {} }) as OpenCV
    return { cv, lastError: () => (thrown ? cv.exceptionFromPtr(thrown).msg : undefined) }
  } finally {
    WebAssembly.instantiate = instantiate
  }
}
