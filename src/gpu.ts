/** The size of an image, and how many bytes each pixel has. */
export interface Shape { width: number; height: number; channels: number }
/** Rows of bytes without gaps, in OpenCV's channel order. */
export interface Bytes extends Shape { data: Uint8Array }

/**
 * One round of work on the GPU. Its code has a function `valueAt(x, y, channel)`, which makes one
 * number of the result, or `pixelAt(x, y)`, which makes all channels of a pixel together. A step
 * such as a blur can take several rounds.
 */
export interface Pass {
  code: string
  /** What the code needs to know, such as the weights of a blur. */
  numbers?: Int32Array<ArrayBuffer>
  /** How many pixels it looks at for each number it makes. */
  reads: number
  /** If the result has another number of channels than what it is made from. */
  channels?: number
  /** Numbers between two rounds can be up to 65535, so they take 16 bits. */
  bits?: 8 | 16
}

/** An image in the memory of the GPU. */
export class OnGPU implements Shape {
  readonly width: number
  readonly height: number
  readonly channels: number
  readonly buffer: GPUBuffer

  constructor({ width, height, channels }: Shape, buffer: GPUBuffer) {
    this.width = width
    this.height = height
    this.channels = channels
    this.buffer = buffer
  }

  get bytes(): number { return this.width * this.height * this.channels }
  delete(): void { this.buffer.destroy() }
}

/** The GPU stopped working, or ran out of memory. The normal version can do everything it does. */
export class GPUProblem extends Error {}

/** The GPU draws the page as well, so work goes there in slices of about half a frame. */
const SLICE_MS = 8
/** How many pixels the first slice looks at. The next ones depend on how long that took. */
const FIRST_SLICE = 20_000_000
/** How many times the code runs in one go, which is fixed in the code. */
const GROUP = 64

/** Runs passes on the graphics card, and moves images there and back. */
export class GPU {
  readonly device: GPUDevice
  #layout: GPUBindGroupLayout
  #programs = new Map<string, Promise<GPUComputePipeline>>()
  /** Mistakes are only known later, so they are collected until an image is brought back. */
  #problems: Promise<GPUError | null>[] = []

  /** Nothing when this browser or computer has no usable GPU. */
  static async start(): Promise<GPU | undefined> {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) return undefined
    const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits
    return new GPU(await adapter.requestDevice({ requiredLimits: { maxBufferSize, maxStorageBufferBindingSize } }))
  }

  private constructor(device: GPUDevice) {
    this.device = device
    const types: GPUBufferBindingType[] = ['uniform', 'read-only-storage', 'storage', 'read-only-storage', 'read-only-storage']
    this.#layout = device.createBindGroupLayout({ entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) })
  }

  /** Whether an image fits in this GPU's memory limits, also with 16 bits for each number, or as pixels for a canvas. */
  fits({ width, height, channels }: Shape): boolean {
    return width * height * Math.max(channels * 2, 4) + 4 <= this.device.limits.maxStorageBufferBindingSize
  }

  upload(image: Bytes): OnGPU {
    this.#watch()
    try {
      return new OnGPU(image, this.#filled(image.data, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC))
    } catch (error) {
      throw new GPUProblem((error as Error).message)
    } finally {
      this.#unwatch()
    }
  }

  /** Get the code for these passes ready, which takes the browser a moment the first time. */
  prepare(passes: Pass[], { channels }: Shape): Promise<GPUComputePipeline[]> {
    let before: Pass | undefined
    return Promise.all(passes.map((pass) => {
      const constants = {
        SOURCE_CHANNELS: before?.channels ?? channels, SOURCE_BITS: before?.bits ?? 8,
        CHANNELS: pass.channels ?? before?.channels ?? channels, BITS: pass.bits ?? 8,
      }
      before = { ...pass, channels: constants.CHANNELS }
      const key = JSON.stringify([constants, pass.code])
      let program = this.#programs.get(key)
      if (!program) {
        const module = this.device.createShaderModule({ code: shared + (makesPixels(pass) ? eachPixel : eachNumber) + pass.code })
        const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.#layout] })
        this.#programs.set(key, (program = this.device.createComputePipelineAsync({ layout, compute: { module, constants } })))
      }
      return program
    }))
  }

  /** Run passes one after the other. The image itself doesn't change. */
  async run(passes: Pass[], image: OnGPU): Promise<OnGPU> {
    let current = image
    try {
      const programs = await this.prepare(passes, image)
      for (const [i, pass] of passes.entries()) {
        const before = current
        current = await this.#pass(programs[i], pass, before, image)
        if (before !== image) before.delete()
      }
      return current
    } catch (error) {
      if (current !== image) current.delete()
      throw new GPUProblem((error as Error).message)
    }
  }

  /** Copy an image out of the GPU's memory. The bytes are gone after `use`. */
  async download(image: OnGPU, use: (bytes: Uint8Array) => void): Promise<void> {
    const { device } = this
    this.#watch()
    const size = Math.ceil(image.bytes / 4) * 4
    const answer = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
    const commands = device.createCommandEncoder()
    commands.copyBufferToBuffer(image.buffer, 0, answer, 0, size)
    device.queue.submit([commands.finish()])
    this.#unwatch()
    try {
      const [problems] = await Promise.all([Promise.all(this.#problems.splice(0)), answer.mapAsync(GPUMapMode.READ)])
      const problem = problems.find(Boolean)
      if (problem) throw new Error(problem.message)
      use(new Uint8Array(answer.getMappedRange(), 0, image.bytes))
    } catch (error) {
      throw new GPUProblem((error as Error).message)
    } finally {
      answer.destroy()
    }
  }

  async #pass(program: GPUComputePipeline, pass: Pass, source: OnGPU, original: OnGPU): Promise<OnGPU> {
    const { device } = this
    const { width, height } = source, { bits = 8, channels = source.channels } = pass
    // Making 4 whole pixels at a time can take a little more space than the image needs.
    const wholePixels = makesPixels(pass)
    const runs = wholePixels ? Math.ceil((width * height) / 4) : Math.ceil((width * height * channels * bits) / 32)
    const size = runs * (wholePixels ? channels : 1) * 4

    this.#watch()
    const settings = this.#filled(Uint32Array.of(width, height, 0, 0), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
    const numbers = this.#filled(pass.numbers ?? new Int32Array(1), GPUBufferUsage.STORAGE)
    const result = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
    const buffers = [settings, source.buffer, result, numbers, original.buffer]
    const bindGroup = device.createBindGroup({ layout: this.#layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) })
    let groups = FIRST_SLICE / (pass.reads * GROUP * (wholePixels ? 4 : 32 / bits))
    for (let first = 0; first < runs;) {
      groups = Math.min(Math.max(1, Math.round(groups)), device.limits.maxComputeWorkgroupsPerDimension, Math.ceil((runs - first) / GROUP))
      const started = performance.now()
      device.queue.writeBuffer(settings, 8, Uint32Array.of(first))
      const commands = device.createCommandEncoder()
      const work = commands.beginComputePass()
      work.setPipeline(program)
      work.setBindGroup(0, bindGroup)
      work.dispatchWorkgroups(groups)
      work.end()
      device.queue.submit([commands.finish()])
      first += groups * GROUP
      if (first < runs) await device.queue.onSubmittedWorkDone()
      groups *= SLICE_MS / (performance.now() - started)
    }
    this.#unwatch()
    settings.destroy()
    numbers.destroy()
    return new OnGPU({ width, height, channels }, result)
  }

  #watch(): void {
    this.device.pushErrorScope('validation')
    this.device.pushErrorScope('out-of-memory')
  }

  #unwatch(): void {
    this.#problems.push(this.device.popErrorScope(), this.device.popErrorScope())
  }

  #filled(data: Uint8Array | Uint32Array | Int32Array, usage: number): GPUBuffer {
    const buffer = this.device.createBuffer({ size: Math.ceil(data.byteLength / 4) * 4, usage, mappedAtCreation: true })
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength))
    buffer.unmap()
    return buffer
  }
}

const makesPixels = ({ code }: Pass): boolean => code.includes('fn pixelAt(')

/** What the code of every pass can use. */
const shared = /* wgsl */ `
override SOURCE_CHANNELS: u32;
override SOURCE_BITS: u32;
override CHANNELS: u32;
override BITS: u32;

struct Settings { width: u32, height: u32, first: u32 }
@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;
@group(0) @binding(3) var<storage, read> numbers: array<i32>;
// The image the first pass started with.
@group(0) @binding(4) var<storage, read> original: array<u32>;

fn sourceAt(x: i32, y: i32, channel: u32) -> i32 {
  let i = (u32(y) * settings.width + u32(x)) * SOURCE_CHANNELS + channel;
  let inWord = 32 / SOURCE_BITS;
  return i32(extractBits(source[i / inWord], (i % inWord) * SOURCE_BITS, SOURCE_BITS));
}

// Past the edge, the image continues as its mirror image.
fn mirror(at: i32, size: u32) -> i32 {
  let last = i32(size) - 1;
  return last - abs(last - abs(at));
}

// Past the edge, the last pixel repeats.
fn repeatEdge(at: i32, size: u32) -> i32 {
  return clamp(at, 0, i32(size) - 1);
}
`

/** Runs `valueAt` for the 4 bytes, or the 2 larger numbers, that go into one word of memory. */
const eachNumber = /* wgsl */ `
@compute @workgroup_size(${GROUP})
fn main(@builtin(global_invocation_id) id: vec3u) {
  let word = settings.first + id.x;
  let inWord = 32 / BITS;
  let total = settings.width * settings.height * CHANNELS;
  if (word * inWord >= total) { return; }

  var bits = 0u;
  for (var i = 0u; i < inWord && word * inWord + i < total; i++) {
    let at = word * inWord + i;
    let pixel = at / CHANNELS;
    bits |= valueAt(i32(pixel % settings.width), i32(pixel / settings.width), at % CHANNELS) << (i * BITS);
  }
  result[word] = bits;
}
`

/** Runs `pixelAt` for 4 pixels at a time, because those always fill a whole number of words. */
const eachPixel = /* wgsl */ `
@compute @workgroup_size(${GROUP})
fn main(@builtin(global_invocation_id) id: vec3u) {
  let run = settings.first + id.x;
  let pixels = settings.width * settings.height;
  if (run * 4 >= pixels) { return; }

  var words = array<u32, 4>();
  for (var i = 0u; i < 4 && run * 4 + i < pixels; i++) {
    let pixel = run * 4 + i;
    let color = pixelAt(i32(pixel % settings.width), i32(pixel / settings.width));
    for (var channel = 0u; channel < CHANNELS; channel++) {
      let byte = i * CHANNELS + channel;
      words[byte / 4] |= color[channel] << ((byte % 4) * 8);
    }
  }
  for (var word = 0u; word < CHANNELS; word++) { result[run * CHANNELS + word] = words[word]; }
}
`
