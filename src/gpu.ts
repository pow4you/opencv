/** Rows of bytes without gaps, in OpenCV's channel order. */
export interface Bytes { data: Uint8Array; width: number; height: number; channels: number }

/** Steps on the graphics card. Each gives the same pixels as OpenCV, give or take one level of rounding. */
export class GPU {
  readonly device: GPUDevice
  #pipelines = new Map<number, GPUComputePipeline>()

  /** Nothing when this browser or computer has no usable GPU. */
  static async start(): Promise<GPU | undefined> {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) return undefined
    const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits
    return new GPU(await adapter.requestDevice({ requiredLimits: { maxBufferSize, maxStorageBufferBindingSize } }))
  }

  private constructor(device: GPUDevice) {
    this.device = device
  }

  /** Whether an image fits in this GPU's memory limits. */
  fits({ data }: Bytes): boolean {
    return data.length + 12 <= this.device.limits.maxStorageBufferBindingSize
  }

  /** OpenCV's bilateralFilter for bytes in one or three channels, with its default border. */
  async bilateralFilter(image: Bytes, d: number, sigmaColor: number, sigmaSpace: number): Promise<Uint8Array> {
    const { data, width, height, channels } = image
    const { device } = this
    const neighbors = neighborsOf(bilateralRadius(d, sigmaSpace), sigmaSpace)

    // Every run of the shader makes four pixels, which always fill a whole number of 4-byte words.
    const runs = Math.ceil((width * height) / 4)
    const groups = Math.ceil(runs / 64)
    const down = Math.ceil(groups / device.limits.maxComputeWorkgroupsPerDimension)
    const across = Math.ceil(groups / down)
    const size = runs * channels * 4

    device.pushErrorScope('validation')
    device.pushErrorScope('out-of-memory')
    const buffers = [
      this.#filled(Uint32Array.of(width, height, neighbors.length / 4, across * 64), GPUBufferUsage.UNIFORM),
      this.#filled(data, GPUBufferUsage.STORAGE),
      this.#filled(neighbors, GPUBufferUsage.STORAGE),
      this.#filled(colorWeights(channels, sigmaColor), GPUBufferUsage.STORAGE),
      device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }),
    ]
    const answer = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
    try {
      const pipeline = this.#bilateralPipeline(channels)
      const commands = device.createCommandEncoder()
      const pass = commands.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
      }))
      pass.dispatchWorkgroups(across, down)
      pass.end()
      commands.copyBufferToBuffer(buffers[4], answer)
      device.queue.submit([commands.finish()])

      const [memory, mistake] = await Promise.all([device.popErrorScope(), device.popErrorScope()])
      const problem = memory ?? mistake
      if (problem) throw new Error(problem.message)
      await answer.mapAsync(GPUMapMode.READ)
      return new Uint8Array(answer.getMappedRange()).slice(0, data.length)
    } finally {
      for (const buffer of [...buffers, answer]) buffer.destroy()
    }
  }

  #filled(data: Uint8Array | Uint32Array | Float32Array, usage: number): GPUBuffer {
    const buffer = this.device.createBuffer({ size: Math.ceil(data.byteLength / 4) * 4, usage, mappedAtCreation: true })
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength))
    buffer.unmap()
    return buffer
  }

  #bilateralPipeline(channels: number): GPUComputePipeline {
    let pipeline = this.#pipelines.get(channels)
    if (!pipeline) {
      const module = this.device.createShaderModule({ code: bilateralShader })
      pipeline = this.device.createComputePipeline({ layout: 'auto', compute: { module, constants: { CHANNELS: channels } } })
      this.#pipelines.set(channels, pipeline)
    }
    return pipeline
  }
}

/** How far the filter looks around each pixel. */
export function bilateralRadius(d: number, sigmaSpace: number): number {
  const wanted = sigmaSpace * 1.5
  const rounded = Math.round(wanted)
  // Like OpenCV, round a half to the even side.
  const fromSigma = wanted % 1 === 0.5 && rounded % 2 ? rounded - 1 : rounded
  return Math.max(1, d > 0 ? Math.trunc(d / 2) : fromSigma)
}

/** The pixels around the middle one, in a circle: how far right, how far down, weight, unused. */
function neighborsOf(radius: number, sigmaSpace: number): Float32Array {
  const scale = Math.fround(-0.5 / sigmaSpace ** 2)
  const found = []
  for (let y = -radius; y <= radius; y++) for (let x = -radius; x <= radius; x++) {
    const squared = x * x + y * y
    if (squared <= radius * radius) found.push(x, y, Math.exp(squared * scale), 0)
  }
  return Float32Array.from(found)
}

/** How much a pixel counts for each difference in color. */
function colorWeights(channels: number, sigmaColor: number): Float32Array {
  const scale = Math.fround(-0.5 / sigmaColor ** 2)
  return Float32Array.from({ length: 256 * channels }, (_, difference) => Math.exp(Math.fround(difference * difference * scale)))
}

const bilateralShader = /* wgsl */ `
override CHANNELS: u32;

struct Settings { width: u32, height: u32, neighbors: u32, runsPerRow: u32 }
@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read> neighbors: array<vec4f>;
@group(0) @binding(3) var<storage, read> colorWeights: array<f32>;
@group(0) @binding(4) var<storage, read_write> result: array<u32>;

fn byteAt(i: u32) -> i32 {
  return i32(extractBits(source[i / 4], (i % 4) * 8, 8));
}

fn colorAt(x: u32, y: u32) -> vec3i {
  let i = (y * settings.width + x) * CHANNELS;
  if (CHANNELS == 1) { return vec3i(byteAt(i), 0, 0); }
  return vec3i(byteAt(i), byteAt(i + 1), byteAt(i + 2));
}

// Past the edge, the image continues as its mirror image.
fn mirror(at: i32, size: u32) -> u32 {
  let last = i32(size) - 1;
  return u32(last - abs(last - abs(at)));
}

fn filtered(x: u32, y: u32) -> vec3u {
  let middle = colorAt(x, y);
  var sum = vec3f();
  var total = 0.0;
  for (var i = 0u; i < settings.neighbors; i++) {
    let neighbor = neighbors[i];
    let color = colorAt(mirror(i32(x) + i32(neighbor.x), settings.width), mirror(i32(y) + i32(neighbor.y), settings.height));
    let difference = abs(color - middle);
    let weight = neighbor.z * colorWeights[difference.x + difference.y + difference.z];
    sum += vec3f(color) * weight;
    total += weight;
  }
  return vec3u(round(sum / total));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let run = id.y * settings.runsPerRow + id.x;
  let pixels = settings.width * settings.height;
  if (run * 4 >= pixels) { return; }

  var words = array<u32, 3>();
  for (var i = 0u; i < 4 && run * 4 + i < pixels; i++) {
    let pixel = run * 4 + i;
    let color = filtered(pixel % settings.width, pixel / settings.width);
    for (var channel = 0u; channel < CHANNELS; channel++) {
      let byte = i * CHANNELS + channel;
      words[byte / 4] |= color[channel] << ((byte % 4) * 8);
    }
  }
  for (var word = 0u; word < CHANNELS; word++) { result[run * CHANNELS + word] = words[word]; }
}
`
