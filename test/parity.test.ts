// Every function has to give the same answer as Python's OpenCV for the same call.
// The calls are in parity/cases.json and Python's answers in parity/expected.json.
import './browser.ts'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import * as cv from '../src/index.ts'
import { signatures } from '../src/generated/signatures.ts'

type Json = null | boolean | number | string | Json[] | { [key: string]: Json }
const read = (name: string) => JSON.parse(readFileSync(new URL(`./parity/${name}`, import.meta.url), 'utf8'))
type Call = [string | { [key: string]: Json }, ...Json[]]
const { given, cases } = read('cases.json') as { given: Record<string, Json>; cases: Call[] }
const expected = read('expected.json') as { width: number; height: number; pictures: Record<string, number[]>; results: number[][] }
const { width, height } = expected
const api = cv as unknown as Record<string, any>

const rows = <T>(value: (x: number, y: number) => T) =>
  Array.from({ length: height }, (_, y) => Array.from({ length: width }, (_, x) => value(x, y)))

// The JavaScript twins of KINDS in make.py. Anything missing here is passed on as plain numbers.
const kinds: Record<string, (v: any) => unknown> = {
  bits: (v: string[]) => v.map((row) => [...row].map(Number)),
  direction: (v) => rows(() => v),
  levels: () => cv.convertScaleAbs(Array.from({ length: 32 }, (_, y) => Array.from({ length: 32 }, (_, x) => [0, 1, 2].map((i) => 1 + (((y * 32 + x) * 3 + i) % 254))))),
  words: (n) => cv.convertScaleAbs(Array.from({ length: 20 }, (_, y) => Array.from({ length: 32 }, (_, x) => (y * y * 37 + x * x * 11 + x * y * n) % 251))),
  ramp256: () => Array.from({ length: 256 }, (_, i) => [i]),
  bend: (axis) => Array.from({ length: 205 }, (_, y) => Array.from({ length: 205 }, (_, x) => (axis === 'x' ? x : y + 8 * Math.sin((Math.PI * x) / 204) - 4))),
  list: (v: Json[]) => Promise.all(v.map(value)),
  model: (name) => new Blob([readFileSync(new URL(`./parity/models/${name}`, import.meta.url))]),
  names: (v: string[]) => v,
  params: async ([, settings]) => Object.fromEntries(await Promise.all(Object.entries(settings).map(async ([key, v]) => [key, await value(v as Json)]))),
  with: withCalls,
  f32: (v) => Float32Array.from(v),
  f32col: (v: number[]) => v.map((n) => [n]),
  points2: (v: number[][]) => v.map(([x, y]) => ({ x, y })),
  points3: (v: number[][]) => v.map((point) => [point]),
  corners: (v: number[][]) => v.map(([x, y]) => ({ x, y })),
  marker: (v: number[][]) => [v],
  keypoints: (v: number[][]) => v.map(([x, y, size]) => ({ pt: { x, y }, size })),
  matches: (v: number[][]) => v.map(([queryIdx, trainIdx, distance]) => ({ queryIdx, trainIdx, distance })),
  lut: (top) => Uint8Array.from({ length: 256 }, (_, i) => top - i),
  colormap: (n) => Array.from({ length: n }, (_, i) => [[i, 255 - i, Math.floor(i / 2)]]),
  weights: (w) => rows(() => w),
  eye: (n) => Array.from({ length: n }, (_, y) => Array.from({ length: n }, (_, x) => Number(x === y))),
  ramp: (axis) => rows((x, y) => (axis === 'x' ? x + 0.5 : height - 1 - y)),
  marks: () => rows((x, y) => Number(y >= 5 && y < 8 && x >= 5 && x < 9)),
  seeds: () => rows((x, y) => (x === 1 && y === 1 ? 1 : x === 8 && y === 8 ? 2 : 0)),
}

const named = new Map<string, unknown>()

async function value(v: Json): Promise<unknown> {
  if (typeof v === 'string') return v[0] === '$' ? named.get(v.slice(1)) : v[0] === '#' ? api[v.slice(1)] : v
  if (v === null || typeof v !== 'object') return v
  if (!Array.isArray(v)) {
    const [kind, inner] = Object.entries(v)[0]
    if (kind[0] === '=') return value(inner)
    if (kind === 'at') return ((await value((inner as Json[])[0])) as unknown[])[(inner as number[])[1]]
    return kinds[kind] ? kinds[kind](inner) : inner
  }
  const called = typeof v[0] === 'object' && v[0] !== null && typeof v[1] === 'string' ? v[1] : typeof v[0] === 'string' ? v[0] : '#'
  if (!'$#'.includes(called[0]) || /^\$\w+\./.test(called)) return run(v as Call)
  return Promise.all(v.map(value))
}

const compared = new Set<string>()

/** Call a method, and remember which class it comes from. */
function callMethod(thing: any, method: string, args: unknown[]): unknown {
  let owner = Object.getPrototypeOf(thing)
  while (owner && !Object.hasOwn(owner, method)) owner = Object.getPrototypeOf(owner)
  compared.add(`${owner?.constructor.name.replace(/^Any/, '')}.${method}`)
  return thing[method](...args)
}

async function withCalls([maker, ...calls]: Call[]): Promise<unknown> {
  const made = await run(maker)
  for (const [method, ...args] of calls) callMethod(made, method as string, await Promise.all(args.map(value)))
  return made
}

/** The settings something starts with, and what they are after changing them. */
async function setGet(maker: Call, settings: Record<string, Json>): Promise<unknown> {
  const made = await run(maker)
  const all = () => Promise.all(Object.keys(settings).map((key) => callMethod(made, `get${key}`, [])))
  const before = await all()
  for (const [key, setting] of Object.entries(settings)) callMethod(made, `set${key}`, [await value(setting)])
  return [before, await all()]
}

async function run([name, ...rest]: Call): Promise<unknown> {
  if (name === 'setGet') return setGet(rest[0] as Call, rest[1] as Record<string, Json>)
  if (typeof name === 'object') return callMethod(await value(name), rest[0] as string, await Promise.all(rest.slice(1).map(value)))
  const args = await Promise.all(rest.map(value))
  if (name[0] === '$') {
    const [thing, method] = name.slice(1).split('.')
    return callMethod(named.get(thing), method, args)
  }
  // Python makes these without a keyword, and JavaScript needs `new`.
  const result = /^class/.test(String(api[name])) ? new api[name](...args) : api[name](...args)
  compared.add(name).add(result?.constructor.name)
  return result
}

/** Everything a call returned, as one flat list of numbers. */
async function numbers(result: any): Promise<number[]> {
  if (result === undefined || result === null) return []
  if (result instanceof cv.Image) return (await result.toArray()).flat(Infinity) as number[]
  if (typeof result === 'string') return [...result].map((letter) => letter.charCodeAt(0))
  // OpenCV gives the fields of these in another order than Python.
  if ('imgIdx' in Object(result) || 'minArea' in Object(result)) result = Object.keys(result).sort().map((key) => (result as Record<string, unknown>)[key])
  if (typeof result === 'object') return (await Promise.all(Object.values(result).map(numbers))).flat()
  return [Number(result)]
}

// Python's build has its own fast code for these, which rounds some pixels the other way.
// For example, 31 * 29 * 0.01 is 8.99: Python's multiply gives 8 on a Mac, and ours gives 9.
// stackBlur rounds twice, once in each direction. All of CLAHE's pixels that differ are exactly halfway, like 59.5.
// The tracker makes some random guesses. In Python its answer is up to 2 pixels off now and then as well.
const rounding: Record<string, number> = { multiply: 1, resize: 1, stackBlur: 2, transform: 1, 'createCLAHE apply': 1, '$tracker.update': 5 }

// The camera's curve comes from equations that magnify rounding up to 80,000 times.
const magnified = new Set(['createCalibrateDebevec process', 'createMergeDebevec process'])

// ORB compares pairs of pixels after rounding their places, so now and then one yes or no is different.
const rarely = /^\$(orb|tunedOrb)\.(compute|detectAndCompute)$/

for (const [name, pixels] of Object.entries(expected.pictures)) {
  named.set(name, await cv.imread(new ImageData(Uint8ClampedArray.from(pixels), width, height)))
}
for (const [name, v] of Object.entries(given)) named.set(name, await value(v))

cases.forEach((call, i) => {
  const name = typeof call[0] === 'string' ? call[0] : `${(call[0].with as Json[][])[0][0]} ${call[1]}`
  test(`${name} matches Python (${i + 1})`, async () => {
    await cv.setRNGSeed(1)
    const actual = await numbers(await run(call))
    const want = expected.results[i]
    assert.equal(actual.length, want.length, 'returned a different amount of data')
    const allowed = rounding[name] ?? 1e-3
    const share = magnified.has(name) ? 3e-3 : 1e-3
    const close = (a: number, b: number) => Math.abs(a - b) <= Math.max(allowed, Math.abs(b) * share)
    const wrong = want.flatMap((n, k) => (close(actual[k], n) ? [] : [`[${k}] ${actual[k]} instead of ${n}`]))
    assert.ok(wrong.length <= (rarely.test(name) ? want.length / 1000 : 0), `${wrong.length} of ${want.length} numbers differ: ${wrong.slice(0, 4).join(', ')}`)
  })
})

test('every function and method is compared with Python', () => {
  // Build information describes the build itself, so there is nothing to compare.
  // The seed is set before every call above: randu and randn would differ without it.
  const exempt = new Set(['getBuildInformation', 'setRNGSeed'])
  const models = [...Object.keys(cv).filter((name) => name.startsWith('readNet')), 'Net.setInput', 'Net.forward', 'Net.getUnconnectedOutLayersNames']
  const missing = [...Object.keys(signatures), ...models].filter((name) => !compared.has(name) && !exempt.has(name))
  assert.deepEqual(missing, [])
})
