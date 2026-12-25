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
const { given, cases } = read('cases.json') as { given: Record<string, Json>; cases: [string, ...Json[]][] }
const expected = read('expected.json') as { width: number; height: number; pictures: Record<string, number[]>; results: number[][] }
const { width, height } = expected
const api = cv as unknown as Record<string, (...args: unknown[]) => unknown>

const rows = (value: (x: number, y: number) => number) =>
  Array.from({ length: height }, (_, y) => Array.from({ length: width }, (_, x) => value(x, y)))

// The JavaScript twins of KINDS in make.py. Anything missing here is passed on as plain numbers.
const kinds: Record<string, (v: any) => unknown> = {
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
  if (typeof v[0] === 'string' && !'$#'.includes(v[0][0])) return run(v as [string, ...Json[]])
  return Promise.all(v.map(value))
}

async function run([name, ...args]: [string, ...Json[]]): Promise<unknown> {
  return api[name](...(await Promise.all(args.map(value))))
}

/** Everything a call returned, as one flat list of numbers. */
async function numbers(result: unknown): Promise<number[]> {
  if (result === undefined || result === null) return []
  if (result instanceof cv.Image) return (await result.toArray()).flat()
  if (typeof result === 'object') return (await Promise.all(Object.values(result).map(numbers))).flat()
  return [Number(result)]
}

// Python's build has its own fast code for these, which rounds some pixels the other way.
// For example, 31 * 29 * 0.01 is 8.99: Python's multiply gives 8 on a Mac, and ours gives 9.
// stackBlur rounds twice, once in each direction.
const rounding: Record<string, number> = { multiply: 1, resize: 1, stackBlur: 2, transform: 1 }

for (const [name, pixels] of Object.entries(expected.pictures)) {
  named.set(name, await cv.imread(new ImageData(Uint8ClampedArray.from(pixels), width, height)))
}
for (const [name, v] of Object.entries(given)) named.set(name, await value(v))

cases.forEach((call, i) => {
  test(`${call[0]} matches Python (${i + 1})`, async () => {
    await cv.setRNGSeed(1)
    const actual = await numbers(await run(call))
    const want = expected.results[i]
    assert.equal(actual.length, want.length, 'returned a different amount of data')
    const allowed = rounding[call[0]] ?? 1e-3
    const close = (a: number, b: number) => Math.abs(a - b) <= Math.max(allowed, Math.abs(b) * 1e-3)
    const wrong = want.flatMap((n, k) => (close(actual[k], n) ? [] : [`[${k}] ${actual[k]} instead of ${n}`]))
    assert.equal(wrong.length, 0, `${wrong.length} of ${want.length} numbers differ: ${wrong.slice(0, 4).join(', ')}`)
  })
})

test('every function is compared with Python', () => {
  // Build information describes the build itself, so there is nothing to compare.
  // The seed is set before every call above: randu and randn would differ without it.
  const exempt = new Set(['getBuildInformation', 'setRNGSeed'])
  const compared = new Set(cases.map(([name]) => name))
  const missing = Object.keys(signatures).filter((name) => !compared.has(name) && !exempt.has(name))
  assert.deepEqual(missing, [])
})
