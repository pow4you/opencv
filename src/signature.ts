import { signatures } from './generated/signatures.ts'

export interface Param {
  name: string
  type: string
  way: 'in' | 'out' | 'inout'
  optional: boolean
  /** Used when a later argument is given and this one is not. */
  fallback?: number
}

export interface Signature {
  /** The function's name in the OpenCV build, which numbers its overloads. */
  call: string
  inputs: Param[]
  params: Param[]
  returns?: string
  /** What the caller gets: the return value first, then the outputs, like in Python. */
  outputs: string[]
}

const ways = { '': 'in', '>': 'out', '<>': 'inout' } as const
const parsed = new Map<string, Signature[]>()

export function signaturesOf(fn: string): Signature[] {
  let found = parsed.get(fn)
  if (!found) parsed.set(fn, (found = signatures[fn].map(parse)))
  return found
}

function parse(line: string): Signature {
  const [head, returns] = line.split(' -> ')
  const [call, ...rest] = head.split(' ')
  const params = rest.map((text): Param => {
    const [, way, name, optional, type, fallback] = text.match(/^([<>]*)(\w+)(\??):(\w+)(?:=(.+))?$/)!
    return { name, type, way: ways[way as keyof typeof ways], optional: optional === '?', fallback: fallback ? Number(fallback) : undefined }
  })
  const inputs = params.filter((p) => p.way !== 'out')
  const outputs = params.filter((p) => p.way !== 'in').map((p) => p.type)
  return { call, inputs, params, returns, outputs: returns ? [returns, ...outputs] : outputs }
}
