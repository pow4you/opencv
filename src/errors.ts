import { isMat } from './convert.ts'
import type { Mat, OpenCV } from './opencv.ts'

/** What a function was given, with the names of its parameters. */
export type Given = [name: string, value: unknown][]

export const outOfMemory = 'OpenCV ran out of memory'

/**
 * What went wrong, in plain words.
 *
 * OpenCV mostly just quotes the check that failed, like "src.type() == CV_8UC1". For the common ones
 * this does the check again with what the function was given, to tell what was wrong with it. If it
 * doesn't find anything wrong, then OpenCV's own words are the best there is.
 */
export function explain(cv: OpenCV, message: string, given: Given): string {
  const { kind, details } = read(message)
  const facts = factsOf(cv, given)
  const { images } = facts
  const notFlat = images.find(({ matSize }) => matSize.length > 2)
  const pick = notFlat && `this works on a picture, but ${nameOf(given.find(([, value]) => value === notFlat)?.[0] ?? 'one of the images', given)} has ${sizeOf(notFlat)} numbers. ${howToPick(notFlat)}`
  if (pick && images.length === 1) return pick
  for (const [pattern, say] of rules) {
    const found = details.match(pattern)
    const words = found && say(facts, found)
    if (words) return words
  }
  const words = whatFailed(conditionIn(kind, details), facts)
  if (words ?? pick) return (words ?? pick)!
  // The rest of these messages repeats the check, after a sentence that is clear by itself.
  const sentence = details.replace(/(?<=\w) \(expected: '.*$/, '')
  return !kind || /^(Unspecified error|Bad argument|Bad flag)/.test(kind) ? sentence : details ? `${kind}: ${sentence}` : kind
}

/** "OpenCV(5.0.0) /src/color.cpp:92: error: (-15:Bad number) in function 'f'\n> Details" → "Bad number" and "Details" */
function read(message: string): { kind: string; details: string } {
  const [, kind, before, after] = message.match(/error: \(-?\d+:(Bad flag \(.*?\)|.*?)\) ?([\s\S]*?) ?in function '[^\n]*'\n?([\s\S]*)/) ?? []
  if (kind === undefined) return { kind: '', details: message.trim() }
  return { kind, details: `${before}\n${after}`.replace(/^>\s*/gm, '').replace(/\s+/g, ' ').trim() }
}

interface Facts {
  cv: OpenCV
  get(name: string): unknown
  given: Given
  /** The image that a step works on, which is the first one. */
  image?: Mat
  /** The images that go together: those in a list, or else the first two. */
  images: Mat[]
}

function factsOf(cv: OpenCV, given: Given): Facts {
  const values = given.filter(([name]) => name !== 'mask').map(([, value]) => value)
  const list = values.find((value): value is Mat[] => Array.isArray(value) && value.some(isMat))
  const mats = values.filter(isMat)
  return { cv, given, get: (name) => given.find(([other]) => other === name)?.[1], image: mats[0], images: (list ?? mats.slice(0, 2)).filter(isMat) }
}

type Rule = [pattern: RegExp, say: (facts: Facts, found: RegExpMatchArray) => string | undefined]

const rules: Rule[] = [
  [/^Failed to allocate/, () => outOfMemory],
  [/empty\(\)|(points\d?|total|count|\bn) >=? 0/, ({ given }) => {
    const empty = given.find(([, value]) => (isMat(value) ? value.total() === 0 : Array.isArray(value) && value.length === 0))
    return empty && `${nameOf(empty[0], given)} is empty`
  }],

  // Kinds of images
  [/'VScn::contains\(scn\)' where 'scn' is (\d+)/, ({ cv, image, get }, [, channels]) => {
    // Some functions convert images of their own.
    if (image?.channels() !== +channels) return
    if (get('code') === undefined) return `this does not work for an image that ${looks(image.channels())}`
    const fromGray = [cv.COLOR_GRAY2BGR, cv.COLOR_GRAY2BGRA].includes(get('code'))
    if (image.channels() === 1 || fromGray) return `this conversion starts from a ${fromGray ? 'gray' : 'color'} image, but the image ${looks(image.channels())}`
    return `this conversion does not work for an image that ${looks(image.channels())}`
  }],
  [/'VDepth::contains\(depth\)' where 'depth' is (\d+)|func != 0|Unsupported (?:combination of \w+ format|format or combination|data type)/, ({ image, get }, [, own]) => {
    if (!image || image.depth() !== +(own ?? image.depth())) return
    const depth = get('ddepth')
    return `this does not work for an image with ${numbersIn(image.depth())}${typeof depth === 'number' && depth >= 0 ? `, when ddepth is ${constantFor(depth)}` : ''}`
  }],

  // Images that have to match
  [/^The operation is neither 'array op array' \(where arrays have the same size and (?:the same )?(type)?/, ({ images }, [, type]) =>
    difference(images, type ? ['size', 'channels', 'numbers'] : ['size', 'channels'])],
  [/have different types, the output array type must be/, ({ images: [one, other] }) =>
    other && `one image has ${numbersIn(one.depth())} and the other has ${numbersIn(other.depth())}. Say what the result should have with dtype, like cv.CV_32F`],
  [/^All the input and output images must have the same size/, ({ images }) => difference(images, ['size'])],
  [/_mask\.sameSize/, ({ image, get }) => {
    const mask = get('mask')
    if (!image || !isMat(mask)) return
    if (mask.rows !== image.rows || mask.cols !== image.cols) return `mask needs the same size as the image, which is ${sizeOf(image)}, but it is ${sizeOf(mask)}`
    return mismatch('mask', mask, [{ depth: 0, channels: 1 }])
  }],
  [/^The lower boundary is neither/, ({ image, get }) =>
    image && !isMat(get('lowerb')) ? `lowerb and upperb need ${image.channels()} numbers, one for each channel of the image` : undefined],

  // Sizes that have to be odd
  [/^ksize\.width > 0 && ksize\.width % 2 == 1/, (facts) =>
    [facts.get('ksize')].flat().includes(0) ? 'ksize can only be 0 if sigmaX is above 0' : wrongNumber(facts, 'ksize', 'an odd number above 0', isOdd)],
  [/\(ksize % 2 == 1\)/, (facts) => wrongNumber(facts, 'ksize', 'an odd number above 0', isOdd)],
  [/^blockSize % 2 == 1/, (facts) => wrongNumber(facts, 'blockSize', 'an odd number above 1', (n) => isOdd(n) && n > 1)],
  [/^The kernel size must be odd and not larger than 31/, (facts) => wrongNumber(facts, 'ksize', 'an odd number up to 31', (n) => isOdd(n) && n <= 31)],
  [/Aperture size should be odd between 3 and 7/, (facts) => wrongNumber(facts, 'apertureSize', '3, 5 or 7', (n) => [3, 5, 7].includes(n))],
  [/^ksize\.width > 0 && ksize\.height > 0/, (facts) => wrongNumber(facts, 'ksize', 'above 0', (n) => n > 0)],
  [/^inv_scale_x > 0/, ({ get }) => get('dsize') === undefined ? undefined : 'the new size has to be above 0. Give dsize like [320, 240], or [0, 0] with fx and fy like 0.5'],

  // Matrices, points and channels
  [/M0\.rows == (\d) && M0\.cols == (\d)/, ({ get }, [, rows, cols]) => {
    if (get('M') === undefined) return
    const [height, width] = shapeOf(get('M'))
    return height === +rows && width === +cols ? undefined : `M needs ${rows} rows and ${cols} columns, but it has ${height} rows and ${width} columns`
  }],
  [/^src\.checkVector\(2, CV_32F\) == (\d)/, ({ given }, [, count]) => {
    const wrong = given.find(([name, value]) => /^(src|dst)$/.test(name) && Array.isArray(value) && value.length !== +count)
    return `src and dst need exactly ${count} points each${wrong ? `, but ${wrong[0]} has ${(wrong[1] as unknown[]).length}` : ''}`
  }],
  [/^j < nimages/, ({ images, get }) => {
    const count = images.reduce((sum, image) => sum + image.channels(), 0)
    const wrong = [get('channels')].flat().find((channel) => (channel as number) >= count)
    return wrong === undefined ? undefined : `channels has ${wrong}, but the images only have channels 0 to ${count - 1}`
  }],
]

const isOdd = (n: number): boolean => n > 0 && n % 2 === 1

function wrongNumber({ get }: Facts, name: string, wanted: string, isRight: (n: number) => boolean): string | undefined {
  const value = get(name) as number | number[] | { width: number; height: number } | undefined
  if (value === undefined) return
  const numbers = typeof value === 'number' ? [value] : Array.isArray(value) ? value : [value.width, value.height]
  if (!numbers.every(isRight)) return `${name} has to be ${wanted}, but it is ${numbers.length === 1 ? numbers[0] : `[${numbers.join(', ')}]`}`
}

/** The check that failed, for errors that quote one or describe it. */
function conditionIn(kind: string, details: string): string {
  if (kind === 'Assertion failed') return details.startsWith('(cn == 1 && ') ? 'cn == 1' : details
  const [, first, second] = details.match(/(?:must have|images of type) (CV_\w+)(?: or (CV_\w+))?/) ?? []
  if (first) return [first, second].filter(Boolean).map((type) => `image.type() == ${type}`).join(' || ')
  return details.match(/'([^']+ == [^']+)'/)?.[1] ?? ''
}

/** Look for the part of a check that is about kinds and sizes of images, and isn't true for these. */
function whatFailed(condition: string, facts: Facts): string | undefined {
  const text = withoutBrackets(condition)
  const kinds = split(text, '||').map(kindIn)
  if (kinds.every((kind) => kind !== undefined)) {
    const { subject } = kinds[0]
    const found = subjectOf(subject, facts)
    return found && kinds.every((kind) => kind.subject === subject) ? mismatch(...found, kinds) : undefined
  }
  if (split(text, '||').length > 1) return
  const parts = split(text, '&&')
  if (parts.length > 1) return parts.map((part) => whatFailed(part, facts)).find((words) => words !== undefined)

  if (/^\w+\.sameSize\(\w+\)$/.test(text)) return difference(facts.images, ['size'])
  if (!/ == /.test(text) || text.split(' == ').some((side) => !/^[\w.[\]*+ ]+(\(\))?$/.test(side))) return
  const [left, right] = text.split(' == ')
  const both = (pattern: RegExp) => pattern.test(left) && pattern.test(right)
  if (both(/\.size(\(\))?$/)) return difference(facts.images, ['size'])
  if (both(/\.rows$/)) return difference(facts.images, ['height'])
  if (both(/\.cols$/)) return difference(facts.images, ['width'])
  if (both(/(^|\.)type(\(\))?$/)) return difference(facts.images, ['channels', 'numbers'])
  if (both(/(^|\.)channels\(\)$/)) return difference(facts.images, ['channels'])
  if (both(/(^|\.)depth(\(\))?$/)) return difference(facts.images, ['numbers'])
}

/** Split a check at one operator, but not inside brackets. */
function split(text: string, operator: string): string[] {
  const parts = ['']
  let depth = 0
  for (const piece of text.split(/(\|\||&&|[()])/)) {
    depth += piece === '(' ? 1 : piece === ')' ? -1 : 0
    if (piece === operator && depth === 0) parts.push('')
    else parts[parts.length - 1] += piece
  }
  return parts.map((part) => part.trim())
}

function withoutBrackets(text: string): string {
  const inside = text.trim().match(/^\((.*)\)$/)?.[1]
  // "(a) && (b)" starts and ends with a bracket as well, but those two aren't a pair.
  let depth = 0
  const isPair = inside !== undefined && [...inside].every((c) => (depth += c === '(' ? 1 : c === ')' ? -1 : 0) >= 0)
  return isPair ? withoutBrackets(inside) : text.trim()
}

const depths = ['CV_8U', 'CV_8S', 'CV_16U', 'CV_16S', 'CV_32S', 'CV_32F', 'CV_64F', 'CV_16F']

interface Kind { subject: string; depth?: number; channels?: number }

/** "src.type() == CV_8UC1" is about src, and wants 8-bit numbers in 1 channel. */
function kindIn(check: string): Kind | undefined {
  const [, subject = '', what, depth, channels, count] =
    withoutBrackets(check).match(/^(?:(\w+)(?:\.getMat\(\))?\.)?(type\(\)|depth\(\)|channels\(\)|type|src_type|depth|iDepth|cn) == (?:(CV_\d+[USF])(?:C(\d))?|(\d))$/) ?? []
  if (!what) return
  const isAbout = (name: string) => what.toLowerCase().includes(name)
  if (count) return isAbout('channels') || what === 'cn' ? { subject, channels: +count } : undefined
  if (!depths.includes(depth)) return
  if (isAbout('depth')) return { subject, depth: depths.indexOf(depth) }
  return isAbout('type') ? { subject, depth: depths.indexOf(depth), channels: +(channels ?? 1) } : undefined
}

/** Find what a check is about. OpenCV's code uses other names than its documentation, but there are only a few for the main image. */
function subjectOf(subject: string, { given, image }: Facts): [name: string, mat: Mat] | undefined {
  const name = subject.replace(/^_/, '')
  const [exact, value] = given.find(([other]) => other === name) ?? []
  if (exact && isMat(value)) return [nameOf(exact, given), value]
  if (/^(|src0?|img|image|in|I)$/.test(name) && image) return [nameOf(given.find(([, value]) => value === image)![0], given), image]
}

const nameOf = (name: string, given: Given): string => (name === given[0][0] && isMat(given[0][1]) ? 'the image' : name)

/** Tell why an image is none of these kinds, if that is so. */
function mismatch(name: string, mat: Mat, kinds: Omit<Kind, 'subject'>[]): string | undefined {
  const [depth, channels] = [mat.depth(), mat.channels()]
  const fits = (kind: Omit<Kind, 'subject'>) => (kind.depth ?? depth) === depth && (kind.channels ?? channels) === channels
  if (kinds.some(fits)) return
  const allowed = <T>(values: (T | undefined)[]) => [...new Set(values)].filter((value) => value !== undefined)
  const channelsFor = allowed(kinds.map((kind) => kind.channels)), depthsFor = allowed(kinds.map((kind) => kind.depth))
  const wanted: string[] = [], actual: string[] = [], advice: string[] = []

  if (depthsFor.length && !depthsFor.includes(depth)) {
    wanted.push(`made of ${depthsFor.map(numbersIn).join(' or ')}`)
    actual.push(`has ${numbersIn(depth)}`)
    if (depthsFor.includes(0)) advice.push('convertScaleAbs()')
    else if (depthsFor.includes(5)) advice.push('add(0, null, cv.CV_32F)')
  }
  if (channelsFor.length && !channelsFor.includes(channels)) {
    wanted.unshift(channelsFor.map((count) => looks(count).replace(/^is /, '').replace(/^has/, 'have')).join(' or '))
    actual.unshift(looks(channels))
    // OpenCV can only convert colors made of these numbers.
    const canConvert = advice.length > 0 || ['CV_8U', 'CV_16U', 'CV_32F'].includes(depths[depth])
    const conversion = channelsFor.includes(3) ? { 1: 'cvtColor(cv.COLOR_GRAY2BGR)', 4: 'cvtColor(cv.COLOR_BGRA2BGR)' }[channels]
      : channelsFor.includes(1) ? { 3: 'gray()', 4: 'gray()' }[channels] : undefined
    if (canConvert && conversion) advice.push(conversion)
  }
  if (!wanted.length) return
  const needs = wanted[0].startsWith('have') ? wanted.join(' and be ') : `be ${wanted.join(' and ')}`
  return `${name} has to ${needs}, but it ${actual.join(' and ')}${advice.length ? `. Use ${advice.join(' and ')} first` : ''}`
}

type Aspect = 'size' | 'width' | 'height' | 'channels' | 'numbers'

/** Tell in which of these ways the images are different, if they are. */
function difference([one, ...others]: Mat[], aspects: Aspect[]): string | undefined {
  for (const aspect of aspects) {
    const { words, of } = ways[aspect]
    const other = others.find((mat) => of(mat) !== of(one))
    if (other) return `the images need the same ${words}, but one ${of(one)} and the other ${of(other)}`
  }
}

const ways: Record<Aspect, { words: string; of(mat: Mat): string }> = {
  size: { words: 'size', of: (mat) => `is ${sizeOf(mat)}` },
  width: { words: 'width', of: (mat) => `is ${mat.cols}` },
  height: { words: 'height', of: (mat) => `is ${mat.rows}` },
  channels: { words: 'number of channels', of: (mat) => looks(mat.channels()) },
  numbers: { words: 'kind of numbers', of: (mat) => `has ${numbersIn(mat.depth())}` },
}

const sizeOf = ({ cols, rows, matSize }: Mat): string => (matSize.length > 2 ? matSize.join(' × ') : `${cols} × ${rows}`)

/** For results of models, which have more than two dimensions. */
export const howToPick = ({ matSize }: Mat): string => `Pick a part of it with at(), like at(${matSize.slice(2).fill(0).join(', ')})`

const shapeOf = (value: unknown): [rows: number, cols: number] =>
  isMat(value) ? [value.rows, value.cols] : [(value as unknown[]).length, [(value as unknown[])[0]].flat().length]

const looks = (channels: number): string =>
  ({ 1: 'is gray', 3: 'is in color', 4: 'is in color with transparency' })[channels] ?? `has ${channels} channels`

const constantFor = (depth: number): string => depths[depth] ?? `type ${depth}`

const numbersIn = (depth: number): string => kindOfNumbers(constantFor(depth))

/** What the name of a type means, like CV_32F. */
export function kindOfNumbers(name: string): string {
  const [, bits, kind] = name.match(/^CV_(\d+)([USF])$/) ?? []
  if (!bits) return `numbers of ${name}`
  const words = kind === 'F' ? 'floats' : bits === '32' ? 'whole numbers' : 'numbers'
  return `${kind === 'S' && bits !== '32' ? 'signed ' : ''}${bits}-bit ${words} (${name})`
}
