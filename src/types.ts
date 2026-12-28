import type { Image } from './image.ts'

export interface Point { x: number; y: number }
export interface Point3 { x: number; y: number; z: number }
export interface Size { width: number; height: number }
export interface Rect { x: number; y: number; width: number; height: number }
export interface RotatedRect { center: Point; size: Size; angle: number }
export interface Circle { center: Point; radius: number }
export interface MinMaxLoc { minVal: number; maxVal: number; minLoc: Point; maxLoc: Point }
export interface KeyPoint { pt: Point; size: number; angle?: number; response?: number; octave?: number; class_id?: number }
export interface DMatch { queryIdx: number; trainIdx: number; distance: number; imgIdx?: number }
export type Moments = Record<
  'm00' | 'm10' | 'm01' | 'm20' | 'm11' | 'm02' | 'm30' | 'm21' | 'm12' | 'm03' |
  'mu20' | 'mu11' | 'mu02' | 'mu30' | 'mu21' | 'mu12' | 'mu03' |
  'nu20' | 'nu11' | 'nu02' | 'nu30' | 'nu21' | 'nu12' | 'nu03', number>

// What functions accept: Python's tuples as arrays, or the objects that OpenCV returns.
export type PointLike = Point | [x: number, y: number]
/** One number means a square. */
export type SizeLike = Size | [width: number, height: number] | number
export type RectLike = Rect | [x: number, y: number, width: number, height: number]
export type RotatedRectLike = RotatedRect | [center: PointLike, size: SizeLike, angle: number]
/** A color in blue, green, red order, or one gray level. */
export type ScalarLike = number | number[]
/** Stop after `maxCount` rounds, or once changes are below `epsilon`. */
export type TermCriteriaLike = [type: number, maxCount: number, epsilon: number]

export type TypedArray = Uint8Array | Uint8ClampedArray | Int8Array | Uint16Array | Int16Array | Int32Array | Float32Array | Float64Array

/** An image, or the plain numbers of a matrix or a list of points. `null` stands for Python's `None`. */
export type InputArray = Image | number | number[] | number[][] | number[][][] | Point[] | TypedArray | null

export interface Call { fn: string; args: unknown[] }

/**
 * One call to an OpenCV function. Images and objects among the arguments are Refs to the steps that make them.
 *
 * If the step makes an object, `calls` change its settings. An object that `learns` stays in the
 * worker, because it can't be made again from nothing.
 */
export interface Step extends Call { id: number; calls?: Call[]; learns?: boolean }

/** One of the results of a step. `index` picks from a result that is a list of images. */
export interface Ref { step: number; out: number; index?: number }

/** Pixels in a Blob, which the browser can hand to the worker without copying them. */
export interface RawPixels { pixels: Blob; width: number; height: number }

/** An array of any kind of numbers, outside of the worker. */
export interface SavedArray { pixels: Blob; rows: number; cols: number; type: number }

/** Stands for a result that stays in the worker: an image, or a list with this many of them. */
export interface Kept { images: number | null }

/** `steps` holds everything needed to make the result from nothing, each step after the ones it uses. */
export interface Request { id: number; want: Want; ref: Ref; steps: Step[]; optimized: boolean }
/** `saved` is like `values`, but with the images themselves. */
export type Want = 'image' | 'shape' | 'pixels' | 'numbers' | 'values' | 'saved'
/** Sent when the page no longer uses an object that learns. */
export interface Forget { forget: number }
export type Reply = { id: number; value: unknown } | { id: number; error: string; cause?: unknown }
