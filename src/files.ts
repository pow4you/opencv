import type { Disposables } from './convert.ts'
import type { OpenCV } from './opencv.ts'

/**
 * Put a file where OpenCV can open it. It could take the bytes as well, but the build copies those
 * one by one, which takes almost a second for a small model.
 */
export function fileFor(cv: OpenCV, bytes: Uint8Array, extension: string, used: Disposables): string {
  if (bytes.length === 0) throw new Error('this file is empty')
  const path = `/file${used.length}.${extension}`
  cv.FS.writeFile(path, bytes)
  used.push({ delete: () => cv.FS.unlink(path) })
  return path
}
