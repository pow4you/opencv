import { checkArgument, isMat, items, toOpenCV, type Disposables } from './convert.ts'
import { kindOfNumbers } from './errors.ts'
import { fileFor } from './files.ts'
import type { Mat, OpenCV } from './opencv.ts'

/** Whether a step is about neural networks, which only the larger OpenCV file has. */
export const needsModels = (fn: string): boolean => /^(readNet|blobFromImage|Net\.|FaceDetectorYN)/.test(fn)

interface Net {
  delete(): void
  setInput(blob: Mat, name: string, scale: number, mean: number[]): void
  forward(output: string): Mat
  forward2(results: unknown, outputs: unknown): void
  getUnconnectedOutLayersNames(): { delete(): void; size(): number; get(i: number): string }
}

const formats: Record<string, [name: string, extension: string]> = {
  readNetFromONNX: ['an ONNX', 'onnx'],
  readNetFromTFLite: ['a TensorFlow Lite', 'tflite'],
  readNetFromTensorflow: ['a TensorFlow', 'pb'],
  FaceDetectorYN: ['an ONNX', 'onnx'],
}

/** Do one of the steps that the table of signatures can't describe. Nothing if it is another step. */
export function runModelStep(cv: OpenCV, fn: string, args: unknown[]): unknown[] | undefined {
  if (fn.startsWith('readNet')) return [readNet(cv, fn, args)]
  if (fn === 'Net.getUnconnectedOutLayersNames') return [outputsOf(args[0] as Net)]
  if (fn !== 'Net.forward') return
  const [net, wanted, names, ...blobs] = args as [Net, string | string[] | undefined, string[], ...unknown[]]
  if (blobs.length === 0) throw new Error('this needs an input first. Give it one with setInput()')
  const used: Disposables = []
  try {
    blobs.forEach((blob, i) => {
      checkArgument(cv, { name: 'blob', type: 'Mat', way: 'in', optional: false }, blob)
      net.setInput(toOpenCV(cv, 'Mat', blob, used) as Mat, names[i], 1, [0, 0, 0, 0])
    })
    return [Array.isArray(wanted) ? forwardAll(cv, net, wanted) : net.forward(wanted ?? '')]
  } finally {
    for (const item of used) item.delete()
  }
}

function readNet(cv: OpenCV, fn: string, files: unknown[]): Net {
  const used: Disposables = []
  try {
    const paths = files.filter((file) => file !== undefined).map((file, i) => {
      const name = i === 0 ? 'model' : 'config'
      checkArgument(cv, { name, type: 'Model', way: 'in', optional: false }, file)
      return fileFor(cv, file as Uint8Array, i === 0 ? formats[fn][1] : 'pbtxt', used)
    })
    return cv[fn](...paths)
  } finally {
    for (const file of used) file.delete()
  }
}

function outputsOf(net: Net): string[] {
  const names = net.getUnconnectedOutLayersNames()
  const all = items(names) as string[]
  names.delete()
  return all
}

/** Several outputs from one run. The build ignores which ones it is asked for, and always gives all of them. */
function forwardAll(cv: OpenCV, net: Net, wanted: string[]): Mat[] {
  const outputs = outputsOf(net)
  const missing = wanted.find((name) => !outputs.includes(name))
  if (missing !== undefined) throw new Error(noOutput(missing, outputs))
  const results = new cv.MatVector(), names = new cv.StringVector()
  try {
    for (const name of outputs) names.push_back(name)
    net.forward2(results, names)
    return wanted.map((name) => results.get(outputs.indexOf(name)))
  } finally {
    results.delete()
    names.delete()
  }
}

const noOutput = (name: string, outputs: string[]): string => `there is no output called ${name}, only ${outputs.join(' and ')}`

/** What went wrong with a model, in plain words. Nothing if OpenCV's message is not a common one. */
export function explainModel(fn: string, message: string, args: unknown[]): string | undefined {
  if (fn in formats) {
    const step = message.match(/Can't create layer "[^"]*" of type "([^"]+)"/)?.[1]
    if (step) return `OpenCV can't run this model, because it doesn't know its step ${step}`
    if (/Failed to parse|has_graph\(\)|model is incorrect|netBinSize/.test(message)) return `this file is not ${formats[fn][0]} model, or it is damaged`
  }
  if (fn !== 'Net.forward') return
  const [net, wanted, , ...blobs] = args as [Net, string, string[], ...unknown[]]
  if (/bufidx >= 0|tensor '.*' is not found/.test(message)) return noOutput(wanted, outputsOf(net))
  const unknown = message.match(/input '(.*)' is not found/)?.[1]
  if (unknown !== undefined) return `this model has no input called ${unknown}`

  const [, input, given, channels, needed] = message.match(/input tensor #\d+ '(.*?)': (CV_\d+[USF])C(\d+) given, (CV_\w+?)C\d+ expected/) ?? []
  if (input !== undefined) {
    const isPicture = given === 'CV_8U' || channels !== '1'
    const problem = given === needed ? `can't have ${channels} channels` : `needs ${kindOfNumbers(needed)}, but it has ${kindOfNumbers(given)}`
    return `the input ${input} ${problem}${isPicture ? '. Turn a picture into an input with blobFromImage()' : ''}`
  }
  // These are where OpenCV works out the size of every step's result.
  if (/in function '[^\n]*(getMemoryShapes|getOutShape)/.test(message) && blobs.length === 1 && isMat(blobs[0])) {
    return `this model can't work with an input of ${blobs[0].matSize.join(' × ')} numbers. It was made for another size`
  }
}
