// Can a phone do this? Times the document demo on a photo, and then repeats it to see if the memory holds.
import { findWithBoth, findWithModel, findWithOpenCV, flatten, type Corner } from '../demo/document.ts'
import * as cv from '../src/index.ts'

const rounds = 15, longest = 60_000
const find = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const status = find('status')

/** What has been measured so far. It is saved before every step, because a page that takes too much memory is closed without a word. */
interface Report { browser: string; photo?: string; steps: [name: string, result: string][]; now?: string }
const saved = (): Report | null => JSON.parse(localStorage.getItem('report') ?? 'null')
let report: Report

function save(): void {
  localStorage.setItem('report', JSON.stringify(report))
  fetch('/report', { method: 'POST', body: JSON.stringify(report), keepalive: true }).catch(() => {})
  find('log').replaceChildren(...report.steps.map(([name, result]) => Object.assign(document.createElement('li'), { textContent: `${name}: ${result}` })))
}

async function measure<T>(name: string, run: () => Promise<T>, tell: (value: T) => string = () => ''): Promise<T> {
  report.now = name
  status.textContent = `${name}…`
  save()
  const started = performance.now()
  try {
    const value = await run()
    report.steps.push([name, [`${Math.round(performance.now() - started)} ms`, tell(value)].filter(Boolean).join(', ')])
    return value
  } catch (error) {
    report.steps.push([name, `failed after ${Math.round(performance.now() - started)} ms: ${(error as Error).message}`])
    throw error
  } finally {
    report.now = undefined
    save()
  }
}

const count = (corners: (Corner | null)[]) => `${corners.filter((corner) => corner !== null).length} of 4 corners`

function show(id: string, pixels: ImageData): void {
  const canvas = find<HTMLCanvasElement>(id)
  canvas.width = pixels.width
  canvas.height = pixels.height
  canvas.getContext('2d')!.putImageData(pixels, 0, 0)
  canvas.hidden = false
}

let running = false

async function test(photo: Blob): Promise<void> {
  if (running) return
  running = find<HTMLButtonElement>('sample').disabled = find<HTMLInputElement>('photo').disabled = true
  report = { browser: navigator.userAgent, steps: [] }
  try {
    const tiny = await measure('Getting OpenCV', async () => {
      const img = await cv.imread(new ImageData(8, 8))
      await img.gray().shape()
      return img
    })
    await measure('Getting the model', () => findWithModel(tiny))
    const img = await cv.imread(photo)
    const [height, width] = await measure('Opening the photo', () => img.shape(), ([h, w]) => `${w} × ${h}`)

    await measure('OpenCV only', () => findWithOpenCV(img), count)
    await measure('The model', () => findWithModel(img), count)
    // Asking for the same thing again would only give the remembered answer, so this one gets its own copy.
    const corners = await measure('Together', async () => findWithBoth(await cv.imread(photo)), count)
    const red = [60, 60, 255], size = Math.ceil(Math.max(width, height) / 100)
    const seen = corners.filter((corner) => corner !== null)
    show('found', await measure('Drawing', () => seen.reduce((out, [x, y]) => out.circle([Math.round(x), Math.round(y)], size, red, -1), img).toImageData()))
    if (corners.every((corner) => corner !== null)) {
      show('flat', await measure('Straightening', () => flatten(img, corners).toImageData()))
      find('flat-title').hidden = false
    }

    const times: number[] = []
    let longestFreeze = 0
    await measure('Again and again', async () => {
      let last = performance.now()
      const timer = setInterval(() => { longestFreeze = Math.max(longestFreeze, performance.now() - last); last = performance.now() }, 10)
      const begin = performance.now()
      for (let i = 0; i < rounds && performance.now() - begin < longest; i++) {
        status.textContent = `${report.now = `Round ${i + 1} of ${rounds}`}…`
        save()
        const started = performance.now()
        await findWithBoth(await cv.imread(photo))
        times.push(Math.round(performance.now() - started))
      }
      clearInterval(timer)
    }, () => `${times.length} times, each ${Math.min(...times)} to ${Math.max(...times)} ms, the page froze for ${Math.round(longestFreeze)} ms at most`)
    status.textContent = 'Done! Thank you.'
  } catch (error) {
    status.textContent = `This didn’t work: ${(error as Error).message}`
  } finally {
    running = find<HTMLButtonElement>('sample').disabled = find<HTMLInputElement>('photo').disabled = false
  }
}

// This only runs when somebody leaves the page, and not when the browser closes it to get its memory back.
addEventListener('pagehide', () => {
  if (!report?.now) return
  report.steps.push([report.now, 'somebody left the page here'])
  report.now = undefined
  save()
})

const last = saved()
if (last?.now) {
  report = last
  report.steps.push([last.now, 'the browser closed the page here'])
  report.now = undefined
  save()
  status.textContent = 'Last time, the browser closed the page during a step. The list shows which one.'
}
find<HTMLInputElement>('photo').onchange = ({ target }) => {
  const [photo] = (target as HTMLInputElement).files!
  if (photo) test(photo)
}
const useSample = async () => test(await (await fetch(new URL('../demo/pictures/desk.jpg', import.meta.url))).blob())
find('sample').onclick = useSample
if (location.hash === '#sample') useSample()
