import * as cv from '../src/index.ts'
import { steps } from './steps.ts'
import source from './steps.ts?raw'

const find = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const canvas = find<HTMLCanvasElement>('result')
const status = find('status')

let picture: Promise<cv.Image>
let step = 'Edges'
let runs = 0

async function run(): Promise<void> {
  for (const button of buttons) button.setAttribute('aria-pressed', String(button.textContent === step))
  find('code').textContent = codeOf(step)
  status.textContent = 'Working…'
  const thisRun = ++runs
  const started = performance.now()
  try {
    const result = await (await steps[step](await picture)).toImageData()
    if (thisRun !== runs) return
    canvas.width = result.width
    canvas.height = result.height
    canvas.getContext('2d')!.putImageData(result, 0, 0)
    status.textContent = `${result.width} × ${result.height}, ${Math.round(performance.now() - started)} ms`
  } catch (error) {
    if (thisRun === runs) status.textContent = (error as Error).message
  }
}

function open(source: Blob | ImageData): void {
  picture = cv.imread(source)
  run()
}

/** The step as it is written in steps.ts, since the browser only has the compiled version. */
function codeOf(name: string): string {
  const [, code] = source.match(new RegExp(`^  ${name}: ([\\s\\S]*?),\\n(?=  \\w|})`, 'm'))!
  return code.replace(/^  /gm, '')
}

/** A receipt on a table, so there is something to try without a file. */
function sample(): ImageData {
  const context = new OffscreenCanvas(900, 700).getContext('2d')!
  context.fillStyle = '#6b4a34'
  context.fillRect(0, 0, 900, 700)
  context.translate(450, 350)
  context.rotate(-0.15)
  context.fillStyle = '#f7f4ec'
  context.fillRect(-170, -280, 340, 560)
  context.fillStyle = '#222'
  context.font = '26px monospace'
  const lines = ['CORNER SHOP', '', 'Bread      2.40', 'Milk       1.15', 'Apples     3.20', 'Coffee     5.60', '', 'TOTAL     12.35']
  lines.forEach((line, i) => context.fillText(line, -125, -215 + i * 58))
  return context.getImageData(0, 0, 900, 700)
}

const buttons = Object.keys(steps).map((name) => {
  const button = document.createElement('button')
  button.textContent = name
  button.onclick = () => { step = name; run() }
  return button
})
find('steps').append(...buttons)
find<HTMLInputElement>('file').onchange = ({ target }) => {
  const [file] = (target as HTMLInputElement).files!
  if (file) open(file)
}
open(sample())
