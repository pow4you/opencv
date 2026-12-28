// The document demo: finding a page with OpenCV alone and with a model, and straightening it.
import './browser.ts'
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { findWithBoth, findWithModel, findWithOpenCV, flatten, sharpen, type Corner } from '../demo/document.ts'
import * as cv from '../src/index.ts'

const page: Corner[] = [[210, 90], [470, 120], [500, 430], [170, 400]]
const table = await cv.imread(new ImageData(new Uint8ClampedArray(640 * 480 * 4).map((_, i) => [120, 80, 50, 255][i % 4]), 640))
// The model learned from photos, so a drawn page needs some text before it recognizes it.
const photo = Array.from({ length: 11 }, (_, i) => 150 + i * 22).reduce(
  (img, y) => img.putText('invoice total amount', [215, y], cv.FONT_HERSHEY_SIMPLEX, 0.6, [50, 50, 50], 1, cv.LINE_AA),
  table.fillConvexPoly(page, [240, 245, 245]),
)
const nothing = [null, null, null, null]

for (const [name, find] of Object.entries({ findWithOpenCV, findWithModel, findWithBoth })) {
  test(`${name} gives the corners from top left, clockwise`, async () => {
    const corners = await find(photo)
    page.forEach(([x, y], i) => {
      const corner = corners[i]
      assert.ok(corner, `corner ${i} is missing`)
      const off = Math.hypot(corner[0] - x, corner[1] - y)
      assert.ok(off < 8, `corner ${i} is ${off} pixels off`)
    })
  })

  test(`${name} finds nothing on an empty table`, async () => {
    assert.deepEqual(await find(table), nothing)
  })
}

test('flatten makes the page upright, and as large as its longest sides', async () => {
  const marked = photo.circle([225, 110], 8, [0, 0, 255], -1)
  const flat = flatten(marked, page)
  const [height, width] = await flat.shape()
  assert.deepEqual([height, width], [Math.round(Math.hypot(40, 310)), Math.round(Math.hypot(330, 30))])
  // Each row is a flat list: blue, green, red, blue, green, red, …
  const rows = await flat.toArray()
  const isRed = (row: number[], x: number) => row[x * 3] < 50 && row[x * 3 + 2] > 200
  const red = rows.flatMap((row, y) => Array.from({ length: width }, (_, x) => [x, y]).filter(([x]) => isRed(row, x)))
  assert.ok(red.length > 100, 'the mark in the top left corner is gone')
  assert.ok(red.every(([x, y]) => x < 40 && y < 40), 'the mark is somewhere else')
  assert.ok(rows[height - 3].at(-9)! > 200, 'the page does not fill the picture')
})

const farthest = (corners: Corner[], from: Corner[]) => Math.max(...corners.map(([x, y], i) => Math.hypot(x - from[i][0], y - from[i][1])))

test('sharpen moves corners to where the edges of the page meet', async () => {
  const rough = page.map(([x, y], i): Corner => [x + [4, -3, 3, -4][i], y + [-3, -4, 4, 3][i]])
  const off = farthest(await sharpen(photo, rough), page)
  // The outline is painted as well, so the page is half a pixel larger on every side.
  assert.ok(off < 1.5, `the farthest corner is ${off} pixels off`)
})

test('sharpen leaves a side alone if there is no edge', async () => {
  const off = farthest(await sharpen(table, page), page)
  assert.ok(off < 0.01, `a corner moved by ${off} pixels`)
})

test('sharpen does not take the edge of the picture for an edge of the page', async () => {
  const close: Corner[] = [[5, 90], [470, 120], [500, 430], [5, 400]]
  const pale = table.rectangle([0, 0], [640, 480], [210, 215, 215], -1)
  const off = farthest(await sharpen(pale.fillConvexPoly(close, [240, 245, 245]), close), close)
  assert.ok(off < 1.5, `the farthest corner is ${off} pixels off`)
})

test('sharpen prefers the edge closest to where the corners were', async () => {
  // A page with a thin rim. Its inside is a slightly stronger edge than the page itself.
  const square: Corner[] = [[200, 100], [440, 100], [440, 400], [200, 400]]
  const framed = table.rectangle([0, 0], [640, 480], [150, 150, 150], -1).rectangle([200, 100], [440, 400], [245, 245, 245], -1).rectangle([205, 105], [435, 395], [140, 140, 140], -1)
  const off = farthest(await sharpen(framed, square), square)
  assert.ok(off < 1.5, `the farthest corner is ${off} pixels off`)
})
