import * as cv from '../src/index.ts'

export type Corner = [x: number, y: number]

/** Top left, top right, bottom right, bottom left. A corner that wasn't found is null. */
export type Corners = (Corner | null)[]

/** Finds the edges, and takes the largest shape with four corners. */
export async function findWithOpenCV(img: cv.Image): Promise<Corners> {
  const edges = img.gray().bilateralFilter(9, 75, 75).gaussianBlur(5, 0)
    .threshold(0, 255, cv.THRESH_OTSU).canny(50, 150)
    .morphologyEx(cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_RECT, 5))
  const [contours] = await edges.findContours(cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)

  const shapes = await Promise.all(contours.map(async (contour) => {
    const hull = cv.convexHull(contour)
    const shape = hull.approxPolyDP(0.02 * await hull.arcLength(true), true)
    return { corners: await shape.toArray<Corner[]>(), area: await shape.contourArea() }
  }))
  const [largest] = shapes.filter(({ corners }) => corners.length === 4).sort((a, b) => b.area - a.area)
  if (!largest) return [null, null, null, null]

  // The top left has the smallest x + y, the top right has the largest x - y.
  const bySum = largest.corners.toSorted((a, b) => a[0] + a[1] - b[0] - b[1])
  const byDifference = largest.corners.toSorted((a, b) => a[0] - a[1] - b[0] + b[1])
  return [bySum[0], byDifference[3], bySum[3], byDifference[0]]
}

let model: Promise<cv.Net> | undefined
const openModel = async () => cv.readNetFromONNX(
  await (await fetch(new URL('./models/docaligner/lcnet100_h_e_bifpn_256_fp16.onnx', import.meta.url))).blob())

/** Asks DocAligner, which was trained on documents. It answers with four small pictures, each with a bright spot where a corner is. */
export async function findWithModel(img: cv.Image): Promise<Corners> {
  const net = await (model ??= openModel())
  const [height, width] = await img.shape()
  const spots = net.setInput(img.resize([256, 256]).blobFromImage(1 / 255)).forward()

  return Promise.all([0, 1, 2, 3].map(async (corner) => {
    const spot = spots.at(0, corner).resize([width, height])
      .threshold(0.3, 1, cv.THRESH_TOZERO).convertScaleAbs(255).threshold(0, 255, cv.THRESH_OTSU)
    const [contours] = await spot.findContours(cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    const moments = await Promise.all(contours.map((contour) => cv.moments(contour)))
    const [largest] = moments.filter(({ m00 }) => m00 > 0).sort((a, b) => b.m00 - a.m00)
    return largest ? [largest.m10 / largest.m00, largest.m01 / largest.m00] : null
  }))
}

/** Lets the model find the page, and OpenCV its exact edges. */
export async function findWithBoth(img: cv.Image): Promise<Corners> {
  const corners = await findWithModel(img)
  return corners.every((corner) => corner !== null) ? sharpen(img, corners) : corners
}

/** Looks for the real edge close to each side of the page, and gives the corners where those edges meet. */
export async function sharpen(img: cv.Image, corners: Corner[]): Promise<Corner[]> {
  const [height, width] = await img.shape()
  const reach = Math.hypot(width, height) / 100 // Any further, and lines of text get in the way.
  const columns = 128, rows = 32
  const gray = img.gray()

  const edges = await Promise.all(corners.map(async (from, i): Promise<Line> => {
    const to = corners[(i + 1) % 4]
    const [x, y] = [to[0] - from[0], to[1] - from[1]]
    /** A point near this side: how far along it, from 0 to 1, and how many pixels outside of the page. */
    const near = (along: number, out: number): Corner => [from[0] + x * along + y * out / distance(from, to), from[1] + y * along - x * out / distance(from, to)]

    // Cut out a strip along the side, without its ends, because corners can be round. Then see where it gets lighter or darker.
    const strip = cutOut(gray, [near(0.1, reach), near(0.9, reach), near(0.9, -reach), near(0.1, -reach)], columns, rows)
    const changes = await strip.gaussianBlur([5, 3], 0).sobel(cv.CV_32F, 0, 1).toArray()

    // Try every line from the left end to the right end, and take the one with the most change along it.
    // A line at the edge of the strip counts half, because it is more likely to be something else.
    const middle = rows / 2
    let most = 0, best = [middle, middle]
    for (let left = 0; left < rows; left++) {
      for (let right = 0; right < rows; right++) {
        let change = 0
        for (let column = 0; column < columns; column++) change += changes[Math.round(left + (right - left) * column / (columns - 1))][column]
        const score = Math.abs(change) * (1 - ((left - middle) ** 2 + (right - middle) ** 2) / rows ** 2)
        if (score > most) [most, best] = [score, [left, right]]
      }
    }
    const out = (row: number) => reach - 2 * reach * row / rows
    return [near(0.1, out(best[0])), near(0.9, out(best[1]))]
  }))
  return corners.map((_, i) => crossing(edges[(i + 3) % 4], edges[i]))
}

/** Straightens the page between the corners, no matter who found them. */
export function flatten(img: cv.Image, corners: Corner[]): cv.Image {
  const [topLeft, topRight, bottomRight, bottomLeft] = corners
  const width = Math.max(distance(topLeft, topRight), distance(bottomLeft, bottomRight))
  const height = Math.max(distance(topLeft, bottomLeft), distance(topRight, bottomRight))
  return cutOut(img, corners, Math.round(width), Math.round(height))
}

function cutOut(img: cv.Image, corners: Corner[], width: number, height: number): cv.Image {
  const matrix = cv.getPerspectiveTransform(corners, [[0, 0], [width, 0], [width, height], [0, height]])
  return img.warpPerspective(matrix, [width, height], cv.INTER_LINEAR, cv.BORDER_REPLICATE)
}

type Line = [Corner, Corner]
const distance = (a: Corner, b: Corner) => Math.hypot(a[0] - b[0], a[1] - b[1])

/** Where two lines meet. */
function crossing([a, b]: Line, [c, d]: Line): Corner {
  const [abx, aby, cdx, cdy] = [b[0] - a[0], b[1] - a[1], d[0] - c[0], d[1] - c[1]]
  const share = ((c[0] - a[0]) * cdy - (c[1] - a[1]) * cdx) / (abx * cdy - aby * cdx)
  return [a[0] + abx * share, a[1] + aby * share]
}
