import assert from 'node:assert/strict'
import { test } from 'node:test'
import './browser.ts'
import * as cv from '../src/index.ts'
import type { Image } from '../src/index.ts'

const image = await cv.imread(new ImageData(new Uint8ClampedArray(80 * 60 * 4).map((_, i) => (i * 31) % 251), 80))
const gray = image.gray(), small = image.resize([40, 30]), floats = gray.sobel(cv.CV_32F, 1, 0), withAlpha = image.cvtColor(cv.COLOR_BGR2BGRA)
const corners = [[0, 0], [9, 0], [9, 9]]

const mistakes: [what: string, call: () => Image | Promise<unknown>, says: string][] = [
  ['gray twice', () => gray.cvtColor(cv.COLOR_BGR2GRAY),
    'cvtColor: this conversion starts from a color image, but the image is gray'],
  ['coloring a color image', () => image.cvtColor(cv.COLOR_GRAY2BGR),
    'cvtColor: this conversion starts from a gray image, but the image is in color'],
  ['a conversion that does not exist', () => image.cvtColor(9999),
    'cvtColor: Unknown/unsupported color conversion code'],

  ['color where only gray works', () => image.adaptiveThreshold(255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 11, 2),
    'adaptiveThreshold: the image has to be gray, but it is in color. Use gray() first'],
  ['color with an automatic threshold', () => image.threshold(0, 255, cv.THRESH_OTSU),
    'threshold: the image has to be gray, but it is in color. Use gray() first'],
  ['contours of a color image', () => image.findContours(cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE),
    'findContours: the image has to be gray, but it is in color. Use gray() first'],
  ['counting in a color image', () => image.countNonZero(),
    'countNonZero: the image has to be gray, but it is in color. Use gray() first'],
  ['the brightest spot of a color image', () => image.minMaxLoc(),
    'minMaxLoc: the image has to be gray, but it is in color. Use gray() first'],
  ['parts of a color image', () => image.connectedComponents(),
    'connectedComponents: the image has to be gray, but it is in color. Use gray() first'],
  ['a method of a class', () => cv.createCLAHE().apply(image),
    'CLAHE.apply: the image has to be gray, but it is in color. Use gray() first'],
  ['gray where only color works', () => gray.grabCut(null, [1, 1, 20, 20], null, null, 1),
    'grabCut: the image has to be in color, but it is gray. Use cvtColor(cv.COLOR_GRAY2BGR) first'],
  ['points without a second number', () => cv.drawDetectedCornersCharuco(image, floats),
    'drawDetectedCornersCharuco: charucoCorners has to have 2 channels, but it is gray'],
  ['transparency', () => withAlpha.bilateralFilter(9, 75, 75),
    'bilateralFilter: the image has to be gray or in color, but it is in color with transparency. Use cvtColor(cv.COLOR_BGRA2BGR) first'],
  ['another kind of number', () => floats.canny(50, 100),
    'Canny: the image has to be made of 8-bit numbers (CV_8U), but it has 32-bit floats (CV_32F). Use convertScaleAbs() first'],
  ['color and another kind of number', () => image.sobel(cv.CV_32F, 1, 0).equalizeHist(),
    'equalizeHist: the image has to be gray and made of 8-bit numbers (CV_8U), but it is in color and has 32-bit floats (CV_32F). Use convertScaleAbs() and gray() first'],
  ['frequencies of whole numbers', () => gray.dft(),
    'dft: the image has to be made of 32-bit floats (CV_32F) or 64-bit floats (CV_64F), but it has 8-bit numbers (CV_8U). Use add(0, null, cv.CV_32F) first'],
  ['frequencies of colors', () => image.sobel(cv.CV_32F, 1, 0).dft(),
    'dft: the image has to be gray or have 2 channels, but it is in color. Use gray() first'],
  ['colors that gray() can not convert', () => image.sobel(cv.CV_64F, 1, 0).countNonZero(),
    'countNonZero: the image has to be gray, but it is in color'],
  ['a kind of number that nothing is written for', () => gray.connectedComponents().then(([, labels]) => labels.resize([10, 10]).toArray()),
    'resize: this does not work for an image with 32-bit whole numbers (CV_32S)'],

  ['images of different sizes', () => cv.add(image, small),
    'add: the images need the same size, but one is 80 × 60 and the other is 40 × 30'],
  ['color with gray', () => cv.absdiff(image, gray),
    'absdiff: the images need the same number of channels, but one is in color and the other is gray'],
  ['bytes with floats', () => cv.add(gray, floats),
    'add: one image has 8-bit numbers (CV_8U) and the other has 32-bit floats (CV_32F). Say what the result should have with dtype, like cv.CV_32F'],
  ['comparing bytes with floats', () => cv.compare(gray, floats, cv.CMP_GT),
    'compare: the images need the same kind of numbers, but one has 8-bit numbers (CV_8U) and the other has 32-bit floats (CV_32F)'],
  ['the difference between images of different sizes', () => cv.norm(gray, small.gray()),
    'norm: the images need the same size, but one is 80 × 60 and the other is 40 × 30'],
  ['a template of another kind', () => image.matchTemplate(small.gray(), cv.TM_CCOEFF),
    'matchTemplate: the images need the same number of channels, but one is in color and the other is gray'],
  ['a row of images with different heights', () => cv.hconcat([image, small]),
    'hconcat: the images need the same height, but one is 60 and the other is 30'],
  ['a column of images of different kinds', () => cv.vconcat([image, image, gray]),
    'vconcat: the images need the same number of channels, but one is in color and the other is gray'],
  ['a mask in color', () => cv.bitwise_and(image, image, image),
    'bitwise_and: mask has to be gray, but it is in color. Use gray() first'],
  ['a mask of another size', () => cv.bitwise_and(image, image, small.gray()),
    'bitwise_and: mask needs the same size as the image, which is 80 × 60, but it is 40 × 30'],
  ['too few bounds', () => image.inRange([1, 2], [3, 4]),
    'inRange: lowerb and upperb need 3 numbers, one for each channel of the image'],

  ['an even blur', () => image.gaussianBlur(4, 0),
    'GaussianBlur: ksize has to be an odd number above 0, but it is 4'],
  ['an even blur in one direction', () => image.gaussianBlur([5, 4], 0),
    'GaussianBlur: ksize has to be an odd number above 0, but it is [5, 4]'],
  ['a blur of nothing', () => image.gaussianBlur(0, 0),
    'GaussianBlur: ksize can only be 0 if sigmaX is above 0'],
  ['an even median', () => image.medianBlur(4),
    'medianBlur: ksize has to be an odd number above 0, but it is 4'],
  ['an even neighborhood', () => gray.adaptiveThreshold(255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 10, 2),
    'adaptiveThreshold: blockSize has to be an odd number above 1, but it is 10'],
  ['an even slope', () => gray.sobel(cv.CV_8U, 1, 0, 4),
    'Sobel: ksize has to be an odd number up to 31, but it is 4'],
  ['an even edge', () => gray.canny(50, 100, 4),
    'Canny: apertureSize has to be 3, 5 or 7, but it is 4'],
  ['a mean of nothing', () => image.blur(0),
    'blur: ksize has to be above 0, but it is 0'],
  ['a size of nothing', () => image.resize([0, 0]),
    'resize: the new size has to be above 0. Give dsize like [320, 240], or [0, 0] with fx and fy like 0.5'],

  ['a matrix with a missing row', () => image.warpPerspective([[1, 0, 0], [0, 1, 0]], [10, 10]),
    'warpPerspective: M needs 3 rows and 3 columns, but it has 2 rows and 3 columns'],
  ['a matrix with an extra row', () => image.warpAffine([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [10, 10]),
    'warpAffine: M needs 2 rows and 3 columns, but it has 3 rows and 3 columns'],
  ['too few corners', () => cv.getPerspectiveTransform(corners, corners),
    'getPerspectiveTransform: src and dst need exactly 4 points each, but src has 3'],
  ['too many corners', () => cv.getAffineTransform(corners, [...corners, [0, 9]]),
    'getAffineTransform: src and dst need exactly 3 points each, but dst has 4'],
  ['too few matching points', () => cv.findHomography(corners, corners),
    'findHomography: The input arrays should have at least 4 corresponding point sets to calculate Homography'],
  ['no points', () => cv.contourArea([]), 'contourArea: contour is empty'],
  ['an empty image', () => gray.threshold(255, 255, 0).houghLinesP(1, 0.01, 10).resize([10, 10]), 'resize: the image is empty'],
  ['no images', () => cv.merge([]), 'merge: mv is empty'],
  ['a channel that is not there', () => cv.calcHist([image], [3], null, [256], [0, 256]),
    'calcHist: channels has 3, but the images only have channels 0 to 2'],

  ['a problem deep inside OpenCV', () => cv.ORB_create().detectAndCompute(gray.resize([1, 1]), null),
    'Feature2D.detectAndCompute: Assertion failed: inv_scale_x > 0'],

  ['something else', () => gray.sobel(cv.CV_8U, 0, 0),
    'Sobel: Assertion failed: dx >= 0 && dy >= 0 && dx+dy > 0'],
]

const finish = async (result: Image | Promise<unknown>) => ('toArray' in result ? result.toArray() : result)

for (const [what, call, says] of mistakes) {
  test(`${what} is explained`, async () => {
    await assert.rejects(async () => finish(call()), { message: says })
  })
}

test('the advice works', async () => {
  const color = image.sobel(cv.CV_32F, 1, 0)
  await color.convertScaleAbs().gray().equalizeHist().toArray()
  await floats.convertScaleAbs().canny(50, 100).toArray()
  await withAlpha.cvtColor(cv.COLOR_BGRA2BGR).bilateralFilter(9, 75, 75).toArray()
  await gray.cvtColor(cv.COLOR_GRAY2BGR).grabCut(null, [1, 1, 20, 20], null, null, 1, cv.GC_INIT_WITH_RECT)
  await cv.add(gray, floats, null, cv.CV_32F).toArray()
  await gray.add(0, null, cv.CV_32F).dft().toArray()
  await image.sobel(cv.CV_32F, 1, 0).gray().dft().toArray()
  await image.resize([0, 0], 0.5, 0.5).toArray()
  await image.gaussianBlur(0, 1).toArray()
})

test("OpenCV's own words are still there, for who needs them", async () => {
  await assert.rejects(image.medianBlur(4).toArray(), ({ cause }: Error) => /ksize % 2 == 1.*medianBlur/s.test(cause as string))
})
