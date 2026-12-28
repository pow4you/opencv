import * as cv from '../src/index.ts'

export const steps: Record<string, (img: cv.Image) => cv.Image | Promise<cv.Image>> = {
  Original: (img) => img,
  Gray: (img) => img.gray(),
  Blur: (img) => img.blur(15),
  Edges: (img) => img.gray().blur(5).canny(50, 150),
  Contours: async (img) => {
    const [contours] = await img.gray().blur(5).threshold(0, 255, cv.THRESH_OTSU).findContours(cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    return img.drawContours(contours, -1, [60, 60, 255], 4)
  },
  Scan: (img) => img.gray().medianBlur(5).gaussianBlur(5, 0).adaptiveThreshold(255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 31, 10),
  Contrast: (img) => cv.createCLAHE(3, [8, 8]).apply(img.gray()),
  Points: async (img) => {
    const points = await cv.ORB_create(500).detect(img)
    return img.drawKeypoints(points, null, [60, 60, 255], cv.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)
  },
}
