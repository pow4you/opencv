import * as cv from '../src/index.ts'

/** OpenCV's own model for faces: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet */
const faceModel = async () => (await fetch(new URL('./models/face_detection_yunet_2023mar.onnx', import.meta.url))).blob()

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
  Faces: async (img) => {
    // Look at a smaller picture, because a whole photo would take seconds, or more memory than there is.
    const [height, width] = await img.shape()
    const scale = Math.min(1, 640 / Math.max(width, height))
    const size = { width: Math.round(width * scale), height: Math.round(height * scale) }
    const [, faces] = await cv.FaceDetectorYN_create(await faceModel(), '', size, 0.7).detect(img.resize(size))
    for (const face of await faces.toArray()) {
      const [x, y, w, h] = face.map((n) => Math.round(n / scale))
      img = img.rectangle([x, y, w, h], [60, 60, 255], Math.ceil(2 / scale))
    }
    return img
  },
}
