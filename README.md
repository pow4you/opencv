# opencv

A typed, promise-based image library for the browser that feels like OpenCV in Python, runs off the main thread, and uses the GPU when it helps.

```js
import * as cv from 'opencv'

cv.imread(file)
  .then(img => img.gray().blur(5).canny(50, 150).toImageData())
```

It wraps 182 functions and 32 classes of OpenCV 5. They run in a worker, and there is nothing to free. The slowest filters can use the GPU.

## Using it

Every function is available as `cv.name(image, …)`, with Python's names and argument order. Functions that start with an image also work as a method, in lowercase: `cv.Canny(img, 50, 150)` is `img.canny(50, 150)`.

```js
const img = await cv.imread(file) // a File, Blob or ImageData

// A function that makes an image returns it right away. Nothing runs yet.
const binary = img.gray().threshold(0, 255, cv.THRESH_OTSU)

// Other results are promises. Several results come as a list, in Python's order.
const [contours, hierarchy] = await binary.findContours(cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
const area = await cv.contourArea(contours[0])

// Read an image as pixels for a canvas, or as numbers.
const pixels = await img.drawContours(contours, -1, [0, 0, 255], 2).toImageData()
const rows = await binary.toArray()
const [height, width] = await img.shape()
```

Classes work the same way. Settings can be changed at any time, and count for what comes after.

```js
// Read a QR code.
const [text, corners] = await new cv.QRCodeDetector().detectAndDecode(img)

// Bring out detail in a dark photo.
const clear = cv.createCLAHE(2, [8, 8]).apply(img.gray())

// Find what two pictures have in common.
const orb = cv.ORB_create(500)
const [points1, descriptors1] = await orb.detectAndCompute(img, null)
const [points2, descriptors2] = await orb.detectAndCompute(other, null)
const matches = await new cv.BFMatcher(cv.NORM_HAMMING, true).match(descriptors1, descriptors2)

// Find ArUco markers. Groups of settings are plain objects.
const dictionary = cv.getPredefinedDictionary(cv.DICT_4X4_50)
const detector = new cv.ArucoDetector(dictionary, { cornerRefinementMethod: cv.CORNER_REFINE_SUBPIX })
const [markers, ids] = await detector.detectMarkers(img)
```

`BackgroundSubtractorMOG2` and `TrackerMIL` learn from every frame of a video, so each call runs right away and returns a promise. If OpenCV stops with an error, for example because of a wrong argument, they lose what they learned. The next call then says so, and you make a new one.

```js
const background = cv.createBackgroundSubtractorMOG2()
for await (const frame of frames) show(await background.apply(frame))
```

If a call is wrong, its promise fails with an error that says why. OpenCV's own words are in the error's `cause`.

```js
await img.findContours(cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
// Error: findContours: the image has to be gray, but it is in color. Use gray() first
```

Where it differs from Python:

- Images never change. Drawing returns a new image.
- `shape` is a promise, `await img.shape()`, because the image is in the worker.
- There are no keyword arguments. Optional arguments can only be left out from the end.
- In a chain, `threshold` gives just the image. `cv.threshold` gives `[value, image]`, like Python.
- Points in results are `{ x, y }`, and sizes are `{ width, height }`. As arguments, `[x, y]` and `[width, height]` work too, and one number is a square size.
- Functions from `cv.fisheye` start with `fisheye_`. Everything from `cv.aruco`, `cv.barcode` and `cv.segmentation` is directly on `cv`.
- Classes that Python makes without a `create` function need `new`, like `new cv.QRCodeDetector()`.

Not included yet: text in other fonts, neural networks, and whatever [the OpenCV build](https://www.npmjs.com/package/@opencvjs/web) doesn't have, such as `SIFT`.

## The download

A page only loads a small script. OpenCV itself is a separate file, `opencv.wasm`, which the worker gets when the first image needs it. It is 7.2 MB, and 2.4 MB with gzip or 1.9 MB with Brotli. Check that your server compresses `.wasm` files, because not all of them do.

The file is made from [an existing build](https://www.npmjs.com/package/@opencvjs/web) by leaving out code this library can't reach. That is about half of all the code, and most of it is for neural networks.

## On the GPU

These steps can run on the GPU, when the browser has WebGPU:

- `bilateralFilter`, `GaussianBlur`, `medianBlur` and `blur`
- `dilate`, `erode`, and opening and closing with `morphologyEx`
- `threshold` with a fixed level, and `adaptiveThreshold` with `ADAPTIVE_THRESH_MEAN_C`
- `gray`

You don't have to do anything for this. In a chain, the image goes to the GPU once and stays there until a step needs the normal version, or until you ask for the result. Each step is only sent there if that is clearly faster, counting the steps after it. Small images, unusual settings, and images that aren't made of bytes take the normal version, and so does everything if the GPU fails.

Milliseconds for color images, in Chrome 156 on an Apple GPU:

| Step | 1920 × 1080 | on the GPU | 4000 × 3000 | on the GPU |
| --- | ---: | ---: | ---: | ---: |
| `bilateralFilter(9, 75, 75)` | 130 | 7 | 749 | 41 |
| `gaussianBlur(15, 0)` | 80 | 9 | 456 | 41 |
| `gaussianBlur(51, 0)` | 300 | 17 | 1736 | 98 |
| `medianBlur(5)` | 104 | 19 | 595 | 102 |
| `dilate` with a 9 × 9 ellipse | 73 | 12 | 417 | 63 |
| A chain of 4, to a canvas | 136 | 26 | 780 | 141 |

The chain is `img.medianBlur(5).gray().gaussianBlur(15, 0).adaptiveThreshold(…)`.

The pixels are exactly the same as those of the normal version, except for `bilateralFilter`. That one can round a number one level differently, which happened to about 5 in a million. Call `cv.setUseOptimized(false)` if you need exactly the same pixels everywhere.

## Guiding rules

1. Feels like Python. Same names and argument order where JS allows. Results are returned, never passed in.
2. Never block the UI. All pixel work happens in the worker.
3. No `Mat` leaks out. Users see `Image`, and cleanup is predictable.
4. WASM is the truth. WebGPU is optional, must match within a tolerance, and falls back to WASM.
5. Earn every op. Add one when something real needs it, with types and a parity test. If something isn't part of the API or used by something exposed, don't wrap it.
6. Promises, not ceremony. Operations chain, and only asking for the result makes a round trip.
7. Light until used. Load lazily, and only what's needed.

## Milestones

- [x] `gray` through the worker
- [x] `Image` class with cleanup
- [x] Chaining and TS types
- [x] The ops the scanner needs, with parity tests
- [x] First WebGPU op, benchmarked

## Working on it

- `npm run dev` opens the demo page.
- `npm test` checks the types and compares every function and method with Python's answers.
- `/test/gpu.html` on the demo server compares the GPU with the normal version and times both. Open it after changing `src/gpu.ts` or `src/gpu-steps.ts`, because `npm test` has no GPU.
- `npm run generate` rewrites `src/generated` from the OpenCV build. What it can't work out by itself is in `scripts/corrections.mjs` and `scripts/classes.mjs`. Run it after using anything new from OpenCV in `src`, because `scripts/shrink.mjs` leaves out what isn't mentioned there.

The comparison calls are in `test/parity/cases.json`. After changing them, record Python's answers again:

```bash
uv run --with 'opencv-python-headless==5.0.*' python test/parity/make.py
```
