# opencv

A typed, promise-based image library for the browser that feels like OpenCV in Python, runs off the main thread, and uses the GPU when it helps.

```js
import * as cv from 'opencv'

cv.imread(file)
  .then(img => img.gray().blur(5).canny(50, 150).toImageData())
```

It wraps 179 functions of OpenCV 5. They run in a worker, and there is nothing to free. The GPU part isn't built yet.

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
```

Where it differs from Python:

- Images never change. Drawing returns a new image.
- There are no keyword arguments. Optional arguments can only be left out from the end.
- In a chain, `threshold` gives just the image. `cv.threshold` gives `[value, image]`, like Python.
- Points in results are `{ x, y }`, and sizes are `{ width, height }`. As arguments, `[x, y]` and `[width, height]` work too, and one number is a square size.
- Functions from `cv.fisheye` start with `fisheye_`, and those from `cv.aruco` are directly on `cv`.

Not included yet: classes such as `ORB`, `CLAHE` and `QRCodeDetector`, and functions that [the OpenCV build](https://www.npmjs.com/package/@opencvjs/web) doesn't have.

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
- [ ] First WebGPU op, benchmarked

## Working on it

- `npm run dev` opens the demo page.
- `npm test` checks the types and compares every function with Python's answers.
- `npm run generate` rewrites `src/generated` from the OpenCV build. What it can't work out by itself is in `scripts/corrections.mjs`.

The comparison calls are in `test/parity/cases.json`. After changing them, record Python's answers again:

```bash
uv run --with 'opencv-python-headless==5.0.*' python test/parity/make.py
```
