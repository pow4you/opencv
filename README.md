# opencv

A typed, promise-based image library for the browser that feels like OpenCV in Python, runs off the main thread, and uses the GPU when it helps.

```js
import * as cv from 'opencv'

cv.imread(file)
  .then(img => img.gray().blur(5).canny(50, 150).toImageData())
```

It wraps 183 functions and 33 classes of OpenCV 5. They run in a worker, and there is nothing to free. The slowest filters can use the GPU.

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

Models work too: ONNX files, TensorFlow Lite, and frozen TensorFlow graphs.

```js
const net = await cv.readNetFromONNX(file) // a File or Blob, like fetch(url).then((r) => r.blob())

// Every model wants its own size and range of numbers. Its documentation says which.
net.setInput(img.blobFromImage(1 / 255, [224, 224], [0, 0, 0], true))
const scores = await net.forward().toArray()

// Results can have more than 2 dimensions. at() picks a part, like mask[0, 2] in Python.
const mask = net.forward('mask').at(0, 2).resize([640, 480])

// Several outputs from one run.
const [boxes, labels] = await net.forward(['boxes', 'labels'])
```

`FaceDetectorYN_create` finds faces with [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), OpenCV's own model for them. The library doesn't come with any models, but the demo has this one.

```js
const small = img.resize([640, 480])
const [, faces] = await cv.FaceDetectorYN_create(model, '', [640, 480]).detect(small)
for (const [x, y, width, height] of await faces.toArray()) console.log(x, y, width, height)
```

Shrink large photos first, like here. 640 × 480 takes less than 0.1 seconds, but a photo of 4000 × 3000 needs more memory than OpenCV has.

[DocAligner](https://github.com/DocsaidLab/DocAligner) finds the corners of a document. With those, OpenCV can straighten the page:

```js
const page = [[0, 0], [600, 0], [600, 800], [0, 800]]
const flat = img.warpPerspective(cv.getPerspectiveTransform(corners, page), [600, 800])
```

[demo/document.ts](demo/document.ts) has all of it, and a way to find the corners without a model. `/demo/document.html` on the demo server compares them. On its pictures, most of which are generated, OpenCV alone takes less than 0.05 seconds instead of 0.24 and is a few pixels more exact, but only if the page stands out from what's behind it. The model also finds a pale page on a pale table or a card in a hand, and it knows when there is no document. Together they are the best of both: the model finds the page, and OpenCV looks for its exact edges close to that. On 60 other generated pictures of about 1280 × 960, the farthest corner was typically 1.3 pixels off instead of 4.9, for a few more milliseconds. On an iPhone, all of it takes about 0.65 seconds for a photo of 12 megapixels. A thick dark frame around the page still fools the model, which then takes the inside of the frame.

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
- Functions from `cv.fisheye` start with `fisheye_`. Everything from `cv.aruco`, `cv.barcode`, `cv.dnn` and `cv.segmentation` is directly on `cv`.
- `setInput` takes no scale or mean, because OpenCV 5 only accepts those in `blobFromImage`.
- Classes that Python makes without a `create` function need `new`, like `new cv.QRCodeDetector()`.

Not included yet: text in other fonts, `readNet`, which only picks one of the functions above, and whatever [the OpenCV build](https://www.npmjs.com/package/@opencvjs/web) doesn't have, such as `SIFT` and `NMSBoxes`.

## The download

A page only loads a small script. OpenCV itself is a separate file, `opencv.wasm`, which the worker gets when the first image needs it. It is 7.2 MB, and 2.4 MB with gzip or 1.9 MB with Brotli. Check that your server compresses `.wasm` files, because not all of them do.

The file is made from [an existing build](https://www.npmjs.com/package/@opencvjs/web) by leaving out code this library can't reach. That is about half of all the code, and most of it is for neural networks.

Pages that use a model get `opencv-models.wasm` as well, which has everything. It is 12.0 MB, and 3.5 MB with gzip or 2.6 MB with Brotli. The worker only asks for it when the first model is opened.

Models run in the worker, but not on the GPU. One as large as MobileNet (17 MB) takes about 0.1 seconds for a picture on an Apple computer, where Python needs 0.01. Files up to about 200 MB fit in OpenCV's memory.

Serve your page over `https`. iPhones open pages from `http` in a safer mode that never compiles WebAssembly, and OpenCV is then about 20 times slower. That also happens when you open your own computer's address on a phone. [Your own https page on your phone](docs/https-on-a-phone.md) explains why, and how to get `https` there.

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
- `npm run phone` offers a page for phones on the same network, which finds a document in a photo again and again, and prints the address to open. It shows the times, and at which step the browser closed the page if it took too much memory. Photos stay on the phone. The phone warns about the certificate, because the script makes it itself. Nothing else of this project can be reached, and it stops with Ctrl+C.
- `npm run generate` rewrites `src/generated` from the OpenCV build. What it can't work out by itself is in `scripts/corrections.mjs` and `scripts/classes.mjs`. Run it after using anything new from OpenCV in `src`, because `scripts/shrink.mjs` leaves out what isn't mentioned there.

The comparison calls are in `test/parity/cases.json`, and the small models they use are made by `test/parity/models.py`. After changing them, record Python's answers again:

```bash
uv run --with 'opencv-python-headless==5.0.*' python test/parity/models.py
uv run --with 'opencv-python-headless==5.0.*' python test/parity/make.py
```
