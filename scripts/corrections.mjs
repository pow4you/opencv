// What generate.mjs can't work out by itself. Everything here is checked against the OpenCV build.
//
// Signatures list the arguments in C++ order: ">" is an output, "<>" is changed in place,
// "?" is optional, and "->" is what the function itself returns.

/** Not part of OpenCV's public API: helpers of the JavaScript build. */
export const internal = [
  'CV_MAT_DEPTH', 'exceptionFromPtr', 'morphologyDefaultBorderValue',
  'rotatedRectPoints', 'rotatedRectBoundingRect', 'rotatedRectBoundingRect2f',
  'findContoursLinkRuns1', // findContoursLinkRuns without its second result
]

/** Public, but this build can't return the clipped points, which are the reason to call it. */
export const broken = ['clipLine']

/** Public, but these need a font or a neural network from a file, which can't be loaded yet. */
export const needsFiles = [
  'putText1', 'blobFromImage',
  'readNet', 'readNet1', 'readNetFromONNX', 'readNetFromONNX1', 'readNetFromTFLite',
  'readNetFromTFLite1', 'readNetFromTensorflow', 'readNetFromTensorflow1',
]

/** The build numbers C++ overloads. Python has one name for them, and tries them in this order. */
export const overloads = {
  Canny: ['Canny', 'Canny1'],
  applyColorMap: ['applyColorMap', 'applyColorMap1'],
  divide: ['divide1', 'divide'],
  drawMatches: ['drawMatches1', 'drawMatches'],
  ellipse: ['ellipse', 'ellipse1'],
  estimateAffine2D: ['estimateAffine2D', 'estimateAffine2D1'],
  findHomography: ['findHomography', 'findHomography1'],
  findTransformECC: ['findTransformECC', 'findTransformECC1'],
  norm: ['norm', 'norm1'],
  rectangle: ['rectangle', 'rectangle1'],
  solvePnPRansac: ['solvePnPRansac', 'solvePnPRansac1'],
}

/** Signatures that are missing from the type files, or wrong in them. */
export const signatures = {
  Canny1: 'dx:Mat dy:Mat >edges:Mat threshold1:double threshold2:double L2gradient?:bool',
  HoughLines: 'image:Mat >lines:Mat rho:double theta:double threshold:int srn?:double stn?:double min_theta?:double max_theta?:double use_edgeval?:bool',
  applyColorMap1: 'src:Mat >dst:Mat userColor:Mat',
  approxPolyN: 'curve:Mat >approxCurve:Mat nsides:int epsilon_percentage?:double ensure_convex?:bool',
  calibrateCameraExtended: 'objectPoints:MatVector imagePoints:MatVector imageSize:Size <>cameraMatrix:Mat <>distCoeffs:Mat >rvecs:MatVector >tvecs:MatVector >stdDeviationsIntrinsics:Mat >stdDeviationsExtrinsics:Mat >perViewErrors:Mat flags?:int criteria?:TermCriteria -> double',
  createHanningWindow: '>dst:Mat winSize:Size type:int',
  distanceTransformWithLabels: 'src:Mat >dst:Mat >labels:Mat distanceType:int maskSize:int labelType?:int',
  divSpectrums: 'a:Mat b:Mat >c:Mat flags:int conjB?:bool',
  divide1: 'scale:double src2:Mat >dst:Mat dtype?:int',
  drawDetectedCornersCharuco: '<>image:Mat charucoCorners:Mat charucoIds?:Mat cornerColor?:Scalar',
  drawDetectedDiamonds: '<>image:Mat diamondCorners:MatVector diamondIds?:Mat borderColor?:Scalar',
  drawDetectedMarkers: '<>image:Mat corners:MatVector ids?:Mat borderColor?:Scalar',
  drawKeypoints: 'image:Mat keypoints:KeyPointVector <>outImage:Mat color?:Scalar flags?:Flags',
  drawMatches: 'img1:Mat keypoints1:KeyPointVector img2:Mat keypoints2:KeyPointVector matches1to2:DMatchVector <>outImg:Mat matchColor?:Scalar singlePointColor?:Scalar matchesMask?:Numbers flags?:Flags',
  drawMatches1: 'img1:Mat keypoints1:KeyPointVector img2:Mat keypoints2:KeyPointVector matches1to2:DMatchVector <>outImg:Mat matchesThickness:int matchColor?:Scalar singlePointColor?:Scalar matchesMask?:Numbers flags?:Flags',
  drawMatchesKnn: 'img1:Mat keypoints1:KeyPointVector img2:Mat keypoints2:KeyPointVector matches1to2:DMatchVectorVector <>outImg:Mat matchColor?:Scalar singlePointColor?:Scalar matchesMask?:CharVectorVector flags?:Flags',
  ellipse1: '<>img:Mat box:RotatedRect color:Scalar thickness?:int lineType?:int',
  ellipse2Poly: 'center:Point axes:Size angle:int arcStart:int arcEnd:int delta:int >pts:PointVector',
  estimateAffine2D1: 'pts1:Mat pts2:Mat >inliers:Mat params:UsacParams -> Mat',
  extendDictionary: 'nMarkers:int markerSize:int baseDictionary?:Dictionary randomSeed?:int -> Dictionary',
  findHomography1: 'srcPoints:Mat dstPoints:Mat >mask:Mat params:UsacParams -> Mat',
  generateImageMarker: 'dictionary:Dictionary id:int sidePixels:int >img:Mat borderBits?:int',
  getPredefinedDictionary: 'dict:int -> Dictionary',
  solvePnPRansac1: 'objectPoints:Mat imagePoints:Mat <>cameraMatrix:Mat distCoeffs:Mat >rvec:Mat >tvec:Mat >inliers:Mat params?:UsacParams -> bool',
  findContoursLinkRuns: 'image:Mat >contours:MatVector >hierarchy:Mat',
  findTransformECC1: 'templateImage:Mat inputImage:Mat <>warpMatrix:Mat motionType?:int criteria?:TermCriteria inputMask?:Mat -> double',
  fisheye_projectPoints: 'objectPoints:Mat >imagePoints:Mat rvec:Mat tvec:Mat K:Mat D:Mat alpha?:double >jacobian?:Mat',
  floodFill: '<>image:Mat <>mask:Mat seedPoint:Point newVal:Scalar >rect:Rect loDiff?:Scalar upDiff?:Scalar flags?:int -> int',
  hconcat: 'src:MatVector >dst:Mat',
  integral2: 'src:Mat >sum:Mat >sqsum:Mat sdepth?:int sqdepth?:int',
  minMaxLoc: 'src:Mat mask?:Mat -> MinMaxLoc',
  norm1: 'src1:Mat src2:Mat normType?:int mask?:Mat -> double',
  rectangle1: '<>img:Mat rec:Rect color:Scalar thickness?:int lineType?:int shift?:int',
  stackBlur: 'src:Mat >dst:Mat ksize:Size',
  vconcat: 'src:MatVector >dst:Mat',
}

/** More exact types than the build gives. A parameter named "...mask" is always ByteMat. */
export const types = {
  LUT: { lut: 'ByteMat' },
  applyColorMap1: { userColor: 'ByteMat' },
  dilate: { kernel: 'ByteMat' },
  erode: { kernel: 'ByteMat' },
  morphologyEx: { kernel: 'ByteMat' },
  convexityDefects: { contour: 'IntMat', convexhull: 'IntMat' },
  drawContours: { contours: 'IntMatVector' },
  drawDetectedCornersCharuco: { charucoIds: 'IntMat' },
  drawDetectedDiamonds: { diamondIds: 'IntMat' },
  drawDetectedMarkers: { ids: 'IntMat' },
  fillConvexPoly: { points: 'IntMat' },
  fillPoly: { pts: 'IntMatVector' },
  findContours: { contours: 'Contours' },
  findContoursLinkRuns: { contours: 'Contours' },
  polylines: { pts: 'IntMatVector' },
  watershed: { markers: 'IntMat' },
}

/** What functions return that the build only calls "any". */
export const returns = { boxPoints: 'Points', CamShift: 'RotatedRectAndRect', meanShift: 'NumberAndRect' }

/** C++ defaults for optional arguments that sit before a result we always ask for. */
export const defaults = {
  findHomography: { method: 0, ransacReprojThreshold: 3 },
  fisheye_projectPoints: { alpha: 0 },
  solvePnPRansac: { useExtrinsicGuess: 0, iterationsCount: 100, reprojectionError: 8, confidence: 0.99 },
}
