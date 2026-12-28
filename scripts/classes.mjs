// The classes to wrap. generate.mjs checks every line against the OpenCV build, and adds the
// methods named get… and set… by itself. See corrections.mjs for how to read a signature.
//
// `make` is Python's name for creating one, if that isn't the class itself.
// `changes` are methods that change the object instead of giving a result, and `undoes` lists the
// earlier changes that such a method makes pointless.
// `learns` marks classes that remember every image they have seen.

const compute = ['compute image:Mat <>keypoints:KeyPointVector >descriptors:Mat', 'compute1 images:MatVector <>keypoints:KeyPointVectorVector >descriptors:MatVector']

export const classes = {
  Feature2D: {
    about: 'Finds points that are easy to recognize in another picture.',
    methods: {
      detect: ['detect image:Mat >keypoints:KeyPointVector mask?:ByteMat', 'detect1 images:MatVector >keypoints:KeyPointVectorVector masks?:MatVector'],
      compute,
      detectAndCompute: 'image:Mat mask:ByteMat >keypoints:KeyPointVector >descriptors:Mat useProvidedKeypoints?:bool',
      descriptorSize: '-> int', descriptorType: '-> int', defaultNorm: '-> int', getDefaultName: '-> string',
    },
  },
  ORB: { about: 'Finds points and describes them, so that they can be matched. Fast and free to use.', make: 'ORB_create', new: 'nfeatures?:int scaleFactor?:double nlevels?:int edgeThreshold?:int firstLevel?:int WTA_K?:int scoreType?:Flags patchSize?:int fastThreshold?:int' },
  FastFeatureDetector: { about: 'Finds corners very quickly.', make: 'FastFeatureDetector_create', new: 'threshold?:int nonmaxSuppression?:bool type?:Flags' },
  GFTTDetector: { about: 'Finds the strongest corners, a minimum distance apart.', make: 'GFTTDetector_create', new: 'maxCorners?:int qualityLevel?:double minDistance?:double blockSize?:int useHarrisDetector?:bool k?:double' },
  SimpleBlobDetector: { about: 'Finds round spots.', make: 'SimpleBlobDetector_create', new: 'parameters?:SimpleBlobDetector_Params' },
  MSER: {
    about: 'Finds areas that stand out from what is around them, such as letters.', make: 'MSER_create',
    new: 'delta?:int min_area?:int max_area?:int max_variation?:double min_diversity?:double max_evolution?:int area_threshold?:double min_margin?:double edge_blur_size?:int',
    methods: { detectRegions: 'image:Mat >msers:PointVectorVector >bboxes:RectVector' },
  },

  DescriptorMatcher: {
    about: 'Finds which points of two pictures belong together.', make: 'DescriptorMatcher_create', new: 'descriptorMatcherType:string',
    methods: {
      match: ['match queryDescriptors:Mat trainDescriptors:Mat >matches:DMatchVector mask?:ByteMat', 'match1 queryDescriptors:Mat >matches:DMatchVector masks?:MatVector'],
      knnMatch: ['knnMatch queryDescriptors:Mat trainDescriptors:Mat >matches:DMatchVectorVector k:int mask?:ByteMat compactResult?:bool', 'knnMatch1 queryDescriptors:Mat >matches:DMatchVectorVector k:int masks?:MatVector compactResult?:bool'],
      radiusMatch: ['radiusMatch queryDescriptors:Mat trainDescriptors:Mat >matches:DMatchVectorVector maxDistance:double mask?:ByteMat compactResult?:bool', 'radiusMatch1 queryDescriptors:Mat >matches:DMatchVectorVector maxDistance:double masks?:MatVector compactResult?:bool'],
      empty: '-> bool', isMaskSupported: '-> bool',
    },
    changes: { add: 'descriptors:MatVector', train: '', clear: '' },
    undoes: { clear: ['add', 'train'] },
  },
  BFMatcher: { about: 'Compares every point with every other one.', new: 'normType?:int crossCheck?:bool' },

  GraphicalCodeDetector: {
    about: 'Finds and reads codes.',
    methods: {
      detect: 'img:Mat >points:Mat -> bool',
      decode: 'img:Mat points:Mat >straight_code?:Mat -> string',
      detectAndDecode: 'img:Mat >points?:Mat >straight_code?:Mat -> string',
      detectMulti: 'img:Mat >points:Mat -> bool',
      decodeMulti: 'img:Mat points:Mat >decoded_info:StringVector >straight_code?:MatVector -> bool',
      detectAndDecodeMulti: 'img:Mat >decoded_info:StringVector >points?:Mat >straight_code?:MatVector -> bool',
    },
  },
  QRCodeDetector: {
    about: 'Finds and reads QR codes.', new: '',
    methods: {
      decodeCurved: 'img:Mat points:Mat >straight_qrcode?:Mat -> string',
      detectAndDecodeCurved: 'img:Mat >points?:Mat >straight_qrcode?:Mat -> string',
    },
  },
  QRCodeDetectorAruco: { about: 'Finds and reads QR codes in another way, which can work better for small or turned ones.', new: 'params?:QRCodeDetectorAruco_Params' },
  BarcodeDetector: {
    about: 'Finds and reads barcodes, such as the ones on groceries.', new: '',
    methods: {
      decodeWithType: 'img:Mat points:Mat >decoded_info:StringVector >decoded_type:StringVector -> bool',
      detectAndDecodeWithType: 'img:Mat >decoded_info:StringVector >decoded_type:StringVector >points?:Mat -> bool',
    },
  },

  FaceDetectorYN: {
    about: "Finds faces, with OpenCV's YuNet model. Each row of the result is a face: x, y, width, height, the x and y of five points (the eyes, the nose and the corners of the mouth), and how sure it is.",
    make: 'FaceDetectorYN_create', new: 'model:Model config:string input_size:Size score_threshold?:double nms_threshold?:double top_k?:int',
    methods: { detect: 'image:Mat >faces:Mat -> int' },
  },

  Dictionary: {
    about: 'A set of ArUco markers that are easy to tell apart. Get one from getPredefinedDictionary.', new: 'bytesList:ByteMat markerSize:int maxcorr:int',
    methods: {
      generateImageMarker: 'id:int sidePixels:int >img:Mat borderBits?:int',
      getDistanceToId: 'bits:ByteMat id:int allRotations?:bool -> int',
    },
  },
  Board: {
    about: 'Markers with a fixed place on something flat.', new: 'objPoints:MatVector dictionary:Dictionary ids:IntMat',
    methods: {
      generateImage: 'outSize:Size >img:Mat marginSize?:int borderBits?:int',
      matchImagePoints: 'detectedCorners:MatVector detectedIds:IntMat >objPoints:Mat >imgPoints:Mat',
    },
  },
  GridBoard: { about: 'Markers in rows and columns.', new: 'size:Size markerLength:double markerSeparation:double dictionary:Dictionary ids?:IntMat=null' },
  CharucoBoard: {
    about: 'A chessboard with markers in its white squares. Good for calibrating a camera.', new: 'size:Size squareLength:double markerLength:double dictionary:Dictionary ids?:IntMat=null',
    methods: { checkCharucoCornersCollinear: 'charucoIds:IntMat -> bool' },
  },
  ArucoDetector: {
    about: 'Finds ArUco markers.', new: 'dictionary:Dictionary detectorParams?:DetectorParameters={} refineParams?:RefineParameters={}',
    methods: {
      detectMarkers: 'image:Mat >corners:Contours >ids:Mat >rejectedImgPoints?:Contours',
      refineDetectedMarkers: 'image:Mat board:Board <>detectedCorners:Contours <>detectedIds:IntMat <>rejectedCorners:Contours cameraMatrix?:Mat=null distCoeffs?:Mat=null >recoveredIdxs?:Mat',
    },
  },
  CharucoDetector: {
    about: 'Finds the corners of a CharucoBoard.', new: 'board:CharucoBoard charucoParams?:CharucoParameters={} detectorParams?:DetectorParameters={} refineParams?:RefineParameters={}',
    methods: {
      detectBoard: 'image:Mat >charucoCorners:Mat >charucoIds:Mat >markerCorners?:Contours >markerIds?:Mat',
      detectDiamonds: 'image:Mat >diamondCorners:Contours >diamondIds:Mat >markerCorners?:Contours >markerIds?:Mat',
    },
  },

  CLAHE: { about: 'Brings out detail by improving the contrast of each part of a picture by itself.', make: 'createCLAHE', new: 'clipLimit?:double tileGridSize?:Size', methods: { apply: 'src:Mat >dst:Mat' } },
  AlignMTB: {
    about: 'Lines up photos of the same thing, taken by hand at different brightnesses.', make: 'createAlignMTB', new: 'max_bits?:int exclude_range?:int cut?:bool',
    methods: {
      // The build asks for two more arguments here, which OpenCV ignores.
      process: 'src:MatVector <>dst?:MatVector times?:Mat=null response?:Mat=null',
      calculateShift: 'img0:Mat img1:Mat -> Point',
      shiftMat: 'src:Mat >dst:Mat shift:Point',
      computeBitmaps: 'img:Mat >tb:Mat >eb:Mat',
    },
  },
  CalibrateDebevec: { about: 'Works out how a camera turns light into numbers.', make: 'createCalibrateDebevec', new: 'samples?:int lambda_?:double random?:bool', methods: { process: 'src:MatVector >dst:Mat times:Mat' } },
  CalibrateRobertson: { about: 'Works out how a camera turns light into numbers.', make: 'createCalibrateRobertson', new: 'max_iter?:int threshold?:double', methods: { process: 'src:MatVector >dst:Mat times:Mat' } },
  MergeDebevec: { about: 'Combines photos of different brightnesses into one with all the light in it.', make: 'createMergeDebevec', new: '', methods: { process: ['process src:MatVector >dst:Mat times:Mat response:Mat', 'process1 src:MatVector >dst:Mat times:Mat'] } },
  MergeRobertson: { about: 'Combines photos of different brightnesses into one with all the light in it.', make: 'createMergeRobertson', new: '', methods: { process: ['process src:MatVector >dst:Mat times:Mat response:Mat', 'process1 src:MatVector >dst:Mat times:Mat'] } },
  MergeMertens: { about: 'Combines the best parts of photos of different brightnesses. Needs no exposure times.', make: 'createMergeMertens', new: 'contrast_weight?:double saturation_weight?:double exposure_weight?:double', methods: { process: ['process1 src:MatVector >dst:Mat', 'process src:MatVector >dst:Mat times:Mat response:Mat'] } },
  Tonemap: { about: 'Turns a picture with all the light in it into one for a screen.', methods: { process: 'src:Mat >dst:Mat' } },
  TonemapDrago: { about: 'Turns a picture with all the light in it into one for a screen.', make: 'createTonemapDrago', new: 'gamma?:double saturation?:double bias?:double' },
  TonemapMantiuk: { about: 'Turns a picture with all the light in it into one for a screen.', make: 'createTonemapMantiuk', new: 'gamma?:double scale?:double saturation?:double' },
  TonemapReinhard: { about: 'Turns a picture with all the light in it into one for a screen.', make: 'createTonemapReinhard', new: 'gamma?:double intensity?:double light_adapt?:double color_adapt?:double' },

  IntelligentScissorsMB: {
    about: 'Follows the edge of something between two points, for cutting it out.', new: '',
    methods: { getContour: 'targetPt:Point >contour:Mat backward?:bool' },
    changes: {
      applyImage: 'image:Mat', buildMap: 'sourcePt:Point',
      applyImageFeatures: 'non_edge:ByteMat gradient_direction:Mat gradient_magnitude:Mat image?:Mat=null',
      setWeights: 'weight_non_edge:double weight_gradient_direction:double weight_gradient_magnitude:double',
      setGradientMagnitudeMaxLimit: 'gradient_magnitude_threshold_max:double',
      setEdgeFeatureZeroCrossingParameters: 'gradient_magnitude_min_value:double',
      setEdgeFeatureCannyParameters: 'threshold1:double threshold2:double apertureSize?:int L2gradient?:bool',
    },
    undoes: { applyImage: ['applyImage', 'applyImageFeatures', 'buildMap'], applyImageFeatures: ['applyImage', 'applyImageFeatures', 'buildMap'] },
  },

  BackgroundSubtractorMOG2: {
    about: 'Learns what the background of a video looks like, and finds what moves in front of it.', make: 'createBackgroundSubtractorMOG2', learns: true,
    new: 'history?:int varThreshold?:double detectShadows?:bool',
    methods: {
      apply: ['apply image:Mat >fgmask:Mat learningRate?:double', 'apply1 image:Mat knownForegroundMask:ByteMat >fgmask:Mat learningRate?:double'],
      getBackgroundImage: '>backgroundImage:Mat',
    },
  },
  TrackerMIL: {
    about: 'Follows one thing through a video.', make: 'TrackerMIL_create', learns: true, new: '',
    methods: { init: 'image:Mat boundingBox:Rect', update: 'image:Mat -> BoolAndRect' },
  },
}

/** Groups of settings, which are plain objects in JavaScript. */
export const settings = [
  'SimpleBlobDetector_Params', 'QRCodeDetectorAruco_Params', 'DetectorParameters', 'RefineParameters', 'CharucoParameters', 'UsacParams',
]

/** Methods that are left out: they only matter to C++, or depend on something this build can't make. */
export const skipped = {
  CLAHE: ['collectGarbage'],
  CalibrateRobertson: ['getRadiance'], // empty until process has run on the same object
  Dictionary: ['getBitsFromByteList', 'getByteListFromBits'],
  Feature2D: ['empty'], // only says something about matchers
}
