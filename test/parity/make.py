"""Runs every call in cases.json with Python's OpenCV and saves what it returns.

    uv run --with 'opencv-python-headless==5.0.*' python test/parity/make.py
"""
import json
import pathlib
import cv2
import numpy as np

HERE = pathlib.Path(__file__).parent
W, H = 24, 20


def picture(seed):
    """A small picture with a gradient, two shapes and some noise."""
    noise = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W]
    image = np.dstack([x * 6 + 20, y * 7 + 30, (x + y) * 4 + 10]).astype(np.uint8)
    cv2.rectangle(image, (4, 4), (14, 13), (210, 190, 230), -1)
    cv2.circle(image, (17, 12), 4, (40, 220, 90), -1)
    return cv2.add(image, noise.integers(0, 12, image.shape, np.uint8))


# Inputs too long to write out in cases.json. The test builds the same ones in JavaScript.
def ramp(axis):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    return x + 0.5 if axis == 'x' else H - 1 - y


def marks(value):
    m = np.zeros((H, W), np.uint8)
    m[5:8, 5:9] = 1
    return m if value == 0 else np.zeros((H, W), np.uint8)


def seeds(_):
    m = np.zeros((H, W), np.int32)
    m[1, 1], m[8, 8] = 1, 2
    return m


KINDS = {
    'i32': np.int32, 'f32': np.float32, 'u8': np.uint8,
    'f32col': lambda v: np.float32(v).reshape(-1, 1),
    'points2': lambda v: np.float32(v).reshape(-1, 1, 2),
    'points3': lambda v: np.float32(v).reshape(-1, 1, 3),
    'corners': lambda v: np.float32(v).reshape(-1, 1, 2),
    'marker': lambda v: np.float32(v).reshape(1, -1, 2),
    'keypoints': lambda v: tuple(cv2.KeyPoint(*map(float, k)) for k in v),
    'matches': lambda v: tuple(cv2.DMatch(q, t, d) for q, t, d in v),
    'lut': lambda top: np.uint8([top - i for i in range(256)]),
    'colormap': lambda n: np.uint8([[[i, 255 - i, i // 2]] for i in range(n)]),
    'weights': lambda w: np.full((H, W), w, np.float32),
    'eye': lambda n: np.eye(n, dtype=np.float32),
    'ramp': ramp, 'marks': marks, 'seeds': seeds,
}
cv2.setNumThreads(1)  # so that sums are always added up in the same order
pictures = {'photo': picture(1), 'other': picture(2)}
given = {}


def value(v):
    if isinstance(v, str):
        if v[0] == '$':
            got = pictures[v[1:]] if v[1:] in pictures else given[v[1:]]
            return got.copy() if isinstance(got, np.ndarray) else got
        return getattr(cv2, v[1:]) if v[0] == '#' else v
    if isinstance(v, dict):
        (kind, inner), = v.items()
        return value(inner[0])[inner[1]] if kind == 'at' else KINDS[kind](inner)
    if not isinstance(v, list) or not v:
        return v
    if isinstance(v[0], str) and v[0][0] not in '$#':
        return run(v)
    if all(isinstance(row, list) and all(isinstance(n, (int, float)) for n in row) for row in v):
        return np.float32(v)
    return tuple(map(value, v))


def run(call):
    name, *args = call
    module = cv2.fisheye if name.startswith('fisheye_') else cv2.aruco if name.startswith('drawDetected') else cv2
    named = {k[1:]: value(a[k]) for a in args if isinstance(a, dict) for k in a if k[0] == '='}
    plain = [value(a) for a in args if not (isinstance(a, dict) and next(iter(a))[0] == '=')]
    return getattr(module, name.removeprefix('fisheye_'))(*plain, **named)


def numbers(result):
    """Everything a call returned, as one flat list of numbers."""
    if result is None:
        return []
    if isinstance(result, dict):
        return [n for v in result.values() for n in numbers(v)]
    if isinstance(result, (tuple, list)):
        return [n for v in result for n in numbers(v)]
    flat = np.asarray(result).ravel()
    return [int(n) if flat.dtype.kind in 'iub' else float(f'{n:.7g}') for n in flat]


table = json.loads((HERE / 'cases.json').read_text())
for name, v in table['given'].items():
    given[name] = value(v)
results = []
for call in table['cases']:
    cv2.setRNGSeed(1)
    results.append(numbers(run(call)))
    if len(results[-1]) == 0:
        print('returned nothing:', json.dumps(call))

lines = [json.dumps(r, separators=(',', ':')) for r in results]
rgb = {name: cv2.cvtColor(p, cv2.COLOR_BGR2RGBA).ravel().tolist() for name, p in pictures.items()}
(HERE / 'expected.json').write_text(
    '{"opencv":"%s","width":%d,"height":%d,"pictures":%s,\n"results":[\n%s\n]}\n'
    % (cv2.__version__, W, H, json.dumps(rgb, separators=(',', ':')), ',\n'.join(lines)))
print(len(results), 'calls,', len({c[0] for c in table['cases']}), 'functions, OpenCV', cv2.__version__)
