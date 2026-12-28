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


def bend(axis):
    y, x = np.mgrid[0:205, 0:205]
    return np.float32(x if axis == 'x' else y + 8 * np.sin(np.pi * x / 204) - 4)


def params(v):
    name, settings = v
    made = getattr(module_of(name), name)()
    for key, setting in settings.items():
        setattr(made, key, value(setting))
    return made


def with_calls(v):
    made = run(v[0])
    for name, *args in v[1:]:
        getattr(made, name)(*map(value, args))
    return made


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
    'bits': lambda v: np.float32([[int(bit) for bit in row] for row in v]),
    'direction': lambda v: np.full((H, W, 2), v, np.float32),
    'levels': lambda _: np.uint8(1 + np.arange(32 * 32 * 3).reshape(32, 32, 3) % 254),
    'words': lambda n: np.uint8([[(y * y * 37 + x * x * 11 + x * y * n) % 251 for x in range(32)] for y in range(20)]),
    'ramp256': lambda _: np.float32([[i] for i in range(256)]),
    'list': lambda v: [value(item) for item in v],
    'model': lambda name: str(HERE / 'models' / name),
    'names': list,
    'ramp': ramp, 'marks': marks, 'seeds': seeds, 'bend': bend, 'params': params, 'with': with_calls,
}
cv2.setNumThreads(1)  # so that sums are always added up in the same order
pictures = {'photo': picture(1), 'other': picture(2)}
given = {}


def value(v):
    if isinstance(v, str):
        if v[:1] == '$':
            got = pictures[v[1:]] if v[1:] in pictures else given[v[1:]]
            return got.copy() if isinstance(got, np.ndarray) else got
        return getattr(module_of(v[1:]), v[1:]) if v[:1] == '#' else v
    if isinstance(v, dict):
        (kind, inner), = v.items()
        return value(inner[0])[inner[1]] if kind == 'at' else KINDS[kind](inner)
    if not isinstance(v, list) or not v:
        return v
    if isinstance(v[0], dict) and len(v) > 1 and isinstance(v[1], str) and v[1][0] not in '$#':
        return run(v)
    if isinstance(v[0], str) and (v[0][0] not in '$#' or '.' in v[0]):
        return run(v)
    if all(isinstance(row, list) and all(isinstance(n, (int, float)) for n in row) for row in v):
        return np.float32(v)
    return tuple(map(value, v))


def module_of(name):
    return next(m for m in (cv2, cv2.aruco, cv2.barcode, cv2.segmentation, cv2.dnn) if hasattr(m, name))


def function(name):
    """A function by our name for it, or a method like "$orb.detect"."""
    if name[0] == '$':
        thing, method = name[1:].split('.')
        return getattr(given[thing], method)
    if name.startswith('fisheye_'):
        return getattr(cv2.fisheye, name.removeprefix('fisheye_'))
    return getattr(module_of(name), name)


def set_get(maker, settings):
    """The settings something starts with, and what they are after changing them."""
    made = run(maker)
    before = [getattr(made, 'get' + key)() for key in settings]
    for key, setting in settings.items():
        getattr(made, 'set' + key)(value(setting))
    return before + [getattr(made, 'get' + key)() for key in settings]


def run(call):
    if call[0] == 'setGet':
        return set_get(*call[1:])
    if isinstance(call[0], dict):
        called, args = getattr(value(call[0]), call[1]), call[2:]
    else:
        called, args = function(call[0]), call[1:]
    named = {k[1:]: value(a[k]) for a in args if isinstance(a, dict) for k in a if k[0] == '='}
    plain = [value(a) for a in args if not (isinstance(a, dict) and next(iter(a))[0] == '=')]
    if isinstance(getattr(called, '__self__', None), cv2.AlignMTB) and called.__name__ == 'process':
        aligned = [image.copy() for image in plain[0]]  # Python writes over these. Ours are returned.
        called(plain[0], aligned)
        return aligned
    return called(*plain, **named)


def numbers(result):
    """Everything a call returned, as one flat list of numbers."""
    if result is None:
        return []
    if isinstance(result, dict):
        return [n for v in result.values() for n in numbers(v)]
    if isinstance(result, (tuple, list)):
        return [n for v in result for n in numbers(v)]
    if isinstance(result, str):
        return list(map(ord, result))
    if isinstance(result, cv2.KeyPoint):
        return numbers([getattr(result, key) for key in ('angle', 'class_id', 'octave', 'pt', 'response', 'size')])
    if isinstance(result, cv2.SimpleBlobDetector_Params):
        return numbers([getattr(result, key) for key in sorted(dir(result)) if key[0] != '_'])
    if isinstance(result, cv2.DMatch):
        return numbers([getattr(result, key) for key in ('distance', 'imgIdx', 'queryIdx', 'trainIdx')])
    flat = np.asarray(result).ravel()
    return [int(n) if flat.dtype.kind in 'iub' else float(f'{n:.7g}') for n in flat]


table = json.loads((HERE / 'cases.json').read_text())
for name, v in table['given'].items():
    given[name] = value(v)
results = []
for call in table['cases']:
    cv2.setRNGSeed(1)
    results.append(numbers(run(call)))
    if len(results[-1]) == 0 or not np.isfinite(results[-1]).all():
        print('check this one:', json.dumps(call))

lines = [json.dumps(r, separators=(',', ':')) for r in results]
rgb = {name: cv2.cvtColor(p, cv2.COLOR_BGR2RGBA).ravel().tolist() for name, p in pictures.items()}
(HERE / 'expected.json').write_text(
    '{"opencv":"%s","width":%d,"height":%d,"pictures":%s,\n"results":[\n%s\n]}\n'
    % (cv2.__version__, W, H, json.dumps(rgb, separators=(',', ':')), ',\n'.join(lines)))
print(len(results), 'calls, OpenCV', cv2.__version__)
