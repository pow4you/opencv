"""Writes the small networks in models/, with random weights: python test/parity/models.py

It writes the files byte by byte, because the usual packages for this are hundreds of megabytes.
"""
import pathlib
import struct
import numpy as np

HERE = pathlib.Path(__file__).parent / 'models'


# ONNX and TensorFlow files are protobuf: numbered fields, each a number or a piece of data.
def varint(n):
    n &= (1 << 64) - 1
    out = b''
    while n > 127:
        out, n = out + bytes([n & 127 | 128]), n >> 7
    return out + bytes([n])


def number(field, n):
    return varint(field << 3) + varint(n)


def decimal(field, x):
    return varint(field << 3 | 5) + struct.pack('<f', x)


def data(field, *parts):
    joined = b''.join(p.encode() if isinstance(p, str) else p for p in parts)
    return varint(field << 3 | 2) + varint(len(joined)) + joined


class Onnx:
    def __init__(self, seed):
        self.random, self.nodes, self.weights, self.count = np.random.default_rng(seed), [], [], 0

    def name(self):
        self.count += 1
        return f'n{self.count}'

    def constant(self, array):
        name, kind = self.name(), {'f': 1, 'i': 7}[array.dtype.kind]
        self.weights.append(data(5, *[number(1, d) for d in array.shape], number(2, kind), data(8, name), data(9, array.tobytes())))
        return name

    def step(self, kind, *inputs, out=None, **settings):
        def setting(key, v):
            if isinstance(v, str):
                return data(5, data(1, key), data(4, v), number(20, 3))
            if isinstance(v, int):
                return data(5, data(1, key), number(3, v), number(20, 2))
            return data(5, data(1, key), *[number(8, i) for i in v], number(20, 7))
        out = out or self.name()
        self.nodes.append(data(1, *[data(1, i) for i in inputs], data(2, out), data(3, self.name()), data(4, kind), *[setting(*s) for s in settings.items()]))
        return out

    def filter(self, x, inputs, outputs, size=3, stride=1, bias=0.01):
        weights = self.random.standard_normal((outputs, inputs, size, size)) * (2 / (size * size * inputs)) ** 0.5
        return self.step('Conv', x, self.constant(np.float32(weights)), self.constant(np.full(outputs, bias, np.float32)),
                         kernel_shape=[size, size], strides=[stride, stride], pads=[size // 2] * 4)

    def write(self, file, inputs, outputs):
        def shape(name, sizes):
            return data(1, name), data(2, data(1, number(1, 1), data(2, *[data(1, number(1, s)) for s in sizes])))
        graph = [*self.nodes, data(2, 'graph'), *self.weights, *[data(11, *shape(*i)) for i in inputs.items()], *[data(12, *shape(*o)) for o in outputs.items()]]
        (HERE / file).write_bytes(number(1, 8) + data(7, *graph) + data(8, data(1, ''), number(2, 13)))


def small():
    """A mask as large as the picture's half, and four scores."""
    net = Onnx(2)
    x = net.step('Relu', net.filter('image', 3, 8, stride=2))
    x = net.step('MaxPool', net.step('Relu', net.filter(x, 8, 4)), kernel_shape=[2, 2], strides=[2, 2])
    larger = net.step('Resize', x, '', net.constant(np.float32([1, 1, 2, 2])), mode='nearest', coordinate_transformation_mode='asymmetric', nearest_mode='floor')
    net.step('Sigmoid', larger, out='mask')
    net.step('Softmax', net.step('Flatten', net.step('GlobalAveragePool', x), axis=1), out='scores', axis=1)
    net.write('small.onnx', {'image': [1, 3, 16, 16]}, {'mask': [1, 4, 8, 8], 'scores': [1, 4]})


def two_inputs():
    net = Onnx(3)
    net.step('Add', net.step('MatMul', 'left', net.constant(np.float32(net.random.standard_normal((3, 2))))), 'right', out='sum')
    net.write('two-inputs.onnx', {'left': [1, 3], 'right': [1, 2]}, {'sum': [1, 2]})


def faces():
    """The same outputs as YuNet, which is what OpenCV's face detector uses."""
    net, outputs, features = Onnx(5), {}, {}
    x = net.step('Relu', net.filter(net.step('Relu', net.filter('input', 3, 4, stride=2)), 4, 4, stride=2))
    for step in (8, 16, 32):
        features[step] = x = net.step('Relu', net.filter(x, 4, 4, stride=2))
    for kind, count in (('cls', 1), ('obj', 1), ('bbox', 4), ('kps', 10)):
        for step, x in features.items():
            y = net.step('Conv', x, net.constant(np.float32(net.random.standard_normal((count, 4, 1, 1)) * 0.004)),
                         net.constant(np.full(count, 0.3, np.float32)), kernel_shape=[1, 1])
            y = net.step('Transpose', net.step('Sigmoid', y) if count == 1 else y, perm=[0, 2, 3, 1])
            shape = outputs[f'{kind}_{step}'] = [1, (64 // step) ** 2, count]
            net.step('Reshape', y, net.constant(np.int64(shape)), out=f'{kind}_{step}')
    net.write('faces.onnx', {'input': [1, 3, 64, 64]}, outputs)


def largest():
    """Which channel is the largest at every point, in whole numbers of 64 bits."""
    net = Onnx(1)
    net.step('ArgMax', 'image', out='largest', axis=1, keepdims=0)
    net.write('largest.onnx', {'image': [1, 3, 16, 16]}, {'largest': [1, 16, 16]})


def unknown():
    net = Onnx(1)
    net.step('Teleport', 'image', out='elsewhere')
    net.write('unknown-step.onnx', {'image': [1, 3, 16, 16]}, {'elsewhere': [1, 3, 16, 16]})


def tensorflow():
    random = np.random.default_rng(4)
    kind = number(6, 1)  # 32-bit floats

    def shape(sizes):
        return [data(2, number(1, s)) for s in sizes]

    def node(name, op, inputs=(), **settings):
        return data(1, data(1, name), data(2, op), *[data(3, i) for i in inputs], *[data(5, data(1, k), data(2, v)) for k, v in settings.items()])

    def constant(name, array):
        return node(name, 'Const', dtype=kind, value=data(8, number(1, 1), data(2, *shape(array.shape)), data(4, array.tobytes())))

    def integers(*n):
        return data(1, *[number(3, i) for i in n])
    (HERE / 'small.pb').write_bytes(b''.join([
        node('image', 'Placeholder', dtype=kind, shape=data(7, *shape([1, 8, 8, 3]))),
        constant('weights', np.float32(random.standard_normal((3, 3, 3, 4)) * 0.3)),
        node('filtered', 'Conv2D', ['image', 'weights'], T=kind, strides=integers(1, 1, 1, 1), padding=data(2, 'SAME'), data_format=data(2, 'NHWC')),
        node('result', 'Relu', ['filtered'], T=kind),
    ]))
    # The same weights with other steps: larger strides, and nothing after the filter.
    (HERE / 'small.pbtxt').write_text('''\
node { name: "image" op: "Placeholder" attr { key: "dtype" value { type: DT_FLOAT } } }
node {
  name: "filtered" op: "Conv2D" input: "image" input: "weights"
  attr { key: "padding" value { s: "SAME" } }
  attr { key: "strides" value { list { i: 1 i: 2 i: 2 i: 1 } } }
  attr { key: "data_format" value { s: "NHWC" } }
}
''')


class Flat:
    """TensorFlow Lite files are a FlatBuffer: tables that point to each other. This one is written front to back."""
    def __init__(self):
        self.bytes, self.later = bytearray(), []

    def align(self, size):
        self.bytes += bytes(-len(self.bytes) % size)

    def point(self, at, thing):
        self.later.append((at, thing))

    def add(self, thing):
        if isinstance(thing, dict):  # a table: {field number: (format, value) or something to point to}
            self.align(4)
            sizes = [struct.calcsize(v[0]) if isinstance(v, tuple) else 4 for v in thing.values()]
            offsets, end = {}, 4
            for key, size in sorted(zip(thing, sizes), key=lambda k: -k[1]):
                offsets[key], end = end, end + size
            count = max(thing, default=-1) + 1
            start = len(self.bytes)
            self.bytes += struct.pack(f'<HH{count}H', 4 + 2 * count, end, *[offsets.get(i, 0) for i in range(count)])
            self.align(4)
            table = len(self.bytes)
            self.bytes += struct.pack('<i', table - start) + bytes(end - 4)
            for key, v in thing.items():
                if isinstance(v, tuple):
                    struct.pack_into('<' + v[0], self.bytes, table + offsets[key], v[1])
                else:
                    self.point(table + offsets[key], v)
            return table
        self.align(4)
        if isinstance(thing, np.ndarray):  # numbers, which start at a multiple of 16
            self.bytes += bytes(-(len(self.bytes) + 4) % 16)
        at = len(self.bytes)
        if isinstance(thing, str):
            self.bytes += struct.pack('<I', len(thing)) + thing.encode() + b'\0'
        elif isinstance(thing, np.ndarray):
            self.bytes += struct.pack('<I', thing.size) + thing.tobytes()
        else:
            self.bytes += struct.pack('<I', len(thing)) + bytes(4 * len(thing))
            for i, item in enumerate(thing):
                self.point(at + 4 + 4 * i, item)
        return at

    def write(self, root):
        self.bytes += bytes(4) + b'TFL3'
        self.point(0, root)
        while self.later:
            at, thing = self.later.pop(0)
            struct.pack_into('<I', self.bytes, at, self.add(thing) - at)
        return bytes(self.bytes)


def tensorflow_lite():
    random = np.random.default_rng(6)
    weights, bias = np.float32(random.standard_normal((4, 3, 3, 3)) * 0.3), np.full(4, 0.1, np.float32)

    def raw(array):
        return np.frombuffer(array.tobytes(), np.uint8)

    def tensor(name, shape, buffer):
        return {0: np.int32(shape), 1: ('b', 0), 2: ('I', buffer), 3: name}
    CONV_2D, SAME, RELU = 3, 0, 1
    (HERE / 'small.tflite').write_bytes(Flat().write({
        0: ('I', 3),
        1: [{0: ('b', CONV_2D), 2: ('i', 1), 3: ('i', CONV_2D)}],
        2: [{
            0: [tensor('image', [1, 8, 8, 3], 0), tensor('weights', weights.shape, 1), tensor('bias', [4], 2), tensor('result', [1, 8, 8, 4], 0)],
            1: np.int32([0]), 2: np.int32([3]),
            3: [{0: ('I', 0), 1: np.int32([0, 1, 2]), 2: np.int32([3]), 3: ('B', 1), 4: {0: ('b', SAME), 1: ('i', 1), 2: ('i', 1), 3: ('b', RELU), 4: ('i', 1), 5: ('i', 1)}}],
            4: 'graph',
        }],
        3: 'a small filter',
        4: [{}, {0: raw(weights)}, {0: raw(bias)}],
    }))


for write in (small, two_inputs, faces, largest, unknown, tensorflow, tensorflow_lite):
    write()
