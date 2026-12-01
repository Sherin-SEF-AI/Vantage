"""A small QR Code encoder (ISO/IEC 18004): byte mode, versions 1 to 10, error correction level M, the mask chosen by
the standard's penalty score. Pure Python and numpy, no dependency: the camera labels (core.camera_labels) carry a
QR of a short JSON payload. Up to 213 bytes fit (version 10-M).

encode(data) -> (size, size) bool array, True = dark module, without the quiet zone (leave 4 modules of white round
it when drawing). The output is checked in the tests by decoding it with OpenCV's QRCodeDetector."""
from __future__ import annotations

import numpy as np

# version -> (error-correction codewords per block, [(blocks, data codewords per block), ...]) at level M
_BLOCKS_M = {1: (10, [(1, 16)]), 2: (16, [(1, 28)]), 3: (26, [(1, 44)]), 4: (18, [(2, 32)]), 5: (24, [(2, 43)]),
             6: (16, [(4, 27)]), 7: (18, [(4, 31)]), 8: (22, [(2, 38), (2, 39)]), 9: (22, [(3, 36), (2, 37)]),
             10: (26, [(4, 43), (1, 44)])}
_ALIGN = {1: [], 2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34], 7: [6, 22, 38], 8: [6, 24, 42],
          9: [6, 26, 46], 10: [6, 28, 50]}
_EC_M = 0                               # the format bits of level M
MAX_VERSION = 10


def capacity(version: int) -> int:
    """Bytes of byte-mode data a version holds at level M."""
    _, groups = _BLOCKS_M[version]
    bits = 8 * sum(n * k for n, k in groups) - 4 - (8 if version < 10 else 16)
    return bits // 8


# ---------------------------------------------------------------- Reed–Solomon over GF(256), polynomial 0x11D
_EXP = [0] * 512
_LOG = [0] * 256
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]


def _mul(a: int, b: int) -> int:
    return 0 if a == 0 or b == 0 else _EXP[_LOG[a] + _LOG[b]]


def _generator(n: int) -> list:
    g = [1]
    for i in range(n):
        out = [0] * (len(g) + 1)
        for j, c in enumerate(g):
            out[j] ^= c
            out[j + 1] ^= _mul(c, _EXP[i])
        g = out
    return g


def rs_remainder(data: list, n: int) -> list:
    """The n error-correction codewords of data (the remainder of data · xⁿ divided by the generator)."""
    g = _generator(n)
    rem = [0] * n
    for b in data:
        f = b ^ rem[0]
        rem = rem[1:] + [0]
        if f:
            for j in range(n):
                rem[j] ^= _mul(g[j + 1], f)
    return rem


# ---------------------------------------------------------------- codewords
def _codewords(data: bytes, version: int) -> list:
    ec, groups = _BLOCKS_M[version]
    n_data = sum(n * k for n, k in groups)
    bits = [0, 1, 0, 0]                                  # byte mode
    cc = 8 if version < 10 else 16
    bits += [(len(data) >> (cc - 1 - i)) & 1 for i in range(cc)]
    for b in data:
        bits += [(b >> (7 - i)) & 1 for i in range(8)]
    cap = 8 * n_data
    if len(bits) > cap:
        raise ValueError('data too long for this version')
    bits += [0] * min(4, cap - len(bits))                # terminator
    bits += [0] * (-len(bits) % 8)
    words = [int(''.join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    pad = 0xEC
    while len(words) < n_data:
        words.append(pad)
        pad ^= 0xEC ^ 0x11
    blocks, k = [], 0
    for n, size in groups:
        for _ in range(n):
            blocks.append(words[k:k + size])
            k += size
    ecs = [rs_remainder(b, ec) for b in blocks]
    out = []
    for i in range(max(len(b) for b in blocks)):         # interleave: the i-th codeword of every block in turn
        out += [b[i] for b in blocks if i < len(b)]
    for i in range(ec):
        out += [e[i] for e in ecs]
    return out


# ---------------------------------------------------------------- matrix
class _Matrix:
    def __init__(self, version: int):
        self.v = version
        self.n = n = 17 + 4 * version
        self.dark = np.zeros((n, n), bool)
        self.func = np.zeros((n, n), bool)

    def set(self, x, y, dark):                           # x column, y row
        self.dark[y, x] = bool(dark)
        self.func[y, x] = True

    def function_patterns(self):
        n = self.n
        for i in range(n):                               # timing patterns
            self.set(6, i, i % 2 == 0)
            self.set(i, 6, i % 2 == 0)
        for cx, cy in ((3, 3), (n - 4, 3), (3, n - 4)):  # finders with their separators
            for dy in range(-4, 5):
                for dx in range(-4, 5):
                    x, y = cx + dx, cy + dy
                    if 0 <= x < n and 0 <= y < n:
                        d = max(abs(dx), abs(dy))
                        self.set(x, y, d not in (2, 4))
        pos = _ALIGN[self.v]
        last = len(pos) - 1
        for i, ay in enumerate(pos):
            for j, ax in enumerate(pos):
                if (i == 0 and j == 0) or (i == 0 and j == last) or (i == last and j == 0):
                    continue
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        self.set(ax + dx, ay + dy, max(abs(dx), abs(dy)) != 1)
        self.format_bits(0)                              # reserve the format areas (rewritten with the mask)
        self.version_bits()

    def format_bits(self, mask: int):
        n = self.n
        data = _EC_M << 3 | mask
        rem = data
        for _ in range(10):
            rem = (rem << 1) ^ ((rem >> 9) * 0x537)
        bits = (data << 10 | rem) ^ 0x5412

        def bit(i):
            return (bits >> i) & 1
        for i in range(6):
            self.set(8, i, bit(i))
        self.set(8, 7, bit(6))
        self.set(8, 8, bit(7))
        self.set(7, 8, bit(8))
        for i in range(9, 15):
            self.set(14 - i, 8, bit(i))
        for i in range(8):
            self.set(n - 1 - i, 8, bit(i))
        for i in range(8, 15):
            self.set(8, n - 15 + i, bit(i))
        self.set(8, n - 8, True)                         # the dark module

    def version_bits(self):
        if self.v < 7:
            return
        rem = self.v
        for _ in range(12):
            rem = (rem << 1) ^ ((rem >> 11) * 0x1F25)
        bits = self.v << 12 | rem
        for i in range(18):
            b = (bits >> i) & 1
            a, c = self.n - 11 + i % 3, i // 3
            self.set(a, c, b)
            self.set(c, a, b)

    def place(self, words: list):
        n = self.n
        i, total = 0, len(words) * 8
        right = n - 1
        while right >= 1:
            if right == 6:
                right = 5
            for vert in range(n):
                for j in range(2):
                    x = right - j
                    up = ((right + 1) & 2) == 0
                    y = n - 1 - vert if up else vert
                    if not self.func[y, x] and i < total:
                        self.dark[y, x] = bool((words[i >> 3] >> (7 - (i & 7))) & 1)
                        i += 1
            right -= 2


def _mask_grid(mask: int, n: int) -> np.ndarray:
    y, x = np.mgrid[0:n, 0:n]
    return [(x + y) % 2 == 0, y % 2 == 0, x % 3 == 0, (x + y) % 3 == 0, (x // 3 + y // 2) % 2 == 0,
            (x * y) % 2 + (x * y) % 3 == 0, ((x * y) % 2 + (x * y) % 3) % 2 == 0,
            ((x + y) % 2 + (x * y) % 3) % 2 == 0][mask]


def penalty(m: np.ndarray) -> int:
    """The standard's penalty score of a masked symbol (lower is better)."""
    n = m.shape[0]
    score = 0
    for grid in (m, m.T):
        for row in grid:                                 # rule 1: runs of five or more
            run, prev = 0, None
            for v in row:
                if v == prev:
                    run += 1
                else:
                    if run >= 5:
                        score += 3 + run - 5
                    run, prev = 1, v
            if run >= 5:
                score += 3 + run - 5
        # rule 3: finder-like 1:1:3:1:1 with four light modules on one side
        a = np.array([1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0], bool)
        for row in grid:
            for k in range(n - 10):
                w = row[k:k + 11]
                if (w == a).all() or (w == a[::-1]).all():
                    score += 40
    blk = m[:-1, :-1] == m[1:, :-1]                      # rule 2: 2 × 2 blocks of one colour
    blk &= m[:-1, :-1] == m[:-1, 1:]
    blk &= m[:-1, :-1] == m[1:, 1:]
    score += 3 * int(blk.sum())
    total = n * n                                        # rule 4: balance of dark and light
    dark = int(m.sum())
    k = (abs(dark * 20 - total * 10) + total - 1) // total - 1
    score += 10 * max(k, 0)
    return score


def encode(data, version: int | None = None, mask: int | None = None) -> np.ndarray:
    """The QR symbol of data (bytes, or str as UTF-8): (size, size) bool, True = dark, no quiet zone. version: the
    smallest that holds the data by default (1–10); mask: chosen by the penalty score by default (0–7)."""
    if isinstance(data, str):
        data = data.encode('utf-8')
    data = bytes(data)
    if version is None:
        version = next((v for v in range(1, MAX_VERSION + 1) if len(data) <= capacity(v)), None)
        if version is None:
            raise ValueError(f'{len(data)} bytes do not fit in a version-{MAX_VERSION} QR code '
                             f'(at most {capacity(MAX_VERSION)})')
    if not 1 <= version <= MAX_VERSION:
        raise ValueError(f'version {version}: 1 to {MAX_VERSION}')
    if len(data) > capacity(version):
        raise ValueError(f'{len(data)} bytes do not fit in version {version} (at most {capacity(version)})')
    words = _codewords(data, version)
    base = _Matrix(version)
    base.function_patterns()
    base.place(words)
    best = None
    for k in (range(8) if mask is None else [int(mask)]):
        mt = _Matrix(version)
        mt.dark, mt.func = base.dark.copy(), base.func.copy()
        mt.dark ^= _mask_grid(k, mt.n) & ~mt.func
        mt.format_bits(k)
        p = penalty(mt.dark) if mask is None else 0
        if best is None or p < best[0]:
            best = (p, mt.dark)
    return best[1]


def to_image(modules: np.ndarray, scale: int = 8, quiet: int = 4) -> np.ndarray:
    """A grey uint8 image of the symbol (0 dark, 255 light), each module scale pixels, with a quiet zone of quiet
    modules round it."""
    m = np.pad(modules, quiet, constant_values=False)
    img = np.where(m, 0, 255).astype(np.uint8)
    return np.kron(img, np.ones((scale, scale), np.uint8))
