"""Pictures for choosing a job's parts: a numbered parts table, part sheets, an overview and a detail view with a
coordinate grid. Everything is drawn with numpy (a point-splat rasteriser and a 3x5 bitmap font), so no imaging package
is needed.

Views are taken in the pipeline frame (z up, the character faces -y, +x is the character's left), in file units:
    front   looks at the face:              image right = +x, up = +z
    side    looks at the character's left:  image right = +y (the face is on the left), up = +z
    back    looks at the back of the head:  image right = -x, up = +z
"""
import os
import re
import struct
import zlib

import numpy as np

from .geom import crease_edges
from .meshio import InputError, concat, select, to_frame

# rows: image right, image up, depth (smaller is nearer the camera)
VIEW = {'front': np.array([[1., 0, 0], [0, 0, 1], [0, 1, 0]]),
        'side': np.array([[0., 1, 0], [0, 0, 1], [-1, 0, 0]]),
        'back': np.array([[-1., 0, 0], [0, 0, 1], [0, -1, 0]])}
U_AXIS = {'front': ('X', 1), 'side': ('Y', 1), 'back': ('X', -1)}
TITLE = {'front': 'FRONT (FACE)', 'side': 'LEFT SIDE (FACE ON THE LEFT)', 'back': 'BACK'}

BG = np.array([246, 246, 246], float)
PART = np.array([235, 105, 15], float)
XRAY = np.array([40, 120, 255], float)
RING = np.array([215, 0, 90], float)
CREASE = np.array([220, 0, 0], float)

# --------------------------------------------------------------------------------------------------------- 3x5 font
_GLYPH_ROWS = {
    'A': '.#.|#.#|###|#.#|#.#', 'B': '##.|#.#|##.|#.#|##.', 'C': '.##|#..|#..|#..|.##', 'D': '##.|#.#|#.#|#.#|##.',
    'E': '###|#..|##.|#..|###', 'F': '###|#..|##.|#..|#..', 'G': '.##|#..|#.#|#.#|.##', 'H': '#.#|#.#|###|#.#|#.#',
    'I': '###|.#.|.#.|.#.|###', 'J': '..#|..#|..#|#.#|.#.', 'K': '#.#|#.#|##.|#.#|#.#', 'L': '#..|#..|#..|#..|###',
    'M': '#.#|###|###|#.#|#.#', 'N': '##.|#.#|#.#|#.#|#.#', 'O': '.#.|#.#|#.#|#.#|.#.', 'P': '##.|#.#|##.|#..|#..',
    'Q': '.#.|#.#|#.#|##.|.##', 'R': '##.|#.#|##.|#.#|#.#', 'S': '.##|#..|.#.|..#|##.', 'T': '###|.#.|.#.|.#.|.#.',
    'U': '#.#|#.#|#.#|#.#|###', 'V': '#.#|#.#|#.#|#.#|.#.', 'W': '#.#|#.#|###|###|#.#', 'X': '#.#|#.#|.#.|#.#|#.#',
    'Y': '#.#|#.#|.#.|.#.|.#.', 'Z': '###|..#|.#.|#..|###',
    '0': '###|#.#|#.#|#.#|###', '1': '.#.|##.|.#.|.#.|###', '2': '##.|..#|.#.|#..|###', '3': '##.|..#|.#.|..#|##.',
    '4': '#.#|#.#|###|..#|..#', '5': '###|#..|##.|..#|##.', '6': '.##|#..|###|#.#|###', '7': '###|..#|.#.|.#.|.#.',
    '8': '###|#.#|###|#.#|###', '9': '###|#.#|###|..#|##.',
    '-': '...|...|###|...|...', '.': '...|...|...|...|.#.', ':': '...|.#.|...|.#.|...', '#': '#.#|###|#.#|###|#.#',
    '_': '...|...|...|...|###', '/': '..#|..#|.#.|#..|#..', '(': '.#.|#..|#..|#..|.#.', ')': '.#.|..#|..#|..#|.#.',
    '=': '...|###|...|###|...', '+': '...|.#.|###|.#.|...', ',': '...|...|...|.#.|#..', ' ': '...|...|...|...|...',
    '?': '##.|..#|.#.|...|.#.', '>': '#..|.#.|..#|.#.|#..', '<': '..#|.#.|#..|.#.|..#', '[': '##.|#..|#..|#..|##.',
    ']': '.##|..#|..#|..#|.##', '|': '.#.|.#.|.#.|.#.|.#.',
}
FONT = {k: np.array([[c == '#' for c in r] for r in v.split('|')]) for k, v in _GLYPH_ROWS.items()}


def text_width(s, sc=2):
    return max(len(s) * 4 * sc - sc, 0)


def draw_text(img, x, y, s, col=(0, 0, 0), sc=2, box=None):
    """Upper-case text with its top-left corner at (x, y); box: a background colour drawn one pixel around it."""
    H, W = img.shape[:2]
    if box is not None:
        x0, y0, x1, y1 = max(x - sc, 0), max(y - sc, 0), min(x + text_width(s, sc) + sc, W), min(y + 6 * sc, H)
        img[y0:y1, x0:x1] = box
    for ch in s.upper():
        g = np.kron(FONT.get(ch, FONT['?']), np.ones((sc, sc), bool))
        h, w = g.shape
        if 0 <= x and x + w <= W and 0 <= y and y + h <= H:
            img[y:y + h, x:x + w][g] = col
        x += 4 * sc


# -------------------------------------------------------------------------------------------------------------- PNG
def write_png(path, img):
    img = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))
    h, w = img.shape[:2]
    raw = b''.join(b'\x00' + img[r].tobytes() for r in range(h))

    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


# --------------------------------------------------------------------------------------------------------- raster
_BARY = {}


def _bary(k):
    if k not in _BARY:
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing='ij'); m = i + j <= k
        a, b = i[m] / k, j[m] / k
        _BARY[k] = np.stack([1 - a - b, a, b], 1)
    return _BARY[k]


class Window:
    """A square view window: centre (u, v) in view coordinates, half width, size in pixels."""
    def __init__(self, view, centre, half, size):
        self.view, self.R, self.c, self.half, self.size = view, VIEW[view], np.asarray(centre, float), float(half), size
        self.s = size / (2 * half)

    def project(self, P):
        Q = np.asarray(P, float) @ self.R.T
        return np.stack([(Q[:, 0] - self.c[0] + self.half) * self.s, (self.c[1] + self.half - Q[:, 1]) * self.s], 1), Q[:, 2]

    def u_pixel(self, w):
        """Image column of the world coordinate w along this view's horizontal axis."""
        sign = U_AXIS[self.view][1]
        return (sign * w - self.c[0] + self.half) * self.s

    def v_pixel(self, z):
        return (self.c[1] + self.half - z) * self.s

    def u_range(self):
        sign = U_AXIS[self.view][1]
        a, b = sign * (self.c[0] - self.half), sign * (self.c[0] + self.half)
        return min(a, b), max(a, b)

    def v_range(self):
        return self.c[1] - self.half, self.c[1] + self.half


def raster(P, F, win):
    """Front-most triangle per pixel (point splatting with a depth test). Returns tri (size, size) with -1 where empty,
    depth (size, size), and the (pixel, triangle) pairs of every sample for coverage masks."""
    n = win.size
    X, D = win.project(P)
    T = X[F]
    lo, hi = T.min(1), T.max(1)
    keep = np.flatnonzero((hi >= 0).all(1) & (lo < n).all(1))
    if not len(keep):
        return np.full((n, n), -1), np.full((n, n), np.inf), np.zeros(0, np.int64), np.zeros(0, np.int64)
    L = np.linalg.norm(T[keep] - T[keep][:, [1, 2, 0]], axis=2).max(1)
    k = np.clip(np.ceil(L / .7), 1, 3000).astype(int)
    pix, dep, tri = [], [], []
    for kk in np.unique(k):
        B = _bary(int(kk)); ids = keep[k == kk]
        step = max(1, int(3e6 // len(B)))
        for c0 in range(0, len(ids), step):
            t = ids[c0:c0 + step]
            xy = np.einsum('mj,cjd->cmd', B, T[t])
            d = D[F[t]] @ B.T
            ix = np.floor(xy[..., 0]).astype(np.int64); iy = np.floor(xy[..., 1]).astype(np.int64)
            ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
            pix.append((iy * n + ix)[ok]); dep.append(d[ok]); tri.append(np.broadcast_to(t[:, None], ok.shape)[ok])
    pix, dep, tri = np.concatenate(pix), np.concatenate(dep), np.concatenate(tri)
    o = np.lexsort((dep, pix)); pix, dep, tri = pix[o], dep[o], tri[o]
    first = np.r_[True, pix[1:] != pix[:-1]] if len(pix) else np.zeros(0, bool)
    TI = np.full(n * n, -1); TI[pix[first]] = tri[first]
    DI = np.full(n * n, np.inf); DI[pix[first]] = dep[first]
    return TI.reshape(n, n), DI.reshape(n, n), pix, tri


def face_shade(P, F, view):
    """Two-sided Lambert shade per face, lit from the camera, a little from above and the left."""
    R = VIEW[view]
    l = -.8 * R[2] + .45 * R[1] - .35 * R[0]; l /= np.linalg.norm(l)
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    return .25 + .75 * np.abs(n @ l)


def shaded(tri, shade, colour=None):
    """RGB image: background where empty, grey (or per-face colour) times the face shade elsewhere."""
    img = np.empty(tri.shape + (3,)); img[:] = BG
    m = tri >= 0
    g = shade[tri[m]]
    img[m] = (60 + 175 * g)[:, None] if colour is None else colour[tri[m]] * (.35 + .65 * g)[:, None]
    return img


def _dilate(m, r):
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def _nice(x):
    e = 10 ** np.floor(np.log10(x)); f = x / e
    return float((1 if f < 1.5 else 2 if f < 3.5 else 5 if f < 7.5 else 10) * e)


def _fmt(v, step):
    d = max(0, int(-np.floor(np.log10(step) + 1e-9)))
    s = f'{v:.{d}f}'
    return '0' if float(s) == 0 else s


def _grid(img, win, x0, y0, lines=9):
    """Grid lines every `step` in world units over the view at (x0, y0) of img, labelled in the margins."""
    n = win.size
    step = _nice(2 * win.half / lines)
    a, b = win.u_range()
    for w in np.arange(np.ceil(a / step) * step, b, step):
        px = int(round(win.u_pixel(w)))
        if 0 <= px < n:
            col = img[y0:y0 + n, x0 + px]; col[:] = .55 * col + .45 * np.array([120, 120, 120])
            lab = _fmt(w, step); draw_text(img, x0 + px - text_width(lab) // 2, y0 + n + 4, lab)
    a, b = win.v_range()
    for z in np.arange(np.ceil(a / step) * step, b, step):
        py = int(round(win.v_pixel(z)))
        if 0 <= py < n:
            row = img[y0 + py, x0:x0 + n]; row[:] = .55 * row + .45 * np.array([120, 120, 120])
            lab = _fmt(z, step); draw_text(img, x0 - text_width(lab) - 6, y0 + py - 5, lab)
    return step


# ----------------------------------------------------------------------------------------------------------- data
class Parts:
    """The model's primitives in file order, concatenated into one surface in the pipeline frame."""
    def __init__(self, model, M):
        self.prims = model.primitives
        P, F = concat(self.prims)
        self.P = to_frame(M, P)
        self.F = F
        n = np.cumsum([0] + [len(p.F) for p in self.prims])
        self.ranges = list(zip(n[:-1], n[1:]))
        self.tri_part = np.repeat(np.arange(len(self.prims)), np.diff(n))
        V = self.P[np.unique(F)] if len(F) else np.zeros((1, 3))
        self.lo, self.hi = V.min(0), V.max(0)

    def verts(self, i):
        a, b = self.ranges[i]
        return self.P[np.unique(self.F[a:b])]


def table(parts, framed):
    unit = 'pipeline frame (z up, the character faces -y), file units' if framed else 'file axes and units'
    rows = [f'bounding boxes in the {unit}',
            'No.  selector  |  node  |  material  |  vertices  triangles  |  bbox min - max  |  size']
    count = {}
    for p in parts.prims:
        count[p.node_name] = count.get(p.node_name, 0) + 1
    for i, p in enumerate(parts.prims, 1):
        V = parts.verts(i - 1)
        lo, hi = (V.min(0), V.max(0)) if len(V) else (np.zeros(3), np.zeros(3))
        f = lambda a: '[' + ', '.join(f'{x:.4g}' for x in a) + ']'
        sel = p.label if count[p.node_name] > 1 else p.node_name      # a whole node needs no '#k'
        rows.append(f'{i:>3}  {sel}  |  {p.node_name}  |  {p.material}  |  {len(V)}  {len(p.F)}  |  '
                    f'{f(lo)} - {f(hi)}  |  {f(hi - lo)}')
    return rows


# --------------------------------------------------------------------------------------------------------- sheets
def _model_window(parts, view, size, pad=1.08):
    R = VIEW[view]
    c = (parts.lo + parts.hi) / 2
    ext = (parts.hi - parts.lo) @ np.abs(R[:2]).T
    return Window(view, c @ R[:2].T, pad * ext.max() / 2, size)


def _part_window(parts, i, view, size):
    """Frames part i with some of the model around it: at least 16 % of the model's largest extent, so a small
    face part is shown with the face around it."""
    V = parts.verts(i)
    R = VIEW[view]
    big = (parts.hi - parts.lo).max()
    ext = (V.max(0) - V.min(0)).max()
    half = max(1.6 * ext, .16 * big) / 2
    whole = _model_window(parts, view, size)
    if half >= whole.half:
        return whole
    return Window(view, ((V.min(0) + V.max(0)) / 2) @ R[:2].T, half, size)


def part_cell(parts, i, view, size, shade):
    win = _part_window(parts, i, view, size)
    tri, _, pix, stri = raster(parts.P, parts.F, win)
    img = shaded(tri, shade)
    a, b = parts.ranges[i]
    vis = (tri >= a) & (tri < b)
    cover = np.zeros(size * size, bool); cover[pix[(stri >= a) & (stri < b)]] = True; cover = cover.reshape(size, size)
    m = vis & (tri >= 0)
    img[m] = PART * (.4 + .6 * shade[tri[m]])[:, None]
    hid = cover & ~vis
    img[hid] = .4 * img[hid] + .6 * XRAY
    if 0 < cover.sum() < 300:              # small part: ring it
        ys, xs = np.nonzero(cover); cy, cx = ys.mean(), xs.mean()
        yy, xx = np.mgrid[:size, :size]; r = np.hypot(yy - cy, xx - cx)
        rr = max(9., 1.6 * np.sqrt(cover.sum() / np.pi) + 6)
        img[(r > rr) & (r < rr + 2.5)] = RING
    return img


def part_sheets(parts, out_dir, per_sheet=10, size=220):
    shades = {v: face_shade(parts.P, parts.F, v) for v in VIEW}
    n = len(parts.prims)
    gap, head, cols = 6, 26, 2
    cell_w = 3 * size + 2 * gap
    W = cols * cell_w + (cols + 1) * 16
    paths = []
    for s0 in range(0, n, per_sheet):
        ids = list(range(s0, min(s0 + per_sheet, n)))
        rows = (len(ids) + cols - 1) // cols
        H = 58 + rows * (head + size + 14)
        img = np.empty((H, W, 3)); img[:] = 255
        draw_text(img, 16, 8, f'PARTS {s0 + 1}-{ids[-1] + 1} OF {n}. NUMBERS = NO. IN PARTS.TXT', sc=2)
        draw_text(img, 16, 24, 'ORANGE = THIS PART. BLUE = THIS PART BEHIND OTHERS. PINK RING = SMALL PART.', sc=2)
        for c in range(cols):
            for j, v in enumerate(('front', 'side', 'back')):
                draw_text(img, 16 + c * (cell_w + 16) + j * (size + gap), 42, TITLE[v] if v != 'side' else 'LEFT SIDE',
                          (90, 90, 90), sc=2)
        for k, i in enumerate(ids):
            r, c = divmod(k, cols)
            x = 16 + c * (cell_w + 16); y = 58 + r * (head + size + 14)
            p = parts.prims[i]
            draw_text(img, x, y + 4, str(i + 1), (0, 0, 0), sc=3)
            many = sum(q.node_name == p.node_name for q in parts.prims) > 1    # '#' is hard to read in 3x5
            name = f'{p.node_name} PRIMITIVE {p.index}' if many else p.node_name
            draw_text(img, x + text_width(str(i + 1), 3) + 12, y + 8, name[:56], (70, 70, 70), sc=2)
            for j, v in enumerate(('front', 'side', 'back')):
                img[y + head:y + head + size, x + j * (size + gap):x + j * (size + gap) + size] = \
                    part_cell(parts, i, v, size, shades[v])
        path = os.path.join(out_dir, f'parts_{s0 // per_sheet + 1:02d}.png')
        write_png(path, img); paths.append(path)
    return paths


def _palette(n):
    h = (np.arange(n) * .618034) % 1
    s, v = .55, .95
    i = np.floor(h * 6).astype(int) % 6; f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    out = np.empty((n, 3))
    for j in range(n):
        out[j] = [(v, t[j], p), (q[j], v, p), (p, v, t[j]), (p, q[j], v), (t[j], p, v), (v, p, q[j])][i[j]]
    return out * 255


def overview(parts, out_dir, size=420):
    """Whole model in three views, each part in its own colour with its number, and a grid in file units."""
    col = _palette(len(parts.prims))[parts.tri_part]
    ml, mt, mb, gap = 64, 26, 26, 24
    W = 3 * (ml + size) + 2 * gap + 16
    H = mt + size + mb + 40
    img = np.empty((H, W, 3)); img[:] = 255
    for j, v in enumerate(('front', 'side', 'back')):
        win = _model_window(parts, v, size)
        tri, _, _, _ = raster(parts.P, parts.F, win)
        x0, y0 = 16 + j * (ml + size + gap) + ml, mt
        img[y0:y0 + size, x0:x0 + size] = shaded(tri, face_shade(parts.P, parts.F, v), col)
        draw_text(img, x0, 6, TITLE[v], sc=2)
        step = _grid(img, win, x0, y0)
        ax = U_AXIS[v][0]
        draw_text(img, x0 + size - text_width(f'{ax} >'), y0 + size + 18, f'{ax} >' if U_AXIS[v][1] > 0 else f'< {ax}',
                  (90, 90, 90))
        part_of = np.where(tri >= 0, parts.tri_part[np.maximum(tri, 0)], -1)
        for i in range(len(parts.prims)):
            ys, xs = np.nonzero(part_of == i)
            if len(ys) < 80:
                continue
            k = np.argmin((ys - np.median(ys)) ** 2 + (xs - np.median(xs)) ** 2)
            lab = str(i + 1)
            draw_text(img, x0 + int(xs[k]) - text_width(lab) // 2, y0 + int(ys[k]) - 5, lab, (0, 0, 0), sc=2,
                      box=(255, 255, 255))
    draw_text(img, 16, H - 16, f'GRID STEP {_fmt(step, step)} FILE UNITS. Z UP. NUMBERS = NO. IN PARTS.TXT (PARTS WITH'
                               f' FEW VISIBLE PIXELS ARE NOT NUMBERED HERE).', (60, 60, 60), sc=2)
    path = os.path.join(out_dir, 'overview.png'); write_png(path, img)
    return path


# --------------------------------------------------------------------------------------------------------- detail
def _creases(img, P, F, win, depth, x0, y0):
    mid, E = crease_edges(P, F)
    if not len(E):
        return 0
    X, D = win.project(P)
    tol = 2 * win.half * .004
    n = win.size
    for t in np.linspace(0, 1, 7):
        q = X[E[:, 0]] * (1 - t) + X[E[:, 1]] * t; d = D[E[:, 0]] * (1 - t) + D[E[:, 1]] * t
        ix, iy = np.floor(q[:, 0]).astype(int), np.floor(q[:, 1]).astype(int)
        ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        ix, iy, d = ix[ok], iy[ok], d[ok]
        front = d <= depth[iy, ix] + tol
        for dy in (0, 1):                     # two pixels wide
            for dx in (0, 1):
                img[y0 + np.minimum(iy[front] + dy, n - 1), x0 + np.minimum(ix[front] + dx, n - 1)] = CREASE
    return len(E)


def profile(P, F, rows=40):
    """Horizontal sections of the surface: for each height z, the x range and the front-most / back-most y."""
    E = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1), axis=0)
    za, zb = P[E[:, 0], 2], P[E[:, 1], 2]
    lo, hi = P[np.unique(F), 2].min(), P[np.unique(F), 2].max()
    step = _nice((hi - lo) / rows)
    out = []
    for z in np.arange(np.floor(hi / step) * step, lo, -step):
        m = (za - z) * (zb - z) < 0
        if not m.any():
            continue
        t = (z - za[m]) / (zb[m] - za[m])
        q = P[E[m, 0]] + t[:, None] * (P[E[m, 1]] - P[E[m, 0]])
        out.append((z, q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()))
    return step, out


def detail(model, M, selectors, out_dir, size=640, zrange=None):
    """The selected parts alone, large, front and left side, with a labelled grid in file units, concave creases in
    red, and a table of horizontal sections. zrange (min, max): keep only the triangles whose centre lies between these
    heights, to look closely at one region of a large part (the head of a whole-body skin)."""
    prims = select(model, selectors, 'inspect --only')
    P, F = concat(prims)
    P = to_frame(M, P)
    if zrange is not None:
        zc = P[F][:, :, 2].mean(1)
        F = F[(zc >= min(zrange)) & (zc <= max(zrange))]
        if not len(F):
            raise InputError(f'inspect --range {zrange[0]} {zrange[1]}: no triangle of {", ".join(map(str, selectors))} '
                             f'lies between these heights (z in the pipeline frame, file units)')
    V = P[np.unique(F)]
    lo, hi = V.min(0), V.max(0)
    ml, mt, mb, gap = 70, 26, 26, 30
    W = 2 * (ml + size) + gap + 16
    H = mt + size + mb + 40
    img = np.empty((H, W, 3)); img[:] = 255
    n_crease = 0
    for j, v in enumerate(('front', 'side')):
        R = VIEW[v]
        ext = (hi - lo) @ np.abs(R[:2]).T
        win = Window(v, ((lo + hi) / 2) @ R[:2].T, 1.06 * ext.max() / 2, size)
        tri, depth, _, _ = raster(P, F, win)
        x0, y0 = 16 + j * (ml + size + gap) + ml, mt
        img[y0:y0 + size, x0:x0 + size] = shaded(tri, face_shade(P, F, v))
        n_crease = _creases(img, P, F, win, depth, x0, y0)
        step = _grid(img, win, x0, y0, lines=12)
        draw_text(img, x0, 6, TITLE[v], sc=2)
        ax = U_AXIS[v][0]
        draw_text(img, x0 + size - text_width(f'{ax} >'), y0 + size + 18, f'{ax} >', (90, 90, 90))
    draw_text(img, 16, H - 16, f'GRID STEP {_fmt(step, step)} FILE UNITS, PIPELINE FRAME. RED = CONCAVE CREASES (LID '
                               f'LINES, FOLDS).', (60, 60, 60), sc=2)
    name = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(selectors[0]))[:40] + (f'_and_{len(selectors) - 1}' if len(selectors) > 1
                                                                       else '')
    path = os.path.join(out_dir, f'detail_{name}.png'); write_png(path, img)
    zstep, prof = profile(P, F)
    dec = max(0, int(-np.floor(np.log10(zstep))) + 1)
    lines = [f'detail of {", ".join(map(str, selectors))}'
             + (f' between z {min(zrange):g} and {max(zrange):g}' if zrange is not None else '')
             + f': {len(V)} vertices, {len(F)} triangles',
             f'bbox (pipeline frame, file units): [{", ".join(f"{a:.4g}" for a in lo)}] - '
             f'[{", ".join(f"{a:.4g}" for a in hi)}]',
             'horizontal sections, top to bottom (y min = front-most point, the face side):',
             f'{"z":>10} {"x min":>10} {"x max":>10} {"y min":>10} {"y max":>10}']
    for z, x0_, x1_, y0_, y1_ in prof:
        lines.append(' '.join(f'{a:>10.{dec}f}' for a in (z, x0_, x1_, y0_, y1_)))
    tpath = os.path.join(out_dir, f'detail_{name}.txt')
    with open(tpath, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return path, tpath, lines
