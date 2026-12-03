"""Mesh input/output: GLB/glTF, OBJ and FBX (through Blender) readers, part selectors, the pipeline frame, and
GLB/OBJ writers.

A model is a list of parts. A part is one mesh node; each of its primitives (submeshes / material groups) can be
selected on its own as "Node#k". Positions are world positions in the file's own frame and units (node transforms
applied; skinned meshes in their rest pose).

Pipeline frame: z up, the character faces -y, +x is the character's left. A file frame is mapped into it from the
config's up and front directions: e_z = up, e_y = -front, e_x = e_y x e_z (a proper rotation, so winding is kept).
"""
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile

import numpy as np


class InputError(Exception):
    """Missing or invalid input."""


# ----------------------------------------------------------------------------------------------------------- model
class Primitive:
    def __init__(self, node, node_name, index, material, P, F, key):
        self.node, self.node_name, self.index, self.material = node, node_name, index, material
        self.P, self.F, self.key = P, F, key          # P shared by the primitives of one vertex block (same key)

    @property
    def label(self):
        return f'{self.node_name}#{self.index}'


class Model:
    def __init__(self, path, nodes):
        self.path = path
        self.nodes = nodes                            # list of (name, [Primitive, ...])

    @property
    def primitives(self):
        return [p for _, prims in self.nodes for p in prims]

    def node_names(self):
        return [n for n, _ in self.nodes]


def _unique_names(names):
    seen, out = {}, []
    for n in names:
        if n in seen:
            seen[n] += 1; out.append(f'{n}.{seen[n]:03d}')
        else:
            seen[n] = 0; out.append(n)
    return out


def load(path, blender=None):
    """Read a GLB/glTF, OBJ or FBX file into a Model."""
    if not os.path.isfile(path):
        raise InputError(f'mesh file not found: {path}')
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.glb', '.gltf'):
        return _load_gltf(path)
    if ext == '.obj':
        return _load_obj(path)
    if ext == '.fbx':
        return _load_fbx(path, blender)
    raise InputError(f'unsupported mesh format {ext!r} ({path}); use .glb, .gltf, .obj or .fbx')


# ------------------------------------------------------------------------------------------------------------ glTF
_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}


def _read_gltf_json(path):
    raw = open(path, 'rb').read()
    if path.lower().endswith('.glb'):
        magic, _, length = struct.unpack('<III', raw[:12])
        if magic != 0x46546C67:
            raise InputError(f'not a GLB file: {path}')
        off, chunks = 12, []
        while off < length:
            cl, ct = struct.unpack('<II', raw[off:off + 8]); chunks.append((ct, raw[off + 8:off + 8 + cl])); off += 8 + cl
        js = json.loads(chunks[0][1].decode('utf8'))
        glb_bin = next((c for t, c in chunks[1:] if t == 0x004E4942), None)
    else:
        js = json.loads(raw.decode('utf8')); glb_bin = None
    used = set(js.get('extensionsUsed', [])) | set(js.get('extensionsRequired', []))
    for ext in ('KHR_draco_mesh_compression', 'EXT_meshopt_compression'):
        if ext in used:
            raise InputError(f'{path} uses {ext}; save it uncompressed (no Draco/meshopt) and try again')
    buffers = []
    for b in js.get('buffers', []):
        uri = b.get('uri')
        if uri is None:
            if glb_bin is None:
                raise InputError(f'{path}: buffer without data')
            buffers.append(glb_bin)
        elif uri.startswith('data:'):
            import base64
            buffers.append(base64.b64decode(uri.split(',', 1)[1]))
        else:
            from urllib.parse import unquote
            buffers.append(open(os.path.join(os.path.dirname(path), unquote(uri)), 'rb').read())
    return js, buffers


def _accessor(js, buffers, i, normalized_floats=False):
    a = js['accessors'][i]
    if 'sparse' in a:
        raise InputError('sparse glTF accessors are not supported; re-export the file without sparse accessors')
    dt = np.dtype(_CT[a['componentType']]).newbyteorder('<'); n = _NC[a['type']]
    if 'bufferView' not in a:
        arr = np.zeros((a['count'], n), dt)
    else:
        bv = js['bufferViews'][a['bufferView']]; buf = buffers[bv['buffer']]
        stride = bv.get('byteStride', 0) or dt.itemsize * n
        off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        arr = np.ndarray((a['count'], n), dt, buf, off, (stride, dt.itemsize)).copy()
    if normalized_floats and a.get('normalized') and dt.kind in 'iu':
        info = np.iinfo(dt); arr = arr.astype(float) / info.max
        if dt.kind == 'i':
            arr = np.maximum(arr, -1.)
    return arr


def _quat_matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _local_matrix(nd):
    if 'matrix' in nd:
        return np.array(nd['matrix'], float).reshape(4, 4).T
    M = np.eye(4)
    R = _quat_matrix(nd.get('rotation', [0, 0, 0, 1])); S = np.diag(nd.get('scale', [1, 1, 1]))
    M[:3, :3] = R @ S; M[:3, 3] = nd.get('translation', [0, 0, 0])
    return M


def _apply(M, P):
    if np.array_equal(M, np.eye(4)):
        return P
    return P @ M[:3, :3].T + M[:3, 3]


def _triangles(mode, idx):
    idx = idx.ravel()
    if mode == 4:
        return idx.reshape(-1, 3)
    if mode == 5:                                    # strip
        t = np.c_[idx[:-2], idx[1:-1], idx[2:]]; t[1::2] = t[1::2][:, [1, 0, 2]]; return t
    if mode == 6:                                    # fan
        return np.c_[np.full(len(idx) - 2, idx[0]), idx[1:-1], idx[2:]]
    return np.zeros((0, 3), np.int64)                # points / lines carry no surface


def _load_gltf(path):
    js, buffers = _read_gltf_json(path)
    nodes = js.get('nodes', [])
    world = {}

    def walk(i, parent):
        world[i] = parent @ _local_matrix(nodes[i])
        for c in nodes[i].get('children', []):
            walk(c, world[i])
    scenes = js.get('scenes')
    if scenes:
        roots = scenes[js.get('scene', 0)].get('nodes', [])
    else:
        child = {c for nd in nodes for c in nd.get('children', [])}
        roots = [i for i in range(len(nodes)) if i not in child]
    for r in roots:
        walk(r, np.eye(4))
    mats = js.get('materials', [])
    order = [i for i in sorted(world) if 'mesh' in nodes[i]]
    names = _unique_names([nodes[i].get('name') or js['meshes'][nodes[i]['mesh']].get('name') or f'node{i}' for i in order])
    out = []
    for ni, (i, name) in enumerate(zip(order, names)):
        nd = nodes[i]; prims = []; block = {}
        skin = js['skins'][nd['skin']] if 'skin' in nd else None
        for k, p in enumerate(js['meshes'][nd['mesh']]['primitives']):
            att = p['attributes']
            if 'POSITION' not in att:
                continue
            key = (ni, att['POSITION'], att.get('JOINTS_0'), att.get('WEIGHTS_0'))
            if key not in block:
                P = _accessor(js, buffers, att['POSITION'], True).astype(float)
                if skin is not None and 'JOINTS_0' in att and 'WEIGHTS_0' in att:
                    P = _skin_rest(js, buffers, skin, world, att, P)
                else:
                    P = _apply(world[i], P)
                block[key] = P
            P = block[key]
            idx = _accessor(js, buffers, p['indices']).astype(np.int64) if 'indices' in p else np.arange(len(P))
            F = _triangles(p.get('mode', 4), idx).astype(np.int64)
            if np.linalg.det(world[i][:3, :3]) < 0 and skin is None:
                F = F[:, [0, 2, 1]]                  # mirrored node: glTF reverses the winding
            m = mats[p['material']].get('name') if 'material' in p and p['material'] < len(mats) else None
            prims.append(Primitive(ni, name, k, m, P, F, key))
        if prims:
            out.append((name, prims))
    return Model(path, out)


def _skin_rest(js, buffers, skin, world, att, P):
    joints = skin['joints']
    if 'inverseBindMatrices' in skin:
        ibm = _accessor(js, buffers, skin['inverseBindMatrices']).astype(float).reshape(-1, 4, 4).transpose(0, 2, 1)
    else:
        ibm = np.tile(np.eye(4), (len(joints), 1, 1))
    J = np.stack([world[j] @ ibm[k] for k, j in enumerate(joints)])
    out = np.zeros_like(P); wsum = np.zeros(len(P))
    sets = [(att['JOINTS_0'], att['WEIGHTS_0'])]
    if 'JOINTS_1' in att and 'WEIGHTS_1' in att:
        sets.append((att['JOINTS_1'], att['WEIGHTS_1']))
    for ja, wa in sets:
        jj = _accessor(js, buffers, ja).astype(np.int64); ww = _accessor(js, buffers, wa, True).astype(float)
        for c in range(jj.shape[1]):
            M = J[jj[:, c]]
            out += ww[:, c, None] * (np.einsum('nij,nj->ni', M[:, :3, :3], P) + M[:, :3, 3]); wsum += ww[:, c]
    bad = wsum <= 0
    out[~bad] /= wsum[~bad, None]
    out[bad] = P[bad]
    return out


# ------------------------------------------------------------------------------------------------------------- OBJ
def _load_obj(path):
    V = []; groups = []; cur = None; mat = None

    def start(name):
        groups.append(dict(name=name, prims=[], mats=[]))
    for line in open(path, encoding='utf8', errors='replace'):
        t = line.split()
        if not t:
            continue
        if t[0] == 'v':
            V.append([float(x) for x in t[1:4]])
        elif t[0] in ('o', 'g'):
            name = ' '.join(t[1:]) or f'part{len(groups)}'
            if t[0] == 'g' and groups and not groups[-1]['prims'] and groups[-1]['name'] == name:
                continue
            start(name); cur = None
        elif t[0] == 'usemtl':
            mat = ' '.join(t[1:]); cur = None
        elif t[0] == 'f':
            if not groups:
                start(os.path.splitext(os.path.basename(path))[0])
            g = groups[-1]
            if cur is None or g['mats'][cur] != mat:
                g['prims'].append([]); g['mats'].append(mat); cur = len(g['prims']) - 1
            ids = []
            for w in t[1:]:
                k = int(w.split('/')[0]); ids.append(k - 1 if k > 0 else len(V) + k)
            for a in range(1, len(ids) - 1):
                g['prims'][cur].append((ids[0], ids[a], ids[a + 1]))
    V = np.array(V, float).reshape(-1, 3)
    groups = [g for g in groups if any(g['prims'])]
    names = _unique_names([g['name'] for g in groups])
    out = []
    for ni, (g, name) in enumerate(zip(groups, names)):
        allf = np.concatenate([np.array(p, np.int64).reshape(-1, 3) for p in g['prims']])
        u, inv = np.unique(allf, return_inverse=True); inv = inv.reshape(allf.shape); P = V[u]; prims = []; o = 0
        for k, (p, m) in enumerate(zip(g['prims'], g['mats'])):
            n = len(p); prims.append(Primitive(ni, name, k, m, P, inv[o:o + n], (ni, 0))); o += n
        out.append((name, prims))
    return Model(path, out)


# ------------------------------------------------------------------------------------------------------------- FBX
def find_blender(blender=None):
    exe = blender or os.environ.get('HAIRWRAP_BLENDER') or shutil.which('blender')
    if not exe or not os.path.isfile(exe):
        raise InputError('reading FBX needs Blender: set "blender" in the config, the HAIRWRAP_BLENDER environment '
                         'variable, or put blender on PATH')
    return exe


def _load_fbx(path, blender):
    exe = find_blender(blender)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'blender_dump.py')
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, 'dump.npz')
        r = subprocess.run([exe, '-b', '--factory-startup', '--python', script, '--', os.path.abspath(path), out],
                           capture_output=True, text=True)
        if r.returncode != 0 or not os.path.isfile(out):
            raise InputError(f'Blender could not read {path}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')
        with np.load(out) as zf:                      # read everything so the temporary file can be removed
            z = {k: zf[k] for k in zf.files}
        meta = json.loads(str(z['meta']))
        res = []
        for ni, m in enumerate(meta):
            P = z[f'o{ni}__P']; prims = []
            for k, mat in enumerate(m['materials']):
                F = z[f'o{ni}__F{k}']
                if len(F):
                    prims.append(Primitive(ni, m['name'], k, mat, P, F.astype(np.int64), (ni, 0)))
            if prims:
                res.append((m['name'], prims))
    return Model(path, res)


# ------------------------------------------------------------------------------------------------------- selectors
def parse_selector(s):
    """"Node" | "Node#k" | "material:Name" | {"node": .., "primitive": k} | {"material": ..}"""
    if isinstance(s, dict):
        if 'material' in s:
            return dict(material=str(s['material']))
        if 'node' in s:
            return dict(node=str(s['node']), prim=None if s.get('primitive') is None else int(s['primitive']))
        raise InputError(f'part selector needs "node" or "material": {s!r}')
    if not isinstance(s, str):
        raise InputError(f'part selector must be a string or an object: {s!r}')
    if s.startswith('material:'):
        return dict(material=s[len('material:'):])
    m = re.match(r'^(.*)#(\d+)$', s)
    if m:
        return dict(node=m.group(1), prim=int(m.group(2)))
    return dict(node=s, prim=None)


def select(model, selectors, what):
    """Primitives matching the selectors, in selector order (a node expands to its primitives in file order)."""
    if isinstance(selectors, (str, dict)):
        selectors = [selectors]
    out = []
    for s in selectors:
        q = parse_selector(s); hit = []
        if 'material' in q:
            hit = [p for p in model.primitives if p.material == q['material']]
        else:
            for name, prims in model.nodes:
                if name == q['node']:
                    hit = [p for p in prims if q['prim'] is None or p.index == q['prim']]
        if not hit:
            raise InputError(f'{what}: {s!r} matches no part of {model.path}. Run "python -m hairwrap inspect" on the '
                             f'file to list its parts. Parts: {", ".join(model.node_names()[:40])}')
        out += hit
    return out


def concat(prims):
    """One (P, F): vertex blocks in first-appearance order, faces in primitive order."""
    blocks, off, Ps = {}, 0, []
    for p in prims:
        if p.key not in blocks:
            blocks[p.key] = off; Ps.append(p.P); off += len(p.P)
    if not prims:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.concatenate(Ps), np.concatenate([p.F + blocks[p.key] for p in prims])


def referenced(p):
    return p.P[np.unique(p.F)]


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]


# ----------------------------------------------------------------------------------------------------------- frame
_AX = {'x': 0, 'y': 1, 'z': 2}


def axis(v, what):
    if isinstance(v, str):
        m = re.match(r'^\s*([+-]?)\s*([xyzXYZ])\s*$', v)
        if not m:
            raise InputError(f'{what}: expected an axis like "+y" or "-z", got {v!r}')
        a = np.zeros(3); a[_AX[m.group(2).lower()]] = -1. if m.group(1) == '-' else 1.; return a
    a = np.asarray(v, float)
    if a.shape != (3,) or not np.isfinite(a).all() or np.linalg.norm(a) == 0:
        raise InputError(f'{what}: expected an axis like "+y" or a 3-vector, got {v!r}')
    return a / np.linalg.norm(a)


def frame_matrix(up, front):
    """Rows e_x, e_y, e_z: p_pipeline = M @ p_file."""
    ez = axis(up, 'up'); f = axis(front, 'front')
    if abs(ez @ f) > 1e-6:
        raise InputError(f'up {up!r} and front {front!r} must be perpendicular')
    ey = -f; ex = np.cross(ey, ez)
    return np.array([ex, ey, ez])


def to_frame(M, P):
    """M @ p for each row. A signed axis permutation is applied by copying coordinates, so it is exact."""
    P = np.asarray(P, float)
    if np.isin(M, (-1., 0., 1.)).all() and (np.abs(M).sum(0) == 1).all():
        out = np.empty_like(P)
        for i in range(3):
            j = int(np.flatnonzero(M[i])[0]); out[:, i] = P[:, j] if M[i, j] > 0 else -P[:, j]
        return out
    return P @ M.T


def from_frame(M, P):
    return to_frame(M.T, P)


# --------------------------------------------------------------------------------------------------------- writers
def write_glb(path, meshes):
    """meshes: [dict(name, P, N=None, prims=[(F, material_name_or_None)])], positions in the file frame."""
    bin_ = bytearray(); views = []; accs = []; jmeshes = []; jnodes = []; mats = []

    def add(arr, target, ctype, typ, minmax=False):
        while len(bin_) % 4:
            bin_.append(0)
        b = np.ascontiguousarray(arr).tobytes(); views.append(dict(buffer=0, byteOffset=len(bin_), byteLength=len(b), target=target))
        bin_.extend(b)
        a = dict(bufferView=len(views) - 1, componentType=ctype, count=int(len(arr)), type=typ)
        if minmax:
            a['min'] = [float(x) for x in arr.min(0)]; a['max'] = [float(x) for x in arr.max(0)]
        accs.append(a); return len(accs) - 1
    for m in meshes:
        P = np.asarray(m['P'], '<f4'); att = dict(POSITION=add(P, 34962, 5126, 'VEC3', True))
        if m.get('N') is not None:
            att['NORMAL'] = add(np.asarray(m['N'], '<f4'), 34962, 5126, 'VEC3')
        prims = []
        for F, mname in m['prims']:
            p = dict(attributes=att, indices=add(np.asarray(F, '<u4').ravel(), 34963, 5125, 'SCALAR'), mode=4)
            if mname is not None:
                if mname not in mats:
                    mats.append(mname)
                p['material'] = mats.index(mname)
            prims.append(p)
        jmeshes.append(dict(name=m['name'], primitives=prims)); jnodes.append(dict(name=m['name'], mesh=len(jmeshes) - 1))
    while len(bin_) % 4:
        bin_.append(0)
    js = dict(asset=dict(version='2.0', generator='hairwrap'), scene=0, scenes=[dict(nodes=list(range(len(jnodes))))],
              nodes=jnodes, meshes=jmeshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(bin_))])
    if mats:
        js['materials'] = [dict(name=n, pbrMetallicRoughness=dict(baseColorFactor=[.8, .8, .8, 1.])) for n in mats]
    jb = json.dumps(js, separators=(',', ':')).encode('utf8')
    jb += b' ' * ((4 - len(jb) % 4) % 4)
    with open(path, 'wb') as fh:
        fh.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(jb) + 8 + len(bin_)))
        fh.write(struct.pack('<II', len(jb), 0x4E4F534A)); fh.write(jb)
        fh.write(struct.pack('<II', len(bin_), 0x004E4942)); fh.write(bytes(bin_))


def write_obj(path, meshes):
    with open(path, 'w', encoding='utf8') as fh:
        fh.write('# hairwrap\n'); o = 1
        for m in meshes:
            fh.write(f'o {m["name"]}\n')
            for p in np.asarray(m['P'], float):
                fh.write('v %.7g %.7g %.7g\n' % tuple(p))
            N = m.get('N')
            if N is not None:
                for n in np.asarray(N, float):
                    fh.write('vn %.6g %.6g %.6g\n' % tuple(n))
            for F, _ in m['prims']:
                for a, b, c in np.asarray(F, np.int64) + o:
                    fh.write(f'f {a}//{a} {b}//{b} {c}//{c}\n' if N is not None else f'f {a} {b} {c}\n')
            o += len(m['P'])
