"""Stage prepare: read the source and target files and bring both into the pipeline frame.

Target (target.npz), all in reference-head units (x K):
    P, F, vis, flab, n   the head shell: head-skin parts position-merged, cut at neck_cut, largest connected piece;
                         vis marks faces visible from outside (the face normal or one of four tilted rays escapes)
    eye_L, eye_R         eye/lash points of each side (split by the sign of x)
    body_skin__P/F       the whole skin (uncut) for penetration and contact
    garment{i}__P/F      worn garments the hair can rest on
    overlay__P/F         face overlays (lashes, brows, eye cards...) the bangs must stay in front of
    K                    scale from target file units into reference-head units
Source (source.npz), pipeline frame, file units:
    head__P/F            the head mesh of the hairstyle model
    eye{i}__P            eye/lash parts (when the source has them)
    hair{i}__P/F         hair parts, one per entry (default: one per remaining node)
"""
import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .. import meshio
from ..geom import merge
from ..meshio import InputError, concat, frame_matrix, natural_key, select, to_frame
from ..rays import any_hit
from ..reference import HEAD_DEPTH, HEAD_WIDTH


def comps(n, F):
    r = np.r_[F[:, 0], F[:, 1], F[:, 2]]; c = np.r_[F[:, 1], F[:, 2], F[:, 0]]
    return connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)[1]


def compact(P, F):
    u, inv = np.unique(F, return_inverse=True); return P[u], inv.reshape(F.shape)


def tilt(n):
    """The face normal and four directions tilted 37 degrees off it (per row of n)."""
    a = np.cross(n, [0, 0, 1.])
    flat = np.linalg.norm(a, axis=1) < 1e-3
    a[flat] = np.cross(n[flat], [1., 0, 0])
    a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(n, a); out = [n]
    for s in (a, -a, b, -b):
        v = n * 0.8 + s * 0.6; out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
    return out


def visible_faces(P, F, n, cen):
    vis = np.zeros(len(F), bool)
    for v in tilt(n):
        todo = np.flatnonzero(~vis)
        if not len(todo):
            break
        hit = any_hit(P, F, cen[todo] + v[todo] * 2e-5, v[todo], 1.0)
        vis[todo[~hit]] = True
    return vis


def _surface(model, M, sel, what):
    P, F = concat(select(model, sel, what))
    return to_frame(M, P), F


def prepare_target(job):
    t = job.target
    model = meshio.load(t['file'], job.blender)
    M = frame_matrix(t['up'], t['front'])

    PB, F0 = _surface(model, M, t['head_skin'], 'target.head_skin')
    P, F = merge(PB, F0)[:2]
    F = F[(P[F][:, :, 2] > t['neck_cut']).all(1)]
    if not len(F):
        raise InputError(f'target.neck_cut = {t["neck_cut"]}: no head-skin triangle lies above it (heights along '
                         f'"up" run from {P[:, 2].min():.4g} to {P[:, 2].max():.4g} in file units)')
    P, F = compact(P, F)
    lab = comps(len(P), F); big = np.bincount(lab[F[:, 0]]).argmax(); F = F[lab[F[:, 0]] == big]; P, F = compact(P, F)

    # scale into reference-head units: reference head width and depth over the target's scale parts
    PS, FS = _surface(model, M, t['scale_parts'], 'target.scale_parts')
    hd = PS[np.unique(FS)]
    K = float(np.sqrt(HEAD_WIDTH / np.ptp(hd[:, 0]) * HEAD_DEPTH / np.ptp(hd[:, 1])))
    P = P * K

    tri = P[F]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    cen = tri.mean(1)
    vis = visible_faces(P, F, n, cen)
    flab = np.ones(len(F), int)            # one skin component; the landmarks stage labels the ears it finds (79 = L, 0 = R)

    # eye points per side: every eye/lash part, split by the sign of x
    eye = {1: [], -1: []}
    for e in t['eyes']:
        Pe, Fe = _surface(model, M, [e], 'target.eyes')
        pe = Pe[np.unique(Fe)]
        for s in (1, -1):
            eye[s].append(pe[s * pe[:, 0] > 0])
    eye = {s: K * np.concatenate(v) for s, v in eye.items()}
    for s, side in ((1, 'left (+x)'), (-1, 'right (-x)')):
        if not len(eye[s]):
            raise InputError(f'target.eyes: no eye points on the {side} side; the target must face -y after its '
                             f'up/front mapping and be centred at x = 0')

    # skin and garments for penetration / contact: kept whole (uncut), scaled the same way
    skin_P, skin_F = merge(*_surface(model, M, t['body_skin'], 'target.body_skin'))[:2]
    out = dict(P=P, F=F, vis=vis, flab=flab, n=n, eye_L=eye[1], eye_R=eye[-1], K=K, neck_cut=float(t['neck_cut']),
               body_skin__P=skin_P * K, body_skin__F=skin_F, M=M, unit=t['unit'])
    for i, g in enumerate(t['garments']):
        gP, gF = merge(*_surface(model, M, g if isinstance(g, list) else [g], 'target.garments'))[:2]
        out[f'garment{i}__P'], out[f'garment{i}__F'] = gP * K, gF
    out['n_garments'] = len(t['garments'])
    oP, oF = _surface(model, M, t['face_overlays'] or t['eyes'], 'target.face_overlays')
    out['overlay__P'], out['overlay__F'] = oP * K, oF
    np.savez(job.work('target.npz'), **out)
    info = dict(K=K, head_shell=dict(vertices=len(P), faces=len(F), visible_faces=int(vis.sum())),
                eye_points=dict(L=len(eye[1]), R=len(eye[-1])), body_skin_faces=len(skin_F),
                garment_faces=[len(out[f'garment{i}__F']) for i in range(len(t['garments']))], overlay_faces=len(oF))
    print('TARGET K', round(K, 5), 'verts', len(P), 'faces', len(F), 'visible', int(vis.sum()),
          'bbox', P.min(0).round(4), P.max(0).round(4), 'eye L', eye[1].min(0).round(4), eye[1].max(0).round(4))
    return info


def prepare_source(job):
    s = job.source
    model = meshio.load(s['file'], job.blender)
    M = frame_matrix(s['up'], s['front'])
    head = select(model, s['head'], 'source.head')
    hP, hF = concat(head)
    out = dict(head__P=to_frame(M, hP), head__F=hF, M=M)
    used = {id(p) for p in head}
    for i, e in enumerate(s['eyes']):
        prims = select(model, [e], 'source.eyes'); used |= {id(p) for p in prims}
        out[f'eye{i}__P'] = to_frame(M, concat(prims)[0])
    out['n_eyes'] = len(s['eyes'])
    used |= {id(p) for p in select(model, s['exclude'], 'source.exclude')} if s['exclude'] else set()
    if s['hair']:
        parts = [(e if isinstance(e, str) else json.dumps(e), select(model, [e], 'source.hair')) for e in s['hair']]
    else:
        parts = [(name, [p for p in prims if id(p) not in used]) for name, prims in model.nodes]
        parts = sorted([(name, prims) for name, prims in parts if prims], key=lambda x: natural_key(x[0]))
    if not parts:
        raise InputError('source: no hair parts (everything is head, eyes or excluded); list them in source.hair')
    for i, (name, prims) in enumerate(parts):
        P, F = concat(prims); out[f'hair{i}__P'], out[f'hair{i}__F'] = to_frame(M, P), F
    out['hair_names'] = np.array([name for name, _ in parts])
    np.savez(job.work('source.npz'), **out)
    info = dict(head=dict(vertices=len(hP), faces=len(hF)), eye_parts=len(s['eyes']),
                hair_parts=[dict(name=name, vertices=len(out[f'hair{i}__P']), faces=len(out[f'hair{i}__F']))
                            for i, (name, _) in enumerate(parts)])
    print('SOURCE head', len(hP), 'verts,', len(s['eyes']), 'eye parts,', len(parts), 'hair parts')
    return info


def run(job):
    info = dict(target=prepare_target(job), source=prepare_source(job))
    json.dump(info, open(job.work('prepare.json'), 'w'), indent=1)
    return info
