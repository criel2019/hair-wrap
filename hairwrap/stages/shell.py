"""Stage shell: a landmark warp that also keeps the hair's height above the scalp (hair_D).

Surface-only pairs let the warp decay back toward identity away from the scalp, so where the target skull is larger the
hair volume gets squashed. Each scalp/face-grid pair near the hair is repeated on offset layers (12, 28, 50, 80 mm)
along smoothed normals (source normal on the source head, destination normal on the target head), so the warp carries
the space the hair occupies, not only the skin. Ear pairs are left out: they sit on the ear, not on skin under the hair.
Hair farther from every pair than the outermost layer (long hair below the jaw) is pinned to the head's overall
similarity transform plus the offset the warp gives where that lock hangs from the head; hair hanging below the head
takes the crown's vertical offset instead, so the squash near the lowest pairs does not pull it up while the lock stays
joined to its root.
Adds hair_D to fit.npz and writes shell.json.
"""
import json

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from ..engine import LandmarkWarp, SurfaceQuery
from ..geom import umeyama

LAYERS = (.012, .028, .050, .080)     # offset layer heights, reference-head metres
ATTACH = .020                         # hair this close to a pair or offset point hangs from the head


def run(job):
    c = np.load(job.work('corr.npz')); f = dict(np.load(job.work('fit.npz')))
    src, dst, kind = c['src_pts'], c['dst'], c['kind']
    AP, HF, TP, TF, H0 = f['AP'], f['HF'], f['TP'], f['TF'], f['H0']
    sq, tq = SurfaceQuery(AP, HF), SurfaceQuery(TP, TF[c['tvis']])
    # a source head can keep a neck stump, so a source offset point that drops under the jaw into the neck fails its
    # check; the target head shell is cut at the neck, so the same point on the target would pass and pull side locks
    # into the neck. Target offsets are checked against the target skin with its neck and upper body instead.
    _tF = np.concatenate([f['headF'], f['upF']]); _t = f['upP'][_tF]
    _tF = _tF[np.linalg.norm(np.cross(_t[:, 1] - _t[:, 0], _t[:, 2] - _t[:, 0]), axis=1) > 1e-14]
    _tF = _tF[np.unique(np.sort(_tF, axis=1), axis=0, return_index=True)[1]]     # head and upper body overlap at the neck
    tbody = SurfaceQuery(f['upP'], _tF)

    base = np.flatnonzero(kind > 0)
    near_hair = cKDTree(H0).query(src[base])[0] < .030
    not_ear = kind[base] != 4
    base = base[near_hair & not_ear]
    ns, nd = sq.probe(src[base]).normal, tq.probe(dst[base]).normal
    # smooth both normal fields over the same 15 mm source neighbourhoods
    nb = cKDTree(src[base]).query_ball_point(src[base], .015)
    ns = np.array([ns[i].mean(0) for i in nb]); nd = np.array([nd[i].mean(0) for i in nb])
    ns /= np.linalg.norm(ns, axis=1)[:, None]; nd /= np.linalg.norm(nd, axis=1)[:, None]

    S, D, info = [src], [dst], {}
    for h in LAYERS:
        ps, pd = src[base] + h * ns, dst[base] + h * nd
        # an offset point must stay about h away from its own head on both sides; otherwise
        # normals crossed in a concave spot and the pair would fold the warp
        ok = (abs(sq.probe(ps).signed_distance - h) < .25 * h) & (abs(tbody.probe(pd).signed_distance - h) < .25 * h)
        # thin to one pair per 8 mm voxel so the dense solve stays small
        key = np.floor(ps[ok] / .008).astype(int)
        _, first = np.unique(key, axis=0, return_index=True)
        idx = np.flatnonzero(ok)[first]
        S.append(ps[idx]); D.append(pd[idx]); info[f'{int(h*1000)}mm'] = int(len(idx))
    S, D = np.concatenate(S), np.concatenate(D)
    # Long hair below the jaw has no pair near it, so the thin-plate warp would carry the vertical squash of the lowest
    # pairs and its affine term down the whole length and pull the hair up. Hair farther from every pair and offset point
    # than the outermost layer, thinned to one vertex per 15 mm voxel, becomes extra pairs of the same warp. Its target
    # is the head's overall similarity G (Umeyama fit to all part-to-part pairs) plus the offset W(q) - G(q) the plain
    # warp gives at the hair that hangs from the head, carried down each lock by a harmonic extension over the hair
    # graph (mesh edges plus links between vertices within 8 mm, weight 1/length), so a lock stays joined to its root
    # and a bun or ponytail keeps its distance from the head. A lock with no attached vertex takes the nearby offsets.
    # The lowest pairs (nape, jaw) take the target's shorter back of the head as an upward pull, and handing that on
    # down each lock lifted long hair about 2 cm. So far hair hanging below the lowest hair-growing pair takes the
    # vertical offset of the attached hair on the upper half of those pairs (the crown) and keeps its scaled drop from
    # there; far hair above their median height (buns, top knots) keeps the value carried from its root, and between
    # the two the vertical offset blends linearly with height. The horizontal offset still comes down each lock.
    gs, gR, gt = umeyama(src, dst)
    G = lambda p: gs * p @ gR.T + gt
    d_S = cKDTree(S).query(H0)[0]
    far = np.flatnonzero(d_S > LAYERS[-1])
    _, first = np.unique(np.floor(H0[far] / .015).astype(int), axis=0, return_index=True)
    anc = far[first]; info['far_anchors'] = int(len(anc))
    n = len(H0); att = d_S < ATTACH; off = np.zeros((n, 3))
    if len(anc) and att.any():
        off[att] = LandmarkWarp(S, D, smoothing=1e-3)(H0[att]) - G(H0[att])
        Fh = f['HF_hair']
        e = np.r_[Fh[:, [0, 1]], Fh[:, [1, 2]], Fh[:, [2, 0]], cKDTree(H0).query_pairs(.008, output_type='ndarray')]
        e = np.unique(np.sort(e, 1), axis=0); e = e[e[:, 0] != e[:, 1]]
        w = 1 / np.maximum(np.linalg.norm(H0[e[:, 0]] - H0[e[:, 1]], axis=1), 1e-5)
        A = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        _, lab = connected_components(A, directed=False)
        has = np.zeros(lab.max() + 1, bool); has[lab[att]] = True
        free = ~att & has[lab]
        L = (diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
        off[free] = spsolve(L[free][:, free].tocsc(), -(L[free][:, att] @ off[att]))
        lone = ~has[lab]
        if lone.any():
            dd, ii = cKDTree(H0[att]).query(H0[lone], k=min(64, int(att.sum())))
            dd, ii = dd.reshape(len(dd), -1), ii.reshape(len(ii), -1)
            ww = np.exp(-(dd - dd[:, :1]) / .010)
            off[lone] = (ww[:, :, None] * off[att][ii]).sum(1) / ww.sum(1)[:, None]
        zb = src[base][:, 2]; top = att & (H0[:, 2] > np.median(zb))
        if top.any():
            crown = off[top, 2].mean(); zhi, zlo = np.median(zb), zb.min()
            w = np.clip((zhi - H0[far, 2]) / max(zhi - zlo, 1e-6), 0, 1)
            off[far, 2] = (1 - w) * off[far, 2] + w * crown; info['crown_off_z_mm'] = float(crown * 1000)
    warp = LandmarkWarp(np.concatenate([S, H0[anc]]), np.concatenate([D, G(H0[anc]) + off[anc]]), smoothing=1e-3)
    hair_D = warp(H0)
    res = np.linalg.norm(warp(S) - D, axis=1) * 1000

    # height above scalp: source hair over the source head vs moved hair over the target head
    head = SurfaceQuery(f['headP'], f['headF'])
    ds, dA, dD = sq.probe(H0).signed_distance, head.probe(f['hair_A']).signed_distance, head.probe(hair_D).signed_distance
    out = ds > .003
    rep = dict(layers=info, pairs=int(len(S)), pair_residual_mm=dict(mean=float(res.mean()), max=float(res.max())),
               height_ratio_A=float(np.median(dA[out] / ds[out])), height_ratio_D=float(np.median(dD[out] / ds[out])),
               inside_head_A=int((dA < -.0005).sum()), inside_head_D=int((dD < -.0005).sum()),
               inside_src_head=int((ds < -.0005).sum()))
    print(json.dumps(rep))
    f['hair_D'] = hair_D; np.savez(job.work('fit.npz'), **f)
    json.dump(rep, open(job.work('shell.json'), 'w'), indent=1)
    return rep
