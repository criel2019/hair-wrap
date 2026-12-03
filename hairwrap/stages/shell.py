"""Stage shell: a landmark warp that also keeps the hair's height above the scalp (hair_D).

Surface-only pairs let the warp decay back toward identity away from the scalp, so where the target skull is larger the
hair volume gets squashed. Each scalp/face-grid pair near the hair is repeated on offset layers (12, 28, 50, 80 mm)
along smoothed normals (source normal on the source head, destination normal on the target head), so the warp carries
the space the hair occupies, not only the skin. Ear pairs are left out: they sit on the ear, not on skin under the hair.
Adds hair_D to fit.npz and writes shell.json.
"""
import json

import numpy as np
from scipy.spatial import cKDTree

from ..engine import LandmarkWarp, SurfaceQuery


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
    for h in (.012, .028, .050, .080):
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
    warp = LandmarkWarp(S, D, smoothing=1e-3)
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
