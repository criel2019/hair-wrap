"""Stage fit: fit the source head surface onto the target head shell, then carry the hair along.

The landmark-warped source head (corr.npz Q2) is pulled onto the visible target shell by a smooth surface fit (two
passes, smoothness 30 then 8) that keeps every correspondence. Where the source surface faces the same way as nearby
target skin it is attracted to it; recesses, rims and the bottom rim are left to the landmarks.
Three hair carriers:
    hair_A   the landmark warp alone
    hair_B   the local motion of the fitted head (smooth transfer, 24 neighbours)
    hair_C   hair_B near the head, blending into hair_A between 15 and 40 mm from the source head
Writes fit.npz and fit.json (fit history, landmark error, penetration of each carrier into the head and upper body).
"""
import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from ..engine import LandmarkWarp, SurfaceQuery, fit_surface, transfer_smooth, vertex_normals


def run(job):
    d = np.load(job.work('corr.npz'))
    AP, HF, Q2, TP, TF, tvis = d['AP'], d['HF'], d['Q2'], d['TP'], d['TF'], d['tvis']
    sf, sb, dst = d['src_face'], d['src_bary'], d['dst']
    s_, R_, t_ = d['sim'][0], d['sim'][1:10].reshape(3, 3), d['sim'][10:]
    SIM = lambda p: s_ * p @ R_.T + t_
    n, m = len(AP), len(sf)
    C = coo_matrix((sb.ravel(), (np.repeat(np.arange(m), 3), HF[sf].ravel())), shape=(m, n)).tocsr()

    # ---------------------------------------------------------------- target: outer head shell (visible faces)
    target = SurfaceQuery(TP, TF[tvis])
    z_bot = TP[:, 2].min()

    def attraction(Q):
        """1 where the source surface faces the same way as nearby target skin; 0 in recesses, rims and below the head."""
        hit = target.probe(Q); vn = vertex_normals(Q, HF)
        w = ((hit.distance < .010) & (np.einsum('ij,ij->i', vn, hit.normal) > .5)).astype(float)
        return w * np.clip((Q[:, 2] - z_bot - .004) / .015, 0, 1)

    def surf_stats(Q, w):
        dist = target.probe(Q).distance[w > 0] * 1000
        return dict(n=int((w > 0).sum()), p50=float(np.median(dist)), p95=float(np.percentile(dist, 95)), max=float(dist.max()))

    q, hist = Q2.copy(), []
    for smooth in (30., 8.):
        w = attraction(q)
        q, h = fit_surface(AP, HF, q, C, dst, target, iterations=20, attraction=.2, landmark_weight=200.,
                           method='smooth', smoothness=smooth, attraction_weights=w)
        hist.append(dict(smoothness=smooth, steps=len(h), landmark_max_mm=h[-1]['landmark_max'] * 1000, surface=surf_stats(q, w)))
    fitted = q
    lm = np.linalg.norm(C @ fitted - dst, axis=1) * 1000
    print('fit', json.dumps(hist))
    print('landmarks mm mean %.2f p95 %.2f max %.2f' % (lm.mean(), np.percentile(lm, 95), lm.max()))
    w_final = attraction(fitted)
    print('landmark-warp-only surface', surf_stats(Q2, w_final), ' fitted', surf_stats(fitted, w_final))

    # target coverage: how far each visible target vertex is from the fitted source head (scalp gaps show here)
    tv = np.unique(TF[tvis]); cov = SurfaceQuery(fitted, HF).probe(TP[tv]).distance * 1000
    print('target->fitted coverage mm p50 %.2f p95 %.2f max %.2f' % (np.median(cov), np.percentile(cov, 95), cov.max()))

    # ---------------------------------------------------------------- hair
    raw = np.load(job.work('source.npz'))
    names = [str(x) for x in raw['hair_names']]
    parts = [(SIM(raw[f'hair{i}__P']), raw[f'hair{i}__F']) for i in range(len(names))]
    H0 = np.concatenate([p for p, _ in parts]); off = np.cumsum([0] + [len(p) for p, _ in parts])
    HFall = np.concatenate([f + o for (_, f), o in zip(parts, off[:-1])])

    c0 = (TP.min(0) + TP.max(0)) / 2; sc0 = .2
    nrm = lambda p: (p - c0) / sc0; den = lambda p: p * sc0 + c0
    W2 = LandmarkWarp(nrm(d['src_pts']), nrm(dst), smoothing=1e-3)
    hair_A = den(W2(nrm(H0)))                                  # A: landmark warp only
    hair_B = transfer_smooth(H0, AP, fitted, neighbors=24)     # B: local motion of the fitted head carrier
    dhead = cKDTree(AP).query(H0)[0]
    t = np.clip((dhead - .015) / .025, 0, 1)[:, None]          # near the head follow the carrier, far strands the warp
    hair_C = (1 - t) * hair_B + t * hair_A

    # ---------------------------------------------------------------- penetration (head + upper body)
    # the target skin: the head part is everything above the head shell's bottom; the upper body is the band from
    # 0.2 below it up to just above it (+.046), in reference-head units
    S_ = np.load(job.work('target.npz')); BA, BF = S_['body_skin__P'], S_['body_skin__F']; z0 = S_['P'][:, 2].min()
    hP, hF = BA, BF[(BA[BF][:, :, 2] > z0 - .002).all(1)]
    up = BF[(BA[BF][:, :, 2] > z0 - .20).all(1) & (BA[BF][:, :, 2] < z0 + .046).all(1)]
    head = SurfaceQuery(hP, hF)
    body = SurfaceQuery(BA, up)
    src_head = SurfaceQuery(AP, HF)

    def pen(X, q_):
        sd = q_.probe(X).signed_distance * 1000
        return dict(n=int((sd < -.5).sum()), p99=float(-np.percentile(sd, 1)), max=float(max(0, -sd.min())))

    report = dict(source_in_source_head=pen(H0, src_head))
    for lab, X in (('A', hair_A), ('B', hair_B), ('C', hair_C)):
        report[lab] = dict(head=pen(X, head), body=pen(X, body))
    print('penetration (vertices deeper than 0.5 mm / p99 / max mm)', json.dumps(report))

    np.savez(job.work('fit.npz'), AP=AP, HF=HF, Q2=Q2, fitted=fitted, w=w_final, H0=H0, HF_hair=HFall, hair_off=off,
             hair_names=np.array(names), hair_A=hair_A, hair_B=hair_B, hair_C=hair_C, TP=TP, TF=TF,
             headP=hP, headF=hF, upP=BA, upF=up)
    rep = dict(fit=hist, landmarks_mm=dict(mean=float(lm.mean()), max=float(lm.max())), penetration=report)
    json.dump(rep, open(job.work('fit.json'), 'w'), indent=1)
    print('saved', job.work('fit.npz'))
    return rep
