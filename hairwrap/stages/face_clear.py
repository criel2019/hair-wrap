"""Stage face_clear: bring bang strands in front of the target's eyes, lashes and brows (hair_D -> hair_E).

For each hair vertex in front of the face skin, a ray toward the viewer (-y) that hits a face-overlay surface means the
hair is behind it; that vertex moves forward to clear it by 0.8 mm, and the shift fades out over nearby hair (12 mm)
so the strand bends smoothly. Up to three passes. Overlays: target.face_overlays (or target.eyes). Skin: the target
body skin. The search band is the reference head's (y < .02, z 1.33-1.46) moved with the eyes: the reference eye top
and front -> this target's eye top and front.
Adds hair_E to fit.npz and writes face_clear.json.
"""
import json

import numpy as np
from scipy.spatial import cKDTree

from ..rays import axis_cast
from ..reference import BAND_Y_MAX, BAND_Z_HI, BAND_Z_LO, EYE_FRONT_Y, EYE_TOP_Z

FWD = np.array([0., -1., 0.])
CLEAR, R = .0008, .012


def run(job, src_key='hair_D', out_key='hair_E'):
    S = np.load(job.work('target.npz'))
    FP, FF = S['overlay__P'], S['overlay__F']
    SP, SF = S['body_skin__P'], S['body_skin__F']
    print('front faces', len(FF), 'skin faces', len(SF))

    eye = np.r_[S['eye_L'], S['eye_R']]
    dz, dy = eye[:, 2].max() - EYE_TOP_Z, eye[:, 1].min() - EYE_FRONT_Y
    Y_MAX, Z_LO, Z_HI = BAND_Y_MAX + dy, BAND_Z_LO + dz, BAND_Z_HI + dz
    print('band y <', round(Y_MAX, 4), 'z', round(Z_LO, 4), '-', round(Z_HI, 4))

    fit = dict(np.load(job.work('fit.npz'))); X = fit[src_key].copy()

    def needed(X):
        i = np.flatnonzero((X[:, 1] <= Y_MAX) & (Z_LO < X[:, 2]) & (X[:, 2] < Z_HI))
        if not len(i):
            return {}
        i = i[~np.isfinite(axis_cast(SP, SF, X[i], FWD, .15))]       # behind the face skin: inside the head, leave it
        t = axis_cast(FP, FF, X[i], FWD, .03)
        hit = np.isfinite(t)
        return dict(zip(i[hit].tolist(), (t[hit] + CLEAR).tolist()))

    log = []
    for it in range(3):
        need = needed(X)
        log.append((len(need), max(need.values()) * 1000 if need else 0.))
        if not need:
            break
        kd = cKDTree(X)
        shift = np.zeros(len(X))
        for i, s in need.items():
            j = np.asarray(kd.query_ball_point(X[i], R), int)
            d = np.linalg.norm(X[j] - X[i], axis=1)
            shift[j] = np.maximum(shift[j], s * (1 - (d / R) ** 2) ** 2)
        X[:, 1] -= shift
    fit[out_key] = X
    np.savez(job.work('fit.npz'), **fit)
    moved = np.linalg.norm(X - fit[src_key], axis=1)
    rep = dict(passes=log, moved_vertices=int((moved > 1e-5).sum()), max_shift_mm=float(moved.max() * 1000))
    print('FACE_CLEAR', rep)
    json.dump(rep, open(job.work('face_clear.json'), 'w'), indent=1)
    return rep
