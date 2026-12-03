"""Stage export: the fitted hair in the target file's own frame and units.

Positions: fit[key] (reference-head units, pipeline frame) / K, mapped back through the target's up/front axes.
Normals: area-weighted, shared by vertices that coincide in the source hair, so split vertices stay smooth.
One mesh per source hair part. Writes hair.glb, hair.obj and report.json (scale, units and every stage's report).
"""
import json
import os

import numpy as np

from ..meshio import InputError, from_frame, write_glb, write_obj

STAGE_REPORTS = ['prepare', 'landmarks', 'fit', 'shell', 'face_clear', 'contact']


def run(job, key='hair_F'):
    fit = np.load(job.work('fit.npz')); T = np.load(job.work('target.npz'))
    if key not in fit.files:
        raise InputError(f'export: {key} is not in {job.work("fit.npz")} (has {[k for k in fit.files if k.startswith("hair_")]}); '
                         f'run the stage that makes it first')
    K, M = float(T['K']), T['M']
    P = fit[key] / K; H = fit['H0']; F = fit['HF_hair']; off = fit['hair_off']; names = [str(x) for x in fit['hair_names']]

    t = P[F]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    _, grp = np.unique(np.round(H, 6), axis=0, return_inverse=True); grp = grp.ravel()
    G = np.zeros((grp.max() + 1, 3))
    for c in range(3):
        np.add.at(G, grp[F[:, c]], fn)
    N = G[grp]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    PO, NO = from_frame(M, P), from_frame(M, N)

    meshes = []
    for i, name in enumerate(names):
        a, b = int(off[i]), int(off[i + 1])
        Fi = F[(F[:, 0] >= a) & (F[:, 0] < b)] - a
        meshes.append(dict(name=name, P=PO[a:b], N=NO[a:b], prims=[(Fi, 'hair')]))
    write_glb(job.work('hair.glb'), meshes)
    write_obj(job.work('hair.obj'), meshes)

    unit = float(T['unit'])
    rep = dict(key=key, K=K, unit_m=unit, target_mm_per_reference_unit=unit / K * 1000,
               vertices=int(len(P)), triangles=int(len(F)), parts=len(names),
               bbox_target_units=dict(min=PO.min(0).tolist(), max=PO.max(0).tolist()))
    for s in STAGE_REPORTS:
        p = job.work(f'{s}.json')
        if os.path.exists(p):
            rep[s] = json.load(open(p))
    json.dump(rep, open(job.work('report.json'), 'w'), indent=1)
    print('EXPORT', job.work('hair.glb'), key, 'verts', len(P), 'tris', len(F), 'bbox', PO.min(0).round(4), PO.max(0).round(4))
    return rep
