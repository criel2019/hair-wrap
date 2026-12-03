"""Stage contact: hair resting on the target's body (hair_E -> hair_F).

A source head usually ends in a short neck stump, so hair hanging below it has no shoulders, back or chest to lie on and
the carried hair sits inside the target's shoulders/back. settle() moves the sampled hair surface out of the skin and
the garments on it with one smooth (Laplacian-regularised) correction, along a single exit field (the negative
gradient of the blurred body occupancy, cached in the job's occupancy file, with the pockets under open garment edges
closed). Only the region below the neck rim is a contact surface: the head is excluded because hair roots sit inside the
scalp by design.
Adds hair_F to fit.npz and writes contact.json.
"""
import hashlib
import json
import os

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import splu

from ..engine import SurfaceQuery, mesh_edges, surface_samples

REACH = .045             # a garment's nearest face is trusted only this close to it
H, SIG = .006, .025      # occupancy grid cell and blur (reference-head units)
CLOSE = .018             # radius of the ball that closes pockets under open garment edges


def _clean(P, F):
    """zero-area triangles (welded duplicate corners) carry no surface; SurfaceQuery rejects them"""
    t = P[F]; a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1); return P, F[a > 1e-14]


class Body:
    """The target's skin (a closed solid, surfaces[0]) and the garments lying on it, below the neck rim."""

    def __init__(self, job, X):
        c = np.load(job.work('target.npz'))
        # the gate sits .023 below the head shell's bottom (reference-head units)
        self.Z_NECK = float(c['P'][:, 2].min()) - .023
        self.BODY = [_clean(c['body_skin__P'], c['body_skin__F'])] + \
                    [_clean(c[f'garment{i}__P'], c[f'garment{i}__F']) for i in range(int(c['n_garments']))]
        self.surfaces = [SurfaceQuery(P, F) for P, F in self.BODY]
        self._grid(job.occupancy, X)

    def query(self, p):
        """surfaces[0] is the skin, a closed solid: a point inside it leaves through the nearest skin, however deep it is.
        The rest are garment sheets lying on the skin: they push only points already outside the skin, and only nearby,
        because an open sheet's face normal says nothing about a point far behind it or beyond its edge."""
        best_q, best_n = p - [0, 0, 1.], np.tile([0, 0, 1.], (len(p), 1))
        gate = p[:, 2] < self.Z_NECK
        r = self.surfaces[0].probe(p); sd = r.signed_distance
        inside_skin = gate & (sd < 0)
        best_q[inside_skin], best_n[inside_skin] = r.location[inside_skin], r.normal[inside_skin]
        best_s = np.where(inside_skin, -np.inf, np.where(gate & (sd < REACH), sd, np.inf))
        near = gate & ~inside_skin & (sd < REACH)
        best_q[near], best_n[near] = r.location[near], r.normal[near]
        for s in self.surfaces[1:]:
            g = s.probe(p); use = gate & ~inside_skin & (np.abs(g.signed_distance) < REACH) & (g.signed_distance < best_s)
            best_q[use], best_n[use], best_s[use] = g.location[use], g.normal[use], g.signed_distance[use]
        return best_q, best_n

    def inside(self, X):
        q, n = self.query(X); d = np.einsum('ij,ij->i', X - q, n) * 1000
        m = d < -.5
        return dict(n=int(m.sum()), p95=float(np.percentile(-d[m], 95)) if m.any() else 0., max=float(-d.min()) if m.any() else 0.)

    def occ(self, p):
        """Body occupancy: inside the skin solid, or between the skin and a garment lying on it (inside the garment
        within REACH, where the nearest garment point is over a face: beside an open edge such as a neckline the sign
        of a clamped nearest point means nothing). Only below the neck rim; the head is not a contact surface."""
        r = self.surfaces[0].probe(p).signed_distance < 0
        for s in self.surfaces[1:]:
            g = s.probe(p); dq = np.linalg.norm(p - g.location, axis=1); sd = g.signed_distance
            r |= (sd < 0) & (sd > -REACH) & (-sd >= .9 * dq - 1e-4)
        return r & (p[:, 2] < self.Z_NECK)

    # exit directions come from the blurred occupancy, not from nearest faces: deep inside the shoulder girdle
    # neighbouring samples have nearest faces on opposite sides of the body, so per-sample normals disagree and the
    # pushes ratchet a strand outward by much more than its depth. The gradient of the occupancy blurred over 25 mm is
    # one smooth field that leaves the body by the short way.
    def _box(self, X):
        """the body below the neck rim, where the hair X can reach it (hair extent + .1)"""
        V = np.concatenate([P for P, _ in self.BODY]); V = V[V[:, 2] < self.Z_NECK + .07]
        lo = np.maximum(np.r_[V.min(0)[:2] - .06, V.min(0)[2]], X.min(0) - .1)
        return lo, np.r_[V.max(0)[:2] + .06, self.Z_NECK + .07]

    def _grid(self, path, X):
        """The grid file is shared by every hair on the same body (same body arrays): a cached grid that covers this
        hair's box is reused as it is; otherwise the grid is rebuilt over the union of both boxes."""
        LO, HI = self._box(X)
        sig = hashlib.sha1(b''.join(np.ascontiguousarray(a).tobytes() for P, F in self.BODY for a in (P, F))).hexdigest()
        g_ = np.load(path) if os.path.exists(path) else None
        if g_ is not None and ('body' not in g_.files or str(g_['body']) != sig):
            g_ = None                                                    # another body: start over
        if g_ is not None and float(g_['H']) == H and (g_['LO'] <= LO + 1e-9).all() and (g_['HI'] >= HI - 1e-9).all():
            O, LO = g_['O'], g_['LO']
        else:
            if g_ is not None: LO, HI = np.minimum(LO, g_['LO']), np.maximum(HI, g_['HI'])
            ax = [np.arange(LO[i], HI[i] + 1e-9, H) for i in range(3)]
            P_ = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
            O = np.concatenate([self.occ(P_[i:i + 200000]) for i in range(0, len(P_), 200000)]).reshape([len(a) for a in ax])
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            np.savez(path, O=O, LO=LO, HI=HI, H=H, body=sig)
        self.LO = LO
        # An open garment edge (an off-shoulder neckline, a hem) leaves a pocket between skin and garment that occ()
        # cannot call inside, and hair falling over the edge tucks into it: its samples get exits up through the opening
        # while their neighbours exit out through the garment, and the smooth correction settles between them. A ball
        # wider than the gap cannot enter the pocket, so a morphological closing fills it; only pocket voxels near a
        # garment are added, so concave bare skin (neck to shoulder) keeps its shape. occ_settle() is occ() plus the
        # pockets. The cache holds occ() alone; the pockets are closed on every run.
        POCKET = self._pockets(O); O = O | POCKET
        self._Of, self._near_pocket = O.astype(float), binary_dilation(POCKET).astype(float)
        self._g = np.gradient(gaussian_filter(self._Of, SIG / H), H)

    def _pockets(self, O):
        r = int(round(CLOSE / H)); b = np.linalg.norm(np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1], axis=0) <= r
        C = binary_closing(np.pad(O, r + 1), b)[(slice(r + 1, -r - 1),) * 3] & ~O
        idx = np.argwhere(C); p = self.LO + idx * H; near = np.zeros(len(p), bool)
        for s in self.surfaces[1:]: near |= np.abs(s.probe(p).signed_distance) < REACH
        C[tuple(idx[~(near & (p[:, 2] < self.Z_NECK))].T)] = False
        return C

    def occ_settle(self, p):
        r = self.occ(p); ijk = ((p - self.LO) / H).T
        m = map_coordinates(self._near_pocket, ijk, order=1, mode='constant', cval=0.) > 0
        if m.any(): r[m] |= map_coordinates(self._Of, ijk[:, m], order=1, mode='nearest') > .5
        return r

    def field(self, p):
        ijk = ((p - self.LO) / H).T
        d = -np.stack([map_coordinates(g, ijk, order=1, mode='nearest') for g in self._g], 1)
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)

    def exit_point(self, p, d, clearance):
        """first point outside the body (pockets included) along d (2 mm steps up to 0.2 m, then bisected), plus the clearance"""
        lo = np.zeros(len(p)); hi = np.full(len(p), np.nan); todo = np.arange(len(p))
        for k in range(1, 101):
            if not len(todo): break
            out = ~self.occ_settle(p[todo] + d[todo] * (k * .002)); hi[todo[out]] = k * .002; lo[todo[~out]] = k * .002; todo = todo[~out]
        hi[np.isnan(hi)] = .2
        for _ in range(4):
            m = (lo + hi) / 2; o = self.occ_settle(p + d * m[:, None]); hi = np.where(o, hi, m); lo = np.where(o, m, lo)
        return p + d * (hi + clearance)[:, None]

    def settle(self, X0, F, clearance=.002, iterations=30, w=100.):
        """Move the sampled hair surface (vertices, face centres, edge midpoints) out of the body by one smooth
        correction U of the whole hair. A sample found inside is given a fixed target, its exit along field(), and
        keeps it; U is re-solved from the original hair against all targets so far, so no push is stacked on an earlier
        one, and the loop ends when no new sample falls inside. The regulariser: a membrane term (graph Laplacian)
        makes the correction fade away from the contacts instead of extrapolating along an uncontacted strand tip
        (bending alone, L^T L, has linear fields in its null space), and bending keeps it smooth."""
        n = len(X0); S = surface_samples(F, n).tocsr(); e = mesh_edges(F)
        A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
        Lb = eye(n) - diags(1 / deg) @ A
        R = 1e-3 * eye(n) + .5 * (diags(deg) - A) + 2 * Lb.T @ Lb
        Y0 = S @ X0; T = np.zeros_like(Y0); glued = np.zeros(len(Y0), bool); X = X0.copy()
        for _ in range(iterations):
            Y = S @ X; new = ~glued & self.occ_settle(Y)
            if not new.any(): break
            T[new] = self.exit_point(Y[new], self.field(Y[new]), clearance); glued |= new
            Sa = S[glued]; X = X0 + splu((R + w * Sa.T @ Sa).tocsc()).solve(w * Sa.T @ (T[glued] - Y0[glued]))
        return X


def run(job, src_key='hair_E', out_key='hair_F'):
    f = dict(np.load(job.work('fit.npz')))
    X0 = f[src_key]
    body = Body(job, X0)
    X1 = body.settle(X0, f['HF_hair'])
    mv = np.linalg.norm(X1 - X0, axis=1) * 1000
    rep = dict(before=body.inside(X0), after=body.inside(X1), moved_vertices=int((mv > .1).sum()),
               moved_mm=dict(p95=float(np.percentile(mv[mv > .1], 95)) if (mv > .1).any() else 0., max=float(mv.max())))
    print('CONTACT', json.dumps(rep))
    f[out_key] = X1; np.savez(job.work('fit.npz'), **f)
    json.dump(rep, open(job.work('contact.json'), 'w'), indent=1)
    return rep
