"""Ray casting against triangle meshes (NumPy, Moller-Trumbore; a triangle is hit from either side)."""
import numpy as np

FLT_EPSILON = float(np.finfo(np.float32).eps)


def any_hit(P, F, origins, dirs, tmax, eps=1e-9, tmin=1e-7, chunk=64):
    """True where the ray origins[i] + t dirs[i] hits a face with tmin <= t <= tmax (every face is tested)."""
    A = P[F[:, 0]]; E1 = P[F[:, 1]] - A; E2 = P[F[:, 2]] - A; hit = np.zeros(len(origins), bool)
    for s in range(0, len(origins), chunk):
        oo = origins[s:s + chunk, None, :]; dd = dirs[s:s + chunk, None, :]
        pv = np.cross(dd, E2[None]); det = np.einsum('rfk,fk->rf', pv, E1)
        ok = det != 0; inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        tv = oo - A[None]; u = np.einsum('rfk,rfk->rf', tv, pv) * inv
        qv = np.cross(tv, E1[None]); v = np.einsum('rk,rfk->rf', dd[:, 0], qv) * inv
        t = np.einsum('fk,rfk->rf', E2, qv) * inv
        h = ok & (u >= -eps) & (u <= 1 + eps) & (v >= -eps) & (u + v <= 1 + eps) & (t >= tmin) & (t <= tmax)
        hit[s:s + chunk] = h.any(1)
    return hit


def axis_cast(P, F, origins, direction, tmax, eps=FLT_EPSILON, chunk=256, margin=1e-6):
    """Nearest hit distance along an axis direction such as (0, -1, 0): 0 <= t < tmax, inf where nothing is hit.
    Faces whose bounding box the ray cannot reach are skipped before the exact test."""
    direction = np.asarray(direction, float); k = int(np.argmax(np.abs(direction))); sgn = np.sign(direction[k])
    a, b = [i for i in range(3) if i != k]
    tri = P[F]; lo, hi = tri.min(1), tri.max(1)
    A = tri[:, 0]; E1 = tri[:, 1] - A; E2 = tri[:, 2] - A
    origins = np.asarray(origins, float); T = np.full(len(origins), np.inf)
    for s in range(0, len(origins), chunk):
        o = origins[s:s + chunk]
        reach_lo, reach_hi = o[:, k] + min(0., sgn * tmax), o[:, k] + max(0., sgn * tmax)
        m = ((lo[None, :, a] - margin <= o[:, None, a]) & (o[:, None, a] <= hi[None, :, a] + margin) &
             (lo[None, :, b] - margin <= o[:, None, b]) & (o[:, None, b] <= hi[None, :, b] + margin) &
             (hi[None, :, k] >= reach_lo[:, None] - margin) & (lo[None, :, k] <= reach_hi[:, None] + margin))
        r, f = np.nonzero(m)
        if not len(r):
            continue
        d = np.broadcast_to(direction, (len(r), 3))
        pv = np.cross(d, E2[f]); det = (pv * E1[f]).sum(1)
        ok = det != 0; inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        tv = o[r] - A[f]; u = (tv * pv).sum(1) * inv
        qv = np.cross(tv, E1[f]); v = (d * qv).sum(1) * inv
        t = (E2[f] * qv).sum(1) * inv
        h = ok & (u >= -eps) & (u <= 1 + eps) & (v >= -eps) & (u + v <= 1 + eps) & (t >= 0) & (t < tmax)
        best = np.full(len(o), np.inf); np.minimum.at(best, r[h], t[h]); T[s:s + chunk] = best
    return T
