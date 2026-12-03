"""Stage landmarks: dense correspondences from the source head onto the target head shell.

The source head is aligned to the target by a similarity (eyes, crown, back of the head, nose), then the same rules run
on both heads and pair part with part:
    semantic    midline profile (bridge, nose, mouth, chin) and eye corners/top/bottom
    face grid   front rays on a grid laid out from the eyes, nose, mouth and chin levels
    ears        each ear is found on both heads (thin flap + raised auricle) and paired ear to ear over its side-view
                outline: top with top, front with front, lobe with lobe, back with back, outer and cranial surface
    dome        rays from a centre between the ears over the skull, in two passes (similarity-aligned, then warped)
Writes corr.npz (pairs, the aligned and warped source head, the target shell with its ears labelled) and
markers.json (the same pairs, editable; pass it back as source.markers to use hand-edited pairs).
"""
import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, Delaunay
from scipy.spatial import cKDTree as _KD

from ..engine import LandmarkWarp, SurfaceQuery
from ..geom import face_normals, merge, raycast, umeyama
from ..meshio import InputError

FRONT = np.array([0., 1., 0.])          # rays travel +y (character faces -y)


class OutlineOrder(Exception):
    """An ear's side-view outline extremes coincide (raised by ear_outline, answered with polar anchors)."""


def vnormals(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); n = np.zeros_like(P)
    for k in range(3): np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def eye_boxes(pts_by_side):
    out = {}
    for s, p in pts_by_side.items():
        out[s] = dict(corner=p[np.argmax(s*p[:, 0])], xin=np.abs(p[:, 0]).min(), xout=np.abs(p[:, 0]).max(), zb=p[:, 2].min(), zt=p[:, 2].max(),
                      c=np.r_[(p[:, 0].min()+p[:, 0].max())/2, p[:, 1].mean(), (p[:, 2].min()+p[:, 2].max())/2])
    return out


def bary_of(tri, p):
    v0, v1, v2 = tri[1] - tri[0], tri[2] - tri[0], p - tri[0]
    d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
    den = d00*d11 - d01*d01; b1 = (d11*d20 - d01*d21)/den; b2 = (d00*d21 - d01*d20)/den
    return np.clip(np.r_[1 - b1 - b2, b1, b2], 0, 1) / np.clip(np.r_[1 - b1 - b2, b1, b2], 0, 1).sum()


def front_rays(P, F, xz):
    xz = np.atleast_2d(xz); o = np.c_[xz[:, 0], np.full(len(xz), -5.), xz[:, 1]]
    T, FI, B, pts = raycast(P, F, o, np.tile(FRONT, (len(xz), 1)))
    return FI, B, pts


def profile_landmarks(P, F, FN, eb):
    """Midline front profile: bridge, nose tip, mouth, chin. A miss, or a hit more than 20 mm behind the last front hit,
    breaks the front. The break is the neck (chin = last front hit) only if the front does not come back within one
    face height (eye centre down to the break); otherwise it is a gap such as an open mouth and the scan goes on.
    The mouth is the middle of the longest gap between nose and chin. No surface lies there, so the mouth pair is
    dropped and the mouth only sets the face-grid level. Without such a gap the mouth is the most downward-facing
    front point between nose and chin."""
    zc = (eb[1]['c'][2] + eb[-1]['c'][2]) / 2; step = .0005
    zs = np.arange(zc, P[:, 2].min() - 1e-4, -step)
    FI, B, pts = front_rays(P, F, np.c_[np.zeros(len(zs)), zs])
    front = np.zeros(len(zs), bool); front[0] = FI[0] >= 0
    chin = None; last = 0; gaps = []
    for i in range(1, len(zs)):
        if FI[i] >= 0 and pts[i, 1] - pts[last, 1] <= .02:
            if i > last + 1: gaps.append((last, i))
            front[i] = True; last = i; continue
        end = min(last + 1 + int(round((zc - zs[last]) / step)), len(zs))
        nxt = np.arange(i, end)
        if not ((FI[nxt] >= 0) & (pts[nxt, 1] - pts[last, 1] <= .02)).any():
            chin = last; break
    if chin is None: chin = last
    nose = int(np.argmin(np.where(front[:chin+1], pts[:chin+1, 1], np.inf)))
    span = zs[nose] - zs[chin]
    inband = lambda z: (z < zs[nose] - .15*span) & (z > zs[chin] + .15*span)
    gaps = [(a, b) for a, b in gaps if inband((zs[a] + zs[b]) / 2)]
    if gaps:
        a, b = max(gaps, key=lambda g: g[1] - g[0])
        mouth = (-1, B[(a + b) // 2], (pts[a] + pts[b]) / 2); zmouth = (zs[a] + zs[b]) / 2
    else:
        band = np.flatnonzero(inband(zs) & front)
        m = band[np.argmin(FN[FI[band], 2])]
        mouth = (FI[m], B[m], pts[m]); zmouth = zs[m]
    out = dict(bridge=(FI[0], B[0], pts[0]), nose=(FI[nose], B[nose], pts[nose]),
               mouth=mouth, chin=(FI[chin], B[chin], pts[chin]))
    return out, zs[chin], zs[nose], zc, zmouth


def closed_eye_points(P, F, reg):
    """Sculpted closed eye: concave crease edges (lid line, upper fold, lower lid edge) in the window. The lid line
    (crease rows around the median height) gives the inner/outer corners; the folds within that span give top/bottom."""
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-20
    fc = P[F].mean(1)
    E = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1); fi = np.tile(np.arange(len(F)), 3)
    o = np.lexsort(E.T[::-1]); E, fi = E[o], fi[o]
    same = (E[1:] == E[:-1]).all(1); a, b, e = fi[:-1][same], fi[1:][same], E[:-1][same]
    ang = np.degrees(np.arccos(np.clip((fn[a]*fn[b]).sum(1), -1, 1)))
    concave = ((fc[b] - fc[a])*fn[a]).sum(1) > 0
    mid = P[e].mean(1); out = {}
    for s in (1, -1):
        m = (s*mid[:, 0] > reg['x'][0]) & (s*mid[:, 0] < reg['x'][1]) & (mid[:, 2] > reg['z'][0]) & (mid[:, 2] < reg['z'][1]) \
            & (mid[:, 1] < reg['y']) & concave & (ang > 25)
        c = mid[m]
        if not len(c):
            raise InputError(f'source.closed_eyes: no lid crease found in the window on the '
                             f'{"left (+x)" if s > 0 else "right (-x)"} side; widen x/z or raise y')
        lid = c[np.abs(c[:, 2] - np.median(c[:, 2])) < .008]
        xa, xb = np.abs(lid[:, 0]).min(), np.abs(lid[:, 0]).max()
        out[s] = np.r_[lid, c[(np.abs(c[:, 0]) >= xa) & (np.abs(c[:, 0]) <= xb)]]
    return out


def rough_points(P, eb, x0):
    zc = (eb[1]['c'][2] + eb[-1]['c'][2]) / 2; he = abs(eb[1]['c'][0] - eb[-1]['c'][0]) / 2
    crown = P[np.argmax(P[:, 2])]
    up = P[:, 2] > zc; back = P[up][np.argmax(P[up, 1])]
    m = (np.abs(P[:, 0] - x0) < .25*he) & (P[:, 2] < zc) & (P[:, 2] > zc - 1.5*he)
    nose = P[m][np.argmin(P[m, 1])]
    return np.array([eb[1]['c'], eb[-1]['c'], crown, back, nose])


# ------------------------------------------------------------------ semantic landmarks (same rules, both heads)
def semantic(P, F, FN, eb, ear_vids):
    L = {}
    prof, zchin, znose, zc, zmouth = profile_landmarks(P, F, FN, eb)
    L.update(prof)
    for s in (1, -1):
        e = eb[s]; w = e['xout'] - e['xin']; h = e['zt'] - e['zb']; xc = s*(e['xin'] + e['xout'])/2; zm = (e['zt'] + e['zb'])/2
        q = {'eye_in': (s*(e['xin'] - .15*w), zm), 'eye_out': (s*(e['xout'] + .15*w), zm),
             'eye_top': (xc, e['zt'] + .25*h), 'eye_bot': (xc, e['zb'] - .5*(e['zb'] - znose))}
        FI, B, pts = front_rays(P, F, np.array(list(q.values())))
        for (k, _), fi, b, p in zip(q.items(), FI, B, pts):
            L[f'{k}_{"L" if s > 0 else "R"}'] = (fi, b, p)
        # outer eye corner: nearest skin to the outermost eye-part point (a front ray slides past a narrow face)
        loc = SurfaceQuery(P, F).probe(e['corner'][None])
        fi = int(loc.face[0]); tri = P[F[fi]]; b = bary_of(tri, loc.location[0])
        L[f'eye_out_{"L" if s > 0 else "R"}'] = (fi, b, loc.location[0])
        # ears: paired part to part over the whole ear below, not by single extreme vertices
    return L, dict(zchin=zchin, znose=znose, zc=zc, zmouth=zmouth)


def find_ears(P, F, VN, eb, zchin):
    """Thin lateral flaps = ears (ray along -normal exits within a few mm)."""
    zt = max(eb[1]['zt'], eb[-1]['zt'])
    res = {}
    for s in (1, -1):
        band = (P[:, 2] > zchin) & (P[:, 2] < zt + .01)
        ext = (s*P[band, 0]).max()
        cand = np.flatnonzero(band & (s*P[:, 0] > .75*ext) & (P[:, 1] > eb[s]['c'][1]))
        T, FI, B, pts = raycast(P, F, P[cand] - VN[cand]*1e-5, -VN[cand])
        thin = cand[T < .012]
        e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; m = np.isin(e, thin).all(1); e = e[m]
        g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(P), len(P)))
        _, lab = connected_components(g, directed=False)
        if not len(thin):
            raise InputError(f'no ear found on the {"left (+x)" if s > 0 else "right (-x)"} side of a head: the head '
                             f'must face -y after its up/front mapping, with its ears beside the eyes')
        ls, cnt = np.unique(lab[thin], return_counts=True); big = ls[np.argmax(cnt)]
        seed = thin[lab[thin] == big]
        res[s] = whole_ear(P, F, seed, s)
        print('ear', s, 'cand', len(cand), 'thin', len(thin), 'seed', len(seed), 'whole ear', len(res[s]),
              'yz extent mm', np.round((P[res[s], 1:].max(0) - P[res[s], 1:].min(0))*1000, 1))
    return res


def _components(F, sel, n):
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; e = e[np.isin(e, sel).all(1)]
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]


def whole_ear(P, F, seed, s, core_rise=.004, keep_rise=.0005, pad=.0015):
    """The thin-flap test only finds the helix rim. The whole auricle is what stands out from the skull side:
    fit the skull side (quadratic x(y,z), trimmed) on a ring just outside the rim, take the strongly raised
    part connected to the rim as the core, and keep the raised vertices inside the core's side-view outline."""
    sp = P[seed]; c = (sp.min(0) + sp.max(0)) / 2; R = np.hypot(sp[:, 1] - c[1], sp[:, 2] - c[2]).max()
    tri = P[F]; fc = tri.mean(1); fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); ar = np.linalg.norm(fn, axis=1) / 2
    fn = fn / np.maximum(2*ar, 1e-20)[:, None]; frho = np.hypot(fc[:, 1] - c[1], fc[:, 2] - c[2])
    fsel = np.flatnonzero((s*fn[:, 0] > .3) & (frho > 1.1*R) & (frho < 1.9*R) & (s*fc[:, 0] > s*c[0] - .03))
    rng = np.random.default_rng(0); n = 4000
    fi = rng.choice(fsel, n, p=ar[fsel] / ar[fsel].sum()); u = rng.random((n, 2)); u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
    X = tri[fi, 0] + u[:, :1]*(tri[fi, 1] - tri[fi, 0]) + u[:, 1:]*(tri[fi, 2] - tri[fi, 0])
    B = lambda q: np.c_[np.ones(len(q)), q - c[1:], (q - c[1:])**2, (q[:, 0] - c[1])*(q[:, 1] - c[2])]
    fit = np.ones(n, bool)
    for _ in range(8):                                   # trim the ear itself and hollows out of the skull fit
        coef = np.linalg.lstsq(B(X[fit, 1:]), s*X[fit, 0], rcond=None)[0]
        r = s*X[:, 0] - B(X[:, 1:]) @ coef; fit = (r < .001) & (r > -.005)
    up = s*P[:, 0] - B(P[:, 1:]) @ coef
    zone = (np.hypot(P[:, 1] - c[1], P[:, 2] - c[2]) < 1.6*R) & (s*P[:, 0] > s*c[0] - .03)
    cand = np.flatnonzero(zone & (up > core_rise)); lab = _components(F, cand, len(P))
    core = np.union1d(cand[np.isin(lab[cand], np.unique(lab[np.intersect1d(cand, seed)]))], seed)
    q = P[core, 1:]; hv = q[ConvexHull(q).vertices]; m = hv.mean(0); d = hv - m
    inside = Delaunay(m + d*(1 + pad/np.linalg.norm(d, axis=1))[:, None]).find_simplex(P[:, 1:]) >= 0
    sel = np.flatnonzero(zone & inside & (up > keep_rise)); lab = _components(F, sel, len(P))
    return np.union1d(sel[np.isin(lab[sel], np.unique(lab[np.intersect1d(sel, core)]))], core)


# ------------------------------------------------------------------ ears: part-to-part pairs
# An ear is paired with the ear: top with top, front attachment with front attachment, lobe with lobe, back edge
# with back edge, concha with concha. The skin around it keeps its own dome / face-grid pairs and the warp carries
# it along with the ear. The same rule on both heads: side-view (yz) silhouette of the ear faces, its outline
# parameterised by arc length between the extremes t = 0 top, 1 front, 2 bottom, 3 back; points at fractions RHO of
# the way from the silhouette centre to the outline, taken on the outer ear surface (first hit of a ray from outside).
NANG = 64
RHO = np.array([.25, .45, .6, .72, .82, .9, .96])
RHO_STEP = np.array([4, 2, 1, 1, 1, 1, 1])        # inner rings use every 4th / 2nd outline sample
PIX = 2e-4


def edges_of(F):
    return np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]


def face_components(F, fmask):
    idx = np.flatnonzero(fmask); sub = F[idx]
    e = np.sort(edges_of(sub), 1); fid = np.tile(np.arange(len(sub)), 3)
    o = np.lexsort((e[:, 1], e[:, 0])); e, fid = e[o], fid[o]
    same = (e[1:] == e[:-1]).all(1)
    g = coo_matrix((np.ones(same.sum()), (fid[:-1][same], fid[1:][same])), shape=(len(sub), len(sub)))
    return idx, connected_components(g, directed=False)[1]


def ear_faces(P, F, ev):
    """Faces of the segmented ear, with the small holes inside it filled."""
    fe = np.isin(F, ev).all(1)
    idx, lab = face_components(F, ~fe); big = np.bincount(lab).argmax()
    lo, hi = P[ev].min(0) - .002, P[ev].max(0) + .002
    for L in np.unique(lab):
        if L == big: continue
        f = idx[lab == L]; v = P[np.unique(F[f])]
        if (v >= lo).all() and (v <= hi).all(): fe[f] = True
    return fe


def bary_vec(P, F, face, p):
    a, b, c = P[F[face, 0]], P[F[face, 1]], P[F[face, 2]]
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0*v0).sum(-1), (v0*v1).sum(-1), (v1*v1).sum(-1)
    d20, d21 = (v2*v0).sum(-1), (v2*v1).sum(-1); dn = d00*d11 - d01*d01
    v = (d11*d20 - d01*d21)/dn; w = (d00*d21 - d01*d20)/dn
    Bc = np.clip(np.c_[1-v-w, v, w], 0, 1); return Bc / Bc.sum(1, keepdims=True)


def side_silhouette(P, Fe):
    """Filled side-view (yz) mask of the faces Fe: grid origin and mask."""
    from scipy.ndimage import binary_fill_holes, binary_closing
    tri = P[Fe][:, :, 1:]; lo = tri.reshape(-1, 2).min(0) - 4*PIX
    n = np.ceil((tri.reshape(-1, 2).max(0) + 4*PIX - lo) / PIX).astype(int) + 1
    mask = np.zeros(n, bool)
    for t in tri:
        i0 = np.floor((t.min(0) - lo) / PIX).astype(int); i1 = np.ceil((t.max(0) - lo) / PIX).astype(int) + 1
        gy, gz = np.meshgrid(lo[0] + PIX*np.arange(i0[0], i1[0]), lo[1] + PIX*np.arange(i0[1], i1[1]), indexing='ij')
        e1, e2 = t[1] - t[0], t[2] - t[0]; dn = e1[0]*e2[1] - e1[1]*e2[0]
        if abs(dn) < 1e-14: continue
        qy, qz = gy - t[0][0], gz - t[0][1]
        u = (qy*e2[1] - qz*e2[0]) / dn; v = (e1[0]*qz - e1[1]*qy) / dn
        mask[i0[0]:i1[0], i0[1]:i1[1]] |= (u >= -1e-3) & (v >= -1e-3) & (u + v <= 1 + 1e-3)
    return lo, binary_fill_holes(binary_closing(mask, iterations=2))


def ear_outline(P, Fe, nang=720, polar=False):
    """Silhouette centre (y, z) and NANG outline points at t = k*4/NANG (0 top, 1 front, 2 bottom, 3 back).
    Anchors are the outline extremes; polar=True takes the outline points straight above / in front of / below / behind
    the centre instead (used for both ears of a side when an ear's extremes coincide, e.g. a tilted ear whose
    front-bottom corner is both the most frontal and the lowest point)."""
    lo, mask = side_silhouette(P, Fe)
    c = lo + PIX*np.argwhere(mask).mean(0)
    A = np.arange(nang) * 2*np.pi/nang; r = np.arange(0, PIX*max(mask.shape), PIX/2)
    Y = c[0] + np.cos(A)[:, None]*r[None]; Z = c[1] + np.sin(A)[:, None]*r[None]
    iy = np.round((Y - lo[0]) / PIX).astype(int); iz = np.round((Z - lo[1]) / PIX).astype(int)
    ok = (iy >= 0) & (iy < mask.shape[0]) & (iz >= 0) & (iz < mask.shape[1])
    ins = np.zeros_like(ok); ins[ok] = mask[iy[ok], iz[ok]]
    rout = np.array([r[np.flatnonzero(m).max()] for m in ins])
    O = c + rout[:, None]*np.c_[np.cos(A), np.sin(A)]      # angle grows back -> top -> front -> bottom
    it, ifr, ibo, iba = int(np.argmax(O[:, 1])), int(np.argmin(O[:, 0])), int(np.argmin(O[:, 1])), int(np.argmax(O[:, 0]))
    if polar: it, ifr, ibo, iba = nang // 4, nang // 2, 3*nang // 4, 0
    O = np.roll(O, -it, 0); pf, pb, pk = (ifr - it) % nang, (ibo - it) % nang, (iba - it) % nang
    if not 0 < pf < pb < pk < nang:
        raise OutlineOrder(('ear outline anchor order', pf, pb, pk))
    Oc = np.r_[O, O[:1]]; seg = np.linalg.norm(np.diff(Oc, axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]
    anc = cum[[0, pf, pb, pk, nang]]
    t = np.arange(NANG) * 4. / NANG; q = np.floor(t).astype(int)
    s_len = anc[q] + (t - q) * (anc[q + 1] - anc[q])
    j = np.clip(np.searchsorted(cum, s_len, 'right') - 1, 0, nang - 1); w = (s_len - cum[j]) / seg[j]
    return c, Oc[j] + w[:, None]*(Oc[j + 1] - Oc[j])


def ear_points(P, F, fmask, s, polar=False):
    """Outer-surface points of one ear at (t, rho): global face id (-1 = no hit) and point."""
    gid = np.flatnonzero(fmask); Fe = F[gid]
    c, O = ear_outline(P, Fe, polar=polar)
    yz = c[None, None] + RHO[None, :, None]*(O[:, None] - c[None, None])          # NANG x NRHO x 2
    x0 = s*(s*P[np.unique(Fe), 0]).max() + s*.05
    o = np.c_[np.full(yz.shape[0]*yz.shape[1], x0), yz.reshape(-1, 2)]
    T, FI, B, pts = raycast(P, Fe, o, np.tile([-s, 0., 0.], (len(o), 1)))
    fc = np.where(FI >= 0, gid[np.maximum(FI, 0)], -1)
    return fc.reshape(yz.shape[:2]), pts.reshape(yz.shape[:2] + (3,)), c, O


def ear_back_points(P, F, fmask, skin, s, c, O, front):
    """Back (cranial) surface of the same ear at the same (t, rho): from the skin under the ear, the first ear face
    outward. -1 where there is no skin under that point or the ear lies on the skin (no back surface apart from the
    outer one)."""
    yz = (c[None, None] + RHO[None, :, None]*(O[:, None] - c[None, None])).reshape(-1, 2); n = len(yz)
    x0 = s*(s*P[np.unique(F[fmask]), 0]).max() + s*.05
    _, FS, _, ps = raycast(P, F[skin], np.c_[np.full(n, x0), yz], np.tile([-s, 0., 0.], (n, 1)))
    ok = (FS >= 0) & (s*ps[:, 0] > 0)
    gid = np.flatnonzero(fmask)
    _, FI, _, pb = raycast(P, F[gid], ps + [s*2e-4, 0, 0], np.tile([s, 0., 0.], (n, 1)))
    ok &= (FI >= 0) & (s*(front.reshape(-1, 3)[:, 0] - pb[:, 0]) > 1e-3)
    fc = np.where(ok, gid[np.maximum(FI, 0)], -1)
    return fc.reshape(front.shape[:2]), pb.reshape(front.shape)


# ------------------------------------------------------------------ face grid (semantic piecewise parameterisation)
def levels(eb, lv):
    xl = {s: np.array([0, eb[s]['xin'], (eb[s]['xin']+eb[s]['xout'])/2, eb[s]['xout'],
                       eb[s]['xout'] + .6*(eb[s]['xout']-eb[s]['xin'])]) for s in (1, -1)}
    zb = (eb[1]['zb']+eb[-1]['zb'])/2; zt = (eb[1]['zt']+eb[-1]['zt'])/2
    zl = np.array([lv['zchin'], lv['zmouth'], lv['znose'], zb, (zb+zt)/2, zt, zt + .6*(zt-zb)])
    return xl, zl


def face_grid(P, F, FN, eb, lv):
    xl, zl = levels(eb, lv); xz = []; key = []
    for u in np.arange(-4, 4.01, .25):
        s = 1 if u >= 0 else -1
        for v in np.arange(0, 6.01, .25):
            if .8 <= abs(u) <= 3.2 and 2.8 <= v <= 5.2: continue   # eye openings
            xz.append((s*np.interp(abs(u), np.arange(5), xl[s]), np.interp(v, np.arange(7), zl))); key.append((u, v))
    FI, B, pts = front_rays(P, F, np.array(xz))
    ok = FI >= 0
    ok[ok] &= FN[FI[ok], 1] < -.45
    # down each column, a hit more than 20 mm behind the last kept hit above it went into a cavity (an open mouth)
    ku = np.array(key)[:, 0]
    for u in np.unique(ku):
        prev = None
        for i in np.flatnonzero(ku == u)[::-1]:
            if not ok[i]: continue
            if prev is not None and pts[i, 1] - pts[prev, 1] > .02: ok[i] = False; continue
            prev = i
    return FI, B, pts, ok, key


def fib_dirs(n):
    i = np.arange(n) + .5; phi = np.arccos(1 - 2*i/n); th = np.pi*(1+5**.5)*i
    return np.c_[np.cos(th)*np.sin(phi), np.sin(th)*np.sin(phi), np.cos(phi)]


def dedupe(src_pts, tol=5e-4):
    keep = np.ones(len(src_pts), bool)
    for i, j in sorted(_KD(src_pts).query_pairs(tol)):
        if keep[i] and keep[j]: keep[j] = False
    return keep


KINDS = ['semantic', 'face_grid', 'dome', 'unused', 'ear']


def run(job):
    # ------------------------------------------------------------------ target head shell (prepare)
    # one skin shell (ears are part of it; they are found below with the same rule as on the source head), eye points
    # per side, all in reference-head units
    S = np.load(job.work('target.npz'))
    TP, TF, tflab, tvis = S['P'], S['F'], S['flab'].copy(), S['vis']; TFN = face_normals(TP, TF)
    tgt_eye_pts = {+1: S['eye_L'], -1: S['eye_R']}

    # ------------------------------------------------------------------ source head
    d = np.load(job.work('source.npz'))
    HP0, HF, _ = merge(d['head__P'], d['head__F'])
    ce = job.source.get('closed_eyes')
    if ce:
        src_eye_pts = closed_eye_points(HP0, HF, ce)
        mid = (src_eye_pts[1][:, 0].mean() + src_eye_pts[-1][:, 0].mean()) / 2
    else:
        eyep = [d[f'eye{i}__P'] for i in range(int(d['n_eyes']))]
        mid = np.mean([p.mean(0)[0] for p in eyep])
        src_eye_pts = {+1: [p for p in eyep if p.mean(0)[0] > mid], -1: [p for p in eyep if p.mean(0)[0] < mid]}
        if not src_eye_pts[1] or not src_eye_pts[-1]:
            raise InputError('source.eyes: list the eye/lash parts of both eyes (they are split left/right by their '
                             'centres along x)')
        src_eye_pts = {s: np.concatenate(v) for s, v in src_eye_pts.items()}

    eb_tgt = eye_boxes(tgt_eye_pts)
    eb_src0 = eye_boxes({s: p for s, p in src_eye_pts.items()})
    s_, R_, t_ = umeyama(rough_points(HP0, eb_src0, mid), rough_points(TP, eb_tgt, 0.0))
    SIM = lambda p: s_ * p @ R_.T + t_
    AP = SIM(HP0); AFN = face_normals(AP, HF); AVN = vnormals(AP, HF)
    eb_src = eye_boxes({s: SIM(p) for s, p in src_eye_pts.items()})
    print('similarity scale', round(s_, 5))

    zchin_src = profile_landmarks(AP, HF, AFN, eb_src)[1]
    src_ear_v = find_ears(AP, HF, AVN, eb_src, zchin_src)
    L_tgt, lv_tgt = semantic(TP, TF, TFN, eb_tgt, None)
    L_src, lv_src = semantic(AP, HF, AFN, eb_src, src_ear_v)
    sem_names = [k for k in L_tgt if L_tgt[k][0] >= 0 and L_src[k][0] >= 0]
    print('semantic', len(sem_names), 'dropped', [k for k in L_tgt if k not in sem_names])

    # target ears: the same thin-flap + whole-auricle rule as on the source head; labelled 79 (L) / 0 (R)
    print('target ears:')
    tgt_ear_v = find_ears(TP, TF, vnormals(TP, TF), eb_tgt, lv_tgt['zchin'])
    for s_e, lab_e in ((1, 79), (-1, 0)): tflab[ear_faces(TP, TF, tgt_ear_v[s_e])] = lab_e
    print('target ear faces L', int((tflab == 79).sum()), 'R', int((tflab == 0).sum()))
    src_ear_f = {s: ear_faces(AP, HF, src_ear_v[s]) for s in (1, -1)}
    tgt_ear_f = {+1: tflab == 79, -1: tflab == 0}
    ear_all = np.unique(HF[src_ear_f[1] | src_ear_f[-1]])
    src_ear_any = src_ear_f[1] | src_ear_f[-1]              # a face belongs to the ear pairs only if it is an ear face;
    src_skin = ~src_ear_any; tgt_skin = tflab == 1          # the skin faces touching the ear rim keep their skin pairs
    EP, EAR_OUT = [], {}
    for s in (1, -1):
        side = 'L' if s > 0 else 'R'
        try:
            ft, pt, ct, Ot = ear_points(AP, HF, src_ear_f[s], s)
            fm, pm, cm, Om = ear_points(TP, TF, tgt_ear_f[s], s)
        except OutlineOrder as err:
            print(f'ear {side}: outline extremes coincide {err.args[0]} -> polar anchors on both ears of this side')
            ft, pt, ct, Ot = ear_points(AP, HF, src_ear_f[s], s, polar=True)
            fm, pm, cm, Om = ear_points(TP, TF, tgt_ear_f[s], s, polar=True)
        bt, qt = ear_back_points(AP, HF, src_ear_f[s], src_skin, s, ct, Ot, pt)
        bm, qm = ear_back_points(TP, TF, tgt_ear_f[s], tgt_skin, s, cm, Om, pm)
        EAR_OUT[s] = (ct, Ot, cm, Om)
        n = nb = 0
        for k in range(NANG):
            for j in range(len(RHO)):
                if k % RHO_STEP[j]: continue
                if ft[k, j] >= 0 and fm[k, j] >= 0:
                    EP.append((ft[k, j], pt[k, j], pm[k, j], k, j, s, 0)); n += 1
                if ft[k, j] >= 0 and fm[k, j] >= 0 and bt[k, j] >= 0 and bm[k, j] >= 0:
                    EP.append((bt[k, j], qt[k, j], qm[k, j], k, j, s, 1)); nb += 1
        tot = sum(NANG // st for st in RHO_STEP)
        print(f'ear {side}: pairs {n}/{tot}, back {nb} (back surface on src {(bt >= 0).sum()} tgt {(bm >= 0).sum()}), '
              f'side-view size yz mm src {np.round(np.ptp(Ot, 0)*1000, 1)} tgt {np.round(np.ptp(Om, 0)*1000, 1)}')
    ep_f = np.array([e[0] for e in EP]); ep_p = np.array([e[1] for e in EP]); ep_d = np.array([e[2] for e in EP])
    ep_b = bary_vec(AP, HF, ep_f, ep_p); ep_lab = np.array([e[3:] for e in EP])

    g_tgt = face_grid(TP, TF, TFN, eb_tgt, lv_tgt)
    g_src = face_grid(AP, HF, AFN, eb_src, lv_src)
    gok = g_tgt[3] & g_src[3]
    # grid rays that land on an ear belong to the ear pairs
    gok &= ~src_ear_any[np.maximum(g_src[0], 0)]
    gok &= ~np.isin(tflab[np.maximum(g_tgt[0], 0)], [0, 79])
    gok &= np.linalg.norm(g_src[2] - g_tgt[2], axis=1) < .025      # a front ray that slid past the face edge lands on the ear/neck
    print('face grid', gok.sum(), '/', len(gok))

    # ------------------------------------------------------------------ helpers
    c0 = (TP.min(0) + TP.max(0)) / 2; sc0 = .2
    nrm = lambda p: (p - c0) / sc0; den = lambda p: p * sc0 + c0

    def pairs_core():
        src_f, src_b, dst, kind, nm = [], [], [], [], []
        for k in sem_names:
            src_f.append(L_src[k][0]); src_b.append(L_src[k][1]); dst.append(L_tgt[k][2]); kind.append(0); nm.append(k)
        for i in np.flatnonzero(gok):
            src_f.append(g_src[0][i]); src_b.append(g_src[1][i]); dst.append(g_tgt[2][i]); kind.append(1); nm.append('face_%.2f_%.2f' % g_src[4][i])
        for i in range(len(ep_f)):
            k, j, s, back = ep_lab[i]
            src_f.append(ep_f[i]); src_b.append(ep_b[i]); dst.append(ep_d[i]); kind.append(4)
            nm.append(f'ear{"b" if back else ""}_{"L" if s > 0 else "R"}_t{k}_r{int(round(RHO[j]*100))}')
        return np.array(src_f), np.array(src_b), np.array(dst), np.array(kind), nm

    ear_tgt_pts = np.r_[TP[tgt_ear_v[1]], TP[tgt_ear_v[-1]]]
    Cdome = np.array([0., ear_tgt_pts[:, 1].mean(), ear_tgt_pts[:, 2].mean() + .02])
    y_earfront = ear_tgt_pts[:, 1].min()
    z_brow_tgt = levels(eb_tgt, lv_tgt)[1][6]

    def dome(Q, maxdist):
        D = fib_dirs(3000)
        D = D[np.degrees(np.arcsin(D[:, 2])) > -72]
        Tq, Fq, Bq, Pq = raycast(Q, HF, Cdome, D)
        Tm, Fm, Bm, Pm = raycast(TP, TF, Cdome, D)
        ok = (Fq >= 0) & (Fm >= 0)
        QFN = face_normals(Q, HF)
        ok[ok] &= (tflab[Fm[ok]] == 1) & tvis[Fm[ok]]
        ok[ok] &= ~src_ear_any[Fq[ok]]
        ok[ok] &= ~((Pm[ok, 2] < z_brow_tgt) & (TFN[Fm[ok], 1] < -.45))     # front of the face handled by grid; sides/jaw stay
        def in_eye(X):
            r = np.zeros(len(X), bool)
            for sd_, e in eb_tgt.items():
                r |= (sd_*X[:, 0] > e['xin'] - .004) & (sd_*X[:, 0] < e['xout'] + .004) & (X[:, 2] > e['zb'] - .004) & (X[:, 2] < e['zt'] + .004)
            return r & (X[:, 1] < y_earfront)
        ok[ok] &= ~in_eye(Pm[ok]) & ~in_eye(Pq[ok])                          # eye sockets: no dome pairs
        ok[ok] &= (np.einsum('ij,ij->i', QFN[Fq[ok]], TFN[Fm[ok]]) > .6)
        ok[ok] &= (np.einsum('ij,ij->i', TFN[Fm[ok]], D[ok]) > .2)
        ok[ok] &= np.linalg.norm(Pq[ok] - Pm[ok], axis=1) < maxdist
        return Fq[ok], Bq[ok], Pm[ok]

    def tps(src_pts, dst_pts, smooth):
        k = dedupe(src_pts); src_pts, dst_pts = src_pts[k], dst_pts[k]
        lw = LandmarkWarp(nrm(src_pts), nrm(dst_pts), smoothing=smooth)
        return lambda p: den(lw(nrm(p)))

    sf, sb, sd, sk, sn = pairs_core()
    srcp = lambda f, b: np.einsum('ij,ijk->ik', b, AP[HF[f]])
    # pass 1 dome on similarity-aligned head
    df1, db1, dd1 = dome(AP, .06)

    # Pass 1 dome pairs pair equal directions from the dome centre; near an ear that would hold the skin where the other
    # head's ear is, so there the ear pairs alone move the region. Pass 2 recasts on the moved head and keeps them all.
    p1 = srcp(df1, db1)
    _far = (_KD(AP[ear_all]).query(p1)[0] > .015) & (_KD(ear_tgt_pts).query(dd1)[0] > .015)
    df1, db1, dd1 = df1[_far], db1[_far], dd1[_far]
    print('dome pass1 kept', len(df1), '| near an ear, left to the ear pairs', int((~_far).sum()))
    W1 = tps(np.r_[srcp(sf, sb), srcp(df1, db1)[::3]], np.r_[sd, dd1[::3]], 1e-3)
    Q1 = W1(AP)
    df2, db2, dd2 = dome(Q1, .025)
    _near = _KD(sd[sk <= 1]).query(dd2)[0] < .005   # grid and semantic points own their neighbourhood
    df2, db2, dd2 = df2[~_near], db2[~_near], dd2[~_near]
    print('dome near grid dropped', _near.sum())
    print('levels src', np.round(levels(eb_src, lv_src)[1], 4), 'tgt', np.round(levels(eb_tgt, lv_tgt)[1], 4))
    print('dome pass1', len(df1), 'pass2', len(df2))
    allf = np.r_[sf, df2]; allb = np.r_[sb, db2]; alld = np.r_[sd, dd2]
    allk = np.r_[sk, np.full(len(df2), 2)]; alln = sn + ['dome_%d' % i for i in range(len(df2))]
    kk = dedupe(srcp(allf, allb)); print('dedupe drop', (~kk).sum(), [n for n, k in zip(alln, kk) if not k][:10])
    allf, allb, alld, allk = allf[kk], allb[kk], alld[kk], allk[kk]; alln = [n for n, k in zip(alln, kk) if k]
    if job.source.get('markers'):
        # hand-edited correspondences: same json layout this stage writes (src_face/src_bary on the source head, dst
        # on the target in reference-head units)
        try:
            mk = json.load(open(job.source['markers'], encoding='utf8'))['markers']
        except (OSError, ValueError, KeyError) as err:
            raise InputError(f'source.markers: cannot read {job.source["markers"]} ({err})') from err
        allf = np.array([m['src_face'] for m in mk]); allb = np.array([m['src_bary'] for m in mk], float)
        alld = np.array([m['dst'] for m in mk], float); allk = np.array([KINDS.index(m.get('kind', 'semantic')) for m in mk])
        alln = [m['name'] for m in mk]
        print('markers from file', len(mk))
    W2 = tps(srcp(allf, allb)[::1], alld, 1e-3)
    Q2 = W2(AP)
    res = np.linalg.norm(np.einsum('ij,ijk->ik', allb, Q2[HF[allf]]) - alld, axis=1)
    print('TPS residual mm  mean %.2f  max %.2f' % (res.mean()*1000, res.max()*1000))

    np.savez(job.work('corr.npz'), AP=AP, HF=HF, Q1=Q1, Q2=Q2, TP=TP, TF=TF, tflab=tflab, tvis=tvis,
             src_face=allf, src_bary=allb, dst=alld, kind=allk,
             src_pts=srcp(allf, allb), sem_src=srcp(allf[allk == 0], allb[allk == 0]), sem_dst=alld[allk == 0],
             grid_src=srcp(allf[allk == 1], allb[allk == 1]), grid_dst=alld[allk == 1],
             dome_src=srcp(allf[allk == 2], allb[allk == 2]), dome_dst=alld[allk == 2], src_ear_verts=AP[ear_all],
             tgt_ear_verts=ear_tgt_pts, ear_src=srcp(ep_f, ep_b), ear_dst=ep_d, ear_lab=ep_lab,
             ear_ctr=np.array([np.r_[EAR_OUT[s][0], EAR_OUT[s][2]] for s in (1, -1)]),
             ear_outline=np.array([[EAR_OUT[s][1], EAR_OUT[s][3]] for s in (1, -1)]),
             sim=np.r_[s_, R_.ravel(), t_])
    json.dump(dict(source=f'{job.source["file"]}: head {job.source["head"]} (position-merged, similarity-aligned)',
                   target=f'{job.target["file"]}: head skin {job.target["head_skin"]} above {job.target["neck_cut"]} '
                          f'along up, x K={float(S["K"]):.5f} (reference-head units)',
                   similarity=dict(scale=float(s_), R=R_.tolist(), t=t_.tolist()),
                   markers=[dict(name=n, kind=KINDS[int(k)], src_face=int(f),
                                 src_bary=[float(x) for x in b], dst=[float(x) for x in p])
                            for n, k, f, b, p in zip(alln, allk, allf, allb, alld)]),
              open(job.work('markers.json'), 'w'), indent=0)
    print('semantic names', [n for n, k in zip(alln, allk) if k == 0])
    print('saved', len(allf), 'markers')
    rep = dict(similarity_scale=float(s_), markers=int(len(allf)),
               by_kind={KINDS[k]: int((allk == k).sum()) for k in np.unique(allk)},
               tps_residual_mm=dict(mean=float(res.mean()*1000), max=float(res.max()*1000)),
               target_ear_faces=dict(L=int((tflab == 79).sum()), R=int((tflab == 0).sum())))
    json.dump(rep, open(job.work('landmarks.json'), 'w'), indent=1)
    return rep
