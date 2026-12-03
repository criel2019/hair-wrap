"""The surface-fitting engine: landmark warp, surface fit, closest-point queries. Pure NumPy/SciPy.

    LandmarkWarp(source, target, smoothing)        smooth landmark warp (thin-plate RBF with an affine term)
    fit_surface(...)                               landmark + attraction fit of a mesh onto a surface
    SurfaceQuery(positions, faces).probe(points)   closest point, normal, face, (signed) distance on a triangle mesh
    transfer_smooth(...)                           carries attached geometry with a deformed carrier
    vertex_normals(positions, faces)

All coordinates must share one world space and unit.
"""
from itertools import chain

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree

__all__ = ['LandmarkWarp', 'fit_surface', 'SurfaceQuery', 'transfer_smooth', 'vertex_normals']


def points3(value, name='points'):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 3 or not np.isfinite(value).all():
        raise ValueError(f'{name} must be a finite (N, 3) array')
    return value


class LandmarkWarp:
    """Global thin-plate RBF displacement with an affine term.

    Normalizing the coordinates makes smoothing independent of asset units. Evaluation is batched to bound memory.
    """
    def __init__(self, source, target, smoothing=0.0):
        source = points3(source, 'source landmarks')
        target = points3(target, 'target landmarks')
        if source.shape != target.shape or len(source) < 4:
            raise ValueError('Provide at least four paired 3D landmarks')
        if smoothing < 0 or not np.isfinite(smoothing):
            raise ValueError('smoothing must be finite and nonnegative')
        self.center = source.mean(axis=0)
        self.scale = float(np.linalg.norm(np.ptp(source, axis=0)))
        if self.scale <= 0:
            raise ValueError('Source landmarks have zero extent')
        normalized = (source - self.center) / self.scale
        if np.linalg.matrix_rank(np.column_stack([np.ones(len(source)), normalized])) < 4:
            raise ValueError('3D landmarks must not all lie on one plane')
        # Coincident seam handles are valid only if their destinations agree.
        _, first, inverse = np.unique(np.round(normalized, 11), axis=0,
                                      return_index=True, return_inverse=True)
        if np.max(np.linalg.norm(target - target[first[inverse]], axis=1)) > self.scale * 1e-8:
            raise ValueError('Coincident source landmarks have conflicting destinations')
        source, target, normalized = source[first], target[first], normalized[first]
        self._rbf = RBFInterpolator(normalized, (target - source) / self.scale,
                                    kernel='thin_plate_spline', degree=1,
                                    smoothing=smoothing)

    def __call__(self, positions, batch_size=8192):
        positions = points3(positions)
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        result = np.empty_like(positions)
        for start in range(0, len(positions), batch_size):
            p = positions[start:start + batch_size]
            result[start:start + batch_size] = p + self.scale * self._rbf((p - self.center) / self.scale)
        if not np.isfinite(result).all():
            raise FloatingPointError('Warp produced non-finite positions')
        return result


def mesh_edges(faces):
    faces = np.asarray(faces, dtype=np.int64)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(edges, axis=1), axis=0)


def fit_surface(rest, faces, initial, constraints, destinations, nearest,
                iterations=20, attraction=0.2, landmark_weight=200.0,
                smoothness=10.0, attraction_weights=None):
    """Surface refinement with a smooth correction.

    `nearest` returns closest points on the target. The landmark warp must already put corresponding regions near
    each other; this is a local fit, not a global registration. The curvature of the *correction* is penalized, so
    the mesh keeps its own detail.
    """
    rest, initial = points3(rest), points3(initial)
    if rest.shape != initial.shape:
        raise ValueError('Rest and initial meshes must have matching vertices')
    if iterations < 0 or attraction < 0 or landmark_weight <= 0 or smoothness <= 0:
        raise ValueError('Invalid fitting parameters')
    n = len(rest)
    weights = np.ones(n) if attraction_weights is None else np.asarray(attraction_weights, dtype=float)
    if weights.shape != (n,) or not np.isfinite(weights).all() or np.min(weights) < 0:
        raise ValueError('attraction_weights must be finite nonnegative vertex weights')
    attraction_per_vertex = attraction * weights
    a, b = mesh_edges(faces).T
    laplacian = coo_matrix((np.tile([1., 1., -1., -1.], (len(a), 1)).ravel(),
                           (np.column_stack([a, b, a, b]).ravel(),
                            np.column_stack([a, b, b, a]).ravel())), shape=(n, n)).tocsc()
    retention = 0.002
    degree = laplacian.diagonal()
    normalized = laplacian.multiply((1 / np.maximum(degree, 1))[:, None]).tocsc()
    regularizer = smoothness * (normalized.T @ normalized)
    system = (regularizer + diags(attraction_per_vertex + retention, format='csc')
              + landmark_weight * (constraints.T @ constraints)).tocsc()
    solve = factorized(system)
    base_rhs = regularizer @ initial + retention * initial + landmark_weight * (constraints.T @ destinations)
    q, history = initial.copy(), []
    for step in range(iterations):
        rhs = base_rhs + attraction_per_vertex[:, None] * nearest(q)
        updated = np.column_stack([solve(rhs[:, axis]) for axis in range(3)])
        change = float(np.max(np.linalg.norm(updated - q, axis=1)))
        q = updated
        history.append(dict(iteration=step + 1, maximum_step=change,
                            landmark_max=float(np.linalg.norm(constraints @ q - destinations, axis=1).max())))
        if change < 1e-6:
            break
    if not np.isfinite(q).all():
        raise FloatingPointError('Surface fitting produced non-finite positions')
    return q, history


class SurfaceProbe:
    """Result of a nearest-surface lookup, one row per query point."""

    __slots__ = ('location', 'normal', 'face', 'distance', 'signed_distance')

    def __init__(self, location, normal, face, distance, signed_distance):
        self.location = location
        self.normal = normal
        self.face = face
        self.distance = distance
        self.signed_distance = signed_distance


def closest_on_triangles(p, a, b, c):
    """Closest point on each triangle (a, b, c) to the matching point in p.

    Ericson's region test, vectorized. Vertex and edge regions overwrite the interior solution last, so a point
    outside the triangle never returns a barycentric combination from outside it.
    """
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    d3 = (ab * bp).sum(-1)
    d4 = (ac * bp).sum(-1)
    d5 = (ab * cp).sum(-1)
    d6 = (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denominator = 1.0 / np.maximum(va + vb + vc, 1e-30)
    result = (a + ab * (vb * denominator)[..., None]
              + ac * (vc * denominator)[..., None])

    on_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = np.where(on_ab, d1 / np.where(d1 - d3 == 0, 1e-30, d1 - d3), 0.0)
    result = np.where(on_ab[..., None], a + ab * t[..., None], result)

    on_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = np.where(on_ac, d2 / np.where(d2 - d6 == 0, 1e-30, d2 - d6), 0.0)
    result = np.where(on_ac[..., None], a + ac * t[..., None], result)

    on_bc = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    span = (d4 - d3) + (d5 - d6)
    t = np.where(on_bc, (d4 - d3) / np.where(span == 0, 1e-30, span), 0.0)
    result = np.where(on_bc[..., None], b + (c - b) * t[..., None], result)

    at_a = (d1 <= 0) & (d2 <= 0)
    result = np.where(at_a[..., None], a, result)
    at_b = (d3 >= 0) & (d4 <= d3)
    result = np.where(at_b[..., None], b, result)
    at_c = (d6 >= 0) & (d5 <= d6)
    result = np.where(at_c[..., None], c, result)
    return result


class SurfaceQuery:
    """Exact nearest point, face and normal on a fixed triangle mesh.

    A cKDTree over triangle centroids, then an exact point-to-triangle test on the candidates. A triangle can beat a
    known distance d only if its centroid lies within d plus its own reach (centroid to farthest corner), so
    triangles are grouped into octaves of reach and each group is searched within its own radius: a nearest-centroid
    pass for an upper bound, then one radius query per octave that returns exactly the triangles still able to beat
    it. Calling the query returns closest points only, the `nearest` that `fit_surface` takes.
    """

    OCTAVES = 8
    CANDIDATES_PER_PASS = 2_000_000

    def __init__(self, positions, faces, candidates=4):
        self.positions = points3(positions, 'surface positions')
        self.faces = np.asarray(faces, dtype=np.int64)
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError('faces must be an (F, 3) triangle array')
        if len(self.faces) == 0:
            raise ValueError('The surface has no triangles')
        if self.faces.min() < 0 or self.faces.max() >= len(self.positions):
            raise ValueError('faces reference vertices outside the position array')
        if candidates < 1:
            raise ValueError('candidates must be positive')
        self.candidates = int(candidates)
        self._triangles = self.positions[self.faces]
        self._centroids = self._triangles.mean(axis=1)
        self._tree = cKDTree(self._centroids)
        reach = np.linalg.norm(self._triangles - self._centroids[:, None], axis=2).max(axis=1)
        self._groups = self._octave_groups(reach)
        edge1 = self._triangles[:, 1] - self._triangles[:, 0]
        edge2 = self._triangles[:, 2] - self._triangles[:, 0]
        normals = np.cross(edge1, edge2)
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        if float(length.min()) <= 0:
            raise ValueError('The surface has a degenerate triangle')
        self._face_normals = normals / length

    def __call__(self, points, chunk=4096):
        return self.probe(points, chunk).location

    def _octave_groups(self, reach):
        """Triangles bucketed by reach, smallest bucket first; each carries the largest reach it contains."""
        largest = float(reach.max())
        octave = np.floor(np.log2(largest / np.maximum(reach, largest * 1e-12)))
        octave = np.clip(octave, 0, self.OCTAVES - 1).astype(np.int64)
        groups = []
        for level in range(self.OCTAVES - 1, -1, -1):
            ids = np.flatnonzero(octave == level)
            if not len(ids):
                continue
            groups.append((ids, cKDTree(self._centroids[ids]), float(reach[ids].max())))
        return groups

    def probe(self, points, chunk=4096):
        """Nearest surface point for every row of `points`."""
        points = points3(points, 'query points')
        count = len(points)
        location = np.empty((count, 3))
        face = np.empty(count, dtype=np.int64)
        for start in range(0, count, chunk):
            block = points[start:start + chunk]
            block_location, block_face = self._solve(block)
            location[start:start + chunk] = block_location
            face[start:start + chunk] = block_face
        normal = self._face_normals[face]
        offset = points - location
        distance = np.linalg.norm(offset, axis=1)
        return SurfaceProbe(location, normal, face, distance,
                            np.einsum('ij,ij->i', offset, normal))

    def _solve(self, block):
        best = np.full(len(block), np.inf)
        location = np.zeros((len(block), 3))
        face = np.zeros(len(block), dtype=np.int64)
        rows = np.arange(len(block))
        ids = self._nearest_ids(self._tree, block, self.candidates)
        self._absorb(block, np.repeat(rows, ids.shape[1]), ids.ravel(), best, location, face)
        for group, tree, bound in self._groups:
            radius = best + bound
            counts = tree.query_ball_point(block, radius, workers=-1, return_length=True)
            if not counts.any():
                continue
            # a point far from the mesh has a large radius that can sweep up most of the group; counting first keeps
            # the triangle test from allocating gigabytes
            for first, last in self._budgeted(counts):
                found = tree.query_ball_point(block[first:last], radius[first:last], workers=-1, return_sorted=False)
                part = counts[first:last]
                local = np.fromiter(chain.from_iterable(found), np.int64, int(part.sum()))
                if not len(local):
                    continue
                self._absorb(block, np.repeat(rows[first:last], part), group[local], best, location, face)
        return location, face

    def _budgeted(self, counts):
        """Split a block into spans of at most CANDIDATES_PER_PASS triangles."""
        running = np.cumsum(counts)
        spans = []
        first = 0
        while first < len(counts):
            last = int(np.searchsorted(running, running[first] - counts[first] + self.CANDIDATES_PER_PASS, 'right'))
            spans.append((first, max(last, first + 1)))
            first = spans[-1][1]
        return spans

    @staticmethod
    def _nearest_ids(tree, points, k):
        """The k nearest centroids, as an (N, k) index array (never more than the tree holds)."""
        k = min(k, tree.n)
        ids = tree.query(points, k=k, workers=-1)[1]
        return ids[:, None] if k == 1 else ids

    def _absorb(self, block, rows, ids, best, location, face):
        """Keep, per point, whichever candidate triangle beats the running best."""
        points = block[rows]
        corners = self._triangles[ids]
        candidate = closest_on_triangles(points, corners[:, 0], corners[:, 1], corners[:, 2])
        distance = np.linalg.norm(candidate - points, axis=1)
        order = np.lexsort((distance, rows))
        ordered = rows[order]
        pick = order[np.flatnonzero(np.concatenate(([True], ordered[1:] != ordered[:-1])))]
        target = rows[pick]
        improved = distance[pick] < best[target]
        pick, target = pick[improved], target[improved]
        best[target] = distance[pick]
        location[target] = candidate[pick]
        face[target] = ids[pick]


def vertex_normals(p, f):
    _, inverse = np.unique(np.round(p, 7), axis=0, return_inverse=True)
    triangles = p[f]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    total = np.zeros((inverse.max() + 1, 3))
    for corner in range(3):
        np.add.at(total, inverse[f[:, corner]], face_normals)
    total /= np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)
    return total[inverse]


def transfer_smooth(clothes, source, deformed, neighbors=24):
    """Transfer local affine motion, regularized toward proper rotations."""
    clothes, source, deformed = points3(clothes), points3(source), points3(deformed)
    if source.shape != deformed.shape or len(source) < 4:
        raise ValueError('Provide corresponding carrier meshes with at least four vertices')
    distance, ids = cKDTree(source).query(clothes, k=min(neighbors, len(source)))
    radius = np.maximum(distance[:, -1:], 1e-6)
    weights = np.maximum(1 - (distance / radius) ** 2, 0) ** 3
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-20)
    source_center = np.einsum('nk,nkj->nj', weights, source[ids])
    target_center = np.einsum('nk,nkj->nj', weights, deformed[ids])
    a, b = source[ids] - source_center[:, None], deformed[ids] - target_center[:, None]
    aa = np.einsum('nk,nki,nkj->nij', weights, a, a)
    ab = np.einsum('nk,nki,nkj->nij', weights, a, b)
    u, _, vt = np.linalg.svd(ab)
    reflected = np.linalg.det(u @ vt) < 0
    u[reflected, :, -1] *= -1
    rotation = u @ vt
    regularizer = np.maximum(np.trace(aa, axis1=1, axis2=2) * .02, 1e-12)
    affine = np.linalg.solve(aa + regularizer[:, None, None] * np.eye(3),
                             ab + regularizer[:, None, None] * rotation)
    result = target_center + np.einsum('ni,nij->nj', clothes - source_center, affine)
    exact = distance[:, 0] < 1e-7
    result[exact] = deformed[ids[exact, 0]]
    return result
