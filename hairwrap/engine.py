"""The surface-fitting engine. Every call hairwrap makes into the engine goes through this module.

The engine is the `wrapfit` package (pure NumPy/SciPy). It is not bundled with hairwrap; install it, or point the
WRAPFIT_PATH environment variable at the folder that contains the `wrapfit` package folder.

Used API:
    wrapfit.core.LandmarkWarp(source, target, smoothing)      smooth landmark warp (thin-plate RBF)
    wrapfit.core.fit_surface(...)                             landmark + attraction fit of a mesh onto a surface
    wrapfit.core.mesh_edges(faces)                            unique edges of a triangle mesh
    wrapfit.query.SurfaceQuery(positions, faces).probe(pts)   closest point, normal, face, (signed) distance
    wrapfit.geometry.transfer_smooth(...)                     carries attached geometry with a deformed carrier
    wrapfit.geometry.vertex_normals(positions, faces)
    wrapfit.geometry.surface_samples(faces, vertex_count)     sparse sampling matrix (vertices, face centres, edges)
"""
import os
import sys

_path = os.environ.get('WRAPFIT_PATH')
if _path and _path not in sys.path:
    sys.path.insert(0, _path)

try:
    from wrapfit.core import LandmarkWarp, fit_surface, mesh_edges
    from wrapfit.query import SurfaceQuery
    from wrapfit.geometry import transfer_smooth, vertex_normals, surface_samples
except ImportError as err:
    raise ImportError('hairwrap needs the wrapfit engine. Install it, or set WRAPFIT_PATH to the folder that '
                      'contains the wrapfit package (the folder holding wrapfit/__init__.py). '
                      f'Import error: {err}') from err

__all__ = ['LandmarkWarp', 'fit_surface', 'mesh_edges', 'SurfaceQuery', 'transfer_smooth', 'vertex_normals',
           'surface_samples']
