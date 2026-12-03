"""Job configuration (JSON). Relative paths are resolved against the config file's folder."""
import json
import os

from .meshio import InputError


def _path(base, p):
    return p if p is None or os.path.isabs(p) else os.path.normpath(os.path.join(base, p))


def _list(v):
    if v is None:
        return []
    return list(v) if isinstance(v, (list, tuple)) else [v]


def _need(d, key, where):
    if d.get(key) in (None, [], ''):
        raise InputError(f'config: {where}.{key} is required')
    return d[key]


class Job:
    """Parsed job: .source, .target (dicts with defaults filled in), .output (folder), .blender."""

    def __init__(self, path):
        if not os.path.isfile(path):
            raise InputError(f'config file not found: {path}')
        try:
            js = json.load(open(path, encoding='utf8'))
        except json.JSONDecodeError as err:
            raise InputError(f'config {path} is not valid JSON: {err}') from err
        base = os.path.dirname(os.path.abspath(path))
        self.path = os.path.abspath(path)
        src, tgt = dict(_need(js, 'source', 'job')), dict(_need(js, 'target', 'job'))

        src['file'] = _path(base, _need(src, 'file', 'source'))
        src.setdefault('up', '+y'); src.setdefault('front', '+z')
        src['head'] = _list(_need(src, 'head', 'source'))
        src['eyes'] = _list(src.get('eyes'))
        ce = src.get('closed_eyes')
        if not src['eyes'] and not ce:
            raise InputError('config: source needs "eyes" (eye/lash parts) or "closed_eyes" (a search window)')
        if ce:
            for k in ('x', 'z'):
                if not (isinstance(ce.get(k), (list, tuple)) and len(ce[k]) == 2):
                    raise InputError(f'config: source.closed_eyes.{k} must be [min, max]')
            if not isinstance(ce.get('y'), (int, float)):
                raise InputError('config: source.closed_eyes.y must be a number')
        src['hair'] = _list(src.get('hair')) or None
        src['exclude'] = _list(src.get('exclude'))
        src['markers'] = _path(base, src.get('markers'))

        tgt['file'] = _path(base, _need(tgt, 'file', 'target'))
        tgt.setdefault('up', '+y'); tgt.setdefault('front', '+z')
        tgt['unit'] = float(tgt.get('unit', 1.0))
        tgt['head_skin'] = _list(_need(tgt, 'head_skin', 'target'))
        tgt['scale_parts'] = _list(tgt.get('scale_parts')) or tgt['head_skin']
        if not isinstance(tgt.get('neck_cut'), (int, float)):
            raise InputError('config: target.neck_cut (height in file units where the head skin is cut off) is required')
        tgt['eyes'] = _list(_need(tgt, 'eyes', 'target'))
        tgt['face_overlays'] = _list(tgt.get('face_overlays'))
        tgt['body_skin'] = _list(tgt.get('body_skin')) or tgt['head_skin']
        tgt['garments'] = _list(tgt.get('garments'))

        self.source, self.target = src, tgt
        self.output = _path(base, js.get('output') or 'hairwrap_out')
        self.blender = _path(base, js.get('blender'))
        # the contact stage's body occupancy grid; jobs on the same target may share one file
        self.occupancy = _path(base, js.get('occupancy_cache')) or os.path.join(self.output, 'occupancy.npz')

    def work(self, name):
        os.makedirs(self.output, exist_ok=True)
        return os.path.join(self.output, name)
