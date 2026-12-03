"""Command line: python -m hairwrap {inspect, run, prepare, landmarks, fit, shell, face-clear, export}"""
import argparse
import sys
import time

import numpy as np

from .meshio import InputError, frame_matrix, load, to_frame
from .stages import ORDER, get


def _bbox(P):
    return '[' + ', '.join(f'{a:.4g}' for a in P.min(0)) + '] - [' + ', '.join(f'{a:.4g}' for a in P.max(0)) + ']'


def inspect(args):
    if args.range and not args.only:
        raise InputError('inspect --range needs --only')
    m = load(args.file, args.blender)
    if args.views or args.only:
        return _views(m, args)
    M = frame_matrix(args.up, args.front) if args.up or args.front else None
    if M is None:
        print(f'{m.path}: {len(m.nodes)} parts; bounding boxes in file units and axes')
    else:
        print(f'{m.path}: {len(m.nodes)} parts; bounding boxes in the pipeline frame (z up, faces -y), file units')
    for name, prims in m.nodes:
        print(f'{name}')
        for p in prims:
            V = p.P[np.unique(p.F)]
            if M is not None:
                V = to_frame(M, V)
            print(f'  {p.label:<48} material={p.material!s:<28} vertices={len(V):<7} triangles={len(p.F):<7} '
                  f'bbox={_bbox(V)}')


def _views(m, args):
    """Pictures and tables for choosing the job's parts, in the pipeline frame (up and front default to +y and +z,
    the same defaults as the job file)."""
    import os
    from . import views
    out = args.views or '.'
    os.makedirs(out, exist_ok=True)
    up, front = args.up or '+y', args.front or '+z'
    M = frame_matrix(up, front)
    print(f'{m.path}: up {up}, front {front}; writing to {os.path.abspath(out)}')
    if args.only:
        png, txt, lines = views.detail(m, M, args.only, out, zrange=args.range)
        print('\n'.join(lines))
        print(f'wrote {png}\nwrote {txt}')
        return
    parts = views.Parts(m, M)
    rows = views.table(parts, True)
    with open(os.path.join(out, 'parts.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(rows) + '\n')
    print('\n'.join(rows))
    print(f'wrote {views.overview(parts, out)}')
    for p in views.part_sheets(parts, out):
        print(f'wrote {p}')
    print(f'wrote {os.path.join(out, "parts.txt")}')


def _stage(job, name, **kw):
    t = time.time()
    print(f'== {name}', flush=True)
    get(name).run(job, **kw)
    print(f'== {name} done in {time.time() - t:.1f} s', flush=True)


def run(args):
    from .config import Job
    job = Job(args.config)
    a = ORDER.index(args.first) if args.first else 0
    b = ORDER.index(args.last) if args.last else len(ORDER) - 1
    if a > b:
        raise InputError(f'--from {args.first} comes after --to {args.last}')
    for name in ORDER[a:b + 1]:
        _stage(job, name)


def one(name):
    def f(args):
        from .config import Job
        job = Job(args.config)
        _stage(job, name, **({'key': args.key} if name == 'export' else {}))
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m hairwrap',
                                 description='Fit a hairstyle made for one head mesh onto another character head.')
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('inspect', help='list the parts of a mesh file (names to use in a job config)')
    p.add_argument('file')
    p.add_argument('--up', help='up axis of the file, e.g. +y (shows bounding boxes in the pipeline frame)')
    p.add_argument('--front', help='direction the character faces, e.g. +z')
    p.add_argument('--blender', help='Blender executable (FBX only)')
    p.add_argument('--views', metavar='DIR', help='write a numbered parts table (parts.txt), overview.png and part '
                                                  'sheets parts_NN.png to DIR')
    p.add_argument('--only', nargs='+', metavar='SEL', help='with --views: a large front and side view of these parts '
                                                           'with a grid in file units, creases and a table of '
                                                           'horizontal sections')
    p.add_argument('--range', nargs=2, type=float, metavar=('ZMIN', 'ZMAX'),
                   help='with --only: keep only the triangles between these heights (z in the pipeline frame, file '
                        'units), e.g. the head of a whole-body skin')
    p.set_defaults(func=inspect)

    p = sub.add_parser('run', help='run the whole pipeline (or a range of stages) for a job')
    p.add_argument('--config', required=True, help='job JSON')
    p.add_argument('--from', dest='first', choices=ORDER, help='first stage (default: prepare)')
    p.add_argument('--to', dest='last', choices=ORDER, help='last stage (default: export)')
    p.set_defaults(func=run)

    for name in ORDER:
        p = sub.add_parser(name.replace('_', '-'), help=f'run the {name} stage only')
        p.add_argument('--config', required=True, help='job JSON')
        if name == 'export':
            p.add_argument('--key', default='hair_E', help='which fitted hair to export (hair_A ... hair_E)')
        p.set_defaults(func=one(name))

    args = ap.parse_args(argv)
    try:
        args.func(args)
    except InputError as err:
        print(f'error: {err}', file=sys.stderr)
        return 1
    return 0
