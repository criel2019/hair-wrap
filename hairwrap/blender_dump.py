"""Blender helper (run by hairwrap.meshio for FBX files): import a file and dump its meshes to an npz.

Every mesh object in its rest pose (armatures switched to REST, modifiers evaluated), world positions converted from
Blender's frame (z up) to the glTF convention (y up, x, z, -y), one triangle list per material slot.

usage: blender -b --factory-startup --python blender_dump.py -- IN.fbx OUT.npz
npz: meta (JSON: [{name, materials}]), o{i}__P, o{i}__F{k}
"""
import json
import os
import sys

import bpy
import numpy as np

src, out = sys.argv[sys.argv.index('--') + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
ext = os.path.splitext(src)[1].lower()
if ext == '.fbx':
    bpy.ops.import_scene.fbx(filepath=src)
elif ext in ('.glb', '.gltf'):
    bpy.ops.import_scene.gltf(filepath=src)
elif ext == '.obj':
    bpy.ops.wm.obj_import(filepath=src)
else:
    raise SystemExit(f'unsupported file {src}')

for ob in bpy.context.scene.objects:
    if ob.type == 'ARMATURE':
        ob.data.pose_position = 'REST'
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()

data, meta = {}, []
for ob in bpy.context.scene.objects:
    if ob.type != 'MESH':
        continue
    ev = ob.evaluated_get(dg); me = ev.to_mesh()
    mw = np.array(ev.matrix_world)
    P = np.array([v.co for v in me.vertices], float).reshape(-1, 3)
    P = P @ mw[:3, :3].T + mw[:3, 3]
    P = np.c_[P[:, 0], P[:, 2], -P[:, 1]]                 # Blender (x, y, z) -> y up (x, z, -y)
    me.calc_loop_triangles()
    tri = np.array([t.vertices[:] for t in me.loop_triangles], np.int64).reshape(-1, 3)
    mi = np.array([t.material_index for t in me.loop_triangles], np.int64)
    mats = [s.material.name if s.material else None for s in ob.material_slots] or [None]
    ni = len(meta)
    data[f'o{ni}__P'] = P
    for k in range(len(mats)):
        data[f'o{ni}__F{k}'] = tri[mi == k] if len(mats) > 1 else tri
    meta.append(dict(name=ob.name, materials=mats))
    ev.to_mesh_clear()
data['meta'] = np.array(json.dumps(meta))
np.savez(out, **data)
print('DUMPED', len(meta), 'meshes')
