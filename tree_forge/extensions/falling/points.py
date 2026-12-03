"""粒（Flight）を Blender の点群メッシュに書く。属性名は gn.py の先頭を参照。"""
from __future__ import annotations

import numpy as np

from ...blender.build_mesh import _add_attr
from . import model


def fill_fall_points(me, F: model.Flight, show_air, show_gnd) -> None:
    n = F.n
    me.vertices.add(n)
    if n == 0:
        me.update()
        return
    me.vertices.foreach_set("co", F.p0.astype(np.float32).ravel())
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    _add_attr(me, "leaf_rot", f32(F.quat), "POINT")
    _add_attr(me, "leaf_scale", f32(F.scale), "POINT")
    _add_attr(me, "leaf_var", f32(F.var), "POINT")
    _add_attr(me, "is_leaf", F.kind == model.KIND_LEAF, "POINT")
    _add_attr(me, "is_flower", F.kind == model.KIND_PETAL, "POINT")
    for name, arr in (("t0", F.t0), ("vz", F.vz), ("wf", F.wf), ("amp", F.amp), ("freq", F.freq), ("phi", F.phi),
                      ("psi", F.psi), ("omega", F.omega), ("spin0", F.spin0), ("yaw", F.yaw)):
        _add_attr(me, f"tf_{name}", f32(arr), "POINT")
    _add_attr(me, "tf_p0", f32(F.p0), "POINT")
    _add_attr(me, "tf_axis", f32(F.axis), "POINT")
    _add_attr(me, "tf_tilt", f32(np.column_stack([F.tilt, np.zeros(n)])), "POINT")
    _add_attr(me, "tf_air", np.asarray(show_air, bool), "POINT")
    _add_attr(me, "tf_gnd", np.asarray(show_gnd, bool), "POINT")
    me.update()
