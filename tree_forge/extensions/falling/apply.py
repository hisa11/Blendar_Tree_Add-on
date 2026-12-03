"""落葉・花吹雪を、木の Blender データに反映する（木そのものは作り直さない）。

木の葉の点群はそのままにして、
  ・落ちる粒を「木の下の子オブジェクト（<木>_Fall）」に点群として作り（GN で舞い・着地を計算）、
  ・木から減らす分は、葉の点群に属性（tf_hide / tf_falls + tf_fall_t0）を付けて GN で隠す。
元に戻すのは clear()。
"""
from __future__ import annotations

import numpy as np

import bpy

from ... import props as tf_props
from ...blender import build_mesh, gn_leaves
from ...core import leaf_shapes
from . import gn, model, plan as planning, points

FALL_ROLE = "fall"
PETAL_ROLE = "petal_src"
HIDE_ATTRS = ("tf_hide", "tf_falls", "tf_fall_t0")


def fps_of(scene) -> float:
    return scene.render.fps / scene.render.fps_base


def _read(me, name, shape, dtype=np.float32, member="value"):
    a = me.attributes.get(name)
    n = len(me.vertices)
    out = np.zeros((n,) + shape, dtype)
    if a is not None and n:
        a.data.foreach_get(member, out.reshape(-1))
    return out


def read_cloud(me):
    """木の葉の点群 → (位置, 向き(w,x,y,z), 大きさ, 色の個体差, 葉か, 花か)。"""
    n = len(me.vertices)
    pos = np.zeros((n, 3), np.float32)
    if n:
        me.vertices.foreach_get("co", pos.reshape(-1))
    return (pos, _read(me, "leaf_rot", (4,)), _read(me, "leaf_scale", (3,), member="vector"),
            _read(me, "leaf_var", ()), _read(me, "is_leaf", (), np.bool_), _read(me, "is_flower", (), np.bool_))


def _drop_attrs(me, names) -> None:
    for nme in names:
        a = me.attributes.get(nme)
        if a is not None:
            me.attributes.remove(a)


def _remove_object(o) -> None:
    me = o.data
    bpy.data.objects.remove(o)
    if me is not None and me.users == 0:
        bpy.data.meshes.remove(me)


def clear(obj) -> None:
    """足したオブジェクトと、葉の点群の属性を取り除き、葉の GN を元に戻す。"""
    for role in (FALL_ROLE, PETAL_ROLE):
        o = build_mesh._adopt(obj, None, role)
        if o is not None:
            _remove_object(o)
    lo = obj.tree_forge.leaves_object
    if lo is not None and lo.data is not None:
        _drop_attrs(lo.data, HIDE_ATTRS)
        gn_leaves.rebuild(lo, None)
    obj.tf_fall.info = ""


def _child(context, obj, role, name):
    o = build_mesh._adopt(obj, None, role)
    if o is None:
        o = bpy.data.objects.new(name, bpy.data.meshes.new(name))
        o[build_mesh.ROLE_KEY] = role
        for col in obj.users_collection:
            col.objects.link(o)
        o.parent = obj
    o.name = name
    return o


def apply(context, obj) -> None:
    """obj の tf_fall の設定を反映する。無効、または落ちる割合が 0 なら、取り除く。"""
    s = obj.tf_fall
    pg = obj.tree_forge
    lo = pg.leaves_object
    if lo is None or lo.data is None or not pg.is_tree:
        return
    if not s.enabled or (s.leaf_fallen <= 0.0 and s.flower_fallen <= 0.0):
        clear(obj)
        return
    ns = tf_props.read(pg)
    mod = lo.modifiers.get(gn_leaves.MODIFIER_NAME)
    if mod is None or mod.node_group is None:
        clear(obj)
        return
    pos, quat, scale, var, is_leaf, is_flower = read_cloud(lo.data)
    rng = np.random.default_rng([int(s.seed), int(pg.seed), 20260])
    res = planning.plan(ns, planning.Settings.from_group(s), fps_of(context.scene), pos, quat, scale, var, is_leaf, is_flower, rng)
    if res is None:
        clear(obj)
        return
    F, wind, dynamic = res["F"], res["wind"], res["dynamic"]

    # --- 木から減らす ---
    me = lo.data
    _drop_attrs(me, HIDE_ATTRS)
    hide = res["hide"]
    any_hide = bool(hide.any())
    if any_hide:
        if dynamic:
            build_mesh._add_attr(me, "tf_falls", hide, "POINT")
            build_mesh._add_attr(me, "tf_fall_t0", np.nan_to_num(res["t0_src"], nan=0.0).astype(np.float32), "POINT")
        else:
            build_mesh._add_attr(me, "tf_hide", hide, "POINT")
    me.update()
    ng_leaves = gn_leaves.rebuild(lo, ("DYNAMIC" if dynamic else "STATIC") if any_hide else None)

    # --- 落ちる粒 ---
    leaf_src, leaf_mat, flower_src, flower_mat = gn_leaves.group_parts(ng_leaves)
    petal_src = None
    if np.any(F.kind == model.KIND_PETAL):
        v, t, uv = leaf_shapes.petal_source(ns)
        petal_src = build_mesh._ensure_source(context, obj, PETAL_ROLE, f"{obj.name}_PetalSrc", v, t, uv, None)
    fo = _child(context, obj, FALL_ROLE, f"{obj.name}_Fall")
    new_me = bpy.data.meshes.new(fo.name)
    points.fill_fall_points(new_me, F, res["air"], res["gnd"])
    build_mesh._replace_mesh(fo, new_me)
    ng = gn.build_group(f"TG_Fall_{obj.name}", leaf_src, leaf_mat, petal_src, flower_mat, wind, dynamic,
                        s.ground_object, s.ground_z)
    gn.attach(fo, ng)
    n_leaf = int(np.sum(F.kind == model.KIND_LEAF))
    n_pet = int(np.sum(F.kind == model.KIND_PETAL))
    note = f"（上限 {s.max_instances:,} で間引き、全 {res['n_total']:,}）" if res["n_total"] > F.n else ""
    s.info = (f"落ちる葉 {n_leaf:,} / 花びら {n_pet:,}{note}、木から減らす点 {int(hide.sum()):,}")
