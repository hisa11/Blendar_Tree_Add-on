"""イルミネーションを、木の Blender データに反映する（木そのものは作り直さない）。

木の子オブジェクト <木>_Lights（球 = 頂点、電線 = 辺、属性つき）を作り、GN で球と電線にする。
骨格は、木を作ったとき（on_built）に覚えておく。覚えていなければ（ファイルを開き直した直後など）、同じパラメータで作り直して得る。
"""
from __future__ import annotations

import hashlib

import numpy as np

import bpy

from ... import props as tf_props
from ...blender import build_mesh
from ...core import pipeline
from . import gn, plan as planning

ROLE = "lights"
BULB_MATERIAL = "TF_Illum_Bulb"
WIRE_MATERIAL = "TF_Illum_Wire"

_SKELETONS: dict = {}          # Object.session_uid → (パラメータの指紋, 骨格)


def _digest(ns) -> str:
    return hashlib.md5(repr(sorted(vars(ns).items())).encode()).hexdigest()


def remember(obj, ns, tree) -> None:
    """木を作ったとき: この木で使うなら、骨格を覚える（次の反映で木を作り直さずに済む）。"""
    _SKELETONS[obj.session_uid] = (_digest(ns), tree.skeleton)


def forget(obj) -> None:
    _SKELETONS.pop(obj.session_uid, None)


def skeleton_of(obj, ns):
    got = _SKELETONS.get(obj.session_uid)
    d = _digest(ns)
    if got is not None and got[0] == d:
        return got[1]
    tree = pipeline.generate(ns)
    _SKELETONS[obj.session_uid] = (d, tree.skeleton)
    return tree.skeleton


def bulb_material():
    mat = bpy.data.materials.get(BULB_MATERIAL)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(BULB_MATERIAL)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (300, 0)
    em = nt.nodes.new("ShaderNodeEmission")
    em.location = (80, 0)
    em.inputs["Strength"].default_value = 1.0               # 強さは GN の tf_rgb に含めてある
    at = nt.nodes.new("ShaderNodeAttribute")
    at.location = (-180, 0)
    at.attribute_type = "INSTANCER"
    at.attribute_name = "tf_rgb"
    nt.links.new(at.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def wire_material(color):
    mat = bpy.data.materials.get(WIRE_MATERIAL)
    if mat is None:
        mat = bpy.data.materials.new(WIRE_MATERIAL)
        mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (float(color[0]), float(color[1]), float(color[2]), 1.0)
        bsdf.inputs["Roughness"].default_value = 0.55
    return mat


def _remove_object(o) -> None:
    me = o.data
    bpy.data.objects.remove(o)
    if me is not None and me.users == 0:
        bpy.data.meshes.remove(me)


def clear(obj) -> None:
    o = build_mesh._adopt(obj, None, ROLE)
    if o is not None:
        _remove_object(o)
    forget(obj)
    obj.tf_illum.info = ""


def _child(context, obj, name):
    o = build_mesh._adopt(obj, None, ROLE)
    if o is None:
        o = bpy.data.objects.new(name, bpy.data.meshes.new(name))
        o[build_mesh.ROLE_KEY] = ROLE
        for col in obj.users_collection:
            col.objects.link(o)
        o.parent = obj
    o.name = name
    return o


def _color_attr(me, name, rgb):
    rgba = np.ones((len(rgb), 4), np.float32)
    rgba[:, :3] = rgb
    a = me.attributes.new(name, "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", rgba.ravel())


def _float_attr(me, name, v):
    a = me.attributes.new(name, "FLOAT", "POINT")
    a.data.foreach_set("value", np.asarray(v, np.float32))


def fill_mesh(me, p: planning.Plan) -> None:
    L = p.L
    me.vertices.add(L.n)
    me.vertices.foreach_set("co", L.pos.astype(np.float32).ravel())
    if len(L.edges):
        me.edges.add(len(L.edges))
        me.edges.foreach_set("vertices", L.edges.astype(np.int32).ravel())
    _color_attr(me, "tf_col", p.col)
    _color_attr(me, "tf_col2", p.col2)
    for name, v in (("tf_ph", p.ph), ("tf_rate", p.rate), ("tf_tw", p.tw), ("tf_u", p.u), ("tf_jit", p.jit)):
        _float_attr(me, name, v)
    me.update()


def leaf_positions(pg) -> np.ndarray:
    lo = pg.leaves_object
    if lo is None or lo.data is None or len(lo.data.vertices) == 0:
        return np.zeros((0, 3), np.float32)
    pos = np.zeros((len(lo.data.vertices), 3), np.float32)
    lo.data.vertices.foreach_get("co", pos.reshape(-1))
    return pos


def apply(context, obj) -> None:
    """obj の tf_illum の設定を反映する。無効なら取り除く。"""
    s = obj.tf_illum
    pg = obj.tree_forge
    if not s.enabled or not pg.is_tree:
        clear(obj)
        return
    ns = tf_props.read(pg)
    st = planning.Settings.from_group(s)
    sk = skeleton_of(obj, ns)
    rng = np.random.default_rng([int(st.seed), int(pg.seed), 8723])
    res = planning.plan(sk, leaf_positions(pg), st, rng)
    if res is None:
        o = build_mesh._adopt(obj, None, ROLE)
        if o is not None:
            _remove_object(o)
        s.info = "球がありません（置き方の設定で、付ける場所を選んでください）"
        return
    lo = _child(context, obj, f"{obj.name}_Lights")
    me = bpy.data.meshes.new(lo.name)
    fill_mesh(me, res)
    build_mesh._replace_mesh(lo, me)
    ng = gn.build_group(f"TG_Illum_{obj.name}", st, res.u_lo, res.u_hi, bulb_material(), wire_material(st.wire_color))
    gn.attach(lo, ng)
    L = res.L
    cnt = np.bincount(L.part, minlength=4)
    s.info = (f"球 {L.n:,}（幹 {cnt[0]:,} / 枝 {cnt[1]:,} / 樹冠 {cnt[2]:,} / つらら {cnt[3]:,}）、"
              f"電線 {int(L.strand.max()) + 1 - cnt[2]:,} 本")
