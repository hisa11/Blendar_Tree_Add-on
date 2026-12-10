"""イルミネーションの Geometry Nodes。式は anim.py と同じ（変えるときは両方）。モディファイアの入力は使わず、定数はノードの値に直接入れる。

点群メッシュ（球 = 頂点、電線 = 辺）の属性（POINT）:
    tf_col tf_col2 (FLOAT_COLOR)   状態 A / B の色（B は掃引のときだけ使う）
    tf_ph tf_rate tf_tw tf_u tf_jit (FLOAT)   位相・周波数・またたく球か・波の座標・明るさの個体差
[Group Input] → Store Named Attribute(tf_rgb = 発光色) → Instance on Points(UV 球) ┐
              └→ Mesh to Curve → Curve to Mesh(細い管 = 電線) ──────────────────┴→ Join → [Group Output]
発光マテリアルは、インスタンスの属性 tf_rgb を Attribute ノード（Instancer）で読む。
"""
from __future__ import annotations

import math

import bpy

from ...blender.gn_expr import ExprBuilder
from . import plan as planning

MODIFIER_NAME = "TG_Illum"
SPHERE_SEGMENTS, SPHERE_RINGS = 10, 6


def _emission(b: ExprBuilder, s: planning.Settings, u_lo: float, u_hi: float):
    """発光色（FLOAT_COLOR のソケット）。"""
    col = b.attr("tf_col", "FLOAT_COLOR")
    A = 1.0
    mode = s.anim_mode
    if mode != "STEADY":
        t = b.scene_seconds()
        ph = b.attr("tf_ph", "FLOAT")
        two_pi = 2.0 * math.pi
        period = max(s.anim_period, 1e-3)
        if mode == "TWINKLE":
            x = b.mx(b.add(0.5, b.mul(0.5, b.cos(b.mul(two_pi, b.add(b.mul(b.attr("tf_rate", "FLOAT"), t), ph))))), 0.0)
            A = b.sub(1.0, b.mul(b.mul(s.anim_depth, b.attr("tf_tw", "FLOAT")), b.pow(x, s.twinkle_sharp)))
        elif mode == "BREATHE":
            c = b.cos(b.mul(two_pi, b.add(b.div(t, period), b.mul(ph, s.phase_spread))))
            A = b.sub(1.0, b.mul(s.anim_depth, b.sub(0.5, b.mul(0.5, c))))
        elif mode == "WAVE":
            u = b.attr("tf_u", "FLOAT")
            c = b.cos(b.mul(two_pi, b.sub(b.div(u, max(s.wave_length, 1e-3)), b.div(t, period))))
            x = b.mx(b.add(0.5, b.mul(0.5, c)), 0.0)
            A = b.sub(1.0, b.mul(s.anim_depth, b.sub(1.0, b.pow(x, s.twinkle_sharp))))
        elif mode == "SWEEP":
            u = b.attr("tf_u", "FLOAT")
            w = max(s.sweep_width * max(u_hi - u_lo, 1e-6), 1e-6)
            phi = b.fract(b.div(t, period))
            psi = b.sub(1.0, b.abs(b.sub(b.mul(2.0, phi), 1.0)))
            front = b.add(u_lo - w, b.mul(u_hi - u_lo + 2.0 * w, psi))
            x = b.clamp01(b.div(b.sub(u, b.sub(front, w)), 2.0 * w))
            mB = b.sub(1.0, b.mul(b.mul(x, x), b.sub(3.0, b.mul(2.0, x))))
            col2 = b.attr("tf_col2", "FLOAT_COLOR")
            diff = b.vmath("SUBTRACT", col2, col)
            col = b.vmath("ADD", col, b.vmath("SCALE", diff, scale=mB))
    gain = b.mul(b.attr("tf_jit", "FLOAT"), s.strength)
    if not isinstance(A, float):
        gain = b.mul(gain, A)
    return b.vmath("SCALE", col, scale=gain)


def build_group(name: str, s: planning.Settings, u_lo: float, u_hi: float, bulb_mat, wire_mat, realize: bool = False):
    """realize=True は、テスト・書き出し用（球を実メッシュにする。電線は作らない）。"""
    ng = bpy.data.node_groups.get(name)
    if ng is None:
        ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
        ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    else:
        ng.nodes.clear()
    b = ExprBuilder(ng)
    gin = b.node("NodeGroupInput")
    gout = b.node("NodeGroupOutput")

    rgb = _emission(b, s, u_lo, u_hi)
    sna = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT_COLOR", domain="POINT")
    ng.links.new(gin.outputs[0], sna.inputs["Geometry"])
    sna.inputs["Name"].default_value = "tf_rgb"
    ng.links.new(rgb, sna.inputs["Value"])

    sph = b.node("GeometryNodeMeshUVSphere")
    sph.inputs["Segments"].default_value = SPHERE_SEGMENTS
    sph.inputs["Rings"].default_value = SPHERE_RINGS
    sph.inputs["Radius"].default_value = float(s.bulb_size)
    setm = b.node("GeometryNodeSetMaterial")
    setm.inputs["Material"].default_value = bulb_mat
    ng.links.new(sph.outputs["Mesh"], setm.inputs["Geometry"])
    iop = b.node("GeometryNodeInstanceOnPoints")
    ng.links.new(sna.outputs[0], iop.inputs["Points"])
    ng.links.new(setm.outputs[0], iop.inputs["Instance"])
    bulbs = iop.outputs["Instances"]
    if realize:
        rl = b.node("GeometryNodeRealizeInstances")
        ng.links.new(bulbs, rl.inputs["Geometry"])
        bulbs = rl.outputs[0]

    join = b.node("GeometryNodeJoinGeometry")
    if s.wire_on and not realize:
        m2c = b.node("GeometryNodeMeshToCurve")
        ng.links.new(gin.outputs[0], m2c.inputs["Mesh"])
        circ = b.node("GeometryNodeCurvePrimitiveCircle")
        circ.inputs["Resolution"].default_value = 4
        circ.inputs["Radius"].default_value = float(s.wire_radius)
        c2m = b.node("GeometryNodeCurveToMesh")
        ng.links.new(m2c.outputs["Curve"], c2m.inputs["Curve"])
        ng.links.new(circ.outputs["Curve"], c2m.inputs["Profile Curve"])
        setw = b.node("GeometryNodeSetMaterial")
        setw.inputs["Material"].default_value = wire_mat
        ng.links.new(c2m.outputs["Mesh"], setw.inputs["Geometry"])
        ng.links.new(setw.outputs[0], join.inputs["Geometry"])
    ng.links.new(bulbs, join.inputs["Geometry"])
    ng.links.new(join.outputs[0], gout.inputs[0])
    return ng


def attach(obj, ng) -> None:
    mod = obj.modifiers.get(MODIFIER_NAME)
    if mod is None:
        mod = obj.modifiers.new(MODIFIER_NAME, "NODES")
    mod.node_group = ng
