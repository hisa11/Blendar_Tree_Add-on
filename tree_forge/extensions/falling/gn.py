"""落葉・花吹雪の Geometry Nodes。粒（点）ごとの定数から、フレームごとの位置・向き・表示を閉じた式で求める。
式は model.py の position() と同じ（変えるときは両方）。モディファイアの入力は使わず、定数はノードの値に直接入れる
（5.1 と 5.2 で同じコードが動く）。

点群メッシュの属性（POINT）:
    leaf_rot(QUATERNION) leaf_scale(VECTOR) leaf_var is_leaf is_flower   木にあるときの向き・大きさ（is_flower = 花びら）
    tf_t0 tf_vz tf_wf tf_amp tf_freq tf_phi tf_psi tf_omega tf_spin0 tf_yaw (FLOAT) tf_p0 tf_axis tf_tilt (VECTOR)
    tf_p0 = 離れる位置（点の位置と同じ。Set Position の後でも変わらない元の位置）
    tf_air tf_gnd (BOOLEAN)   空中で見せるか・地面で見せるか
[Group Input] → Set Position → Instance on Points(葉 / 花びら) → Join → [Group Output]
"""
from __future__ import annotations

import math

import bpy

from ...blender.gn_expr import ExprBuilder as _B
from . import model

MODIFIER_NAME = "TG_Fall"
RAY_FROM_Z = 1000.0            # 地面への光線の始点の高さ [m]（木のローカル座標）


def _flight_terms(b: _B, w: model.Wind, tt, P):
    """離れて tt 秒後の (風の向きの距離, 風と直角の揺れ, 上下の揺れ)。P は粒ごとの定数のソケット。"""
    tau, om = max(w.lag, 1e-3), w.omega_g
    drift = b.add(tt, b.mul(-tau, b.sub(1.0, b.exp(b.mul(tt, -1.0 / tau)))))
    gust = b.mul(w.gust / om, b.sub(b.cos(P["psi"]), b.cos(b.add(b.mul(tt, om), P["psi"]))))
    along = b.mul(b.mul(P["wf"], w.speed), b.add(drift, gust))
    r = b.sub(1.0, b.exp(b.mul(tt, -1.0 / model.RAMP_S)))
    a2 = b.mul(2.0 * math.pi, b.mul(P["freq"], tt))                       # 2π f t
    amp_r = b.mul(P["amp"], r)
    side = b.mul(amp_r, b.sin(b.add(a2, P["phi"])))
    fore = b.mul(b.mul(0.35, amp_r), b.sin(b.add(b.mul(a2, 1.31), b.add(P["phi"], 1.2))))
    zw = b.mul(b.mul(0.15, amp_r), b.sin(b.add(b.mul(a2, 1.9), b.add(P["phi"], 2.1))))
    return b.add(along, fore), side, zw


def _xy_at(b: _B, w, tt, P, x0, y0):
    ex, ey = w.e_w[0], w.e_w[1]
    px, py = w.e_p[0], w.e_p[1]
    al, side, _ = _flight_terms(b, w, tt, P)
    x = b.add(x0, b.add(b.mul(al, ex), b.mul(side, px)))
    y = b.add(y0, b.add(b.mul(al, ey), b.mul(side, py)))
    return x, y


def build_group(name: str, leaf_src, leaf_mat, petal_src, petal_mat, wind: model.Wind, dynamic: bool,
                ground_obj=None, ground_z: float = 0.0):
    ng = bpy.data.node_groups.get(name)
    if ng is None:
        ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
        ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    else:
        ng.nodes.clear()
    b = _B(ng)
    gin = b.node("NodeGroupInput")
    gout = b.node("NodeGroupOutput")

    P = {k: b.attr(f"tf_{k}", "FLOAT") for k in ("t0", "vz", "wf", "amp", "freq", "phi", "psi", "omega", "spin0", "yaw")}
    axis = b.attr("tf_axis", "FLOAT_VECTOR")
    tilt = b.attr("tf_tilt", "FLOAT_VECTOR")
    # 離れた位置は属性で持つ。Position ノードだと、Set Position の後の（動いた）位置で評価し直されて、着地の判定などがずれる
    p0 = b.attr("tf_p0", "FLOAT_VECTOR")
    x0, y0, z0 = b.xyz(p0)

    if dynamic:
        t_abs = b.node("GeometryNodeInputSceneTime").outputs["Seconds"]
    else:
        v = b.node("ShaderNodeValue")
        v.outputs[0].default_value = 0.0
        t_abs = v.outputs[0]
    rel = b.sub(t_abs, P["t0"])

    # --- 地面の高さと着地までの時間 ---
    normal = None
    if ground_obj is None:
        zg = float(ground_z)
        T = b.div(b.mx(b.sub(z0, zg), 0.0), P["vz"])
    else:
        info = b.node("GeometryNodeObjectInfo", transform_space="RELATIVE")
        info.inputs["Object"].default_value = ground_obj
        info.inputs["As Instance"].default_value = False

        def ray(x, y):
            r = b.node("GeometryNodeRaycast", data_type="FLOAT")
            ng.links.new(info.outputs["Geometry"], r.inputs["Target Geometry"])
            b.put(r, "Source Position", b.vec(x, y, RAY_FROM_Z))
            r.inputs["Ray Direction"].default_value = (0.0, 0.0, -1.0)
            r.inputs["Ray Length"].default_value = 2.0 * RAY_FROM_Z
            hz = b.xyz(r.outputs["Hit Position"])[2]
            return b.switch("FLOAT", r.outputs["Is Hit"], float(ground_z), hz), r.outputs["Hit Normal"], r.outputs["Is Hit"]

        def t_to(zg_):
            return b.div(b.mx(b.sub(z0, zg_), 0.0), P["vz"])

        T0 = t_to(float(ground_z))
        xa, ya = _xy_at(b, wind, T0, P, x0, y0)
        zg1, _, _ = ray(xa, ya)
        xb, yb = _xy_at(b, wind, t_to(zg1), P, x0, y0)
        zg, normal, hit = ray(xb, yb)
        T = t_to(zg)

    tt = b.mn(b.mx(rel, 0.0), T)                                          # 離れてからの経過（着地で止まる）
    along, side, zw = _flight_terms(b, wind, tt, P)
    ex, ey, px, py = wind.e_w[0], wind.e_w[1], wind.e_p[0], wind.e_p[1]
    x = b.add(x0, b.add(b.mul(along, ex), b.mul(side, px)))
    y = b.add(y0, b.add(b.mul(along, ey), b.mul(side, py)))
    zfly = b.add(b.sub(z0, b.mul(P["vz"], tt)), zw)
    floor = b.add(zg, model.GROUND_EPS)
    landed = b.cmp("GREATER_EQUAL", rel, T)
    air = b.band(b.cmp("GREATER_EQUAL", rel, 0.0), b.cmp("LESS_THAN", rel, T))
    z = b.switch("FLOAT", landed, b.mx(zfly, floor), floor)

    setp = b.node("GeometryNodeSetPosition")
    ng.links.new(gin.outputs[0], setp.inputs["Geometry"])
    b.put(setp, "Position", b.vec(x, y, z))

    # --- 向き: 空中は回転しながら、着地したら地面に平らに ---
    quat = b.attr("leaf_rot", "QUATERNION")
    ang = b.add(P["spin0"], b.mul(P["omega"], tt))
    aa = b.node("FunctionNodeAxisAngleToRotation")
    b.put(aa, 0, axis)
    b.put(aa, 1, ang)
    fly_rot = b.node("FunctionNodeRotateRotation")
    b.put(fly_rot, 0, quat)
    b.put(fly_rot, 1, aa.outputs[0])
    tx, ty, _ = b.xyz(tilt)
    eul = b.node("FunctionNodeEulerToRotation")
    b.put(eul, 0, b.vec(tx, ty, P["yaw"]))
    ground_rot = eul.outputs[0]
    if normal is not None:                                                # 斜面なら法線にそろえる
        al = b.node("FunctionNodeAlignRotationToVector", axis="Z")
        b.put(al, 0, ground_rot)
        al.inputs["Factor"].default_value = 1.0
        b.put(al, "Vector", normal)
        ground_rot = al.outputs[0]
    rot = b.switch("ROTATION", landed, fly_rot.outputs[0], ground_rot)

    # --- 表示: 空中は tf_air、地面は tf_gnd。木にある間（rel < 0）は出さない ---
    visible = b.bor(b.band(air, b.attr("tf_air", "BOOLEAN")), b.band(landed, b.attr("tf_gnd", "BOOLEAN")))
    scl = b.attr("leaf_scale", "FLOAT_VECTOR")

    join = b.node("GeometryNodeJoinGeometry")
    for flag, src, mat in (("is_leaf", leaf_src, leaf_mat), ("is_flower", petal_src, petal_mat)):
        if src is None:
            continue
        info = b.node("GeometryNodeObjectInfo", transform_space="ORIGINAL")
        info.inputs["Object"].default_value = src
        info.inputs["As Instance"].default_value = False
        setm = b.node("GeometryNodeSetMaterial")
        if mat is not None:
            setm.inputs["Material"].default_value = mat
        ng.links.new(info.outputs["Geometry"], setm.inputs["Geometry"])
        iop = b.node("GeometryNodeInstanceOnPoints")
        ng.links.new(setp.outputs[0], iop.inputs["Points"])
        b.put(iop, "Selection", b.band(visible, b.attr(flag, "BOOLEAN")))
        ng.links.new(setm.outputs[0], iop.inputs["Instance"])
        b.put(iop, "Rotation", rot)
        b.put(iop, "Scale", scl)
        ng.links.new(iop.outputs["Instances"], join.inputs["Geometry"])
    ng.links.new(join.outputs[0], gout.inputs[0])
    return ng


def attach(obj, ng) -> None:
    mod = obj.modifiers.get(MODIFIER_NAME)
    if mod is None:
        mod = obj.modifiers.new(MODIFIER_NAME, "NODES")
    mod.node_group = ng
