"""葉・花を Instance on Points で置く固定構成の Geometry Nodes。

モディファイアの入力（modifier["Socket_x"] / modifier.properties）は一切使わない。
インスタンス元オブジェクトとマテリアルはノードの default_value に直接入れる。
そのため 5.1 と 5.2 以降で同じコードが動く。木ごとに専用のノードグループを持つ。

  点群メッシュの属性: is_leaf / is_flower (BOOLEAN), leaf_rot (QUATERNION), leaf_scale (FLOAT_VECTOR)
  [Group Input] → Instance on Points(葉) ┐
                  Instance on Points(花) ┴→ Join Geometry → [Group Output]
  インスタンス元 = Object Info → Set Material → Instance
"""
from __future__ import annotations

import bpy

MODIFIER_NAME = "TG_Leaves"


def _node(ng, bl_idname, x, y, label=None):
    n = ng.nodes.new(bl_idname)
    n.location = (x, y)
    if label:
        n.label = label
    return n


def _named_attr(ng, name, data_type, x, y):
    n = _node(ng, "GeometryNodeInputNamedAttribute", x, y, name)
    n.data_type = data_type
    n.inputs["Name"].default_value = name
    return n.outputs["Attribute"]


def _bool_node(ng, op, a, b, x, y):
    n = _node(ng, "FunctionNodeBooleanMath", x, y)
    n.operation = op
    ng.links.new(a, n.inputs[0])
    if b is not None:
        ng.links.new(b, n.inputs[1])
    return n.outputs[0]


def _hidden(ng, hide, x, y):
    """木から消す点（拡張機能「落葉・花吹雪」が付ける属性）。属性が無ければ全部 false = 何も消えない。
    STATIC: tf_hide。DYNAMIC: tf_falls かつ 現在の秒 >= tf_fall_t0（フレームで消えていく。シーンの時間に依存する）。"""
    if hide == "STATIC":
        return _named_attr(ng, "tf_hide", "BOOLEAN", x, y)
    falls = _named_attr(ng, "tf_falls", "BOOLEAN", x, y)
    t0 = _named_attr(ng, "tf_fall_t0", "FLOAT", x, y - 100)
    now = _node(ng, "GeometryNodeInputSceneTime", x, y - 200)
    cmp_ = _node(ng, "FunctionNodeCompare", x + 220, y - 150)
    cmp_.data_type, cmp_.operation = "FLOAT", "GREATER_EQUAL"
    ng.links.new(now.outputs["Seconds"], cmp_.inputs[0])
    ng.links.new(t0, cmp_.inputs[1])
    return _bool_node(ng, "AND", falls, cmp_.outputs[0], x + 440, y)


def _instancer(ng, flag_attr, src_obj, mat, x, y, hide=None):
    """flag_attr の点だけに src_obj を置く。(Instances 出力ソケット) を返す。hide があれば、その点は置かない。"""
    sel = _named_attr(ng, flag_attr, "BOOLEAN", x, y + 220)
    if hide:
        gone = _hidden(ng, hide, x - 500, y + 500)
        sel = _bool_node(ng, "AND", sel, _bool_node(ng, "NOT", gone, None, x + 100, y + 400), x + 300, y + 300)
    rot = _named_attr(ng, "leaf_rot", "QUATERNION", x, y + 120)
    scl = _named_attr(ng, "leaf_scale", "FLOAT_VECTOR", x, y + 20)
    info = _node(ng, "GeometryNodeObjectInfo", x, y - 180, "Source")
    info.transform_space = "ORIGINAL"
    info.inputs["Object"].default_value = src_obj
    info.inputs["As Instance"].default_value = False
    setm = _node(ng, "GeometryNodeSetMaterial", x + 220, y - 180)
    if mat is not None:
        setm.inputs["Material"].default_value = mat
    ng.links.new(info.outputs["Geometry"], setm.inputs["Geometry"])
    iop = _node(ng, "GeometryNodeInstanceOnPoints", x + 440, y)
    ng.links.new(sel, iop.inputs["Selection"])
    ng.links.new(setm.outputs["Geometry"], iop.inputs["Instance"])
    ng.links.new(rot, iop.inputs["Rotation"])
    ng.links.new(scl, iop.inputs["Scale"])
    return iop


def ensure_group(name: str):
    ng = bpy.data.node_groups.get(name)
    if ng is None:
        ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
        ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    else:
        ng.nodes.clear()
    return ng


def build_group(name: str, leaf_src, leaf_mat, flower_src=None, flower_mat=None, hide=None):
    """hide: None（既定。ノードは従来と同じ）/ "STATIC" / "DYNAMIC"。拡張機能が木から消す点の扱い。"""
    ng = ensure_group(name)
    gin = _node(ng, "NodeGroupInput", -300, 0)
    gout = _node(ng, "NodeGroupOutput", 1100, 0)
    join = _node(ng, "GeometryNodeJoinGeometry", 900, 0)
    leaves = _instancer(ng, "is_leaf", leaf_src, leaf_mat, 0, 200, hide)
    ng.links.new(gin.outputs[0], leaves.inputs["Points"])
    ng.links.new(leaves.outputs["Instances"], join.inputs["Geometry"])
    if flower_src is not None:
        flowers = _instancer(ng, "is_flower", flower_src, flower_mat, 0, -450, hide)
        ng.links.new(gin.outputs[0], flowers.inputs["Points"])
        ng.links.new(flowers.outputs["Instances"], join.inputs["Geometry"])
    ng.links.new(join.outputs["Geometry"], gout.inputs[0])
    return ng


def attach(leaves_obj, ng) -> None:
    mod = leaves_obj.modifiers.get(MODIFIER_NAME)
    if mod is None:
        mod = leaves_obj.modifiers.new(MODIFIER_NAME, "NODES")
    mod.node_group = ng


def set_materials(ng, leaf_mat, flower_mat) -> None:
    """既存グループの Set Material を差し替える（再生成せずにマテリアルだけ変える用）。"""
    setm = [n for n in ng.nodes if n.bl_idname == "GeometryNodeSetMaterial"]
    setm.sort(key=lambda n: -n.location.y)         # 上 = 葉、下 = 花
    for n, m in zip(setm, (leaf_mat, flower_mat)):
        if m is not None:
            n.inputs["Material"].default_value = m


def realize_copy(ng):
    """書き出し用: Join の後ろに Realize Instances を挟んだ複製ノードグループを返す。"""
    cp = ng.copy()
    cp.name = ng.name + "_realize"
    join = next(n for n in cp.nodes if n.bl_idname == "GeometryNodeJoinGeometry")
    gout = next(n for n in cp.nodes if n.bl_idname == "NodeGroupOutput")
    real = cp.nodes.new("GeometryNodeRealizeInstances")
    real.location = (1000, 0)
    cp.links.new(join.outputs["Geometry"], real.inputs["Geometry"])
    cp.links.new(real.outputs["Geometry"], gout.inputs[0])
    return cp


def group_parts(ng):
    """既存グループから (葉の元, 葉の材質, 花の元, 花の材質) を取り出す（ノードの値から。上 = 葉、下 = 花）。"""
    infos = sorted([n for n in ng.nodes if n.bl_idname == "GeometryNodeObjectInfo"], key=lambda n: -n.location.y)
    setm = sorted([n for n in ng.nodes if n.bl_idname == "GeometryNodeSetMaterial"], key=lambda n: -n.location.y)
    src = [n.inputs["Object"].default_value for n in infos]
    mat = [n.inputs["Material"].default_value for n in setm]
    src += [None] * (2 - len(src))
    mat += [None] * (2 - len(mat))
    return src[0], mat[0], src[1], mat[1]


def rebuild(leaves_obj, hide=None):
    """葉の GN を、木から消す点の扱い（hide）を変えて作り直す。元・材質は今のグループのまま。変更が無ければ何もしない。"""
    mod = leaves_obj.modifiers.get(MODIFIER_NAME)
    if mod is None or mod.node_group is None:
        return None
    ng = mod.node_group
    has_time = any(n.bl_idname == "GeometryNodeInputSceneTime" for n in ng.nodes)
    has_static = any(n.bl_idname == "GeometryNodeInputNamedAttribute" and n.inputs["Name"].default_value == "tf_hide"
                     for n in ng.nodes)
    cur = "DYNAMIC" if has_time else ("STATIC" if has_static else None)
    if cur == hide:
        return ng
    leaf_src, leaf_mat, flower_src, flower_mat = group_parts(ng)
    return build_group(ng.name, leaf_src, leaf_mat, flower_src, flower_mat, hide)

