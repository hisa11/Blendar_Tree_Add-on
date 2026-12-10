"""イルミネーションの UI（TreeForge の「拡張機能」パネルの中）。"""
from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty
from bpy.types import Operator, Panel

from . import colors


def _tree(context):
    obj = context.active_object
    if obj is not None and obj.tree_forge.is_tree:
        return obj
    if obj is not None and obj.parent is not None and obj.parent.tree_forge.is_tree:
        return obj.parent
    return None


class _Op(Operator):
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _tree(context) is not None


class _SceneOp(Operator):
    """シーン全体を変える操作（木が選ばれていなくても使える）。"""
    bl_options = {"REGISTER", "UNDO"}


class TREEFORGE_OT_illum_apply(_Op):
    bl_idname = "treeforge.illum_apply"
    bl_label = "反映"
    bl_description = "イルミネーションの設定を木に反映する（木は作り直さない）"

    def execute(self, context):
        from . import apply
        obj = _tree(context)
        apply.apply(context, obj)
        self.report({"INFO"}, obj.tf_illum.info or "球はありません")
        return {"FINISHED"}


class TREEFORGE_OT_illum_clear(_Op):
    bl_idname = "treeforge.illum_clear"
    bl_label = "取り除く"
    bl_description = "足した電飾を取り除く（この木では使わない設定にする）"

    def execute(self, context):
        from . import apply, props
        obj = _tree(context)
        props.set_quiet(obj.tf_illum, enabled=False)
        apply.clear(obj)
        return {"FINISHED"}


def _preset_items():
    return [(k, v["label"], "") for k, v in colors.PRESETS.items()]


class TREEFORGE_OT_illum_preset(_Op):
    bl_idname = "treeforge.illum_preset"
    bl_label = "色のプリセット"
    bl_description = "色・色の付け方をまとめて入れる（置き方や点灯は変えない）"

    preset: EnumProperty(name="プリセット", items=_preset_items())

    def execute(self, context):
        from . import apply, props
        obj = _tree(context)
        s = obj.tf_illum
        pr = colors.PRESETS[self.preset]
        kw = dict(pr["settings"])
        for i in range(4):
            kw[f"col{i + 1}"] = pr["colors"][i]
        kw["weights"] = pr["weights"]
        props.set_quiet(s, **kw)
        if s.enabled:
            apply.apply(context, obj)
        return {"FINISHED"}


class TREEFORGE_OT_illum_night(_SceneOp):
    bl_idname = "treeforge.illum_night"
    bl_label = "夜の空にする"
    bl_description = "ワールドを暗い夜の色にする。太陽光が昼の明るさのままだと電飾が目立たないので、必要なら弱める"

    dim_sun: BoolProperty(name="太陽光を弱める", default=True, description="シーンの太陽光（Sun）の強さを 3% にする")

    def execute(self, context):
        sc = context.scene
        w = sc.world or bpy.data.worlds.new("World")
        sc.world = w
        if w.node_tree is None:
            w.use_nodes = True
        nt = w.node_tree
        bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None) or nt.nodes.new("ShaderNodeBackground")
        for lk in list(nt.links):
            if lk.to_node is bg:
                nt.links.remove(lk)
        bg.inputs["Color"].default_value = (0.012, 0.02, 0.05, 1.0)
        bg.inputs["Strength"].default_value = 0.5
        out = next((n for n in nt.nodes if n.type == "OUTPUT_WORLD"), None) or nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
        if self.dim_sun:
            for o in sc.objects:
                if o.type == "LIGHT" and o.data.type == "SUN":
                    o.data.energy *= 0.03
        return {"FINISHED"}


GLOW_GROUP = "TreeForge_Glow"


class TREEFORGE_OT_illum_glow(_SceneOp):
    bl_idname = "treeforge.illum_glow"
    bl_label = "グローを足す"
    bl_description = "コンポジットに Glare（Bloom）を入れて、電球のにじみ・光の広がりを足す（レンダリングに効く。Blender 5 のコンポジット）"

    def execute(self, context):
        sc = context.scene
        g = bpy.data.node_groups.get(GLOW_GROUP)
        if g is not None:
            bpy.data.node_groups.remove(g)
        g = bpy.data.node_groups.new(GLOW_GROUP, "CompositorNodeTree")
        g.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        rl = g.nodes.new("CompositorNodeRLayers")
        rl.location = (-300, 0)
        gl = g.nodes.new("CompositorNodeGlare")
        gl.location = (0, 0)
        gl.inputs["Type"].default_value = "Bloom"
        gl.inputs["Threshold"].default_value = 1.0
        gl.inputs["Strength"].default_value = 0.6
        gl.inputs["Size"].default_value = 0.6
        out = g.nodes.new("NodeGroupOutput")
        out.location = (300, 0)
        g.links.new(rl.outputs["Image"], gl.inputs["Image"])
        g.links.new(gl.outputs["Image"], out.inputs[0])
        sc.compositing_node_group = g
        return {"FINISHED"}


class TREEFORGE_PT_illum(Panel):
    bl_idname = "TREEFORGE_PT_illum"
    bl_label = "イルミネーション"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "TreeForge"
    bl_parent_id = "TREEFORGE_PT_extensions"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return _tree(context) is not None

    def draw_header(self, context):
        self.layout.prop(_tree(context).tf_illum, "enabled", text="")

    @staticmethod
    def _layer(lay, s, on, *props_):
        box = lay.box()
        box.prop(s, on, toggle=1)
        if getattr(s, on):
            col = box.column(align=True)
            for p in props_:
                col.prop(s, p)

    def draw(self, context):
        obj = _tree(context)
        s = obj.tf_illum
        lay = self.layout
        lay.active = s.enabled

        box = lay.box()
        box.label(text="置き方（電線の通し方）")
        self._layer(box, s, "trunk_on", "trunk_style", "trunk_extent", "wrap_pitch")
        self._layer(box, s, "branch_on", "branch_style", "branch_levels", "branch_density", "branch_start")
        self._layer(box, s, "crown_on", "crown_spacing", "crown_shell", "crown_offset")
        self._layer(box, s, "icicle_on", "icicle_count", "icicle_length")
        col = box.column(align=True)
        col.prop(s, "bulb_pitch")
        col.prop(s, "max_bulbs")

        box = lay.box()
        box.label(text="色")
        box.operator_menu_enum("treeforge.illum_preset", "preset", text="プリセット", icon="COLOR")
        box.prop(s, "color_scheme", text="")
        box.prop(s, "color_count")
        for i in range(1, s.color_count + 1):
            row = box.row(align=True)
            row.prop(s, f"col{i}", text="")
            row.prop(s, "weights", index=i - 1, text="割合", slider=True)
        box.prop(s, "sprinkle", slider=True)
        sch = s.color_scheme
        if sch in ("PATCHES", "SPLIT", "GRADIENT"):
            box.prop(s, "patch_size")
        if sch in ("SPLIT", "GRADIENT"):
            col = box.column(align=True)
            col.prop(s, "split_axis", text="軸")
            if s.split_axis != "ANGLE":
                col.prop(s, "split_measure", text="測り方")
            if s.split_axis == "ANGLE":
                col.prop(s, "split_dir_deg")
            col.prop(s, "split_shift", slider=True)
            if sch == "SPLIT":
                col.prop(s, "split_blend", slider=True)
            col.prop(s, "split_wobble", slider=True)
            col.prop(s, "jitter", slider=True)
        if sch == "ALTERNATE":
            box.prop(s, "alt_run")

        box = lay.box()
        box.label(text="点灯（シーンの時刻で動く）")
        box.prop(s, "anim_mode", text="")
        if s.anim_mode != "STEADY":
            col = box.column(align=True)
            col.prop(s, "anim_period")
            if s.anim_mode != "SWEEP":
                col.prop(s, "anim_depth", slider=True)
            if s.anim_mode == "TWINKLE":
                col.prop(s, "twinkle_ratio", slider=True)
            if s.anim_mode in ("TWINKLE", "WAVE"):
                col.prop(s, "twinkle_sharp")
            if s.anim_mode == "BREATHE":
                col.prop(s, "phase_spread", slider=True)
            if s.anim_mode in ("WAVE", "SWEEP"):
                col.prop(s, "wave_axis", text="向き")
            if s.anim_mode == "WAVE":
                col.prop(s, "wave_length")
            if s.anim_mode == "SWEEP":
                col.prop(s, "sweep_width", slider=True)

        box = lay.box()
        box.label(text="球・電線・光")
        col = box.column(align=True)
        col.prop(s, "bulb_size")
        col.prop(s, "strength")
        col.prop(s, "str_jitter", slider=True)
        row = box.row(align=True)
        row.prop(s, "wire_on")
        if s.wire_on:
            row.prop(s, "wire_color", text="")
            box.prop(s, "wire_radius")
        box.prop(s, "seed")

        lay.prop(s, "auto_apply")
        row = lay.row(align=True)
        row.operator("treeforge.illum_apply", icon="FILE_REFRESH")
        row.operator("treeforge.illum_clear", icon="LOOP_BACK")
        row = lay.row(align=True)
        row.operator("treeforge.illum_night", icon="LIGHT_SUN")
        row.operator("treeforge.illum_glow", icon="SHADING_RENDERED")
        if s.info:
            lay.label(text=s.info)


CLASSES = (TREEFORGE_OT_illum_apply, TREEFORGE_OT_illum_clear, TREEFORGE_OT_illum_preset, TREEFORGE_OT_illum_night,
           TREEFORGE_OT_illum_glow, TREEFORGE_PT_illum)
