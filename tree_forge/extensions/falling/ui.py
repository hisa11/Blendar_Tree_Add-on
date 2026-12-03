"""落葉・花吹雪の UI（TreeForge の「拡張機能」パネルの中）。"""
from __future__ import annotations

import bpy
from bpy.types import Operator, Panel

from ... import props as tf_props
from . import model


def _tree(context):
    obj = context.active_object
    if obj is not None and obj.tree_forge.is_tree:
        return obj
    if obj is not None and obj.parent is not None and obj.parent.tree_forge.is_tree:
        return obj.parent
    return None


class TREEFORGE_OT_fall_apply(Operator):
    bl_idname = "treeforge.fall_apply"
    bl_label = "反映"
    bl_description = "落葉・花吹雪の設定を木に反映する（木は作り直さない）"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _tree(context) is not None

    def execute(self, context):
        from . import apply
        obj = _tree(context)
        apply.apply(context, obj)
        self.report({"INFO"}, obj.tf_fall.info or "落ちる粒はありません")
        return {"FINISHED"}


class TREEFORGE_OT_fall_clear(Operator):
    bl_idname = "treeforge.fall_clear"
    bl_label = "元に戻す"
    bl_description = "足したオブジェクトを取り除き、木の葉を元に戻す（この木では使わない設定にする）"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _tree(context) is not None

    def execute(self, context):
        from . import apply, props
        obj = _tree(context)
        props.set_quiet(obj.tf_fall, enabled=False)
        apply.clear(obj)
        return {"FINISHED"}


class TREEFORGE_PT_fall(Panel):
    bl_idname = "TREEFORGE_PT_fall"
    bl_label = "落葉・花吹雪"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "TreeForge"
    bl_parent_id = "TREEFORGE_PT_extensions"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return _tree(context) is not None

    def draw_header(self, context):
        self.layout.prop(_tree(context).tf_fall, "enabled", text="")

    @staticmethod
    def _kind_box(lay, s, title, frac, show, ground, remove, cap):
        box = lay.box()
        box.label(text=title)
        box.prop(s, frac, slider=True)
        if cap < 1.0:
            note = "ほぼ落ちない樹種" if cap <= 0.15 else "落ちにくい樹種"
            box.label(text=f"{note}: 落ちやすさ {cap:.2f}" + ("（指定した割合に掛けます）" if s.species_factor else "（反映オフ）"), icon="INFO")
        row = box.row(align=True)
        row.prop(s, show, toggle=1)
        row.prop(s, ground, toggle=1)
        row.prop(s, remove, toggle=1)

    def draw(self, context):
        obj = _tree(context)
        s = obj.tf_fall
        ns = tf_props.read(obj.tree_forge)
        lay = self.layout
        lay.active = s.enabled
        lay.prop(s, "mode", expand=True)
        self._kind_box(lay, s, "葉", "leaf_fallen", "leaf_show_falling", "leaf_on_ground", "leaf_remove", model.leaf_cap(ns))
        if ns.flower_density > 0.0:
            self._kind_box(lay, s, "花（花びら）", "flower_fallen", "flower_show_falling", "flower_on_ground", "flower_remove",
                           model.flower_cap(ns))
        lay.prop(s, "species_factor")
        if s.mode == "STATIC":
            lay.prop(s, "airborne_ratio", slider=True)
        else:
            col = lay.column(align=True)
            col.prop(s, "start_frame")
            col.prop(s, "duration_frames")
        box = lay.box()
        box.label(text="風・動き")
        col = box.column(align=True)
        col.prop(s, "wind_speed")
        col.prop(s, "wind_dir_deg")
        col.prop(s, "gust", slider=True)
        col.prop(s, "gust_period")
        col = box.column(align=True)
        col.prop(s, "flutter")
        col.prop(s, "tumble")
        col.prop(s, "fall_speed")
        col.prop(s, "particle_scale")
        box = lay.box()
        box.label(text="地面・詳細")
        box.prop(s, "ground_object")
        box.prop(s, "ground_z")
        box.prop(s, "petals_per_flower")
        row = box.row(align=True)
        row.prop(s, "seed")
        row.prop(s, "max_instances")
        lay.prop(s, "auto_apply")
        row = lay.row(align=True)
        row.operator("treeforge.fall_apply", icon="FILE_REFRESH")
        row.operator("treeforge.fall_clear", icon="LOOP_BACK")
        if s.info:
            lay.label(text=s.info)
