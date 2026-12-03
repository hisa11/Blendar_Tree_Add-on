"""N パネル「拡張機能」（一覧・有効化・ディスクからインストール）。拡張機能のパネルはこの中に入る。"""
from __future__ import annotations

from pathlib import Path

import bpy
from bpy.props import StringProperty
from bpy.types import Operator, Panel

from ..extensions import REGISTRY, ExtensionError, host


class TREEFORGE_PT_extensions(Panel):
    bl_idname = "TREEFORGE_PT_extensions"
    bl_label = "拡張機能"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "TreeForge"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        lay = self.layout
        col = lay.column(align=True)
        for ext_id, ext in REGISTRY.exts.items():
            on = ext_id in REGISTRY.enabled
            row = col.row(align=True)
            op = row.operator("treeforge.ext_toggle", text=f"{ext.name}  {ext.version}",
                              icon="CHECKBOX_HLT" if on else "CHECKBOX_DEHLT", emboss=False)
            op.ext_id = ext_id
            if REGISTRY.source.get(ext_id, "builtin") != "builtin":
                op = row.operator("treeforge.ext_remove", text="", icon="TRASH")
                op.ext_id = ext_id
        for key, msg in REGISTRY.errors.items():
            lay.label(text=f"{key}: {msg}", icon="ERROR")
        row = lay.row(align=True)
        row.operator("treeforge.ext_install", icon="IMPORT")
        row.operator("treeforge.ext_reload", text="", icon="FILE_REFRESH")
        lay.label(text="拡張機能は Python のコードを実行します。信頼できるものだけ入れてください。", icon="ERROR")


class TREEFORGE_OT_ext_toggle(Operator):
    bl_idname = "treeforge.ext_toggle"
    bl_label = "拡張機能の有効・無効"
    bl_description = "拡張機能を有効にする / 無効にする（無効にすると、足したオブジェクトも取り除く）"
    bl_options = {"REGISTER", "UNDO"}

    ext_id: StringProperty()

    def execute(self, context):
        if self.ext_id not in REGISTRY.exts:
            return {"CANCELLED"}
        if self.ext_id in REGISTRY.enabled:
            host.disable(self.ext_id)
        else:
            REGISTRY.enable(self.ext_id)
        return {"FINISHED"}


class TREEFORGE_OT_ext_install(Operator):
    bl_idname = "treeforge.ext_install"
    bl_label = "ディスクからインストール"
    bl_description = "拡張機能の .py または .zip を選んで入れる（Python のコードを実行します。信頼できるものだけ）"

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.py;*.zip", options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            ext_id = REGISTRY.install(Path(self.filepath))
        except ExtensionError as e:
            self.report({"ERROR"}, f"入れられません: {e}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"拡張機能「{REGISTRY.exts[ext_id].name}」を入れました")
        return {"FINISHED"}


class TREEFORGE_OT_ext_remove(Operator):
    bl_idname = "treeforge.ext_remove"
    bl_label = "拡張機能を削除"
    bl_description = "入れた拡張機能を削除する（足したオブジェクトも取り除く）"
    bl_options = {"REGISTER", "UNDO"}

    ext_id: StringProperty()

    def execute(self, context):
        if self.ext_id not in REGISTRY.exts:
            return {"CANCELLED"}
        host.disable(self.ext_id)
        try:
            REGISTRY.uninstall(self.ext_id)
        except ExtensionError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class TREEFORGE_OT_ext_reload(Operator):
    bl_idname = "treeforge.ext_reload"
    bl_label = "拡張機能を読み込み直す"
    bl_description = "拡張機能のフォルダを読み直す（ファイルを書き換えたとき）"

    def execute(self, context):
        host.teardown()
        host.setup()
        return {"FINISHED"}


CLASSES = (TREEFORGE_PT_extensions, TREEFORGE_OT_ext_toggle, TREEFORGE_OT_ext_install, TREEFORGE_OT_ext_remove,
           TREEFORGE_OT_ext_reload)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
