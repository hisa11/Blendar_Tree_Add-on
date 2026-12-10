"""イルミネーション（TreeForge の同梱の拡張機能）。bpy を使う部分は有効にしたときに読み込む。"""
from ..base import Extension, ExtContext


class IlluminationExtension(Extension):
    id = "illumination"
    name = "イルミネーション"
    version = "0.1.0"
    description = ("木に電飾を付ける。幹巻き・枝沿い・樹冠・つららの置き方と、色のまばら・ムラ・境・グラデーション・"
                   "交互、またたき・波・色の掃引などの点灯を選べる。")

    def classes(self):
        from . import props, ui
        return (props.TF_IllumProps,) + tuple(ui.CLASSES)

    def register(self):
        import bpy
        from bpy.props import PointerProperty
        from . import props
        bpy.types.Object.tf_illum = PointerProperty(type=props.TF_IllumProps)

    def unregister(self):
        import bpy
        if hasattr(bpy.types.Object, "tf_illum"):
            del bpy.types.Object.tf_illum

    def on_built(self, ctx: ExtContext):
        from . import apply
        obj = ctx.obj
        if obj is not None and obj.tf_illum.enabled:
            apply.remember(obj, ctx.params, ctx.tree)          # 骨格を覚えて、設定を変えるたびに木を作り直さずに済ませる
            apply.apply(ctx.context, obj)

    def on_remove(self, obj):
        from . import apply
        if hasattr(obj, "tf_illum"):
            apply.clear(obj)


EXTENSION = IlluminationExtension
