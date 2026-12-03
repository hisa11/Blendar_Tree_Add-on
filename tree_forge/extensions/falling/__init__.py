"""落葉・花吹雪（TreeForge の同梱の拡張機能）。bpy を使う部分は有効にしたときに読み込む。"""
from ..base import Extension, ExtContext


class FallingExtension(Extension):
    id = "falling"
    name = "落葉・花吹雪"
    version = "0.1.0"
    description = "桜の花びらや落ち葉を、風で舞わせて落とす（動的）。落ちた割合を指定して、地面に落ち葉を置く（静的）。"

    def classes(self):
        from . import props, ui
        return (props.TF_FallProps, ui.TREEFORGE_OT_fall_apply, ui.TREEFORGE_OT_fall_clear, ui.TREEFORGE_PT_fall)

    def register(self):
        import bpy
        from bpy.props import PointerProperty
        from . import props
        bpy.types.Object.tf_fall = PointerProperty(type=props.TF_FallProps)

    def unregister(self):
        import bpy
        if hasattr(bpy.types.Object, "tf_fall"):
            del bpy.types.Object.tf_fall

    def on_built(self, ctx: ExtContext):
        from . import apply
        if ctx.obj is not None and ctx.obj.tf_fall.enabled:
            apply.apply(ctx.context, ctx.obj)

    def on_remove(self, obj):
        from . import apply
        if hasattr(obj, "tf_fall"):
            apply.clear(obj)


EXTENSION = FallingExtension
