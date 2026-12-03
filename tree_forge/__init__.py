"""TreeForge — 寸法指定でリアルな樹木を作る Blender 拡張機能。

bpy に依存するモジュールは register() の中で読み込む（core/ と schema は bpy なしでテストできる）。
"""

_modules: list = []


def register():
    from . import props
    from .blender import ext_ui, operators, ui
    from .extensions import host

    props.register()
    operators.register()
    ui.register()
    ext_ui.register()
    host.register()                  # 拡張機能（同梱 + ユーザーが入れたもの）。パネルは ext_ui の中に入るので最後
    _modules[:] = [props, operators, ui, ext_ui, host]


def unregister():
    for m in reversed(_modules):
        m.unregister()
    _modules.clear()
