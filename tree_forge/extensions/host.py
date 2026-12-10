"""拡張機能の仕組みを Blender につなぐ（register / unregister から呼ぶ）。"""
from __future__ import annotations

import bpy

from .. import compat
from . import REGISTRY


def setup() -> None:
    """同梱の拡張機能と、ユーザーが入れた拡張機能を読み込む。"""
    from .falling import FallingExtension
    from .illumination import IlluminationExtension
    udir = compat.user_extension_dir()
    REGISTRY.user_dir = udir
    REGISTRY.state_file = udir / "_state.json"
    REGISTRY.register_class = bpy.utils.register_class
    REGISTRY.unregister_class = bpy.utils.unregister_class
    REGISTRY.load_state()
    REGISTRY.add(FallingExtension)
    REGISTRY.add(IlluminationExtension)
    REGISTRY.load_user_dir()


def teardown() -> None:
    REGISTRY.shutdown()


def trees():
    return [o for o in bpy.data.objects if getattr(o, "tree_forge", None) is not None and o.tree_forge.is_tree]


def disable(ext_id: str) -> None:
    """無効にする。足したオブジェクトなどは、木ごとに on_remove で取り除いてから解除する。"""
    ext = REGISTRY.exts[ext_id]
    if ext_id in REGISTRY.enabled:
        for o in trees():
            try:
                ext.on_remove(o)
            except Exception:  # noqa: BLE001 - 壊れた拡張機能で無効化まで止めない
                import traceback
                traceback.print_exc()
    REGISTRY.disable(ext_id)


def register() -> None:
    setup()


def unregister() -> None:
    teardown()
