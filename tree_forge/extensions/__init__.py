"""TreeForge の拡張機能（プラグイン）の仕組み。

    from tree_forge.extensions import REGISTRY          # 登録簿（有効化・インストール・フック）
    from tree_forge.extensions import Extension         # 拡張機能の基底クラス

Blender に読み込まれると host.setup() が、同梱の拡張機能とユーザーの拡張機能を読み込む。
"""
from .base import API_VERSION, ExtContext, Extension
from .registry import ExtensionError, Registry

REGISTRY = Registry()

__all__ = ["API_VERSION", "ExtContext", "Extension", "ExtensionError", "Registry", "REGISTRY"]
