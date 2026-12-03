"""拡張機能の土台（bpy 非依存）。

拡張機能は Python のファイル（または __init__.py のあるフォルダ）で、モジュールの中に EXTENSION を置く。
EXTENSION は Extension のサブクラス（クラスそのものでも、インスタンスでもよい）。
ユーザーの拡張機能からは、パッケージ名に依存せず次の形で読み込む:

    from tree_forge_ext_api import Extension

TreeForge は木を作り直すたびに、有効な拡張機能の on_leaves（葉・花の点群を直す）と on_built（Blender のオブジェクトを足す）を呼ぶ。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

API_VERSION = 1


@dataclass
class ExtContext:
    """フックに渡す、いま作っている木の情報。"""
    params: Any = None                 # core が使うパラメータ（SimpleNamespace）
    tree: Any = None                   # pipeline.Tree（on_built のときだけ。on_leaves では None）
    obj: Any = None                    # 木の Object（Blender 側のフックのみ）
    pg: Any = None                     # obj.tree_forge
    context: Any = None                # bpy.context
    extras: dict = field(default_factory=dict)


class Extension:
    """拡張機能の基底クラス。必要なフックだけを上書きする。"""

    id: str = ""                       # 英数字と _ のみ。重複しないこと
    name: str = ""                     # 画面に出す名前
    version: str = "0.0.0"
    description: str = ""
    api_version: int = API_VERSION

    def classes(self) -> tuple:
        """有効にしたとき登録する bpy のクラス（PropertyGroup・Operator・Panel）。無効にすると逆順で解除する。
        パネルは bl_parent_id = "TREEFORGE_PT_extensions" にすると、TreeForge の「拡張機能」の中に入る。"""
        return ()

    def register(self) -> None:
        """クラスの登録後に呼ぶ（Object へのプロパティ追加など）。"""

    def unregister(self) -> None:
        """クラスの解除前に呼ぶ。"""

    def on_leaves(self, ctx: ExtContext, leaves):
        """葉・花の点群（core.leaf_points.LeafData）を直して返す。何もしないなら、そのまま返す。"""
        return leaves

    def on_built(self, ctx: ExtContext) -> None:
        """幹・葉のオブジェクトを作り終えたあとに呼ぶ。ctx.obj の子オブジェクトを足すなど。"""

    def on_remove(self, obj) -> None:
        """この拡張機能が足したもの（子オブジェクトなど）を取り除く。無効にしたときに、木ごとに呼ぶ。"""


def is_valid_id(s: str) -> bool:
    return bool(s) and s.replace("_", "").isalnum() and not s[0].isdigit()
