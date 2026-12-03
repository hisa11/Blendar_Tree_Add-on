"""TreeForge の拡張機能の最小の例: 葉を 2 割間引く。

使い方: TreeForge の「拡張機能」→「ディスクからインストール」でこのファイルを選ぶ。
木を作り直すたびに on_leaves が呼ばれ、葉・花の点群（LeafData）を直して返す。
"""
import numpy as np
from tree_forge_ext_api import Extension


class LeafThinner(Extension):
    id = "leaf_thinner"
    name = "葉を間引く（例）"
    version = "1.0.0"
    description = "葉の 2 割をランダムに取り除く。花はそのまま。"
    KEEP = 0.8

    def on_leaves(self, ctx, leaves):
        rng = np.random.default_rng(1)
        keep = ~leaves.is_leaf | (rng.random(leaves.n) < self.KEEP)
        for name in ("pos", "quat", "scale", "var", "is_leaf", "is_flower"):
            setattr(leaves, name, getattr(leaves, name)[keep])
        return leaves


EXTENSION = LeafThinner
