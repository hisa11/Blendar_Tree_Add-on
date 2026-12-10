# TreeForge の拡張機能（プラグイン）

TreeForge 本体を書き換えずに、木の生成に機能を足せます。拡張機能は Python のファイル（または `__init__.py` のあるフォルダ、それを入れた zip）です。
同梱の拡張機能は [落葉・花吹雪](FALLING.md) と [イルミネーション](ILLUMINATION.md) の 2 つです。

## 使う人向け

N パネル「TreeForge」→「拡張機能」。

- 一覧の名前を押すと、有効 / 無効を切り替えます（無効にすると、その拡張機能が足したオブジェクトなども取り除きます）。有効・無効は保存されます。
- 「ディスクからインストール」で `.py` または `.zip` を選びます。入れたものはユーザーの拡張機能フォルダ（Blender の拡張機能のユーザー領域の `tree_forge_extensions`）に置かれ、次回の起動でも読み込まれます。ごみ箱のボタンで削除できます。同梱のものは削除できません。
- 読み込めない拡張機能は、エラーの文がパネルに出ます（TreeForge 本体は止まりません）。

**拡張機能は Python のコードを実行します。信頼できる出所のものだけ入れてください。** 読み込むとき、そのコードは Blender と同じ権限で動きます。

## 作る人向け

最小の例は [examples/leaf_thinner.py](examples/leaf_thinner.py) です（葉を 2 割間引く）。

```python
import numpy as np
from tree_forge_ext_api import Extension          # パッケージ名に依存しない読み込み口

class LeafThinner(Extension):
    id = "leaf_thinner"                           # 英数字と _ だけ。数字で始めない。重複しないこと
    name = "葉を間引く（例）"
    version = "1.0.0"

    def on_leaves(self, ctx, leaves):             # 葉・花の点群 LeafData を直して返す
        keep = ~leaves.is_leaf | (np.random.default_rng(1).random(leaves.n) < 0.8)
        for k in ("pos", "quat", "scale", "var", "is_leaf", "is_flower"):
            setattr(leaves, k, getattr(leaves, k)[keep])
        return leaves

EXTENSION = LeafThinner                           # クラスそのものでも、インスタンスでもよい
```

### Extension のメンバー

| 名前 | いつ呼ばれるか | 用途 |
|---|---|---|
| `id` `name` `version` `description` `api_version` | — | 識別・表示。`api_version` は 1 |
| `classes()` | 有効にしたとき | 登録する bpy のクラス（PropertyGroup・Operator・Panel）を返す。無効にすると逆順で解除する |
| `register()` | クラスの登録後 | `bpy.types.Object.xxx = PointerProperty(...)` など |
| `unregister()` | クラスの解除前 | `register()` で足したものを消す |
| `on_leaves(ctx, leaves)` | 木を作るたび、`pipeline.generate` の直後（bpy 非依存でも書ける） | `LeafData`（`pos` `quat` `scale` `var` `is_leaf` `is_flower`）を直して返す |
| `on_built(ctx)` | 幹・葉のオブジェクトを作り終えたとき | `ctx.obj` の子オブジェクトを足す、属性を書くなど |
| `on_remove(obj)` | 拡張機能を無効にしたとき、木ごとに | 足したものを取り除く |

`ExtContext`: `params`（core が使うパラメータ）、`tree`（`on_built` のとき `pipeline.Tree`）、`obj`（木の Object）、`pg`（`obj.tree_forge`）、`context`（`bpy.context`）、`extras`（フック間の受け渡し用の辞書）。

フックで例外が起きても、木の生成は続きます（エラーはパネルに出ます）。

### パネルを足す

`bl_parent_id = "TREEFORGE_PT_extensions"` にした Panel を `classes()` で返すと、TreeForge の「拡張機能」の中に折りたたみで入ります。
木ごとの設定は、PropertyGroup を `Object` に付けて持つのが、同梱の拡張機能（`tree_forge/extensions/falling/`）のやり方です。

### 作るときの注意

- 木のオブジェクトの子として足したものは、`obj.tree_forge` を複製しても付いていきません。再生成では `on_built` が呼ばれるので、そこで作り直してください。
- 5.1 と 5.2 で同じコードが動くよう、Geometry Nodes のモディファイア入力は使わず、ノードの値に直接入れてください（`gn_leaves.py` と同じ方針）。
- 登録簿は `tree_forge.extensions.REGISTRY` です。bpy なしで読み込み・有効化・フックを試せます（`tests/unit/test_extensions.py`）。
