"""落葉・花吹雪の設定。木の Object に tf_fall として持つ。"""
from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import PropertyGroup

_applying = False


def _on_update(self, context):
    """値を変えたら、自動反映が有効なときだけ作り直す（木そのものは作り直さない）。"""
    if _applying or not self.auto_apply:
        return
    obj = self.id_data
    if isinstance(obj, bpy.types.Object) and obj.tree_forge.is_tree:
        from . import apply
        apply.apply(bpy.context, obj)


def _f(name, desc, default, lo, hi, **kw):
    return FloatProperty(name=name, description=desc, default=default, min=lo, max=hi, update=_on_update, **kw)


def _b(name, desc, default=True):
    return BoolProperty(name=name, description=desc, default=default, update=_on_update)


class TF_FallProps(PropertyGroup):
    enabled: BoolProperty(name="この木で使う", default=False, update=_on_update,
                          description="落葉・花吹雪を使う。オフにすると、足したオブジェクトと木の側の設定を元に戻す")
    mode: EnumProperty(name="モード", default="STATIC", update=_on_update,
                       items=[("STATIC", "静的", "落ちた割合の状態を 1 枚の絵として作る（時間で動かない）"),
                              ("DYNAMIC", "動的", "指定したフレームの間に、少しずつ離れて風で舞い、落ちる（アニメーション）")])
    # 落ちた割合（木にいま付いている葉・花に対する割合。樹種の落ちやすさを掛ける）
    leaf_fallen: _f("落ちた葉の割合", "木に付いている葉のうち、落ちた割合（樹種の落ちやすさを掛ける）", 0.0, 0.0, 1.0, subtype="FACTOR")
    flower_fallen: _f("落ちた花の割合", "木に付いている花のうち、落ちた割合。花は花びらに分かれて落ちる", 0.0, 0.0, 1.0, subtype="FACTOR")
    # 葉・花ごとの個別設定
    leaf_show_falling: _b("散らす（舞う）", "落ちている途中の葉を表示する")
    leaf_on_ground: _b("地面に置く", "着地した葉を地面に表示する")
    leaf_remove: _b("木から減らす", "落ちた分を木から消す（オフなら、木はそのままで落ち葉が足される）")
    flower_show_falling: _b("散らす（舞う）", "落ちている途中の花びらを表示する")
    flower_on_ground: _b("地面に置く", "着地した花びらを地面に表示する")
    flower_remove: _b("木から減らす", "落ちた分を木から消す（オフなら、木はそのままで花びらが足される）")
    species_factor: _b("樹種の落ちやすさを反映", "落ちにくい樹種（スギ・ヒノキなどの常緑針葉樹）は、指定した割合を小さくする")
    # 静的
    airborne_ratio: _f("空中の割合", "静的モード: 落ちた粒のうち、空中を舞っている途中のものの割合（吹雪の一瞬）", 0.15, 0.0, 1.0, subtype="FACTOR")
    # 動的
    start_frame: IntProperty(name="開始フレーム", description="動的モード: 最初の粒が離れるフレーム", default=1,
                             min=-100000, max=1000000, update=_on_update)
    duration_frames: IntProperty(name="長さ [フレーム]", description="動的モード: 粒が離れ続けるフレーム数", default=120,
                                 min=1, max=100000, update=_on_update)
    # 風・動き
    wind_speed: _f("風の強さ [m/s]", "風速。粒はこの速さに近づくように流される", 1.2, 0.0, 30.0)
    wind_dir_deg: _f("風の向き [°]", "+X から反時計回り（木のローカル座標）", 0.0, -360.0, 360.0)
    gust: _f("突風", "風の強弱の大きさ。動的モードでは、突風ごとに粒がまとまって離れる", 0.5, 0.0, 1.0, subtype="FACTOR")
    gust_period: _f("突風の周期 [s]", "風が強まる周期", 3.0, 0.5, 20.0)
    flutter: _f("ひらひら", "揺れの大きさの倍率", 1.0, 0.0, 3.0)
    tumble: _f("回転", "回転の速さの倍率", 1.0, 0.0, 3.0)
    fall_speed: _f("落下の速さ", "落下速度の倍率", 1.0, 0.2, 3.0)
    particle_scale: _f("粒の大きさ", "落ちる葉・花びらの大きさの倍率。引きの絵で花びらが点にしか見えないときに上げる", 1.0, 0.3, 6.0)
    # 詳細
    petals_per_flower: IntProperty(name="花 1 つあたりの花びら", description="木の花 1 つ（房）が持つ花びらの数の目安。落ちる花びらの総数 = 花の数 × この値 × 落ちた割合。"
                                   "花びらは、木の全体から 1 枚ずつ無作為に選ぶ", default=5,
                                   min=1, max=10, update=_on_update)
    ground_object: PointerProperty(type=bpy.types.Object, name="地面", update=_on_update,
                                   description="落ち葉を置く地面のメッシュ。未指定なら、木の根元の高さの水平な面")
    ground_z: _f("地面の高さ [m]", "木の根元からの高さ（地面オブジェクトを指定したときは、当たらなかった所の高さ）", 0.0, -100.0, 100.0)
    seed: IntProperty(name="乱数", description="どの粒が落ちるか、どう舞うか", default=0, min=0, max=99999, update=_on_update)
    max_instances: IntProperty(name="粒の上限", description="表示する粒（葉・花びら）の数の上限。超えるときは間引く",
                               default=300000, min=1000, max=3000000, update=_on_update)
    auto_apply: BoolProperty(name="変更を自動で反映", default=True,
                             description="値を変えるたびに作り直す。重いときはオフにして「反映」で作る")
    info: StringProperty(default="")


def set_quiet(pg, **kw) -> None:
    """update を呼ばずに値を入れる（テスト・プログラムからの一括設定用）。"""
    global _applying
    _applying = True
    try:
        for k, v in kw.items():
            setattr(pg, k, v)
    finally:
        _applying = False
