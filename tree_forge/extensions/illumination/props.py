"""イルミネーションの設定。木の Object に tf_illum として持つ。名前と既定値は plan.Settings と同じ。"""
from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty
from bpy.types import PropertyGroup

from . import plan

_applying = False
_D = plan.Settings()


def _on_update(self, context):
    """値を変えたら、自動反映が有効なときだけ作り直す（木そのものは作り直さない）。"""
    if _applying or not self.auto_apply:
        return
    obj = self.id_data
    if isinstance(obj, bpy.types.Object) and obj.tree_forge.is_tree:
        from . import apply
        apply.apply(bpy.context, obj)


def _f(name, desc, key, lo, hi, **kw):
    return FloatProperty(name=name, description=desc, default=getattr(_D, key), min=lo, max=hi, update=_on_update, **kw)


def _i(name, desc, key, lo, hi):
    return IntProperty(name=name, description=desc, default=getattr(_D, key), min=lo, max=hi, update=_on_update)


def _b(name, desc, key):
    return BoolProperty(name=name, description=desc, default=getattr(_D, key), update=_on_update)


def _e(name, desc, key, items):
    return EnumProperty(name=name, description=desc, default=getattr(_D, key), items=items, update=_on_update)


def _col(name, key):
    return FloatVectorProperty(name=name, description="線形の色。プリセットで入れるか、直接選ぶ", subtype="COLOR", size=3,
                               min=0.0, max=1.0, default=getattr(_D, key), update=_on_update)


AXIS_ITEMS = [("Z", "高さ", "下から上へ"), ("X", "X", "木のローカルの X 方向"), ("Y", "Y", "木のローカルの Y 方向"),
              ("RADIAL", "中心から", "幹から外へ"), ("ANGLE", "方位", "上から見た向き（指定した向きから反時計回り）")]
WAVE_AXIS_ITEMS = [("Z", "高さ", "下から上へ進む"), ("RADIAL", "中心から", "幹から外へ進む"),
                   ("ANGLE", "方位", "木のまわりを回る"), ("STRAND", "電線に沿って", "ストリングごとに、電線に沿って進む")]


class TF_IllumProps(PropertyGroup):
    enabled: BoolProperty(name="この木で使う", default=False, update=_on_update,
                          description="イルミネーションを付ける。オフにすると、足したオブジェクトを取り除く")
    seed: _i("乱数", "球の置き場所・色・点灯の個体差", "seed", 0, 99999)
    # --- 置き方 ---
    trunk_on: _b("幹", "幹に電線を付ける（既定はオフ。巻き付けると、光るテープのように見える）", "trunk_on")
    trunk_style: _e("幹の付け方", "巻き付けは、らせんに電線を巻く。沿わせは、幹の上側に 1 本通す", "trunk_style",
                    [("WRAP", "巻き付け", "らせんに巻く（一般的な幹巻き）"), ("LINE", "沿わせる", "幹に沿って 1 本通す")])
    trunk_extent: _f("幹の高さ", "幹の根元から、何割の高さまで付けるか", "trunk_extent", 0.05, 1.0, subtype="FACTOR")
    wrap_pitch: _f("巻きの間隔 [m]", "1 周するあいだに進む長さ。小さいほど、きつく巻く（枝は 2 倍）", "wrap_pitch", 0.03, 1.0)
    branch_on: _b("枝", "枝に電線を付ける", "branch_on")
    branch_style: _e("枝の付け方", "日本の施工では、樹形をラインとして見せる『沿わせる』が基本", "branch_style",
                     [("LINE", "沿わせる", "枝の上側に沿って 1 本通す。枝先には必ず球を付ける"), ("WRAP", "巻き付ける", "らせんに巻く")])
    branch_levels: _i("枝の段数", "何段目の枝まで付けるか（1 = 太い枝だけ）", "branch_levels", 1, 3)
    branch_density: _f("枝に付ける割合", "付ける枝の割合。残りは付けない", "branch_density", 0.0, 1.0, subtype="FACTOR")
    branch_start: _f("枝の付け根をあける", "枝の長さに対する、付け根の付けない部分", "branch_start", 0.0, 0.9, subtype="FACTOR")
    crown_on: _b("樹冠", "樹冠の外側にも球を散らす（ネットライト風。電線なし）", "crown_on")
    crown_spacing: _f("樹冠の間隔 [m]", "樹冠の球どうしの最小の間隔の目安", "crown_spacing", 0.1, 5.0)
    crown_shell: _f("外側寄り", "0 = 樹冠の中まで、1 = 外側の表面だけ", "crown_shell", 0.0, 1.0, subtype="FACTOR")
    crown_offset: _f("葉からの出し [m]", "葉の位置から、外向きに出す距離（葉に埋もれない）", "crown_offset", 0.0, 1.0)
    icicle_on: _b("つらら", "枝から電線を垂らす（アイシクルライト）", "icicle_on")
    icicle_count: _i("つららの本数", "垂らす電線の本数", "icicle_count", 1, 5000)
    icicle_length: _f("つららの長さ [m]", "いちばん長い電線の長さ（実際は 35〜100% でばらつく）", "icicle_length", 0.2, 6.0)
    bulb_pitch: _f("球の間隔 [m]", "電線に沿った、球どうしの間隔。実際の施工は 0.15〜0.2 m が多い", "bulb_pitch", 0.03, 1.0)
    max_bulbs: _i("球の上限", "球の数の上限。超えるときは、電線ごとに無作為に残す", "max_bulbs", 100, 2000000)
    # --- 色 ---
    color_scheme: _e("色の付け方", "球の色をどう決めるか", "color_scheme", [
        ("SOLID", "単色", "1 色目だけ（まぶしで、ところどころ別の色）"),
        ("RANDOM", "ランダム（まばら）", "球ごとに、重みに比例してランダム"),
        ("PER_GROUP", "枝ごと", "枝・電線ごとに 1 色。ところどころ別の色（まぶし）"),
        ("PATCHES", "ムラ", "色のかたまりが木のあちこちにできる。割合は重みどおり"),
        ("SPLIT", "境で変える", "ある軸の境で色が変わる（2〜4 色の帯）"),
        ("GRADIENT", "グラデーション", "軸に沿って、色が滑らかにつながる"),
        ("ALTERNATE", "交互", "電線に沿って、色を順に繰り返す（赤白赤白…）"),
        ("BY_PART", "部位ごと", "幹・枝・樹冠・つららで色を変える")])
    color_count: _i("色の数", "パレットのうち、使う色の数", "color_count", 1, 4)
    col1: _col("色 1", "col1")
    col2: _col("色 2", "col2")
    col3: _col("色 3", "col3")
    col4: _col("色 4", "col4")
    weights: FloatVectorProperty(name="割合", description="各色の割合の重み（ランダム・ムラ・境の幅に使う）", size=4, min=0.0, max=1.0,
                                 default=_D.weights, update=_on_update)
    sprinkle: _f("まぶし", "この割合の球だけ、ほかの色にすり替える（ところどころ違う色）", "sprinkle", 0.0, 1.0, subtype="FACTOR")
    patch_size: _f("ムラの大きさ [m]", "ムラ・境のゆらぎの、かたまりの大きさ", "patch_size", 0.2, 10.0)
    split_axis: _e("境・グラデーションの軸", "どの方向に色を変えるか", "split_axis", AXIS_ITEMS)
    split_measure: _e("境の測り方", "境の位置を何で測るか", "split_measure", [
        ("COUNT", "球の数", "球の何割より下か（色の割合が『割合』どおりになる）"),
        ("LENGTH", "距離", "軸の長さに対する割合（球の少ない幹も、同じ幅になる）")])
    split_shift: _f("境の位置", "境（グラデーションでは色全体）を、軸の上でずらす", "split_shift", -0.5, 0.5, subtype="FACTOR")
    split_dir_deg: _f("方位の向き [°]", "軸が『方位』のとき、0 の位置の向き（+X から反時計回り）", "split_dir_deg", -360.0, 360.0)
    split_blend: _f("境のぼかし", "境の両側で、球ごとにランダムに混ざる幅。0 = くっきり", "split_blend", 0.0, 0.5, subtype="FACTOR")
    split_wobble: _f("境のゆらぎ", "境を波打たせる大きさ。0 = 平らな境", "split_wobble", 0.0, 1.0, subtype="FACTOR")
    jitter: _f("ばらつき", "境・グラデーションの座標を、球ごとにずらす大きさ", "jitter", 0.0, 1.0, subtype="FACTOR")
    alt_run: _i("同じ色が続く数", "交互: 同じ色を何球続けるか", "alt_run", 1, 20)
    # --- 球・光り方 ---
    bulb_size: _f("球の半径 [m]", "球の大きさ。引きの絵で点にしか見えないときに上げる", "bulb_size", 0.002, 0.2)
    strength: _f("明るさ", "発光の強さ（レンダリング時）。グローを使うなら高めにする", "strength", 0.0, 500.0)
    str_jitter: _f("明るさのばらつき", "球ごとの明るさの個体差", "str_jitter", 0.0, 0.8, subtype="FACTOR")
    wire_on: _b("電線を作る", "球をつなぐ細い電線を作る", "wire_on")
    wire_radius: _f("電線の太さ（半径）[m]", "電線の半径", "wire_radius", 0.0005, 0.03)
    wire_color: FloatVectorProperty(name="電線の色", subtype="COLOR", size=3, min=0.0, max=1.0, default=_D.wire_color,
                                    update=_on_update, description="電線の色（線形）。緑や黒、白が多い")
    # --- 点灯 ---
    anim_mode: _e("点灯", "時間で変わる光り方（シーンの時刻で動く）", "anim_mode", [
        ("STEADY", "つけっぱなし", "動かない"),
        ("TWINKLE", "またたき", "球ごとに別の周期で明るさが変わる"),
        ("BREATHE", "ゆっくり明滅", "全体が、ゆっくり明るく・暗くなる"),
        ("WAVE", "波・追いかけ", "明るい帯が、軸に沿って進む"),
        ("SWEEP", "色の掃引", "色の境が行ったり来たりし、通った所が次の色に変わる")])
    anim_depth: _f("暗くなる深さ", "いちばん暗いときの、明るさの減り方", "anim_depth", 0.0, 1.0, subtype="FACTOR")
    anim_period: _f("周期 [s]", "またたき: 平均の周期。明滅・波・掃引: 1 周期の時間", "anim_period", 0.2, 60.0)
    twinkle_ratio: _f("またたく球の割合", "またたきで、動く球の割合（残りはつけっぱなし）", "twinkle_ratio", 0.0, 1.0, subtype="FACTOR")
    twinkle_sharp: _f("切れ味", "またたき・波の、明るい時間の短さ。大きいほど、一瞬だけ光る", "twinkle_sharp", 1.0, 12.0)
    wave_axis: _e("波・掃引の向き", "波や色の境が進む方向", "wave_axis", WAVE_AXIS_ITEMS)
    wave_length: _f("波長 [m]", "波: 明るい帯どうしの間隔", "wave_length", 0.2, 50.0)
    sweep_width: _f("掃引の境の幅", "掃引: 色が切り替わる幅（範囲に対する割合）", "sweep_width", 0.01, 0.5, subtype="FACTOR")
    phase_spread: _f("明滅のずれ", "ゆっくり明滅: 球ごとにずらす度合い。0 = 全体がそろって明滅", "phase_spread", 0.0, 1.0, subtype="FACTOR")
    auto_apply: BoolProperty(name="変更を自動で反映", default=True,
                             description="値を変えるたびに作り直す。球が多くて重いときはオフにして「反映」で作る")
    info: StringProperty(default="")


def set_quiet(pg, **kw) -> None:
    """update を呼ばずに値を入れる（プリセット・テスト・プログラムからの一括設定用）。"""
    global _applying
    _applying = True
    try:
        for k, v in kw.items():
            setattr(pg, k, v)
    finally:
        _applying = False
