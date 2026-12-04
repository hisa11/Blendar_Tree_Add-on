"""拡張機能の仕組みと、同梱の「落葉・花吹雪」の Blender 結合テスト。

    python tests/blender/test_falling.py                    # bpy モジュール
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import check, register_addon, reset_scene, run_all  # noqa: E402

import bpy  # noqa: E402
import numpy as np  # noqa: E402

register_addon()
from tree_forge import preset_io, props  # noqa: E402
from tree_forge.blender import build_mesh, gn_leaves  # noqa: E402
from tree_forge.extensions import REGISTRY, ExtensionError, host  # noqa: E402
from tree_forge.extensions.falling import apply as fapply, model, plan  # noqa: E402
from tree_forge.extensions.falling import props as fprops  # noqa: E402

FPS = 24.0


def new_tree(species="someiyoshino", **ov):
    reset_scene()
    sc = bpy.context.scene
    d = preset_io.builtin_overrides(species)
    d.update(ov)
    d.setdefault("quality", "PREVIEW")
    props.write(sc.tree_forge, d)
    sc.tree_forge.initialized = True
    sc.tree_forge.quality = d["quality"]
    assert bpy.ops.treeforge.generate() == {"FINISHED"}
    return bpy.context.active_object


def configure(obj, **kw):
    """update を呼ばずに設定して、1 回だけ反映する。"""
    kw.setdefault("enabled", True)
    fprops.set_quiet(obj.tf_fall, **kw)
    fapply.apply(bpy.context, obj)


def children(obj, role):
    return [c for c in obj.children if c.get(build_mesh.ROLE_KEY) == role]


class _Inst:
    """Depsgraph のインスタンスは反復中しか有効でないので、位置と向きだけ写しておく。"""

    def __init__(self, i):
        m = i.matrix_world.copy()
        self.matrix_world = m
        self.co = tuple(m.translation)
        self.quat = m.to_quaternion()


def instances(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    return [_Inst(i) for i in dg.object_instances if i.is_instance and i.parent and i.parent.original == obj]


def attr(me, name, shape=(), dtype=np.float32, member="value"):
    out = np.zeros((len(me.vertices),) + shape, dtype)
    me.attributes[name].data.foreach_get(member, out.reshape(-1))
    return out


def flight_from(me):
    """Fall オブジェクトの点群から、model.Flight を作り直す（GN が読むのと同じデータ）。"""
    n = len(me.vertices)
    p0 = np.zeros((n, 3), np.float32)
    me.vertices.foreach_get("co", p0.reshape(-1))
    g = lambda nme: attr(me, nme).astype(float)
    return model.Flight(
        p0=p0.astype(float), quat=attr(me, "leaf_rot", (4,)).astype(float), scale=attr(me, "leaf_scale", (3,), member="vector").astype(float),
        var=g("leaf_var"), kind=np.where(attr(me, "is_flower", (), np.bool_), 1, 0), src=np.arange(n),
        vz=g("tf_vz"), wf=g("tf_wf"), amp=g("tf_amp"), freq=g("tf_freq"), phi=g("tf_phi"), psi=g("tf_psi"),
        omega=g("tf_omega"), axis=attr(me, "tf_axis", (3,), member="vector").astype(float), spin0=g("tf_spin0"),
        yaw=g("tf_yaw"), tilt=attr(me, "tf_tilt", (3,), member="vector").astype(float)[:, :2], t0=g("tf_t0"))


@check("拡張機能: 同梱の「落葉・花吹雪」が有効で、パネルと Object.tf_fall がある")
def _():
    assert "falling" in REGISTRY.exts and "falling" in REGISTRY.enabled and not REGISTRY.errors
    assert hasattr(bpy.types, "TREEFORGE_PT_extensions") and hasattr(bpy.types, "TREEFORGE_PT_fall")
    assert hasattr(bpy.types.Object, "tf_fall")
    import tree_forge
    tree_forge.unregister()
    assert not hasattr(bpy.types.Object, "tf_fall") and not REGISTRY.exts
    tree_forge.register()
    assert "falling" in REGISTRY.enabled and hasattr(bpy.types.Object, "tf_fall")


@check("設定の既定値が plan.Settings と同じ")
def _():
    obj = new_tree()
    d = plan.Settings()
    for f in plan.fields(plan.Settings):
        if f.name == "enabled":
            continue
        prop = obj.tf_fall.bl_rna.properties[f.name]
        assert getattr(obj.tf_fall, f.name) == getattr(d, f.name) or abs(getattr(obj.tf_fall, f.name) - getattr(d, f.name)) < 1e-6, f.name
        assert prop.default == getattr(d, f.name) or abs(prop.default - getattr(d, f.name)) < 1e-6, f.name


@check("無効のままなら何も足さず、葉の GN は従来のまま（時間に依存しない）")
def _():
    obj = new_tree()
    assert not children(obj, "fall") and not obj.tf_fall.enabled
    ng = obj.tree_forge.leaves_object.modifiers[gn_leaves.MODIFIER_NAME].node_group
    assert not any(n.bl_idname == "GeometryNodeInputSceneTime" for n in ng.nodes)


@check("静的: 落ちた割合ぶんの粒ができ、木から同じ数が減る")
def _():
    obj = new_tree(season=0.15)
    lo = obj.tree_forge.leaves_object
    n_flower = int(attr(lo.data, "is_flower", (), np.bool_).sum())
    n_leaf = int(attr(lo.data, "is_leaf", (), np.bool_).sum())
    before = len(instances(lo))
    configure(obj, flower_fallen=0.5, leaf_fallen=0.0, airborne_ratio=0.25)
    fo = children(obj, "fall")
    assert len(fo) == 1 and children(obj, "petal_src")
    k = round(0.5 * n_flower)
    assert len(fo[0].data.vertices) == round(0.5 * n_flower * 5), (len(fo[0].data.vertices), n_flower)
    hide = attr(lo.data, "tf_hide", (), np.bool_)
    assert hide.sum() == k and not np.any(hide & attr(lo.data, "is_leaf", (), np.bool_))
    assert len(instances(lo)) == before - k                                            # 木の葉・花（房）のインスタンスが k 減る
    # 見える粒 = 空中 & tf_air、または着地 & tf_gnd（静的は時刻 0）
    me = fo[0].data
    F = flight_from(me)
    _, st = model.position(F, 0.0, model.Wind(), 0.0)
    want = int(((st == 1) & attr(me, "tf_air", (), np.bool_) | (st == 2) & attr(me, "tf_gnd", (), np.bool_)).sum())
    assert len(instances(fo[0])) == want and want == len(me.vertices)
    assert abs((st == 1).mean() - 0.25) < 0.03


@check("木から減らすをオフにすると、木はそのまま")
def _():
    obj = new_tree(season=0.15)
    lo = obj.tree_forge.leaves_object
    before = len(instances(lo))
    configure(obj, flower_fallen=0.5, flower_remove=False)
    assert lo.data.attributes.get("tf_hide") is None and len(instances(lo)) == before
    assert len(children(obj, "fall")) == 1


@check("地面に置く / 散らす（舞う）の個別オフ")
def _():
    obj = new_tree(season=0.15)
    configure(obj, flower_fallen=0.6, airborne_ratio=0.3, flower_on_ground=False)
    fo = children(obj, "fall")[0]
    n_air = len(instances(fo))
    F = flight_from(fo.data)
    _, st = model.position(F, 0.0, model.Wind(), 0.0)
    assert n_air == int((st == 1).sum()) and 0 < n_air < len(F.p0)                     # 空中のものだけ見える
    configure(obj, flower_fallen=0.6, airborne_ratio=0.3, flower_on_ground=True, flower_show_falling=False)
    F = flight_from(children(obj, "fall")[0].data)
    _, st = model.position(F, 0.0, model.Wind(), 0.0)
    assert np.all(st == 2) and len(instances(children(obj, "fall")[0])) == len(F.p0)   # 全部着地済み


@check("常緑針葉樹（スギ）はほとんど落ちない。反映オフなら指定どおり")
def _():
    obj = new_tree("sugi", quality="PREVIEW")
    lo = obj.tree_forge.leaves_object
    n_leaf = int(attr(lo.data, "is_leaf", (), np.bool_).sum())
    configure(obj, leaf_fallen=1.0)
    assert len(children(obj, "fall")[0].data.vertices) == round(0.10 * n_leaf)
    configure(obj, leaf_fallen=1.0, species_factor=False)
    assert len(children(obj, "fall")[0].data.vertices) == n_leaf


@check("動的: 木からフレームで減っていき、粒は開始前に無く、終わると着地して残る")
def _():
    obj = new_tree(season=0.15)
    lo = obj.tree_forge.leaves_object
    sc = bpy.context.scene
    full = len(instances(lo))
    configure(obj, mode="DYNAMIC", flower_fallen=0.5, start_frame=30, duration_frames=60, wind_speed=2.0)
    fo = children(obj, "fall")[0]
    assert any(n.bl_idname == "GeometryNodeInputSceneTime"
               for n in lo.modifiers[gn_leaves.MODIFIER_NAME].node_group.nodes)
    counts = {}
    for f in (1, 29, 45, 70, 90, 600):
        sc.frame_set(f)
        counts[f] = (len(instances(lo)), len(instances(fo)))
    assert counts[1] == (full, 0) and counts[29][1] == 0
    tree_counts = [counts[f][0] for f in (1, 29, 45, 70, 90, 600)]
    assert all(a >= b for a, b in zip(tree_counts, tree_counts[1:])) and tree_counts[-1] == full - round(0.5 * int(attr(lo.data, "is_flower", (), np.bool_).sum()))
    assert 0 < counts[45][1] and counts[600][1] == len(fo.data.vertices)               # 途中は一部、最後は全部が地面に
    sc.frame_set(1)


@check("動的: GN の位置が numpy の式と一致する（フレームごと）")
def _():
    obj = new_tree(season=0.15)
    sc = bpy.context.scene
    configure(obj, mode="DYNAMIC", flower_fallen=0.4, start_frame=1, duration_frames=48, wind_speed=2.5, wind_dir_deg=40.0,
              gust=0.8, flutter=1.5, tumble=2.0)
    fo = children(obj, "fall")[0]
    F = flight_from(fo.data)
    w = model.Wind(speed=2.5, dir_deg=40.0, gust=0.8)
    for f in (10, 30, 70, 400):
        sc.frame_set(f)
        pos, st = model.position(F, f / FPS, w, 0.0)
        vis = st > 0
        got = np.array([i.co for i in instances(fo)])
        assert len(got) == int(vis.sum()), (f, len(got), int(vis.sum()))
        assert np.abs(got - pos[vis]).max() < 2e-3, (f, np.abs(got - pos[vis]).max())
    sc.frame_set(1)


@check("地面オブジェクトを指定すると、その高さに着地する（傾いた面は法線にそろう）")
def _():
    obj = new_tree(season=0.15)
    bpy.ops.mesh.primitive_plane_add(size=400.0, location=(0.0, 0.0, -0.4))
    ground = bpy.context.active_object
    bpy.context.view_layer.objects.active = obj
    configure(obj, flower_fallen=0.5, airborne_ratio=0.0, ground_object=ground, ground_z=-0.4)
    fo = children(obj, "fall")[0]
    got = np.array([i.co for i in instances(fo)])
    assert len(got) == len(fo.data.vertices)
    assert np.abs(got[:, 2] - (-0.4 + model.GROUND_EPS)).max() < 2e-3
    q = np.array([np.array(i.quat @ __import__("mathutils").Vector((0, 0, 1))) for i in instances(fo)])
    assert q[:, 2].min() > 0.999                                                        # 平らな地面では真上を向く


@check("再生成しても Fall は 1 つで、設定が保たれる")
def _():
    obj = new_tree(season=0.15)
    configure(obj, flower_fallen=0.3)
    info = obj.tf_fall.info
    assert bpy.ops.treeforge.regenerate() == {"FINISHED"}
    assert len(children(obj, "fall")) == 1 and obj.tf_fall.info == info
    assert obj.tree_forge.leaves_object.data.attributes.get("tf_hide") is not None
    obj.tf_fall.enabled = False                                                          # 無効にすると取り除く
    assert not children(obj, "fall") and obj.tree_forge.leaves_object.data.attributes.get("tf_hide") is None
    ng = obj.tree_forge.leaves_object.modifiers[gn_leaves.MODIFIER_NAME].node_group
    assert not any(n.bl_idname in ("GeometryNodeInputSceneTime",) for n in ng.nodes)


class _FakeLayout:
    """UI の描画コードを、ダミーのレイアウトで走らせる（prop に渡された名前が、実在するかを確かめる）。"""

    def __init__(self, seen):
        self._seen = seen

    def prop(self, data, name, **kw):
        assert hasattr(data, name), f"{type(data).__name__} に {name} が無い"
        self._seen.append(name)

    def __setattr__(self, k, v):
        object.__setattr__(self, k, v)

    def __getattr__(self, k):
        if k.startswith("_"):
            raise AttributeError(k)
        return lambda *a, **kw: _FakeLayout(self._seen)


@check("UI の描画コードが、実在する設定名だけを使う（落葉・花吹雪・拡張機能の一覧）")
def _():
    import types
    from tree_forge.blender import ext_ui
    from tree_forge.extensions.falling import ui as fall_ui
    obj = new_tree(season=0.15)
    obj.tf_fall.enabled = True
    ctx = types.SimpleNamespace(active_object=obj)
    for mode in ("STATIC", "DYNAMIC"):
        fprops.set_quiet(obj.tf_fall, mode=mode)
        seen = []
        me = types.SimpleNamespace(layout=_FakeLayout(seen), _kind_box=fall_ui.TREEFORGE_PT_fall._kind_box)
        fall_ui.TREEFORGE_PT_fall.draw(me, ctx)
        assert {"leaf_fallen", "flower_fallen", "wind_speed", "ground_object", "auto_apply"} <= set(seen)
        assert ("airborne_ratio" in seen) == (mode == "STATIC") and ("start_frame" in seen) == (mode == "DYNAMIC")
    ext_ui.TREEFORGE_PT_extensions.draw(types.SimpleNamespace(layout=_FakeLayout([])), ctx)
    # 葉も花も無い樹種（スギ）では、花の欄を出さない
    obj2 = new_tree("sugi")
    seen = []
    fall_ui.TREEFORGE_PT_fall.draw(types.SimpleNamespace(layout=_FakeLayout(seen), _kind_box=fall_ui.TREEFORGE_PT_fall._kind_box),
                                   types.SimpleNamespace(active_object=obj2))
    assert "leaf_fallen" in seen and "flower_fallen" not in seen


@check("書き出し用に実体化すると、落ちた粒（Fall）も実メッシュになる")
def _():
    obj = new_tree(season=0.15)
    configure(obj, flower_fallen=0.3, airborne_ratio=0.2)
    assert bpy.ops.treeforge.realize_for_export() == {"FINISHED"}
    names = {o.name: o for o in bpy.data.objects if o.name.endswith("_export")}
    fall_name = f"{obj.name}_fall_export"
    assert fall_name in names and f"{obj.name}_leaves_export" in names, sorted(names)
    n_fall = len(children(obj, "fall")[0].data.vertices)
    assert len(names[fall_name].data.vertices) >= n_fall * 4                            # 花びら 1 枚 = 数頂点のメッシュ


@check("拡張機能を無効にすると足したものが消え、有効にすると戻る")
def _():
    obj = new_tree(season=0.15)
    configure(obj, flower_fallen=0.4)
    assert children(obj, "fall")
    assert bpy.ops.treeforge.ext_toggle(ext_id="falling") == {"FINISHED"}
    assert "falling" not in REGISTRY.enabled and not children(obj, "fall") and not hasattr(bpy.types, "TREEFORGE_PT_fall")
    assert bpy.ops.treeforge.ext_toggle(ext_id="falling") == {"FINISHED"}
    assert "falling" in REGISTRY.enabled and hasattr(bpy.types, "TREEFORGE_PT_fall")


USER_EXT = '''
from tree_forge_ext_api import Extension
import bpy

class Marker(Extension):
    id = "marker"
    name = "目印"
    version = "0.0.1"

    def on_leaves(self, ctx, leaves):
        ctx.extras["leaf_count_seen"] = leaves.n
        return leaves

    def on_built(self, ctx):
        ctx.obj["marker_leaves"] = int(ctx.tree.leaves.n)

EXTENSION = Marker
'''


@check("ユーザーの拡張機能を .py からインストールすると、木の生成で呼ばれる。削除できる")
def _():
    tmp = Path(tempfile.mkdtemp())
    keep = (REGISTRY.user_dir, REGISTRY.state_file)
    REGISTRY.user_dir, REGISTRY.state_file = tmp / "ext", tmp / "ext" / "_state.json"
    try:
        src = tmp / "marker.py"
        src.write_text(USER_EXT, encoding="utf-8")
        assert bpy.ops.treeforge.ext_install(filepath=str(src)) == {"FINISHED"}
        assert "marker" in REGISTRY.enabled and (tmp / "ext" / "marker.py").exists()
        obj = new_tree()
        assert obj["marker_leaves"] == int(len(obj.tree_forge.leaves_object.data.vertices))
        assert bpy.ops.treeforge.ext_remove(ext_id="marker") == {"FINISHED"}
        assert "marker" not in REGISTRY.exts and not (tmp / "ext" / "marker.py").exists()
        bad = tmp / "bad.py"
        bad.write_text("raise RuntimeError('x')", encoding="utf-8")
        try:
            bpy.ops.treeforge.ext_install(filepath=str(bad))
            raise AssertionError("壊れた拡張機能が入ってしまった")
        except RuntimeError as e:                                                        # エラーを報告するオペレータは例外になる
            assert "入れられません" in str(e)
        assert "bad" not in REGISTRY.exts and not (tmp / "ext" / "bad.py").exists()
    finally:
        REGISTRY.user_dir, REGISTRY.state_file = keep


if __name__ == "__main__":
    sys.exit(1 if run_all() else 0)
