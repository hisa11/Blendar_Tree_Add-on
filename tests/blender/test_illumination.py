"""同梱の拡張機能「イルミネーション」の Blender 結合テスト。

    python tests/blender/test_illumination.py                    # bpy モジュール
"""
import sys
import types
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import check, register_addon, reset_scene, run_all  # noqa: E402

import bpy  # noqa: E402
import numpy as np  # noqa: E402

register_addon()
from tree_forge import preset_io, props  # noqa: E402
from tree_forge.blender import build_mesh  # noqa: E402
from tree_forge.extensions import REGISTRY  # noqa: E402
from tree_forge.extensions.illumination import anim, apply as iapply, gn, plan  # noqa: E402
from tree_forge.extensions.illumination import props as iprops  # noqa: E402

FPS = 24.0


def new_tree(species="keyaki", **ov):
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
    kw.setdefault("enabled", True)
    iprops.set_quiet(obj.tf_illum, **kw)
    iapply.apply(bpy.context, obj)


def lights(obj):
    c = [c for c in obj.children if c.get(build_mesh.ROLE_KEY) == "lights"]
    assert len(c) <= 1
    return c[0] if c else None


def attr(me, name, member="value", shape=()):
    n = len(me.vertices)
    out = np.zeros((n,) + shape, np.float32)
    me.attributes[name].data.foreach_get(member, out.reshape(-1))
    return out


@check("拡張機能が登録され、設定の既定値が plan.Settings と一致する")
def _():
    assert "illumination" in REGISTRY.exts and "illumination" in REGISTRY.enabled and not REGISTRY.errors
    assert hasattr(bpy.types.Object, "tf_illum") and hasattr(bpy.types, "TREEFORGE_PT_illum")
    obj = new_tree()
    d = plan.Settings()
    for f in fields(plan.Settings):
        if f.name == "enabled":
            continue
        v, ref = getattr(obj.tf_illum, f.name), getattr(d, f.name)
        if isinstance(ref, tuple):
            assert np.allclose(tuple(v), ref, atol=1e-6), f.name
        elif isinstance(ref, float):
            assert abs(v - ref) < 1e-6, f.name
        else:
            assert v == ref, (f.name, v, ref)
    s2 = plan.Settings.from_group(obj.tf_illum)
    assert s2.col1 == tuple(obj.tf_illum.col1) and len(s2.weights) == 4


@check("無効のままでは何も足さず、有効にすると 1 つの Lights を作り、再反映しても増えない")
def _():
    obj = new_tree()
    assert lights(obj) is None
    configure(obj)
    lo = lights(obj)
    assert lo is not None and lo.parent is obj and obj.tf_illum.info
    me = lo.data
    assert len(me.vertices) > 500 and len(me.edges) > 400
    for a in ("tf_col", "tf_col2", "tf_ph", "tf_rate", "tf_tw", "tf_u", "tf_jit"):
        assert a in me.attributes, a
    assert me.attributes["tf_col"].data_type == "FLOAT_COLOR"
    mod = lo.modifiers[gn.MODIFIER_NAME]
    assert mod.node_group is not None
    mats = {n.inputs["Material"].default_value.name for n in mod.node_group.nodes if n.bl_idname == "GeometryNodeSetMaterial"}
    assert mats == {iapply.BULB_MATERIAL, iapply.WIRE_MATERIAL}
    iapply.apply(bpy.context, obj)
    iapply.apply(bpy.context, obj)
    assert lights(obj) is lo or lights(obj).name == lo.name
    assert len([o for o in bpy.data.objects if o.name.startswith(f"{obj.name}_Lights")]) == 1


@check("木を作り直しても Lights は 1 つで、骨格を覚えているので反映で木を作り直さない")
def _():
    obj = new_tree()
    configure(obj)
    n0 = len(lights(obj).data.vertices)
    assert bpy.ops.treeforge.regenerate() == {"FINISHED"}
    assert lights(obj) is not None and len(lights(obj).data.vertices) == n0
    assert obj.session_uid in iapply._SKELETONS
    # 骨格を忘れても、同じパラメータで作り直して同じ結果になる
    iapply.forget(obj)
    configure(obj)
    assert len(lights(obj).data.vertices) == n0


@check("層のオン・オフと、樹冠・つららで球の数が変わる")
def _():
    obj = new_tree(season=0.5)
    configure(obj)
    base = len(lights(obj).data.vertices)
    assert not obj.tf_illum.trunk_on                                              # 幹は既定で付けない
    configure(obj, trunk_on=True)
    assert len(lights(obj).data.vertices) > base
    configure(obj, trunk_on=False, crown_on=True)
    assert len(lights(obj).data.vertices) > base
    configure(obj, crown_on=False, icicle_on=True)
    assert len(lights(obj).data.vertices) > base
    configure(obj, icicle_on=False, trunk_on=False, branch_on=False)
    assert lights(obj) is None and "球がありません" in obj.tf_illum.info
    configure(obj, branch_on=True, max_bulbs=300)
    assert 0 < len(lights(obj).data.vertices) <= 300


@check("無効にすると Lights が消え、設定を戻すと復活する")
def _():
    obj = new_tree()
    configure(obj)
    assert lights(obj) is not None
    configure(obj, enabled=False)
    assert lights(obj) is None and not obj.tf_illum.info
    configure(obj, enabled=True)
    assert lights(obj) is not None


def _gn_rgb(obj, st, t_frame, n_bulbs):
    """Lights の点群に、球を実メッシュにする GN を当てて、各球の tf_rgb（先頭の頂点）を返す。"""
    lo = lights(obj)
    me = lo.data
    u = attr(me, "tf_u")
    ng = gn.build_group("TG_Illum_test", st, float(u.min()), float(u.max()), iapply.bulb_material(), iapply.wire_material((0, 0, 0)),
                        realize=True)
    tmp = bpy.data.objects.new("tf_tmp", me.copy())
    bpy.context.collection.objects.link(tmp)
    tmp.modifiers.new("t", "NODES").node_group = ng
    bpy.context.scene.frame_set(t_frame)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = tmp.evaluated_get(dg)
    em = ev.to_mesh()
    per = gn.SPHERE_SEGMENTS * (gn.SPHERE_RINGS - 1) + 2
    assert len(em.vertices) == n_bulbs * per
    rgba = np.zeros((len(em.vertices), 4), np.float32)
    em.attributes["tf_rgb"].data.foreach_get("color", rgba.reshape(-1))
    ev.to_mesh_clear()
    bpy.data.objects.remove(tmp)
    return rgba[::per, :3]


@check("GN の発光色が、numpy の式（anim.emission）と一致する（全点灯方式・複数フレーム）")
def _():
    obj = new_tree()
    for mode, extra in (("STEADY", {}), ("TWINKLE", dict(twinkle_ratio=0.6)), ("BREATHE", {}), ("WAVE", dict(wave_axis="RADIAL")),
                        ("SWEEP", dict(wave_axis="Z", color_scheme="SPLIT", sweep_width=0.2))):
        configure(obj, max_bulbs=400, wire_on=False, anim_mode=mode, anim_period=2.5, anim_depth=0.6, strength=9.0, **extra)
        me = lights(obj).data
        st = plan.Settings.from_group(obj.tf_illum)
        arrs = dict(col=attr(me, "tf_col", "color", (4,)).reshape(-1, 4)[:, :3], col2=attr(me, "tf_col2", "color", (4,)).reshape(-1, 4)[:, :3],
                    ph=attr(me, "tf_ph"), rate=attr(me, "tf_rate"), tw=attr(me, "tf_tw"), u=attr(me, "tf_u"), jit=attr(me, "tf_jit"))
        n = len(me.vertices)
        for frame in (1, 17, 53, 90):
            got = _gn_rgb(obj, st, frame, n)
            want = anim.emission(mode, frame / FPS, arrs["col"], arrs["col2"], arrs["ph"], arrs["rate"], arrs["tw"], arrs["u"], arrs["jit"],
                                 st.anim_depth, st.anim_period, st.wave_length, st.twinkle_sharp, st.phase_spread, st.sweep_width,
                                 float(arrs["u"].min()), float(arrs["u"].max()), st.strength)
            err = np.abs(got - want).max() / max(float(want.max()), 1e-6)
            assert err < 2e-3, (mode, frame, err)
        if mode != "STEADY":                                                     # 時間で変わっているか（式が定数になっていない）
            a = _gn_rgb(obj, st, 1, n)
            b = _gn_rgb(obj, st, 40, n)
            assert np.abs(a - b).max() > 0.05 * a.max(), mode


@check("つけっぱなしのときは、シーンの時刻を使わない（時間依存のノードが無い）")
def _():
    obj = new_tree()
    configure(obj, anim_mode="STEADY")
    ng = lights(obj).modifiers[gn.MODIFIER_NAME].node_group
    assert not any(n.bl_idname == "GeometryNodeInputSceneTime" for n in ng.nodes)
    configure(obj, anim_mode="TWINKLE")
    ng = lights(obj).modifiers[gn.MODIFIER_NAME].node_group
    assert any(n.bl_idname == "GeometryNodeInputSceneTime" for n in ng.nodes)
    configure(obj, wire_on=False)
    ng = lights(obj).modifiers[gn.MODIFIER_NAME].node_group
    assert not any(n.bl_idname == "GeometryNodeMeshToCurve" for n in ng.nodes)


@check("色のプリセットで、色の付け方・色・割合が入り、反映される")
def _():
    obj = new_tree()
    configure(obj)
    col0 = np.array(attr(lights(obj).data, "tf_col", "color", (4,))).reshape(-1, 4)[:, :3].copy()
    assert bpy.ops.treeforge.illum_preset(preset="BLUE_GOLD") == {"FINISHED"}
    s = obj.tf_illum
    assert s.color_scheme == "SPLIT" and s.color_count == 2 and s.split_axis == "Z"
    assert s.col2[2] > s.col2[0]                                                  # 2 色目は青
    col1 = attr(lights(obj).data, "tf_col", "color", (4,)).reshape(-1, 4)[:, :3]
    assert not np.allclose(col0, col1) and col1[:, 2].max() > 0.8                  # 青い球ができた
    for key in ("CHAMPAGNE", "WARM", "COOL", "XMAS", "MULTI", "SAKURA", "AURORA"):
        assert bpy.ops.treeforge.illum_preset(preset=key) == {"FINISHED"}


@check("夜の空にする・グローを足す（コンポジットの Glare）")
def _():
    obj = new_tree()
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 4.0
    so = bpy.data.objects.new("sun", sun)
    bpy.context.collection.objects.link(so)
    assert bpy.ops.treeforge.illum_night() == {"FINISHED"}
    w = bpy.context.scene.world
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    assert max(bg.inputs["Color"].default_value[:3]) < 0.1 and abs(sun.energy - 0.12) < 1e-6
    assert bpy.ops.treeforge.illum_glow() == {"FINISHED"}
    g = bpy.context.scene.compositing_node_group
    assert g is not None and any(n.bl_idname == "CompositorNodeGlare" for n in g.nodes)
    assert bpy.ops.treeforge.illum_glow() == {"FINISHED"}                          # 2 回押しても増えない
    assert len([x for x in bpy.data.node_groups if x.name.startswith("TreeForge_Glow")]) == 1


class _FakeLayout:
    def __init__(self, seen):
        self._seen = seen

    def prop(self, data, name, **kw):
        assert hasattr(data, name), f"{type(data).__name__} に {name} が無い"
        self._seen.append(name)

    def __getattr__(self, k):
        if k.startswith("_"):
            raise AttributeError(k)
        return lambda *a, **kw: _FakeLayout(self._seen)


@check("UI の描画コードが、実在する設定名だけを使う（全部の色の付け方・点灯）")
def _():
    from tree_forge.extensions.illumination import ui
    obj = new_tree()
    obj.tf_illum.enabled = True
    ctx = types.SimpleNamespace(active_object=obj)
    seen_all = set()
    for sch in ("SOLID", "RANDOM", "PER_GROUP", "PATCHES", "SPLIT", "GRADIENT", "ALTERNATE", "BY_PART"):
        for am, ax, wax in (("STEADY", "Z", "Z"), ("TWINKLE", "X", "Z"), ("BREATHE", "RADIAL", "Z"), ("WAVE", "Y", "STRAND"),
                            ("SWEEP", "ANGLE", "ANGLE")):
            iprops.set_quiet(obj.tf_illum, color_scheme=sch, anim_mode=am, split_axis=ax, wave_axis=wax, wire_on=True)
            seen = []
            ui.TREEFORGE_PT_illum.draw(types.SimpleNamespace(layout=_FakeLayout(seen), _layer=ui.TREEFORGE_PT_illum._layer), ctx)
            seen_all |= set(seen)
            assert {"color_scheme", "anim_mode", "sprinkle", "bulb_pitch", "auto_apply"} <= set(seen)
    assert {"alt_run", "split_blend", "patch_size", "twinkle_ratio", "wave_length", "sweep_width", "phase_spread", "split_dir_deg"} <= seen_all


@check("書き出し用に実体化すると、電飾（Lights）も実メッシュになる")
def _():
    obj = new_tree()
    configure(obj, max_bulbs=300, anim_mode="STEADY")
    n = len(lights(obj).data.vertices)
    assert bpy.ops.treeforge.realize_for_export() == {"FINISHED"}
    names = {o.name: o for o in bpy.data.objects if o.name.endswith("_export")}
    name = f"{obj.name}_lights_export"
    assert name in names, sorted(names)
    assert len(names[name].data.vertices) >= n * 40                                  # 球 1 つ = 数十頂点


@check("拡張機能を無効にすると足したものが消え、有効にすると戻る")
def _():
    obj = new_tree()
    configure(obj)
    assert lights(obj) is not None
    assert bpy.ops.treeforge.ext_toggle(ext_id="illumination") == {"FINISHED"}
    assert "illumination" not in REGISTRY.enabled and lights(obj) is None and not hasattr(bpy.types, "TREEFORGE_PT_illum")
    assert bpy.ops.treeforge.ext_toggle(ext_id="illumination") == {"FINISHED"}
    assert "illumination" in REGISTRY.enabled and hasattr(bpy.types, "TREEFORGE_PT_illum")


@check("落葉・花吹雪と同時に使える（どちらも、木の子として共存する）")
def _():
    obj = new_tree("someiyoshino", season=0.2)
    from tree_forge.extensions.falling import apply as fapply, props as fprops
    fprops.set_quiet(obj.tf_fall, enabled=True, flower_fallen=0.3)
    fapply.apply(bpy.context, obj)
    configure(obj, crown_on=True)
    roles = sorted(c.get(build_mesh.ROLE_KEY) for c in obj.children)
    assert "lights" in roles and "fall" in roles
    assert bpy.ops.treeforge.regenerate() == {"FINISHED"}
    roles2 = sorted(c.get(build_mesh.ROLE_KEY) for c in obj.children)
    assert roles2.count("lights") == 1 and roles2.count("fall") == 1


if __name__ == "__main__":
    sys.exit(1 if run_all() else 0)
