"""落ちる粒の計画（bpy なし）: どれが落ちるか・いつ離れるか・どこで見せるか・木から減らすか。"""
import numpy as np
import pytest

from tests.unit.helpers import species_params
from tree_forge.extensions.falling import model, plan


def cloud(n_leaf=1000, n_flower=400, seed=0):
    rng = np.random.default_rng(seed)
    n = n_leaf + n_flower
    pos = rng.random((n, 3)) * [8.0, 8.0, 5.0] + [-4.0, -4.0, 4.0]
    quat = np.tile([1.0, 0, 0, 0], (n, 1))
    is_leaf = np.zeros(n, bool)
    is_leaf[:n_leaf] = True
    return pos, quat, np.ones((n, 3)), rng.random(n), is_leaf, ~is_leaf


def run(sid="someiyoshino", fps=24.0, seed=1, **kw):
    ns = species_params(sid)
    s = plan.Settings(**kw)
    return plan.plan(ns, s, fps, *cloud(), np.random.default_rng(seed))


def test_nothing_is_picked_when_the_fractions_are_zero():
    assert run() is None
    assert run(leaf_fallen=0.0, flower_fallen=0.0) is None


def test_leaf_and_petal_counts_follow_the_fraction_and_the_species_cap():
    r = run("keyaki", leaf_fallen=0.3, flower_fallen=1.0)                       # ケヤキ: 花びらを持たない樹種（flower_cap 0）
    assert (r["F"].kind == model.KIND_LEAF).sum() == 300 and not (r["F"].kind == model.KIND_PETAL).any()
    r = run("someiyoshino", leaf_fallen=0.3, flower_fallen=0.5, petals_per_flower=4)
    F = r["F"]
    assert (F.kind == model.KIND_LEAF).sum() == round(0.3 * 1000)
    assert (F.kind == model.KIND_PETAL).sum() == round(0.5 * 400) * 4
    r = run("sugi", leaf_fallen=1.0)                                            # スギ: 落ちやすさ 0.10
    assert (r["F"].kind == model.KIND_LEAF).sum() == round(0.10 * 1000)
    r = run("sugi", leaf_fallen=1.0, species_factor=False)                      # 反映オフなら指定どおり
    assert (r["F"].kind == model.KIND_LEAF).sum() == 1000


def test_tree_hide_marks_only_the_picked_points_with_remove_on():
    r = run(leaf_fallen=0.5, flower_fallen=0.5, leaf_remove=True, flower_remove=False)
    pos, quat, scale, var, is_leaf, is_flower = cloud()
    assert r["hide"].sum() == 500 and not np.any(r["hide"] & is_flower)
    F = r["F"]
    assert set(np.nonzero(r["hide"])[0]) == set(F.src[F.kind == model.KIND_LEAF])       # 隠すのは、落ちる葉の元の点だけ
    r = run(leaf_fallen=0.5, leaf_remove=False)
    assert not r["hide"].any()


def test_visibility_flags_are_per_kind():
    r = run(leaf_fallen=0.2, flower_fallen=0.2, leaf_show_falling=False, leaf_on_ground=True,
            flower_show_falling=True, flower_on_ground=False)
    F = r["F"]
    leaf, pet = F.kind == model.KIND_LEAF, F.kind == model.KIND_PETAL
    assert not r["air"][leaf].any() and r["gnd"][leaf].all()
    assert r["air"][pet].all() and not r["gnd"][pet].any()


def test_static_schedule_hides_the_airborne_phase_when_not_shown():
    r = run(leaf_fallen=0.5, leaf_show_falling=False, airborne_ratio=0.9)
    _, st = model.position(r["F"], 0.0, r["wind"])
    assert np.all(st == 2)                                                      # 散らす表現なし → 全部着地済み


def test_dynamic_schedule_stays_in_the_window_and_petals_leave_with_their_flower():
    fps = 24.0
    r = run(mode="DYNAMIC", leaf_fallen=0.4, flower_fallen=0.4, start_frame=25, duration_frames=48, fps=fps)
    F = r["F"]
    assert r["dynamic"] and F.t0.min() >= 25 / fps - 1e-9 and F.t0.max() <= (25 + 48) / fps + 1e-9
    assert np.array_equal(F.t0, r["t0_src"][F.src])                             # 花びらは元の花と同じ時刻に離れる
    assert not np.isnan(r["t0_src"][r["hide"]]).any()


def test_particle_cap_thins_the_particles_but_not_the_tree_removal():
    r = run(leaf_fallen=0.8, flower_fallen=0.8, max_instances=1000)
    assert r["F"].n == 1000 and r["n_total"] > 1000
    assert r["hide"].sum() == 800 + 320


def test_same_seed_gives_the_same_plan():
    a = run(leaf_fallen=0.3, flower_fallen=0.3, seed=5)
    b = run(leaf_fallen=0.3, flower_fallen=0.3, seed=5)
    assert np.array_equal(a["F"].p0, b["F"].p0) and np.array_equal(a["F"].t0, b["F"].t0)
    c = run(leaf_fallen=0.3, flower_fallen=0.3, seed=6)
    assert not np.array_equal(a["F"].t0, c["F"].t0)


def test_particle_scale_multiplies_the_size_of_every_particle():
    a = run(leaf_fallen=0.3, flower_fallen=0.3)["F"]
    b = run(leaf_fallen=0.3, flower_fallen=0.3, particle_scale=2.5)["F"]
    assert a.n == b.n and np.allclose(b.scale, a.scale * 2.5)

