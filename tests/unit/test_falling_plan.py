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


def test_dynamic_schedule_stays_in_the_window_and_leaves_leave_with_their_tree_point():
    fps = 24.0
    r = run(mode="DYNAMIC", leaf_fallen=0.4, flower_fallen=0.4, start_frame=25, duration_frames=48, fps=fps)
    F = r["F"]
    assert r["dynamic"] and F.t0.min() >= 25 / fps - 1e-9 and F.t0.max() <= (25 + 48) / fps + 1e-9
    leaf = F.kind == model.KIND_LEAF
    assert np.array_equal(F.t0[leaf], r["t0_src"][F.src[leaf]])                 # 葉は、木から消える時刻に離れる
    assert not np.isnan(r["t0_src"][r["hide"]]).any()                          # 木から減らす点には、消える時刻がある
    gone = r["t0_src"][~np.isnan(r["t0_src"])]
    assert gone.min() >= 25 / fps - 1e-9 and gone.max() <= (25 + 48) / fps + 1e-9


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


def test_petals_come_from_the_whole_tree_without_position_bias_even_for_a_small_amount():
    """少量を散らすと、花びらの出どころが外側に偏り、数か所に束になっていた。全体の花びらから 1 枚ずつ無作為に選ぶ。"""
    rng = np.random.default_rng(0)
    n = 6000
    r = rng.random(n) ** 0.5 * 5.0                                              # 外側ほど花が多い、円盤状の樹冠
    th = rng.random(n) * 2 * np.pi
    pos = np.column_stack([r * np.cos(th), r * np.sin(th), rng.uniform(4.0, 9.0, n)])
    quat = np.tile([1.0, 0, 0, 0], (n, 1))
    is_flower = np.ones(n, bool)
    ns = species_params("someiyoshino")
    dr, distinct = [], []
    for sd in range(30):
        res = plan.plan(ns, plan.Settings(flower_fallen=0.02, petals_per_flower=5), 24.0, pos, quat, np.ones((n, 3)),
                        rng.random(n), np.zeros(n, bool), is_flower, np.random.default_rng(sd))
        F = res["F"]
        assert F.n == round(0.02 * n * 5)
        dr.append(np.hypot(F.p0[:, 0], F.p0[:, 1]).mean() - r.mean())
        distinct.append(len(np.unique(F.src)) / F.n)
        # 花びらは、出どころの花の近く（0.15 m 以内）に出る
        assert np.linalg.norm(F.p0 - pos[F.src], axis=1).max() < 0.15
    assert abs(np.mean(dr)) < 0.03                                              # 水平距離の平均が、全体と同じ（重み付けがあると +1 m 以上）
    assert np.mean(distinct) > 0.9                                              # ほぼ全部が別々の花から（束にならない）


def test_tree_flowers_removed_and_petals_dropped_have_the_same_share():
    r = run(flower_fallen=0.25, flower_remove=True, petals_per_flower=4)
    pos, quat, scale, var, is_leaf, is_flower = cloud()
    assert r["hide"].sum() == round(0.25 * 400)                                 # 木から減る花の割合
    assert (r["F"].kind == model.KIND_PETAL).sum() == round(0.25 * 400 * 4)      # 落ちる花びらの割合

