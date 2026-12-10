"""イルミネーションの球の配置（bpy なし）。"""
import numpy as np
import pytest

from tests.unit.helpers import gen
from tree_forge.extensions.illumination import layout, plan as pl

RNG = lambda s=0: np.random.default_rng(s)  # noqa: E731


def straight(L=5.0, r=0.3, n=51):
    P = np.zeros((n, 3))
    P[:, 2] = np.linspace(0.0, L, n)
    return P, np.full(n, r)


def test_wrap_puts_every_ball_on_the_helix_around_the_trunk_with_the_wire_pitch():
    P, rad = straight()
    pos, s = layout.along_axis(P, rad, 0.2, 4.0, pitch=0.15, wrap_pitch=0.12, off=0.02, rng=RNG(), tip=False)
    d = np.hypot(pos[:, 0], pos[:, 1])
    assert np.allclose(d, 0.32, atol=1e-3)                                          # 表面 + off の円筒の上
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    assert (step < 0.15 + 1e-3).all() and (step > 0.15 * 0.8).all()                 # 電線に沿って 0.15 m（弦はわずかに短い）
    assert np.allclose(np.diff(s), 0.15, atol=1e-5)
    ang = np.unwrap(np.arctan2(pos[:, 1], pos[:, 0]))
    turns = abs(ang[-1] - ang[0]) / (2 * np.pi)
    assert turns == pytest.approx((pos[-1, 2] - pos[0, 2]) / 0.12, rel=0.05)         # 1 周で 0.12 m 進む


def test_line_runs_along_the_top_of_a_horizontal_branch_and_ends_with_a_ball_at_the_tip():
    P = np.zeros((41, 3))
    P[:, 0] = np.linspace(0.0, 2.0, 41)
    P[:, 2] = 3.0
    pos, s = layout.along_axis(P, np.full(41, 0.05), 0.2, 2.0, pitch=0.2, wrap_pitch=None, off=0.01, rng=RNG(), tip=True)
    assert np.allclose(pos[:, 2], 3.06, atol=1e-3) and np.allclose(pos[:, 1], 0.0, atol=1e-6)     # 上側、枝の真上
    assert pos[-1, 0] == pytest.approx(2.0, abs=1e-4)                                              # 枝先
    assert (np.diff(s) <= 0.2 + 1e-6).all() and (np.diff(s) > 0.07).all()


def test_too_short_axes_get_nothing():
    P, rad = straight(L=0.2)
    assert layout.along_axis(P, rad, 0.0, 0.2, 0.15, None, 0.01, RNG()) is None


@pytest.fixture(scope="module")
def tree():
    return gen("keyaki")


def build(tree, rng_seed=0, **kw):
    s = pl.Settings(**kw)
    return s, layout.build(tree.skeleton, tree.leaves.pos, s, RNG(rng_seed), bulb_r=s.bulb_size, wire_r=s.wire_radius)


def test_the_trunk_is_not_lit_by_default_and_big_limbs_count_as_branches(tree):
    s, L = build(tree)
    assert not (L.part == 0).any() and (L.part == 1).sum() > 1000
    root = tree.skeleton.axes[0]
    limbs = [ax for ax in tree.skeleton.axes if ax.level == 0 and ax.parent >= 0 and not ax.removed and not ax.dead]
    _, T = build(tree, trunk_on=True)
    assert set(np.unique(T.group[T.part == 0])) == {root.id}                           # 幹の層は、根元の幹だけ
    if limbs:
        assert any((T.group[T.part == 1] == ax.id).any() for ax in limbs)             # 幹から分かれる大枝は、枝の層


def test_a_real_tree_gets_trunk_and_branch_strands_that_stay_above_the_ground(tree):
    s, L = build(tree, trunk_on=True)
    assert L.n > 1000 and (np.bincount(L.part, minlength=4)[[0, 1]] > 100).all()
    assert L.pos[:, 2].min() >= layout.GROUND_CLEAR - 1e-3
    # 辺は、同じストリングの隣どうしだけ。球の間隔は、電線に沿って bulb_pitch 以下
    a, b = L.edges[:, 0], L.edges[:, 1]
    assert (L.strand[a] == L.strand[b]).all() and (b == a + 1).all()
    seg = np.linalg.norm(L.pos[b] - L.pos[a], axis=1)
    assert seg.max() <= 1.5 * s.bulb_pitch + 2e-3 and 0.9 * s.bulb_pitch < np.median(seg) <= s.bulb_pitch + 2e-3
    # ストリングの中の番号と距離
    assert (L.k[L.strand == 0] == np.arange((L.strand == 0).sum())).all()
    assert (L.s[L.strand == 0][0] == 0.0)


def test_layers_can_be_switched_off_individually(tree):
    _, L = build(tree, trunk_on=False)
    assert (L.part != 0).all()
    _, L = build(tree, trunk_on=True, branch_on=False)
    assert (L.part == 0).all() and L.n > 100
    _, L = build(tree, trunk_on=False, branch_on=False)
    assert L.n == 0


def test_trunk_extent_limits_the_height_of_the_trunk_wrap(tree):
    _, lo = build(tree, trunk_on=True, branch_on=False, trunk_extent=0.3)
    _, hi = build(tree, trunk_on=True, branch_on=False, trunk_extent=0.9)
    assert lo.pos[:, 2].max() < hi.pos[:, 2].max() and lo.n < hi.n
    ax = tree.skeleton.axes[0]                                                         # 根元からの幹（幹分かれの枝は別）
    assert lo.pos[lo.group == ax.id, 2].max() <= 0.3 * ax.arc()[-1] + 0.1


def test_branch_density_and_levels_change_the_amount(tree):
    _, a = build(tree, trunk_on=False, branch_density=0.3)
    _, b = build(tree, trunk_on=False, branch_density=1.0)
    _, c = build(tree, trunk_on=False, branch_density=1.0, branch_levels=3)
    assert a.n < b.n < c.n


def test_wrap_style_puts_more_balls_than_line_on_the_same_branches(tree):
    _, line = build(tree, trunk_on=False, branch_density=1.0)
    _, wrap = build(tree, trunk_on=False, branch_density=1.0, branch_style="WRAP")
    assert wrap.n > line.n


def test_crown_balls_keep_to_the_outside_and_are_separate_strands(tree):
    s, L = build(tree, trunk_on=False, branch_on=False, crown_on=True, crown_spacing=0.8, crown_shell=1.0)
    assert L.n > 100 and (L.part == 2).all() and len(L.edges) == 0 and len(np.unique(L.strand)) == L.n
    s2, L2 = build(tree, trunk_on=False, branch_on=False, crown_on=True, crown_spacing=0.8, crown_shell=0.0)
    c = tree.leaves.pos.mean(axis=0)
    r1 = np.linalg.norm(L.pos - c, axis=1).mean()
    r2 = np.linalg.norm(L2.pos - c, axis=1).mean()
    assert r1 > r2                                                                    # 外側寄りにするほど、中心から遠い


def test_crown_falls_back_to_twig_nodes_when_there_are_no_leaves(tree):
    s = pl.Settings(trunk_on=False, branch_on=False, crown_on=True)
    L = layout.build(tree.skeleton, np.zeros((0, 3)), s, RNG(), bulb_r=0.012, wire_r=0.003)
    assert L.n > 50


def test_icicles_hang_straight_down_within_the_length(tree):
    s, L = build(tree, trunk_on=False, branch_on=False, icicle_on=True, icicle_count=100, icicle_length=1.5)
    assert L.n > 100 and (L.part == 3).all()
    for st in np.unique(L.strand)[:40]:
        p = L.pos[L.strand == st]
        assert np.allclose(p[:, :2], p[0, :2]) and (np.diff(p[:, 2]) < 0).all()
        assert p[0, 2] - p[-1, 2] <= 1.5 + 1e-6 and p[-1, 2] >= 0.1 - 1e-6


def test_the_ball_limit_keeps_whole_strands(tree):
    _, full = build(tree)
    _, cap = build(tree, max_bulbs=full.n // 3)
    assert cap.n <= full.n // 3 and cap.n > full.n // 4
    sizes = np.bincount(cap.strand)
    a, b = cap.edges[:, 0], cap.edges[:, 1]
    assert (cap.strand[a] == cap.strand[b]).all() and (sizes >= 2).all()


def test_same_seed_gives_the_same_layout_and_a_different_seed_a_different_one(tree):
    _, a = build(tree, rng_seed=3)
    _, b = build(tree, rng_seed=3)
    _, c = build(tree, rng_seed=4)
    assert np.array_equal(a.pos, b.pos) and (a.n != c.n or not np.array_equal(a.pos, c.pos))


def test_plan_attributes_have_matching_lengths_and_ranges(tree):
    s = pl.Settings(crown_on=True, icicle_on=True, anim_mode="SWEEP")
    p = pl.plan(tree.skeleton, tree.leaves.pos, s, RNG())
    n = p.L.n
    for a in (p.col, p.col2):
        assert a.shape == (n, 3) and a.min() >= 0.0
    for a in (p.ph, p.rate, p.tw, p.u, p.jit):
        assert a.shape == (n,)
    assert p.ph.min() >= 0 and p.ph.max() < 1 and set(np.unique(p.tw)) <= {0.0, 1.0}
    assert (p.rate > 0).all() and p.u_lo == pytest.approx(p.u.min()) and p.u_hi == pytest.approx(p.u.max())
    assert not np.array_equal(p.col, p.col2)                                           # 掃引: 次の色は別


def test_wave_coordinate_per_axis(tree):
    s = pl.Settings()
    p = pl.plan(tree.skeleton, tree.leaves.pos, s, RNG())
    L = p.L
    c = (L.pos[:, 0].mean(), L.pos[:, 1].mean())
    assert np.allclose(pl.wave_coordinate("Z", L, c, RNG()), L.pos[:, 2])
    r = pl.wave_coordinate("RADIAL", L, c, RNG())
    assert r.min() >= 0 and r.max() > 3.0
    u = pl.wave_coordinate("STRAND", L, c, RNG())
    assert u.shape == (L.n,) and (u >= L.s - 1e-6).all()


def test_no_balls_gives_none(tree):
    assert pl.plan(tree.skeleton, tree.leaves.pos, pl.Settings(trunk_on=False, branch_on=False), RNG()) is None
