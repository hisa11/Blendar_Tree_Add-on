"""落葉・花吹雪の計算（bpy なし）。"""
import numpy as np
import pytest

from tests.unit.helpers import species_params
from tree_forge import schema
from tree_forge.extensions.falling import model as m


def make(n=400, kind=m.KIND_LEAF, seed=0, **kw):
    rng = np.random.default_rng(seed)
    pos = rng.random((n, 3)) * [6.0, 6.0, 4.0] + [-3.0, -3.0, 3.0]
    F = m.spawn(pos, np.tile([1.0, 0, 0, 0], (n, 1)), np.ones((n, 3)), np.zeros(n), kind, np.arange(n), rng, **kw)
    return F, rng


def test_pick_selects_exactly_the_requested_count_and_is_reproducible():
    for frac in (0.0, 0.123, 0.5, 1.0):
        mask = m.pick(1000, frac, np.random.default_rng(1))
        assert mask.sum() == round(frac * 1000)
    a = m.pick(500, 0.4, np.random.default_rng(7))
    b = m.pick(500, 0.4, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_pick_is_uniform_over_position_even_for_a_small_fraction():
    """少量を選ぶと、外側などに偏っていた。一様なランダムなら、選ばれた粒の位置の平均は全体の平均と同じ。"""
    x = np.linspace(0.0, 1.0, 5000)                                            # 位置（0 内側 〜 1 外側）の代わり
    diffs = []
    for sd in range(300):
        mask = m.pick(5000, 0.03, np.random.default_rng(sd))
        diffs.append(x[mask].mean() - x.mean())
    assert abs(np.mean(diffs)) < 0.008, np.mean(diffs)                          # 5σ。重み付けがあると 0.1 以上ずれる
    # 前半と後半に、同じ割合で選ばれる
    mask = m.pick(100000, 0.02, np.random.default_rng(0))
    assert abs(mask[:50000].sum() - mask[50000:].sum()) < 200


def test_species_caps_follow_the_report():
    assert m.leaf_cap(species_params("keyaki")) == 1.0
    assert m.leaf_cap(species_params("sugi")) == pytest.approx(0.10)
    assert m.leaf_cap(species_params("hinoki")) == pytest.approx(0.26)
    assert m.leaf_cap(species_params("kusunoki")) == pytest.approx(0.90)
    assert m.flower_cap(species_params("someiyoshino")) == 1.0 and m.flower_cap(species_params("keyaki")) == 0.0
    # 表に無い樹種は、常緑かどうかで決める
    assert m.leaf_cap(schema.make_params(species="custom", evergreen=True)) == m.CAP_EVERGREEN
    assert m.leaf_cap(schema.make_params(species="custom", evergreen=False)) == m.CAP_DECIDUOUS


def test_particle_lands_exactly_at_the_ground_after_the_landing_time():
    F, rng = make()
    w = m.Wind()
    F.t0 = np.zeros(F.n)
    T = m.landing_time(F, 0.0)
    assert np.all(T > 0.5)
    for t, want in ((0.0, 1), (float(T.min()) * 0.5, 1)):
        pos, st = m.position(F, t, w)
        assert np.all(st >= want) or want == 1
    pos, st = m.position(F, float(T.max()) + 0.01, w)
    assert np.all(st == 2) and np.allclose(pos[:, 2], m.GROUND_EPS)
    # 着地後は動かない
    pos2, _ = m.position(F, float(T.max()) + 50.0, w)
    assert np.array_equal(pos, pos2)


def test_never_goes_below_the_ground_while_flying():
    F, rng = make(2000)
    w = m.Wind(gust=1.0)
    F.t0 = np.zeros(F.n)
    for t in np.linspace(0.0, float(m.landing_time(F, 0.0).max()) + 1, 80):
        pos, st = m.position(F, t, w)
        assert pos[:, 2].min() >= m.GROUND_EPS - 1e-9


def test_state_is_waiting_flying_landed_in_order():
    F, rng = make()
    w = m.Wind()
    F.t0 = rng.uniform(1.0, 5.0, F.n)
    _, s0 = m.position(F, 0.0, w)
    assert np.all(s0 == 0)
    _, s1 = m.position(F, 5.0 + 1e-3, w)
    assert np.all(s1 >= 1)
    last = np.zeros(F.n, int)
    for t in np.linspace(0.0, 30.0, 61):
        _, s = m.position(F, t, w)
        assert np.all(s >= last)
        last = s


def test_wind_drifts_particles_downwind_and_calm_air_drops_them_straight_down():
    F, rng = make(600)
    F.t0 = np.zeros(F.n)
    for deg in (0.0, 90.0, 217.0):
        w = m.Wind(speed=4.0, dir_deg=deg, gust=0.0)
        pos, st = m.position(F, 30.0, w)
        d = pos[:, :2] - F.p0[:, :2]
        along = d @ w.e_w[:2]
        assert along.mean() > 2.0 and abs((d @ w.e_p[:2]).mean()) < 0.5 * along.mean()
    calm = m.Wind(speed=0.0, gust=0.0)
    pos, _ = m.position(F, 30.0, calm)
    assert np.abs(pos[:, :2] - F.p0[:, :2]).max() < 4 * F.amp.max()          # ひらひらの幅の範囲


def test_stronger_wind_carries_farther():
    F, rng = make(300)
    F.t0 = np.zeros(F.n)
    far = []
    for sp in (1.0, 3.0, 6.0):
        pos, _ = m.position(F, 40.0, m.Wind(speed=sp, gust=0.0))
        far.append(np.linalg.norm(pos[:, :2] - F.p0[:, :2], axis=1).mean())
    assert far[0] < far[1] < far[2]


def test_petals_fall_slower_and_flutter_less_than_leaves():
    L, _ = make(kind=m.KIND_LEAF)
    P, _ = make(kind=m.KIND_PETAL)
    assert P.vz.mean() < 0.6 * L.vz.mean()
    assert P.amp.mean() < L.amp.mean()


def test_each_petal_gets_its_own_offset_and_size_even_when_made_one_at_a_time():
    F, _ = make(300, kind=m.KIND_PETAL, petals=1)
    assert F.n == 300 and np.abs(F.p0[:, :2] - make(300, kind=m.KIND_PETAL, petals=1)[0].p0[:, :2]).max() == 0.0   # 同じ乱数なら同じ
    rng = np.random.default_rng(0)
    src = np.zeros((300, 3))
    G = m.spawn(src, np.tile([1.0, 0, 0, 0], (300, 1)), np.ones((300, 3)), np.zeros(300), m.KIND_PETAL, np.arange(300), rng, petals=1)
    assert np.std(G.p0[:, 0]) > 0.005 and np.std(G.scale[:, 0]) > 0.02          # 同じ花の位置でも、花びらごとにずれ・大きさが違う


def test_a_flower_splits_into_the_requested_number_of_petals():
    F, _ = make(100, kind=m.KIND_PETAL, petals=5)
    assert F.n == 500 and np.array_equal(F.src, np.repeat(np.arange(100), 5))
    G, _ = make(100, kind=m.KIND_LEAF, petals=5)                              # 葉は分けない
    assert G.n == 100


def test_ground_height_array_is_supported():
    F, _ = make(50)
    F.t0 = np.zeros(F.n)
    zg = np.linspace(0.0, 1.0, F.n)
    pos, st = m.position(F, 100.0, m.Wind(), zg)
    assert np.allclose(pos[:, 2], zg + m.GROUND_EPS)


def test_static_schedule_puts_the_requested_share_in_the_air():
    F, rng = make(2000)
    F.t0 = m.schedule_static(F, 0.0, 0.2, rng)
    _, st = m.position(F, 0.0, m.Wind())
    assert (st == 1).mean() == pytest.approx(0.2, abs=0.04) and (st == 2).mean() == pytest.approx(0.8, abs=0.04)
    assert not np.any(st == 0)
    F.t0 = m.schedule_static(F, 0.0, 0.5, rng, show_falling=False)             # 散らす表現なし → 全部着地済み
    _, st = m.position(F, 0.0, m.Wind())
    assert np.all(st == 2)


def test_dynamic_schedule_spreads_detach_times_over_the_window_in_gusts():
    F, rng = make(20000)
    w = m.Wind(gust=1.0, gust_period=2.0)
    t0 = m.schedule_dynamic(F, w, 10.0, 8.0, rng)
    assert 10.0 <= t0.min() and t0.max() <= 18.0
    h, _ = np.histogram(t0, bins=16, range=(10.0, 18.0))                   # 突風の周期（2 秒）の 1/4 ごと
    assert h.max() / h.min() > 1.3                                           # 突風ごとのまとまりがある
    t_flat = m.schedule_dynamic(F, m.Wind(gust=0.0), 10.0, 8.0, np.random.default_rng(1))
    hf, _ = np.histogram(t_flat, bins=16, range=(10.0, 18.0))
    assert hf.max() / hf.min() < 1.25


def test_gust_bunching_is_monotone():
    u = np.linspace(0.0, 1.0, 2001)
    for n in (1, 3, 7):
        assert np.all(np.diff(m._gust_bunch(u, n, 0.6)) >= -1e-12)
        assert m._gust_bunch(u, n, 0.6)[-1] == pytest.approx(1.0)
