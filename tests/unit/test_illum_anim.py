"""イルミネーションの点灯の式（bpy なし）。GN と同じ式なので、ここで性質を押さえる。"""
import numpy as np
import pytest

from tree_forge.extensions.illumination import anim


def balls(n=500, seed=0):
    rng = np.random.default_rng(seed)
    return dict(ph=rng.random(n), rate=0.3 + 0.7 * rng.random(n), tw=(rng.random(n) < 0.5).astype(float), u=rng.random(n) * 10.0)


def A(mode, t, b, depth=0.7, period=3.0, wl=2.0, sharp=3.0, spread=1.0):
    return anim.intensity(mode, t, b["ph"], b["rate"], b["tw"], b["u"], depth, period, wl, sharp, spread)


def test_steady_is_always_one():
    assert (A("STEADY", 1.7, balls()) == 1.0).all()


def test_twinkle_only_moves_the_chosen_balls_and_stays_within_the_depth():
    b = balls()
    ts = np.linspace(0, 20, 400)
    vals = np.stack([A("TWINKLE", t, b) for t in ts])
    still = b["tw"] == 0
    assert np.allclose(vals[:, still], 1.0)
    assert vals[:, ~still].min() >= 1.0 - 0.7 - 1e-9 and vals[:, ~still].max() <= 1.0 + 1e-9
    assert vals[:, ~still].min() < 0.35                                             # ちゃんと暗くなる
    # 球ごとに周期が違う: 周期 1/rate で元に戻る
    i = np.nonzero(~still)[0][:5]
    for j in i:
        T = 1.0 / b["rate"][j]
        assert A("TWINKLE", 2.3, b)[j] == pytest.approx(A("TWINKLE", 2.3 + T, b)[j], abs=1e-9)


def test_breathe_has_the_given_period_and_depth_and_sync_when_spread_is_zero():
    b = balls()
    a0 = A("BREATHE", 0.0, b, spread=0.0)
    assert np.allclose(a0, a0[0])                                                    # そろって明滅
    assert A("BREATHE", 1.1, b, period=3.0)[0] == pytest.approx(A("BREATHE", 4.1, b, period=3.0)[0])
    lo = min(A("BREATHE", t, b, depth=0.6).min() for t in np.linspace(0, 3, 200))
    assert lo == pytest.approx(0.4, abs=1e-3)
    assert not np.allclose(A("BREATHE", 0.0, b, spread=1.0), A("BREATHE", 0.0, b, spread=1.0)[0])


def test_wave_travels_along_u_at_wavelength_over_period():
    b = balls()
    wl, T = 2.0, 3.0
    a = A("WAVE", 0.4, b, wl=wl, period=T)
    b2 = dict(b, u=b["u"] + wl * 0.5 / T)                                            # 0.5 s で wl*0.5/T だけ進む
    assert np.allclose(A("WAVE", 0.9, b2, wl=wl, period=T), a, atol=1e-9)           # 同じ形が +u 向きに進む
    b3 = dict(b, u=b["u"] + wl)
    assert np.allclose(A("WAVE", 0.4, b3, wl=wl, period=T), a, atol=1e-9)           # 波長ごとに同じ
    v = np.stack([A("WAVE", t, b, wl=wl, period=T, depth=0.8) for t in np.linspace(0, 3, 100)])
    assert v.min() >= 0.2 - 1e-9 and v.max() <= 1.0 + 1e-9


def test_sweep_mix_goes_from_a_to_b_and_back_with_a_soft_front():
    u = np.linspace(0.0, 10.0, 201)
    m0 = anim.sweep_mix(0.0, u, 0.0, 10.0, 4.0, 0.15)
    mh = anim.sweep_mix(2.0, u, 0.0, 10.0, 4.0, 0.15)
    m1 = anim.sweep_mix(1.0, u, 0.0, 10.0, 4.0, 0.15)
    assert np.allclose(m0, 0.0) and np.allclose(mh, 1.0)                              # 始めは全部 A、半周期で全部 B
    assert (np.diff(m1) <= 1e-12).all() and m1[0] > 0.99 and m1[-1] < 0.01            # 途中は、低い側から B、高い側は A
    assert 0.0 < m1[np.argmin(np.abs(m1 - 0.5))] < 1.0
    assert anim.sweep_mix(3.0, u, 0.0, 10.0, 4.0, 0.15)[0] == pytest.approx(anim.sweep_mix(1.0, u, 0.0, 10.0, 4.0, 0.15)[0])  # 往復


def test_emission_scales_with_strength_and_jitter_and_blends_in_sweep():
    b = balls(50)
    col = np.tile([1.0, 0.5, 0.2], (50, 1))
    col2 = np.tile([0.0, 0.0, 1.0], (50, 1))
    jit = np.full(50, 1.2)
    kw = dict(ph=b["ph"], rate=b["rate"], tw=b["tw"], u=b["u"], strength_jit=jit, depth=0.7, period=4.0, wave_len=2.0, sharp=3.0,
              spread=1.0, sweep_width=0.1, u_lo=0.0, u_hi=10.0)
    e = anim.emission("STEADY", 0.0, col, col2, strength=10.0, **kw)
    assert np.allclose(e, col * 12.0)
    e = anim.emission("SWEEP", 2.0, col, col2, strength=10.0, **kw)                  # 半周期: 全部 B
    assert np.allclose(e, col2 * 12.0)
