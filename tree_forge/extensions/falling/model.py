"""落葉・花吹雪の計算（bpy 非依存）。

1 粒（葉 1 枚、または花びら 1 枚）の動きは、粒ごとの乱数だけで決まる閉じた式で表す。
時刻 t（秒、離れた時刻が 0）での位置:

    along(t) = wf·W·[ t − τ(1 − e^(−t/τ)) + g·(cos ψ − cos(Ω t + ψ))/Ω ]       風に流される距離（τ: 風への追従の遅れ、g: 突風）
    r(t)     = 1 − e^(−t/0.4)                                                  ひらひらの立ち上がり
    side(t)  = A·r·sin(2π f t + φ)                                             風と直角の揺れ
    fore(t)  = 0.35·A·r·sin(2π·1.31 f t + φ + 1.2)                             風の向きの揺れ
    z(t)     = z0 − vz·t + 0.15·A·r·sin(2π·1.9 f t + φ + 2.1)                  一定の落下速度
    着地      = (z0 − z地面)/vz 秒後。そこで止まり、地面に平らに置く（空中でも z は 地面 + GROUND_EPS より下へは出ない）

Geometry Nodes（gn.py）も同じ式を使う。式を変えるときは両方をそろえる（tests/blender に一致の確認がある）。
数値（落下速度・揺れの大きさなど）は見た目の目安で、実測値ではない。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# --- 樹種ごとの「落ちやすさ」（0〜1）。ユーザーが指定した落ちた割合に掛ける。docs/FALLING.md のレポートに基づく ---
# 落葉樹は秋に一斉に落ちる（気象庁の落葉日 = 約 8 割が落ちた日）→ 1.0。
# 常緑針葉樹は葉を複数年つけ、年に落とすのは着葉量の約 1〜2.6 割（スギ 11%、ヒノキ 26%、トウヒ 10%）→ その値。
# クロマツは一次データが無い（マツ類は葉寿命 約 1.5 年）→ 0.3（推測）。クスノキは春の新葉と入れ替わりに旧葉のほぼ全部 → 0.9。
LEAF_CAP = {
    "sugi": 0.10, "sugi_giant": 0.10, "hinoki": 0.26, "kuromatsu": 0.30, "picea_abies": 0.10, "kusunoki": 0.90,
    "keyaki": 1.0, "someiyoshino": 1.0, "ichou": 1.0, "iroha_momiji": 1.0, "shirakaba": 1.0,
    "quercus_robur": 1.0, "shidareyanagi": 1.0,
}
CAP_EVERGREEN = 0.10          # 表に無い樹種（カスタム）の常緑
CAP_DECIDUOUS = 1.0           # 表に無い樹種の落葉
GROUND_EPS = 0.003            # 地面からの浮き [m]（面のちらつきを避ける）
RAMP_S = 0.4                  # ひらひらの立ち上がりの時定数 [s]
KIND_LEAF, KIND_PETAL = 0, 1


def leaf_cap(p) -> float:
    """葉の落ちやすさ。樹種表になければ、常緑かどうかで決める。"""
    cap = LEAF_CAP.get(getattr(p, "species", ""))
    if cap is not None:
        return cap
    return CAP_EVERGREEN if getattr(p, "evergreen", False) else CAP_DECIDUOUS


def flower_cap(p) -> float:
    return 1.0 if getattr(p, "flower_density", 0.0) > 0.0 else 0.0


@dataclass
class Wind:
    speed: float = 1.2             # [m/s]
    dir_deg: float = 0.0           # +X から反時計回り（木のローカル座標）
    gust: float = 0.5              # 0〜1
    gust_period: float = 3.0       # [s]
    lag: float = 0.8               # 風に追いつくまでの時定数 [s]

    @property
    def e_w(self):
        a = math.radians(self.dir_deg)
        return np.array([math.cos(a), math.sin(a), 0.0])

    @property
    def e_p(self):
        a = math.radians(self.dir_deg)
        return np.array([-math.sin(a), math.cos(a), 0.0])

    @property
    def omega_g(self) -> float:
        return 2.0 * math.pi / max(self.gust_period, 0.1)


@dataclass
class Flight:
    """粒ごとの定数。n 個。"""
    p0: np.ndarray            # (n,3) 離れる位置（木のローカル座標）
    quat: np.ndarray          # (n,4) 木にあるときの向き (w,x,y,z)
    scale: np.ndarray         # (n,3)
    var: np.ndarray           # (n,) 色の個体差
    kind: np.ndarray          # (n,) 0 葉 / 1 花びら
    src: np.ndarray           # (n,) 木の点群での元の点の番号
    vz: np.ndarray            # 落下速度 [m/s]
    wf: np.ndarray            # 風への乗りやすさ（0.8〜1.2）
    amp: np.ndarray           # ひらひらの振幅 [m]
    freq: np.ndarray          # 周波数 [Hz]
    phi: np.ndarray           # 位相
    psi: np.ndarray           # 突風の位相
    omega: np.ndarray         # 回転の速さ [rad/s]
    axis: np.ndarray          # (n,3) 回転軸
    spin0: np.ndarray         # 回転の初期角
    yaw: np.ndarray           # 地面での向き
    tilt: np.ndarray          # (n,2) 地面での傾き（x, y 軸まわり）
    t0: np.ndarray = field(default=None)   # 離れる時刻 [s]

    @property
    def n(self) -> int:
        return len(self.p0)


def pick(n: int, frac: float, rng: np.random.Generator, exposure: np.ndarray | None = None, bias: float = 0.3) -> np.ndarray:
    """n 個のうち、ちょうど round(frac·n) 個を選ぶ（bool 配列）。exposure（0〜1: 樹冠の外側ほど大）が
    あれば、外側の粒ほど少しだけ落ちやすい（bias の重み）。"""
    k = int(round(float(np.clip(frac, 0.0, 1.0)) * n))
    score = rng.random(n)
    if exposure is not None and len(exposure) == n:
        score = (1.0 - bias) * score + bias * np.clip(exposure, 0.0, 1.0)
    mask = np.zeros(n, bool)
    if k > 0:
        mask[np.argsort(-score, kind="stable")[:k]] = True
    return mask


def exposure_of(pos: np.ndarray) -> np.ndarray:
    """樹冠の外側度（0〜1）。幹の軸からの水平距離を最大で割る。"""
    if len(pos) == 0:
        return np.zeros(0)
    r = np.hypot(pos[:, 0], pos[:, 1])
    return r / max(float(r.max()), 1e-6)


_LEAF = dict(vz=1.4, amp=0.35, f=(0.8, 1.6), om=(2.0, 6.0))
_PETAL = dict(vz=0.7, amp=0.18, f=(1.2, 2.6), om=(4.0, 10.0))


def spawn(pos, quat, scale, var, kind: int, src, rng, *, flutter=1.0, tumble=1.0, speed=1.0,
          petals: int = 1, scatter: float = 0.02) -> Flight:
    """点（葉または花）から粒を作る。花は petals 枚の花びらに分ける（位置は scatter [m] ほど散らす）。"""
    pos, quat, scale = np.asarray(pos, float), np.asarray(quat, float), np.asarray(scale, float)
    var, src = np.asarray(var, float), np.asarray(src)
    rep = max(int(petals), 1) if kind == KIND_PETAL else 1
    if rep > 1:
        pos, quat, scale, var, src = (np.repeat(a, rep, axis=0) for a in (pos, quat, scale, var, src))
        pos = pos + rng.normal(0.0, scatter, pos.shape)
        scale = scale * rng.uniform(0.9, 1.15, (len(pos), 1))
    n = len(pos)
    c = _PETAL if kind == KIND_PETAL else _LEAF
    axis = rng.normal(size=(n, 3))
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
    return Flight(
        p0=pos, quat=quat, scale=scale, var=var, kind=np.full(n, kind, np.int32), src=src,
        vz=c["vz"] * speed * rng.uniform(0.7, 1.4, n),
        wf=rng.uniform(0.8, 1.2, n),
        amp=c["amp"] * flutter * rng.uniform(0.5, 1.3, n),
        freq=rng.uniform(*c["f"], n),
        phi=rng.uniform(0.0, 2 * math.pi, n),
        psi=rng.uniform(0.0, 2 * math.pi, n),
        omega=rng.uniform(*c["om"], n) * tumble,
        axis=axis,
        spin0=rng.uniform(0.0, 2 * math.pi, n),
        yaw=rng.uniform(0.0, 2 * math.pi, n),
        tilt=rng.normal(0.0, 0.12, (n, 2)),
    )


def concat(a: Flight, b: Flight) -> Flight:
    return Flight(**{k: (np.concatenate([getattr(a, k), getattr(b, k)]) if getattr(a, k) is not None else None)
                     for k in a.__dataclass_fields__})


def subset(F: Flight, idx) -> Flight:
    return Flight(**{k: (getattr(F, k)[idx] if getattr(F, k) is not None else None) for k in F.__dataclass_fields__})


def landing_time(F: Flight, z_ground) -> np.ndarray:
    """着地するまでの時間 [s]。z_ground は数値、または (n,) の配列。"""
    return np.maximum(F.p0[:, 2] - z_ground, 0.0) / F.vz


def resolve_ground(F: Flight, w: Wind, height_fn, z_base: float = 0.0) -> np.ndarray:
    """起伏のある地面での、粒ごとの着地点の高さ (n,)。height_fn(x, y) → 地面の高さ。gn.py と同じく 2 回反復する:
    平らな地面（z_base）への着地点 → そこの高さ → その高さへの着地点 → そこの高さ。"""
    p = F.p0

    def at(zg):
        d = displacement(F, np.maximum(p[:, 2] - zg, 0.0) / F.vz, w)
        return height_fn(p[:, 0] + d[:, 0], p[:, 1] + d[:, 1])
    return at(at(z_base))


def displacement(F: Flight, t: np.ndarray, w: Wind) -> np.ndarray:
    """離れてから t 秒後の、離れた位置からのずれ (n,3)。t < 0 は 0 秒として扱う。"""
    tt = np.maximum(np.asarray(t, float), 0.0)
    tau, om = max(w.lag, 1e-3), w.omega_g
    along = F.wf * w.speed * (tt - tau * (1.0 - np.exp(-tt / tau)) + w.gust * (np.cos(F.psi) - np.cos(om * tt + F.psi)) / om)
    r = 1.0 - np.exp(-tt / RAMP_S)
    two_pi_ft = 2.0 * math.pi * F.freq * tt
    side = F.amp * r * np.sin(two_pi_ft + F.phi)
    fore = 0.35 * F.amp * r * np.sin(1.31 * two_pi_ft + F.phi + 1.2)
    zw = 0.15 * F.amp * r * np.sin(1.9 * two_pi_ft + F.phi + 2.1)
    d = (along + fore)[:, None] * w.e_w[None, :] + side[:, None] * w.e_p[None, :]
    d[:, 2] = -F.vz * tt + zw
    return d


def position(F: Flight, t, w: Wind, z_ground=0.0):
    """時刻 t（秒。F.t0 を引く前の絶対時刻）での位置 (n,3) と状態 (n,)。

    状態: 0 まだ木にある（t < t0）、1 空中、2 着地して地面にある。着地した粒は着地点で止まり、z は地面 + GROUND_EPS。
    """
    rel = np.asarray(t, float) - F.t0
    T = landing_time(F, z_ground)
    state = np.where(rel < 0.0, 0, np.where(rel < T, 1, 2))
    pos = F.p0 + displacement(F, np.minimum(rel, T), w)
    zg = np.broadcast_to(np.asarray(z_ground, float), (F.n,)) + GROUND_EPS
    pos[:, 2] = np.where(state == 2, zg, np.where(state == 1, np.maximum(pos[:, 2], zg), pos[:, 2]))   # 空中でも地面より下へは出ない
    return pos, state


def _gust_bunch(u: np.ndarray, n_gusts: int, strength: float) -> np.ndarray:
    """一様な u（0〜1）を、突風ごとに落ちる粒が集まるように曲げる（単調増加）。密度 = 1 + strength·cos(2π n u)。"""
    s = float(np.clip(strength, 0.0, 1.0))
    return u + s * np.sin(2.0 * math.pi * n_gusts * u) / (2.0 * math.pi * n_gusts)


def schedule_dynamic(F, w: Wind, start_s: float, dur_s: float, rng: np.random.Generator) -> np.ndarray:
    """離れる時刻を、[start, start+dur] に突風ごとのまとまりをつけて散らす。F は Flight または粒の数。"""
    u = rng.random(F if isinstance(F, (int, np.integer)) else F.n)
    n_g = max(int(round(dur_s / max(w.gust_period, 0.1))), 1)
    return start_s + dur_s * _gust_bunch(u, n_g, 0.6 * w.gust)


def schedule_static(F: Flight, z_ground, airborne_ratio: float, rng: np.random.Generator,
                    show_falling: np.ndarray | bool = True) -> np.ndarray:
    """静止した場面（時刻 0）の離れる時刻。airborne_ratio の粒は空中の途中（吹雪の一瞬）、残りは着地済み。"""
    T = landing_time(F, z_ground)
    air = rng.random(F.n) < float(np.clip(airborne_ratio, 0.0, 1.0))
    air &= np.asarray(show_falling, bool)
    t0 = np.where(air, -rng.uniform(0.05, 0.95, F.n) * T, -(T + rng.uniform(0.2, 3.0, F.n)))
    return t0
