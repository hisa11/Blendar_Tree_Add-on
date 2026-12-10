"""イルミネーションの計画（bpy 非依存）: 設定 → 球の位置・色・点灯用の属性。

Settings は props.TF_IllumProps と同じ名前・同じ既定値（tests/blender/test_illumination.py で一致を確かめる）。
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np

from . import anim, colors, layout

COLOR_FIELDS = ("col1", "col2", "col3", "col4")


def _c(name):
    return colors.kelvin_to_linear({"col1": 2300, "col2": 2900, "col3": 5200, "col4": 5200}[name])


@dataclass
class Settings:
    enabled: bool = False
    seed: int = 0
    # --- 置き方 ---
    trunk_on: bool = False
    trunk_style: str = "WRAP"
    trunk_extent: float = 0.55
    wrap_pitch: float = 0.12
    branch_on: bool = True
    branch_style: str = "LINE"
    branch_levels: int = 2
    branch_density: float = 0.6
    branch_start: float = 0.1
    crown_on: bool = False
    crown_spacing: float = 0.6
    crown_shell: float = 0.6
    crown_offset: float = 0.15
    icicle_on: bool = False
    icicle_count: int = 150
    icicle_length: float = 1.0
    bulb_pitch: float = 0.16
    max_bulbs: int = 80000
    # --- 色 ---
    color_scheme: str = "SOLID"
    color_count: int = 3
    col1: tuple = field(default_factory=lambda: _c("col1"))
    col2: tuple = field(default_factory=lambda: _c("col2"))
    col3: tuple = field(default_factory=lambda: _c("col3"))
    col4: tuple = field(default_factory=lambda: _c("col4"))
    weights: tuple = (1.0, 1.0, 1.0, 1.0)
    sprinkle: float = 0.07
    patch_size: float = 1.5
    split_axis: str = "Z"
    split_measure: str = "COUNT"
    split_shift: float = 0.0
    split_dir_deg: float = 0.0
    split_blend: float = 0.08
    split_wobble: float = 0.15
    jitter: float = 0.0
    alt_run: int = 1
    # --- 球・光り方 ---
    bulb_size: float = 0.012
    strength: float = 14.0
    str_jitter: float = 0.15
    wire_on: bool = True
    wire_radius: float = 0.003
    wire_color: tuple = (0.01, 0.04, 0.012)
    # --- 点灯 ---
    anim_mode: str = "STEADY"
    anim_depth: float = 0.7
    anim_period: float = 3.0
    twinkle_ratio: float = 0.5
    twinkle_sharp: float = 3.0
    wave_axis: str = "Z"
    wave_length: float = 2.0
    sweep_width: float = 0.15
    phase_spread: float = 1.0

    @classmethod
    def from_group(cls, g) -> "Settings":
        out = {}
        for f in fields(cls):
            v = getattr(g, f.name)
            out[f.name] = tuple(float(x) for x in v) if hasattr(v, "__len__") and not isinstance(v, str) else v
        return cls(**out)

    def palette(self):
        k = int(np.clip(self.color_count, 1, 4))
        return np.array([getattr(self, n) for n in COLOR_FIELDS[:k]], float).reshape(k, 3)

    def color_spec(self) -> colors.ColorSpec:
        return colors.ColorSpec(self.color_scheme, tuple(map(tuple, self.palette())), tuple(self.weights), self.sprinkle,
                                self.patch_size, self.split_axis, self.split_measure, self.split_shift, self.split_dir_deg, self.split_blend,
                                self.split_wobble, self.jitter, self.alt_run)


@dataclass
class Plan:
    L: layout.Lights
    col: np.ndarray            # (n,3) 状態 A の色
    col2: np.ndarray           # (n,3) 状態 B の色（SWEEP のとき。ほかは col と同じ）
    ph: np.ndarray             # 位相 0〜1
    rate: np.ndarray           # まばたきの周波数 [Hz]
    tw: np.ndarray             # まばたきする球は 1
    u: np.ndarray              # 波・掃引の座標 [m]
    jit: np.ndarray            # 明るさの個体差（1 付近）
    u_lo: float
    u_hi: float
    thinned: int               # 上限で間引いた球の数（目安）


def wave_coordinate(axis, L: layout.Lights, center_xy, rng):
    """波・掃引の座標 [m]。STRAND は電線に沿った距離にストリングごとの位相ずれを足す（電線が同時に動かない）。"""
    p = L.pos.astype(float)
    if axis == "Z":
        return p[:, 2]
    if axis == "RADIAL":
        return np.hypot(p[:, 0] - center_xy[0], p[:, 1] - center_xy[1])
    if axis == "ANGLE":
        a = np.arctan2(p[:, 1] - center_xy[1], p[:, 0] - center_xy[0]) % (2.0 * np.pi)
        r = np.hypot(p[:, 0] - center_xy[0], p[:, 1] - center_xy[1])
        return a * max(float(r.mean()), 1e-3)
    nstr = int(L.strand.max()) + 1 if L.n else 0
    return L.s.astype(float) + rng.uniform(0.0, 8.0, size=nstr)[L.strand]


def plan(sk, leaf_pos, s: Settings, rng, seed: int = 0) -> Plan | None:
    """計算だけ。球が 1 つもなければ None。"""
    L = layout.build(sk, leaf_pos, s, rng, bulb_r=s.bulb_size, wire_r=s.wire_radius if s.wire_on else 0.0)
    if L.n == 0:
        return None
    center = np.array([L.pos[:, 0].mean(), L.pos[:, 1].mean()])
    spec = s.color_spec()
    cseed = int(rng.integers(1, 1 << 30))
    col, _ = colors.assign(spec, L.pos, L.part, L.strand, L.k, L.group, center, cseed)
    if s.anim_mode == "SWEEP":
        col2, _ = colors.assign(spec, L.pos, L.part, L.strand, L.k, L.group, center, cseed, palette_shift=1)
    else:
        col2 = col
    n = L.n
    ph = rng.random(n).astype(np.float32)
    mean_rate = 1.0 / max(s.anim_period, 1e-3)
    rate = (mean_rate * (0.6 + 0.8 * rng.random(n))).astype(np.float32)
    tw = (rng.random(n) < s.twinkle_ratio).astype(np.float32)
    u = wave_coordinate(s.wave_axis, L, center, rng).astype(np.float32)
    jit = (1.0 + s.str_jitter * (rng.random(n) * 2.0 - 1.0)).astype(np.float32)
    return Plan(L, col, col2, ph, rate, tw, u, jit, float(u.min()), float(u.max()), 0)


def emission_at(p: Plan, s: Settings, t: float):
    """時刻 t [s] の各球の発光色 (n,3)。GN の結果と照らし合わせる基準。"""
    return anim.emission(s.anim_mode, t, p.col, p.col2, p.ph, p.rate, p.tw, p.u, p.jit, s.anim_depth, s.anim_period,
                         s.wave_length, s.twinkle_sharp, s.phase_spread, s.sweep_width, p.u_lo, p.u_hi, s.strength)
