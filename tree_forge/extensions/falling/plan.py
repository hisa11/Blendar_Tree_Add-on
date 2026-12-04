"""落ちる粒の計画（bpy 非依存）。どの葉・花が落ちるか、いつ離れるか、どこで見せるかを決める。

Settings は props.TF_FallProps と同じ名前・同じ既定値（tests/blender/test_falling.py で一致を確かめる）。
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from . import model


@dataclass
class Settings:
    enabled: bool = False
    mode: str = "STATIC"
    leaf_fallen: float = 0.0
    flower_fallen: float = 0.0
    leaf_show_falling: bool = True
    leaf_on_ground: bool = True
    leaf_remove: bool = True
    flower_show_falling: bool = True
    flower_on_ground: bool = True
    flower_remove: bool = True
    species_factor: bool = True
    airborne_ratio: float = 0.15
    start_frame: int = 1
    duration_frames: int = 120
    wind_speed: float = 1.2
    wind_dir_deg: float = 0.0
    gust: float = 0.5
    gust_period: float = 3.0
    flutter: float = 1.0
    tumble: float = 1.0
    fall_speed: float = 1.0
    particle_scale: float = 1.0
    petals_per_flower: int = 5
    ground_z: float = 0.0
    seed: int = 0
    max_instances: int = 300000

    @classmethod
    def from_group(cls, g) -> "Settings":
        return cls(**{f.name: getattr(g, f.name) for f in fields(cls)})


def plan(ns, s: Settings, scene_fps: float, pos, quat, scale, var, is_leaf, is_flower, rng):
    """計算だけ（bpy 非依存の入力）。落ちる粒（Flight）と、木から減らす点などの辞書を返す。テストしやすいよう分けてある。

    葉: 木の全体の葉の点（房）から一様なランダムで選ぶ。落ちた点は、そのまま木から消える（同じ点）。
    花: 木の全体の花びら（花の点の数 × petals_per_flower 枚）から、1 枚ずつ一様なランダムで選ぶ。少量でも、場所が偏らず、束にもならない。
        木から減らす花の点は、別に一様なランダムで選ぶ（同じ割合。花びらが出る場所と、花が消える場所は一致しない）。
    """
    wind = model.Wind(speed=s.wind_speed, dir_deg=s.wind_dir_deg, gust=s.gust, gust_period=s.gust_period)
    dynamic = s.mode == "DYNAMIC"
    start_s, dur_s = s.start_frame / scene_fps, s.duration_frames / scene_fps
    ps = s.particle_scale
    flights = []
    hide = np.zeros(len(pos), bool)
    t0_src = np.full(len(pos), np.nan)

    def eff(frac, cap_fn):
        return frac * (cap_fn(ns) if s.species_factor else 1.0)

    # --- 葉 ---
    idx = np.nonzero(is_leaf)[0]
    f = eff(s.leaf_fallen, model.leaf_cap)
    if len(idx) and f > 0.0:
        sel = idx[model.pick(len(idx), f, rng)]
        if len(sel):
            F = model.spawn(pos[sel], quat[sel], scale[sel] * ps, var[sel], model.KIND_LEAF, sel, rng,
                            flutter=s.flutter, tumble=s.tumble, speed=s.fall_speed)
            if dynamic:
                F.t0 = model.schedule_dynamic(F, wind, start_s, dur_s, rng)
                t0_src[sel] = F.t0
            if s.leaf_remove:
                hide[sel] = True
            flights.append(F)

    # --- 花（花びら 1 枚ずつ） ---
    idx = np.nonzero(is_flower)[0]
    f = eff(s.flower_fallen, model.flower_cap)
    if len(idx) and f > 0.0:
        per = max(int(s.petals_per_flower), 1)
        k = int(round(min(f, 1.0) * len(idx) * per))
        if k > 0:
            ids = rng.choice(len(idx) * per, size=k, replace=False)               # 全体の花びらから、1 枚ずつ無作為に
            src = idx[ids // per]
            F = model.spawn(pos[src], quat[src], scale[src] * ps, var[src], model.KIND_PETAL, src, rng,
                            flutter=s.flutter, tumble=s.tumble, speed=s.fall_speed, petals=1)
            if dynamic:
                F.t0 = model.schedule_dynamic(F, wind, start_s, dur_s, rng)
            flights.append(F)
        if s.flower_remove:
            gone = idx[model.pick(len(idx), min(f, 1.0), rng)]
            hide[gone] = True
            if dynamic:
                t0_src[gone] = model.schedule_dynamic(len(gone), wind, start_s, dur_s, rng)
    if not flights:
        return None
    F = flights[0]
    for G in flights[1:]:
        F = model.concat(F, G)
    if not dynamic:
        show_air = np.where(F.kind == model.KIND_LEAF, s.leaf_show_falling, s.flower_show_falling)
        F.t0 = model.schedule_static(F, s.ground_z, s.airborne_ratio, rng, show_air)
    # 表示
    F_air = np.where(F.kind == model.KIND_LEAF, s.leaf_show_falling, s.flower_show_falling)
    F_gnd = np.where(F.kind == model.KIND_LEAF, s.leaf_on_ground, s.flower_on_ground)
    # 粒の上限
    keep = np.arange(F.n)
    if F.n > s.max_instances:
        keep = np.sort(rng.permutation(F.n)[: s.max_instances])
    return dict(F=model.subset(F, keep), air=F_air[keep], gnd=F_gnd[keep], hide=hide, t0_src=t0_src, wind=wind,
                n_total=F.n, dynamic=dynamic)
