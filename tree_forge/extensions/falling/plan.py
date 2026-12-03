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
    """計算だけ（bpy 非依存の入力）。落ちる粒（Flight）と、木から減らす点などの辞書を返す。テストしやすいよう分けてある。"""
    wind = model.Wind(speed=s.wind_speed, dir_deg=s.wind_dir_deg, gust=s.gust, gust_period=s.gust_period)
    dynamic = s.mode == "DYNAMIC"
    parts = []
    picked = np.zeros(len(pos), bool)
    for kind, flag, frac, cap_fn, remove in (
            (model.KIND_LEAF, is_leaf, s.leaf_fallen, model.leaf_cap, s.leaf_remove),
            (model.KIND_PETAL, is_flower, s.flower_fallen, model.flower_cap, s.flower_remove)):
        idx = np.nonzero(flag)[0]
        if len(idx) == 0 or frac <= 0.0:
            continue
        eff = frac * (cap_fn(ns) if s.species_factor else 1.0)
        mask = model.pick(len(idx), eff, rng, model.exposure_of(pos[idx]))
        sel = idx[mask]
        if len(sel) == 0:
            continue
        picked[sel] = True
        F = model.spawn(pos[sel], quat[sel], scale[sel] * s.particle_scale, var[sel], kind, sel, rng, flutter=s.flutter, tumble=s.tumble,
                        speed=s.fall_speed, petals=s.petals_per_flower)
        parts.append((F, remove))
    if not parts:
        return None
    F = parts[0][0]
    for G, _ in parts[1:]:
        F = model.concat(F, G)
    # 離れる時刻
    t0_src = np.full(len(pos), np.nan)
    if dynamic:
        idx = np.nonzero(picked)[0]
        t0_src[idx] = model.schedule_dynamic(len(idx), wind, s.start_frame / scene_fps, s.duration_frames / scene_fps, rng)
        F.t0 = t0_src[F.src]                                                   # 花びらは、花が離れる時刻にいっしょに離れる
    else:
        show_air = np.where(F.kind == model.KIND_LEAF, s.leaf_show_falling, s.flower_show_falling)
        F.t0 = model.schedule_static(F, s.ground_z, s.airborne_ratio, rng, show_air)
    # 表示
    F_air = np.where(F.kind == model.KIND_LEAF, s.leaf_show_falling, s.flower_show_falling)
    F_gnd = np.where(F.kind == model.KIND_LEAF, s.leaf_on_ground, s.flower_on_ground)
    # 木から減らす点
    hide = np.zeros(len(pos), bool)
    hide[picked & is_leaf] = bool(s.leaf_remove)
    hide[picked & is_flower] = bool(s.flower_remove)
    # 粒の上限
    keep = np.arange(F.n)
    if F.n > s.max_instances:
        keep = np.sort(rng.permutation(F.n)[: s.max_instances])
    return dict(F=model.subset(F, keep), air=F_air[keep], gnd=F_gnd[keep], hide=hide, t0_src=t0_src, wind=wind,
                n_total=F.n, dynamic=dynamic)
