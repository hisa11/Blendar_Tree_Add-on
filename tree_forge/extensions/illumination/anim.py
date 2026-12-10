"""点灯のしかた（bpy 非依存）。gn.py の Geometry Nodes と同じ式（変えるときは両方）。

球ごとの定数: ph（位相 0〜1）, rate（周波数 [Hz]）, tw（まばたきする球なら 1）, u（波・掃引の座標 [m]）, strength（個体差）。
    STEADY   つけっぱなし
    TWINKLE  tw=1 の球が、それぞれ別の周期でまたたく:   A = 1 - depth * tw * (0.5 + 0.5 cos 2π(rate t + ph)) ^ sharp
    BREATHE  全体がゆっくり明るくなったり暗くなったり:     A = 1 - depth * (0.5 - 0.5 cos 2π(t / period + ph * spread))
    WAVE     明るい帯が u の方向に進む（追いかけ）:        A = 1 - depth * (1 - (0.5 + 0.5 cos 2π(u / λ - t / period)) ^ sharp)
    SWEEP    色の境が u の方向に往復し、通った所が次の色に変わる（A は 1）
最終的な発光色 = 色 × A × 個体差 × strength。
"""
from __future__ import annotations

import numpy as np

MODES = ("STEADY", "TWINKLE", "BREATHE", "WAVE", "SWEEP")
TWO_PI = 2.0 * np.pi


def intensity(mode: str, t, ph, rate, tw, u, depth, period, wave_len, sharp, spread=1.0):
    """時刻 t [s] の明るさの倍率 A（球ごと）。"""
    n = len(ph)
    if mode == "TWINKLE":
        x = np.maximum(0.5 + 0.5 * np.cos(TWO_PI * (rate * t + ph)), 0.0)
        return 1.0 - depth * tw * x ** sharp
    if mode == "BREATHE":
        return 1.0 - depth * (0.5 - 0.5 * np.cos(TWO_PI * (t / period + ph * spread))) + np.zeros(n)
    if mode == "WAVE":
        x = np.maximum(0.5 + 0.5 * np.cos(TWO_PI * (u / wave_len - t / period)), 0.0)
        return 1.0 - depth * (1.0 - x ** sharp)
    return np.ones(n)


def sweep_mix(t, u, u_lo, u_hi, period, width):
    """SWEEP: 次の色（B）の割合 0〜1。width は範囲に対する割合。時間 period [s] で A→B→A と往復する。"""
    w = width * max(u_hi - u_lo, 1e-6)
    phi = (t / period) % 1.0
    psi = 1.0 - abs(2.0 * phi - 1.0)
    front = u_lo - w + (u_hi - u_lo + 2.0 * w) * psi
    x = np.clip((u - (front - w)) / (2.0 * w), 0.0, 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)


def emission(mode, t, col, col2, ph, rate, tw, u, strength_jit, depth, period, wave_len, sharp, spread,
             sweep_width, u_lo, u_hi, strength):
    """時刻 t の発光色 (n,3)（線形 RGB、strength 込み）。"""
    A = intensity(mode, t, ph, rate, tw, u, depth, period, wave_len, sharp, spread)
    c = np.asarray(col, float)
    if mode == "SWEEP":
        m = sweep_mix(t, u, u_lo, u_hi, period, sweep_width)[:, None]
        c = c + (np.asarray(col2, float) - c) * m
    return c * (A * strength_jit * strength)[:, None]
