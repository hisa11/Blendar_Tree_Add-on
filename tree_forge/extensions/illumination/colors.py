"""イルミネーションの色の計算（bpy 非依存）。

球ごとの色は「パレット（最大 4 色）」と「色の付け方（scheme）」で決める:
    SOLID      全部 1 色目
    RANDOM     球ごとに重み（weights）に比例してランダム（まばら）
    PER_GROUP  枝・ストリングごとに 1 色（ほぼ同色で、ところどころ別色）
    PATCHES    空間のノイズで、色のかたまり（ムラ）を作る。色の割合は重みどおり
    SPLIT      ある軸（高さ・X・Y・中心からの距離・方位）の境で色が変わる。境のぼかし・ゆらぎつき
    GRADIENT   軸に沿って、パレットの色を滑らかにつなぐ
    ALTERNATE  ストリングに沿って、色を順に繰り返す（赤白赤白…）
    BY_PART    幹・枝・樹冠・つららで色を変える
さらに sprinkle（0〜1）の割合だけ、別の色にすり替える（まぶし）。
すべて同じ乱数の種から決まる。palette_shift で色を 1 つずらすと、同じ配置のまま色だけ入れ替わる（掃引の「次の状態」）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SCHEMES = ("SOLID", "RANDOM", "PER_GROUP", "PATCHES", "SPLIT", "GRADIENT", "ALTERNATE", "BY_PART")
AXES = ("Z", "X", "Y", "RADIAL", "ANGLE")
PART_TRUNK, PART_BRANCH, PART_CROWN, PART_ICICLE = 0, 1, 2, 3


# ---------------------------------------------------------------- 色の変換
def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def hex_to_linear(h: str):
    h = h.lstrip("#")
    return tuple(float(x) for x in srgb_to_linear([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]))


def kelvin_to_linear(k: float):
    """色温度 [K] → 線形 sRGB（最大成分 1）。Tanner Helland の近似式。1000〜12000 K で使う。"""
    t = float(np.clip(k, 1000.0, 12000.0)) / 100.0
    if t <= 66.0:
        r = 255.0
        g = 99.4708025861 * np.log(t) - 161.1195681661
        b = 0.0 if t <= 19.0 else 138.5177312231 * np.log(t - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * (t - 60.0) ** -0.1332047592
        g = 288.1221695283 * (t - 60.0) ** -0.0755148492
        b = 255.0
    rgb = np.clip([r, g, b], 0.0, 255.0) / 255.0
    return tuple(float(x) for x in srgb_to_linear(rgb))


# ---------------------------------------------------------------- プリセット
# colors は線形 RGB。settings は Settings に上書きする値（色以外もここで決める）。
def _presets():
    gold, warm, white = kelvin_to_linear(2300), kelvin_to_linear(2900), kelvin_to_linear(5200)
    return {
        "CHAMPAGNE": dict(label="シャンパンゴールド", colors=[gold, warm, white, white], weights=[1.0, 1.0, 1.0, 1.0],
                          settings=dict(color_scheme="SOLID", color_count=3, sprinkle=0.07)),
        "WARM": dict(label="電球色", colors=[kelvin_to_linear(2700)] * 4, weights=[1.0] * 4,
                     settings=dict(color_scheme="SOLID", color_count=1, sprinkle=0.0)),
        "COOL": dict(label="白＋青白", colors=[kelvin_to_linear(6000), kelvin_to_linear(9500), hex_to_linear("#7fa8ff"), white],
                     weights=[1.0, 1.0, 0.5, 1.0], settings=dict(color_scheme="RANDOM", color_count=3, sprinkle=0.0)),
        "BLUE_GOLD": dict(label="ブルー＆ゴールド（高さで境）", colors=[gold, hex_to_linear("#2f63ff"), warm, white],
                          weights=[1.0, 1.0, 1.0, 1.0],
                          settings=dict(color_scheme="SPLIT", color_count=2, split_axis="Z", split_blend=0.08,
                                        split_wobble=0.25, sprinkle=0.03)),
        "XMAS": dict(label="クリスマス（赤・緑・金・白）",
                     colors=[hex_to_linear("#ff1f1f"), hex_to_linear("#16d63c"), gold, white], weights=[1.0] * 4,
                     settings=dict(color_scheme="PER_GROUP", color_count=4, sprinkle=0.12)),
        "MULTI": dict(label="マルチカラー",
                      colors=[hex_to_linear("#ff2a1a"), hex_to_linear("#ffb000"), hex_to_linear("#1ed84a"), hex_to_linear("#2a62ff")],
                      weights=[1.0] * 4, settings=dict(color_scheme="RANDOM", color_count=4, sprinkle=0.0)),
        "SAKURA": dict(label="桜（ピンクのムラ）",
                       colors=[hex_to_linear("#ff7fb0"), hex_to_linear("#ffd2e4"), kelvin_to_linear(3000), hex_to_linear("#d6a2ff")],
                       weights=[1.0, 1.0, 0.5, 0.3],
                       settings=dict(color_scheme="PATCHES", color_count=4, patch_size=1.0, sprinkle=0.0)),
        "AURORA": dict(label="オーロラ（グラデーション）",
                       colors=[hex_to_linear("#18e0a8"), hex_to_linear("#2f7bff"), hex_to_linear("#9a5cff"), hex_to_linear("#ff5cc8")],
                       weights=[1.0] * 4,
                       settings=dict(color_scheme="GRADIENT", color_count=4, split_axis="Z", split_measure="LENGTH", split_wobble=0.1, jitter=0.15, sprinkle=0.0)),
    }


PRESETS = _presets()


# ---------------------------------------------------------------- 乱数の格子ノイズ
def value_noise(pos, size: float, seed: int):
    """3 次元の格子ノイズ（0〜1）。size [m] ごとに 1 つの格子点。pos は (n,3)。"""
    q = np.asarray(pos, np.float64) / max(float(size), 1e-6)
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3.0 - 2.0 * f)
    out = np.zeros(len(q))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = ((i[:, 0] + dx) * 73856093) ^ ((i[:, 1] + dy) * 19349663) ^ ((i[:, 2] + dz) * 83492791) ^ (int(seed) * 2654435761)
                h = (h ^ (h >> 13)) * 1274126177
                h = (h ^ (h >> 16)) & 0xFFFF
                v = h / 65535.0
                wx = f[:, 0] if dx else 1.0 - f[:, 0]
                wy = f[:, 1] if dy else 1.0 - f[:, 1]
                wz = f[:, 2] if dz else 1.0 - f[:, 2]
                out += v * wx * wy * wz
    return out


def smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------- 軸の座標
def coordinate(axis: str, pos, center_xy, dir_deg: float, measure: str = "LENGTH"):
    """球の位置 → 0〜1 の座標。ANGLE は dir_deg の向きから反時計回りに 0〜1。
    measure が COUNT なら、球の数に対する順位（0 = いちばん低い球、1 = いちばん高い球）にする。境の位置が『球の何割より下』になり、色の割合が重みどおりになる。"""
    p = np.asarray(pos, float)
    if axis == "ANGLE":
        a = np.arctan2(p[:, 1] - center_xy[1], p[:, 0] - center_xy[0]) - np.radians(dir_deg)
        return (a / (2.0 * np.pi)) % 1.0
    if axis == "RADIAL":
        c = np.hypot(p[:, 0] - center_xy[0], p[:, 1] - center_xy[1])
    else:
        c = p[:, {"X": 0, "Y": 1, "Z": 2}[axis]]
    if measure == "COUNT":
        return np.argsort(np.argsort(c, kind="stable"), kind="stable") / max(len(c) - 1, 1)
    lo, hi = float(c.min()), float(c.max())
    return (c - lo) / (hi - lo) if hi - lo > 1e-9 else np.zeros(len(c))


# ---------------------------------------------------------------- 色の割り当て
@dataclass
class ColorSpec:
    scheme: str = "SOLID"
    palette: tuple = ()            # (k,3) 線形 RGB。先頭 color_count 色だけ使う
    weights: tuple = (1.0, 1.0, 1.0, 1.0)
    sprinkle: float = 0.0
    patch_size: float = 1.5
    split_axis: str = "Z"
    split_measure: str = "COUNT"
    split_shift: float = 0.0
    split_dir_deg: float = 0.0
    split_blend: float = 0.08
    split_wobble: float = 0.15
    jitter: float = 0.0
    alt_run: int = 1


def _weighted(w, n, rng):
    w = np.maximum(np.asarray(w, float), 0.0)
    if w.sum() <= 0:
        w = np.ones(len(w))
    return rng.choice(len(w), size=n, p=w / w.sum())


def assign(spec: ColorSpec, pos, part, strand, k_in, group, center_xy, seed: int, palette_shift: int = 0):
    """球ごとの色 (n,3) と、パレット番号 (n,)（GRADIENT は -1）を返す。"""
    pos = np.asarray(pos, float)
    n = len(pos)
    k = max(len(spec.palette), 1)
    pal = np.roll(np.asarray(spec.palette, float).reshape(-1, 3), -int(palette_shift) % k, axis=0)
    w = np.asarray(spec.weights[:k], float)                     # 重みはそのまま（同じ配置で、色だけ 1 つずれる）
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    if n == 0:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.int32)
    idx = np.zeros(n, np.int64)
    cols = None
    sch = spec.scheme

    if sch == "RANDOM":
        idx = _weighted(w, n, rng)
    elif sch == "PER_GROUP":
        uniq, inv = np.unique(group, return_inverse=True)
        idx = _weighted(w, len(uniq), rng)[inv]
    elif sch == "PATCHES":
        v = value_noise(pos, spec.patch_size, int(rng.integers(1, 1 << 30)))
        v = v + 0.5 * value_noise(pos, spec.patch_size * 0.45, int(rng.integers(1, 1 << 30)))          # 細かい凹凸
        rank = np.argsort(np.argsort(v)) / max(n - 1, 1)                                               # 割合が重みどおりになる
        edges = np.cumsum(np.maximum(w, 0.0))
        edges = edges[:-1] / max(edges[-1], 1e-9)
        idx = np.searchsorted(edges, rank, side="right")
    elif sch in ("SPLIT", "GRADIENT"):
        u = coordinate(spec.split_axis, pos, center_xy, spec.split_dir_deg, spec.split_measure)
        if spec.split_wobble > 0.0:
            nz = value_noise(pos, spec.patch_size, int(rng.integers(1, 1 << 30)))
            u = u + spec.split_wobble * (nz - 0.5)
        if spec.jitter > 0.0:
            u = u + spec.jitter * 0.25 * (rng.random(n) * 2.0 - 1.0)
        r = rng.random(n)
        if sch == "SPLIT":
            cw = np.cumsum(np.maximum(w, 0.0))
            edges = cw[:-1] / max(cw[-1], 1e-9) + spec.split_shift
            if spec.split_blend <= 0.0 or len(edges) == 0:
                idx = np.searchsorted(edges, u, side="right")
            else:
                p = smoothstep(-spec.split_blend, spec.split_blend, u[:, None] - edges[None, :])
                idx = (r[:, None] < p).sum(axis=1)
        else:
            if k == 1:
                cols = np.repeat(pal[:1], n, axis=0)
            else:
                stops = np.linspace(0.0, 1.0, k)
                uu = np.clip(u + spec.split_shift, 0.0, 1.0)
                cols = np.stack([np.interp(uu, stops, pal[:, c]) for c in range(3)], axis=1)
            idx = np.full(n, -1)
    elif sch == "ALTERNATE":
        off = (np.asarray(strand, np.int64) % k)
        idx = ((np.asarray(k_in, np.int64) // max(int(spec.alt_run), 1)) + off) % k
    elif sch == "BY_PART":
        idx = np.asarray(part, np.int64) % k
    # SOLID: idx = 0
    idx = np.where(idx >= 0, np.minimum(idx, k - 1), idx)

    if cols is None:
        cols = pal[np.maximum(idx, 0)]
    if spec.sprinkle > 0.0 and k > 1:
        m = rng.random(n) < spec.sprinkle
        new = (np.maximum(idx, 0) + rng.integers(1, k, size=n)) % k
        cols = np.where(m[:, None], pal[new], cols)
        idx = np.where(m, new, idx)
    idx = np.where(idx >= 0, (idx + int(palette_shift)) % k, idx)      # 元のパレットの番号で返す
    return cols.astype(np.float32), idx.astype(np.int32)
