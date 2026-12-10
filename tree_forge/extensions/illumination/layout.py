"""球（電球）の配置（bpy 非依存）。骨格と葉の点から、ストリング（1 本の電線）ごとの球の位置を作る。

実際の施工にならって 5 つの層を重ねる（それぞれオン・オフできる）:
    幹    根元から立つ幹に、巻き付ける（WRAP: らせん）か、沿わせる（LINE）。既定はオフ（巻き付けると、光るテープに見える）
    枝    枝（幹から分かれる大枝も含む）に沿わせる（LINE, 既定）か、巻き付ける（WRAP）。枝先には必ず球を付ける
          （日本の施工では、巻き付けは成長で断線するので避け、樹形をラインとして見せるのが定石）
    樹冠  葉の点から、外側寄りに間引いて選ぶ（ネットライト風）。一定の間隔より近い球は置かない
    つらら  枝から垂らす電線（アイシクルライト）
各ストリングは、隣り合う球を辺でつなぐ（電線になる）。樹冠の球は 1 つずつが別のストリング（電線なし）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .colors import PART_BRANCH, PART_CROWN, PART_ICICLE, PART_TRUNK

DENSE_STEP = 0.02          # 軸を細かく刻む間隔 [m]
Z_AXIS = np.array([0.0, 0.0, 1.0])
X_AXIS = np.array([1.0, 0.0, 0.0])
MIN_AXIS_LEN = 0.25        # これより短い軸には付けない [m]
GROUND_CLEAR = 0.12        # 地面から、電線を始める高さ [m]


@dataclass
class Lights:
    pos: np.ndarray            # (n,3) float32
    part: np.ndarray           # (n,) int8   0 幹 1 枝 2 樹冠 3 つらら
    strand: np.ndarray         # (n,) int32  ストリングの番号（球が 1 つだけでも別番号）
    k: np.ndarray              # (n,) int32  ストリングの中の何番目か
    s: np.ndarray              # (n,) float32 ストリングの始点から、電線に沿った距離 [m]
    group: np.ndarray          # (n,) int32  色をまとめる単位（枝の番号など）
    edges: np.ndarray          # (m,2) int32 電線

    @property
    def n(self) -> int:
        return len(self.pos)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _rows(x, xp, fp):
    return np.stack([np.interp(x, xp, fp[:, c]) for c in range(fp.shape[1])], axis=1)


def along_axis(P, rad, s0, s1, pitch, wrap_pitch, off, rng, tip=True):
    """軸（折れ線 P、各点の半径 rad）の s0〜s1 [m] に沿って球を置く。
    wrap_pitch が None なら、軸の上側に沿わせる。数値なら、その長さで 1 周するらせんで巻き付ける。
    球の間隔 pitch は、電線に沿った長さ。戻り値: (位置 (m,3), 電線に沿った距離 (m,))。短すぎれば None。"""
    P = np.asarray(P, float)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    L = cum[-1]
    s1 = min(s1, L)
    if L < MIN_AXIS_LEN or s1 - s0 < max(0.5 * pitch, 0.05):
        return None
    rad = np.asarray(rad, float) if rad is not None and len(rad) == len(P) else np.full(len(P), 0.02)
    a = np.append(np.arange(s0, s1, DENSE_STEP), s1)
    c = _rows(a, cum, P)
    r = np.interp(a, cum, rad) + off
    T = _unit(np.gradient(c, axis=0)) if len(a) > 1 else np.tile(Z_AXIS, (len(a), 1))
    ref = Z_AXIS if abs(float(_unit(T.mean(axis=0, keepdims=True))[0] @ Z_AXIS)) < 0.8 else X_AXIS
    N = _unit(np.cross(T, ref))
    B = np.cross(T, N)
    f = np.sqrt(1.0 + (2.0 * np.pi * r / wrap_pitch) ** 2) if wrap_pitch else np.ones(len(a))
    cw = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(a))])
    if tip:                                                        # 枝先に必ず球を付けるので、間隔を等分する（pitch の 0.5〜1.5 倍の範囲）
        tw = np.linspace(0.0, cw[-1], max(int(round(cw[-1] / pitch)), 1) + 1)
    else:
        tw = np.arange(0.0, cw[-1], pitch)
    if len(tw) < 2:
        return None
    ak = np.interp(tw, cw, a)
    ck, rk = _rows(ak, a, c), np.interp(ak, a, r)
    Nk, Bk, Tk = _unit(_rows(ak, a, N)), _unit(_rows(ak, a, B)), _unit(_rows(ak, a, T))
    if wrap_pitch:
        th = 2.0 * np.pi * (ak - s0) / wrap_pitch + rng.uniform(0.0, 2.0 * np.pi)
        d = np.cos(th)[:, None] * Nk + np.sin(th)[:, None] * Bk
    else:
        up = Z_AXIS - (Tk @ Z_AXIS)[:, None] * Tk                              # 軸に直角な「上」
        phi = rng.uniform(0.0, 2.0 * np.pi)
        side = np.cos(phi) * Nk + np.sin(phi) * Bk
        good = np.linalg.norm(up, axis=1) > 0.3
        d = np.where(good[:, None], _unit(up), side)
    return (ck + rk[:, None] * d).astype(np.float32), tw.astype(np.float32)


class _Acc:
    """ストリングを集める。"""

    def __init__(self):
        self.pos, self.part, self.group, self.s, self.strand = [], [], [], [], []
        self.ns = 0

    def add(self, pos, s, part, group):
        n = len(pos)
        self.pos.append(np.asarray(pos, np.float32))
        self.s.append(np.asarray(s, np.float32))
        self.part.append(np.full(n, part, np.int8))
        self.group.append(np.full(n, group, np.int32))
        self.strand.append(np.full(n, self.ns, np.int32))
        self.ns += 1

    def add_singles(self, pos, part, group):
        """1 つずつが別のストリング（電線なし）。group は配列。"""
        n = len(pos)
        if n == 0:
            return
        self.pos.append(np.asarray(pos, np.float32))
        self.s.append(np.zeros(n, np.float32))
        self.part.append(np.full(n, part, np.int8))
        self.group.append(np.asarray(group, np.int32))
        self.strand.append(np.arange(self.ns, self.ns + n, dtype=np.int32))
        self.ns += n

    def total(self):
        return int(sum(len(p) for p in self.pos))


def _axes(sk):
    return [ax for ax in sk.axes if not ax.removed and not ax.dead and ax.n >= 2]


def crown_points(cand, spacing, shell, offset, rng):
    """樹冠の球: 候補の点（葉の位置）から、外側寄りに選び、spacing より近いものを間引き、外向きに offset だけ出す。"""
    cand = np.asarray(cand, float)
    if len(cand) == 0:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.int32)
    center = np.array([cand[:, 0].mean(), cand[:, 1].mean(), np.median(cand[:, 2])])
    d = cand - center
    dist = np.linalg.norm(d, axis=1)
    rn = dist / max(dist.max(), 1e-9)
    w = rn ** (1.0 + 6.0 * float(shell))
    sel = np.nonzero(rng.random(len(cand)) < w)[0]
    rng.shuffle(sel)
    cell = max(float(spacing), 0.05)
    q = np.floor(cand[sel] / cell).astype(np.int64)
    q -= q.min(axis=0)
    key = (q[:, 0] * (int(q[:, 1].max()) + 1) + q[:, 1]) * (int(q[:, 2].max()) + 1) + q[:, 2]
    _, first = np.unique(key, return_index=True)
    sel = sel[np.sort(first)]
    pts = cand[sel] + _unit(d[sel]) * float(offset)
    g = np.floor(pts / 1.5).astype(np.int64)
    g -= g.min(axis=0)
    gk = (g[:, 0] * (int(g[:, 1].max()) + 1) + g[:, 1]) * (int(g[:, 2].max()) + 1) + g[:, 2]
    _, inv = np.unique(gk, return_inverse=True)
    return pts.astype(np.float32), (100000 + inv).astype(np.int32)


def build(sk, leaf_pos, s, rng, bulb_r: float, wire_r: float) -> Lights:
    """s は plan.Settings（trunk_*, branch_*, crown_*, icicle_*, bulb_pitch, max_bulbs）。"""
    acc = _Acc()
    off = bulb_r + wire_r + 0.004                                  # 電線の中心を、幹・枝の表面から離す距離
    axes = _axes(sk)
    pitch = max(float(s.bulb_pitch), 0.03)

    # --- 幹 ---
    if s.trunk_on:
        for ax in axes:
            if ax.level != 0 or ax.parent >= 0:                    # 幹 = 根元から立つ軸。幹から分かれる大枝は、枝の層で扱う
                continue
            L = float(ax.arc()[-1])
            s0 = min(GROUND_CLEAR + 0.03, 0.1 * L)
            res = along_axis(ax.pos, ax.radius, s0, s.trunk_extent * L, pitch,
                             s.wrap_pitch if s.trunk_style == "WRAP" else None, off, rng, tip=False)
            if res is not None:
                acc.add(res[0], res[1], PART_TRUNK, ax.id)

    # --- 枝 ---
    if s.branch_on:
        cand = [ax for ax in axes if (ax.level == 0 and ax.parent >= 0) or 1 <= ax.level <= int(s.branch_levels)]
        keep = rng.random(len(cand)) < s.branch_density
        for ax, kp in zip(cand, keep):
            if not kp:
                continue
            L = float(ax.arc()[-1])
            wp = 2.0 * s.wrap_pitch if s.branch_style == "WRAP" else None
            res = along_axis(ax.pos, ax.radius, s.branch_start * L, L, pitch, wp, off, rng, tip=True)
            if res is not None:
                acc.add(res[0], res[1], PART_BRANCH, ax.id)

    # --- 樹冠 ---
    leaf_pos = np.asarray(leaf_pos, float).reshape(-1, 3)
    if s.crown_on or s.icicle_on:
        if len(leaf_pos) >= 50:
            pool = leaf_pos
        else:                                                      # 葉がない（冬など）: 細い枝の節を候補にする
            pool = np.concatenate([ax.pos[1:] for ax in axes if ax.level >= 2] or [np.zeros((0, 3))])
    if s.crown_on and len(pool):
        pts, g = crown_points(pool, s.crown_spacing, s.crown_shell, s.crown_offset, rng)
        acc.add_singles(pts, PART_CROWN, g)

    # --- つらら ---
    if s.icicle_on:
        nodes = [ax.pos[1:] for ax in axes if ax.level >= 1]
        owner = np.concatenate([np.full(len(ax.pos) - 1, ax.id) for ax in axes if ax.level >= 1] or [np.zeros(0, int)])
        if nodes:
            nodes = np.concatenate(nodes)
            ctr = np.array([nodes[:, 0].mean(), nodes[:, 1].mean()])
            rr = np.hypot(nodes[:, 0] - ctr[0], nodes[:, 1] - ctr[1])
            zn = (nodes[:, 2] - nodes[:, 2].min()) / max(float(np.ptp(nodes[:, 2])), 1e-9)
            w = (rr / max(rr.max(), 1e-9)) ** 2 * (1.2 - 0.6 * zn) + 1e-6
            cnt = int(min(s.icicle_count, len(nodes)))
            pick = rng.choice(len(nodes), size=cnt, replace=False, p=w / w.sum())
            for i in pick:
                x, y, z = nodes[i]
                length = float(s.icicle_length) * rng.uniform(0.35, 1.0)
                length = min(length, max(z - 0.1 - bulb_r, 0.0))
                m = int(length // pitch) + 1
                if m < 2:
                    continue
                zz = (z - bulb_r - 0.03) - pitch * np.arange(m)
                acc.add(np.stack([np.full(m, x), np.full(m, y), zz], axis=1), pitch * np.arange(m), PART_ICICLE, int(owner[i]))

    if acc.total() == 0:
        return Lights(np.zeros((0, 3), np.float32), np.zeros(0, np.int8), np.zeros(0, np.int32), np.zeros(0, np.int32),
                      np.zeros(0, np.float32), np.zeros(0, np.int32), np.zeros((0, 2), np.int32))
    pos = np.concatenate(acc.pos)
    part, group = np.concatenate(acc.part), np.concatenate(acc.group)
    sv, strand = np.concatenate(acc.s), np.concatenate(acc.strand)

    # --- 上限: ストリングごと、無作為に残す ---
    if len(pos) > s.max_bulbs:
        sizes = np.bincount(strand, minlength=acc.ns)
        order = rng.permutation(acc.ns)
        ok = order[np.cumsum(sizes[order]) <= s.max_bulbs]
        keep_s = np.zeros(acc.ns, bool)
        keep_s[ok] = True
        m = keep_s[strand]
        pos, part, group, sv, strand = pos[m], part[m], group[m], sv[m], strand[m]
        _, strand = np.unique(strand, return_inverse=True)
        strand = strand.astype(np.int32)
    first = np.concatenate([[0], np.nonzero(np.diff(strand))[0] + 1])
    start = np.repeat(first, np.diff(np.append(first, len(strand))))
    k = (np.arange(len(strand)) - start).astype(np.int32)
    i = np.nonzero(strand[1:] == strand[:-1])[0]
    edges = np.stack([i, i + 1], axis=1).astype(np.int32)
    return Lights(pos.astype(np.float32), part, strand.astype(np.int32), k, sv, group, edges)
