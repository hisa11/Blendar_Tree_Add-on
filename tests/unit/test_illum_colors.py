"""イルミネーションの色の割り当て（bpy なし）。"""
import numpy as np
import pytest

from tree_forge.extensions.illumination import colors
from tree_forge.extensions.illumination.colors import ColorSpec, assign

PAL = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 0.0))


def cloud(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.random((n, 3)) * [10.0, 10.0, 12.0] - [5.0, 5.0, 0.0]
    part = rng.integers(0, 4, n)
    strand = np.arange(n) // 20
    k_in = np.arange(n) % 20
    group = strand // 3
    return pos, part, strand, k_in, group


def run(scheme, k=4, weights=(1, 1, 1, 1), shift=0, **kw):
    pos, part, strand, k_in, group = cloud()
    spec = ColorSpec(scheme=scheme, palette=PAL[:k], weights=weights, **kw)
    cols, idx = assign(spec, pos, part, strand, k_in, group, (0.0, 0.0), seed=7, palette_shift=shift)
    return pos, part, strand, k_in, group, cols, idx


def test_kelvin_is_warmer_for_lower_temperatures_and_white_near_6500k():
    r1, g1, b1 = colors.kelvin_to_linear(2300)
    r2, g2, b2 = colors.kelvin_to_linear(5000)
    assert r1 == pytest.approx(1.0) and b1 < 0.1 < g1 < r1                         # 橙〜金
    assert (b2 / r2) > (b1 / r1)
    r, g, b = colors.kelvin_to_linear(6500)
    assert max(r, g, b) == pytest.approx(1.0, abs=1e-6) and min(r, g, b) > 0.8


def test_solid_uses_only_the_first_color():
    *_, cols, idx = run("SOLID")
    assert (idx == 0).all() and np.allclose(cols, PAL[0])


def test_random_follows_the_weights():
    idx = run("RANDOM", weights=(3, 1, 0, 0))[-1]
    assert abs((idx == 0).mean() - 0.75) < 0.02 and (idx == 1).mean() > 0.2 and not (idx >= 2).any()


def test_per_group_gives_one_color_per_group():
    pos, part, strand, k_in, group, cols, idx = run("PER_GROUP")
    for g in np.unique(group)[:50]:
        assert len(np.unique(idx[group == g])) == 1
    assert len(np.unique(idx)) == 4


def test_sprinkle_replaces_the_given_share_with_another_color():
    base = run("SOLID")[-1]
    spr = run("SOLID", sprinkle=0.1)[-1]
    changed = base != spr
    assert abs(changed.mean() - 0.1) < 0.015
    assert (spr[changed] != 0).all()


def test_patches_keep_the_weights_and_form_clusters():
    pos, *_, idx = run("PATCHES", k=3, weights=(2, 1, 1), patch_size=2.0)
    assert abs((idx == 0).mean() - 0.5) < 0.01 and abs((idx == 1).mean() - 0.25) < 0.01
    # 近い 2 点（0.7 m 以内）が同じ色になる割合が、無作為（= 0.5² + 0.25² + 0.25² = 0.375）より大きい
    sub = np.random.default_rng(1).choice(len(pos), 2500, replace=False)
    d = np.linalg.norm(pos[sub][:, None] - pos[sub][None], axis=2)
    i, j = np.nonzero(np.triu(d < 0.7, 1))
    same = (idx[sub][i] == idx[sub][j]).mean()
    assert len(i) > 300 and same > 0.6, (len(i), same)


def test_split_by_count_gives_each_band_the_weighted_share_and_a_clean_boundary():
    pos, *_, idx = run("SPLIT", k=2, split_axis="Z", split_blend=0.0, split_wobble=0.0)
    assert abs((idx == 0).mean() - 0.5) < 0.001
    z = pos[:, 2]
    assert z[idx == 0].max() <= z[idx == 1].min() + 1e-9                           # 下が 1 色目、上が 2 色目で、くっきり
    pos, *_, idx = run("SPLIT", k=3, weights=(1, 2, 1, 0), split_axis="Z", split_blend=0.0, split_wobble=0.0)
    assert [round((idx == i).mean(), 2) for i in range(3)] == [0.25, 0.5, 0.25]
    pos, *_, idx = run("SPLIT", k=2, split_axis="Z", split_blend=0.0, split_wobble=0.0, split_shift=0.2)
    assert abs((idx == 0).mean() - 0.7) < 0.001                                    # 境を上へずらすと、1 色目が増える


def test_split_by_length_uses_the_geometric_extent():
    pos, *_, idx = run("SPLIT", k=2, split_axis="Z", split_measure="LENGTH", split_blend=0.0, split_wobble=0.0)
    z = pos[:, 2]
    assert (idx[z < 0.45 * 12.0] == 0).all() and (idx[z > 0.55 * 12.0] == 1).all()


def test_split_blend_mixes_colors_only_near_the_boundary():
    pos, *_, idx = run("SPLIT", k=2, split_axis="Z", split_blend=0.1, split_wobble=0.0)
    u = np.argsort(np.argsort(pos[:, 2])) / (len(pos) - 1)
    assert (idx[u < 0.35] == 0).all() and (idx[u > 0.65] == 1).all()
    near = np.abs(u - 0.5) < 0.05
    assert 0.2 < (idx[near] == 0).mean() < 0.8                                      # 境のそばは、混ざる


def test_split_wobble_bends_the_boundary():
    pos, *_, idx = run("SPLIT", k=2, split_axis="Z", split_blend=0.0, split_wobble=0.8, patch_size=2.0)
    z = pos[:, 2]
    assert z[idx == 0].max() > z[idx == 1].min() + 0.5                              # 平らな境ではない


def test_split_by_angle_is_a_half_and_half_by_direction():
    pos, *_, idx = run("SPLIT", k=2, split_axis="ANGLE", split_dir_deg=0.0, split_blend=0.0, split_wobble=0.0)
    ang = np.arctan2(pos[:, 1], pos[:, 0]) % (2 * np.pi)
    assert (idx[ang < np.pi - 0.05] == 0).all() and (idx[ang > np.pi + 0.05] == 1).all()


def test_gradient_interpolates_the_palette_along_the_axis():
    pos, *_, cols, idx = run("GRADIENT", k=3, split_axis="Z", split_measure="LENGTH", split_wobble=0.0, jitter=0.0)
    assert (idx == -1).all()
    z = pos[:, 2]
    lo, hi = z.argmin(), z.argmax()
    assert np.allclose(cols[lo], PAL[0], atol=1e-6) and np.allclose(cols[hi], PAL[2], atol=1e-6)
    mid = np.abs(z - z.min() - 0.5 * np.ptp(z)) < 0.05
    assert np.allclose(cols[mid], PAL[1], atol=0.02)                               # 真ん中は 2 色目


def test_alternate_repeats_colors_along_the_strand():
    pos, part, strand, k_in, group, cols, idx = run("ALTERNATE", k=2)
    s0 = np.nonzero(strand == 0)[0]
    seq = idx[s0]
    assert (np.diff(seq) != 0).all()                                                 # 1 球ごとに交互
    *_, idx2 = run("ALTERNATE", k=2, alt_run=3)
    assert list(idx2[s0][:7]) == [seq[0]] * 3 + [1 - seq[0]] * 3 + [seq[0]]


def test_by_part_maps_part_to_palette_slot():
    pos, part, *_, idx = run("BY_PART", k=4)
    assert (idx == part).all()
    pos, part, *_, idx3 = run("BY_PART", k=3)
    assert (idx3 == part % 3).all()


@pytest.mark.parametrize("scheme", ["SOLID", "RANDOM", "PER_GROUP", "PATCHES", "SPLIT", "ALTERNATE", "BY_PART"])
def test_palette_shift_moves_every_ball_to_the_next_color(scheme):
    a = run(scheme, k=3, split_blend=0.0)[-1]
    b = run(scheme, k=3, split_blend=0.0, shift=1)[-1]
    assert (b == (a + 1) % 3).all()


def test_same_seed_gives_the_same_colors():
    a = run("PATCHES", sprinkle=0.05)[-2]
    b = run("PATCHES", sprinkle=0.05)[-2]
    assert np.array_equal(a, b)


def test_every_preset_builds_a_valid_assignment():
    pos, part, strand, k_in, group = cloud(800)
    for key, pr in colors.PRESETS.items():
        assert len(pr["colors"]) == 4 and len(pr["weights"]) == 4 and pr["label"]
        kw = dict(pr["settings"])
        spec = ColorSpec(scheme=kw.pop("color_scheme"), palette=tuple(pr["colors"][: kw.pop("color_count")]),
                         weights=tuple(pr["weights"]), **{k: v for k, v in kw.items() if k in ColorSpec.__dataclass_fields__})
        cols, _ = assign(spec, pos, part, strand, k_in, group, (0, 0), 1)
        assert cols.shape == (800, 3) and np.isfinite(cols).all() and cols.min() >= 0.0 and cols.max() <= 1.0 + 1e-6, key
