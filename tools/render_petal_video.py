"""桜の花びらが散る 5 秒の動画（拡張機能「落葉・花吹雪」の動的モード）のコマを描き、ffmpeg があれば mp4 にする。

    python tools/render_petal_video.py OUTDIR [--first 1] [--last 120] [--samples 14] [--width 1280] [--no-mp4]

bpy（モジュール版または blender 本体）の中で実行する。Cycles（CPU）で 1 コマ 12〜15 秒（1280×720、4 コア）。
モーションブラーは、花びらがにじんで逆効果で、1 コマが 10 倍以上かかるので使わない。
"""
import argparse
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("outdir")
ap.add_argument("--first", type=int, default=1)
ap.add_argument("--last", type=int, default=120)
ap.add_argument("--samples", type=int, default=14)
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--no-mp4", action="store_true")
args = ap.parse_args()
outdir, first, last, spp, width = args.outdir, args.first, args.last, args.samples, args.width
mblur = False
sys.argv = ["x"]
import importlib.util
spec = importlib.util.spec_from_file_location("rv", ROOT / "tools" / "render_views.py"); rv = importlib.util.module_from_spec(spec); spec.loader.exec_module(rv)
spec = importlib.util.spec_from_file_location("ds", ROOT / "tools" / "debug_sweep.py"); ds = importlib.util.module_from_spec(spec); spec.loader.exec_module(ds)
import bpy
import tree_forge
from tree_forge import props, schema
tree_forge.register()
out = Path(outdir); out.mkdir(parents=True, exist_ok=True)

SID = "someiyoshino"
si = list(schema.SPECIES_IDS).index(SID)
ov = ds.variant_overrides(SID, si, 1, 1, ds.SIZE_SCALES[1]); ov["quality"] = "MEDIUM"; ov["season"] = 0.19
rv.clear_scene()
obj = rv.make_tree(ov)
s = obj.tf_fall
s.auto_apply = False
s.enabled = True
s.mode = "DYNAMIC"
s.flower_fallen = 0.5
s.start_frame = -72           # 最初のコマですでに空中に花びらがある（助走）
s.duration_frames = 230
s.wind_speed = 2.0
s.wind_dir_deg = 0.0          # +X（画面の右）へ
s.gust = 0.7
s.flutter = 1.2
s.particle_scale = 2.0
from tree_forge.extensions.falling import apply
apply.apply(bpy.context, obj)
print("fall:", s.info, flush=True)

p = props.read(obj.tree_forge)
H, W = p.height_m, p.crown_width_m
rv.build_environment(H, ground_size=300.0)
sc = bpy.context.scene
sc.frame_start, sc.frame_end = 1, 120
sc.render.fps = 24

# 空: カメラに見える空（Nishita の空。太陽の円盤なし）と、物を照らす環境光（一様な淡い青）を分ける。
# 花びらは薄く、裏側が空の弱い光しか受けないと暗い点に見えるので、環境光は明るめにする
w = sc.world
nt = w.node_tree
bg_sky = nt.nodes["Background"]
sky = nt.nodes.new("ShaderNodeTexSky")
sky.sky_type = "SINGLE_SCATTERING"; sky.sun_disc = False; sky.sun_elevation = math.radians(40); sky.sun_rotation = math.radians(-35)
nt.links.new(sky.outputs["Color"], bg_sky.inputs["Color"])
bg_sky.inputs["Strength"].default_value = 0.16
bg_amb = nt.nodes.new("ShaderNodeBackground")
bg_amb.inputs["Color"].default_value = (0.78, 0.86, 1.0, 1.0)
bg_amb.inputs["Strength"].default_value = 0.55
lp = nt.nodes.new("ShaderNodeLightPath")
mix = nt.nodes.new("ShaderNodeMixShader")
nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
nt.links.new(bg_amb.outputs["Background"], mix.inputs[1])
nt.links.new(bg_sky.outputs["Background"], mix.inputs[2])
out_node = nt.nodes["World Output"]
nt.links.new(mix.outputs["Shader"], out_node.inputs["Surface"])
for o in bpy.data.objects:
    if o.type == "LIGHT":
        o.data.energy = 5.0
        o.rotation_euler = (math.radians(50), 0, math.radians(-30))

import addon_utils
addon_utils.enable("cycles", default_set=False)
sc.render.engine = "CYCLES"; sc.cycles.samples = spp; sc.cycles.use_denoising = True
try: sc.cycles.denoiser = "OPENIMAGEDENOISE"
except Exception: sc.cycles.use_denoising = False
sc.cycles.use_adaptive_sampling = True
sc.view_settings.view_transform = "AgX"
try:
    sc.view_settings.look = "AgX - Punchy"
except TypeError:
    pass
sc.render.use_motion_blur = mblur
if mblur:
    sc.render.motion_blur_shutter = 0.5
sc.render.resolution_x, sc.render.resolution_y = width, width * 9 // 16
cam = bpy.data.cameras.new("cam"); cam.lens = 35
co = bpy.data.objects.new("cam", cam); sc.collection.objects.link(co); sc.camera = co

def place(f):
    u = (f - 1) / 119.0
    d = 19.0 - 3.0 * u                                      # ゆっくり近づく
    x = -2.5 + 1.2 * u
    rv.aim(co, (x, -d, H * 0.40), (1.8 + 0.8 * u, 0.0, H * 0.50))

t_all = time.time()
for f in range(first, last + 1):
    sc.frame_set(f)
    place(f)
    sc.render.filepath = str(out / f"f_{f:04d}.png")
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"frame {f} {time.time() - t:.1f}s", flush=True)
print(f"done {time.time() - t_all:.0f}s", flush=True)

if not args.no_mp4 and first == 1 and last == 120 and shutil.which("ffmpeg"):
    mp4 = out.parent / "sakura_petals_5s.mp4"
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", str(out / "f_%04d.png"), "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "slow", "-movflags", "+faststart", str(mp4)])
    print("mp4:", mp4, flush=True)
