"""Assemble the deliverable: one packed .blend with every shot, the live edit, the lander state sheet and the specification terrain.

    python 06_build_master.py OUT.blend [score.wav] [density]
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import film_env as E, film_assets as A, film_shots as F, film_states as ST, film_edit as ED, film_grade as G
from mathutils import Vector

out = os.path.abspath(sys.argv[1]); score = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None; q = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
bpy.ops.wm.read_factory_settings(use_empty=True)
first = bpy.context.window.scene if bpy.context.window else bpy.data.scenes[0]


def gpu(sc):
    """use a GPU when the machine that opens the file has one (falls back to CPU by itself)"""
    sc.cycles.device = "GPU"


for name in F.SHOTS:
    sc = F.BUILD[name](q); G.apply(sc); gpu(sc); sc.cycles.samples = 256; sc.cycles.adaptive_threshold = .01
    sc.render.filepath = f"//renders/{name}/####"; im = sc.render.image_settings; im.file_format, im.color_mode, im.color_depth = "PNG", "RGB", "16"; print("BUILT", name, flush=True)


def plan_scene(fn, name, stops):
    """same light handling as the shots, applied to a plan scene"""
    F.EXPOSURE[name] = stops; sc = F.exposed(fn, name)(q); G.apply(sc); gpu(sc); sc.cycles.samples = 256; sc.cycles.adaptive_threshold = .01; sc.render.filepath = f"//renders/{name}_####"; print("BUILT", name, flush=True); return sc


st = plan_scene(lambda q_: ST.lander_states(q_)[0], "CONOPS_R5_Lander_States", .45)
ov = plan_scene(ST.overview, "CONOPS_R5_Overview_TetraLander", .60)
cave = ST.closed_cave(); G.apply(cave); print("BUILT CONOPS_R5_Closed_Cave", flush=True)
sp = E.spec.setup_scene(); print("BUILT spec", flush=True)

ed, end = ED.build_edit(live=True, sound=score); ed.render.filepath = "//renders/MTP_Pit_Mission_film"
ed.render.image_settings.file_format = "FFMPEG"; ff = ed.render.ffmpeg; ff.format, ff.codec, ff.constant_rate_factor, ff.audio_codec = "MPEG4", "H264", "HIGH", "AAC"

t = bpy.data.texts.new("READ_ME_FIRST")
t.write("""MARE TRANQUILLITATIS PIT - LANDER / ROVER MISSION (30 s film, 24 fps, 2.39:1)

Scenes
  CONOPS_R5_Lander_States         stages L00-L06, independent copies. Frames 1-7 switch between seven cameras.
  CONOPS_R5_Overview_TetraLander  anchoring and descent in front, traverse and landing stages behind. Each group is a different time.
  CONOPS_R5_Closed_Cave           the descender in the closed conduit, lit only by its own lamp (same objects as S7_Cave)
  S1_Abyss ... S7_Cave            the seven shots, each with its own animated camera, sun and compositor (group FILM_LOOK)
  FILM_EDIT                       the 720-frame cut, built live from the shot scenes. Render > Render Animation makes the film.
  MTP_Terrain_Spec                the pit terrain built to the specification PDF

Tips
  * The terrain is live Geometry Nodes with millions of faces: switch scenes with the viewport in Solid mode.
  * Preferences > System > Cycles Render Devices: tick your GPU. For 4K set the resolution scale to 200 %.
  * Petals: rotate <lander>_PETAL_PIVOT_A/B/C about X (0 = flat, 109.4712 = closed). Petal A carries EGRESS_APRON.
  * Everything (maps, sound) is packed into this file.

The rovers and the lander were modelled for this project from the dimensions and layout in the execution plan;
no CAD was available. To swap in CAD, parent it to the *_ROOT empties.
The scenes illustrate a concept. They do not show landing survival, anchoring capacity, actuator ratings or mass.
""")
for s in [first] if first.name not in F.SHOTS and first is not ed else []: bpy.data.scenes.remove(s)
if bpy.context.window: bpy.context.window.scene = bpy.data.scenes["CONOPS_R5_Overview_TetraLander"]
bpy.ops.outliner.orphans_purge(do_recursive=True); bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=out, compress=True); print("SAVED", out, round(os.path.getsize(out) / 1e6, 1), "MB", flush=True)
