"""Resumable renderer.  python 03_render_frames.py OUTDIR SHOT[,SHOT] WIDTH SAMPLES THREADS [PART/PARTS] [TIMELIMIT_S] [FRAME,FRAME,...]
Writes linear half-float EXR beauty frames; existing frames are skipped, so it can be stopped and restarted."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import film_shots as F
import film_grade as FG

out, shots, width, spp, thr = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
part, parts = map(int, (sys.argv[6] if len(sys.argv) > 6 else "0/1").split("/")); limit = float(sys.argv[7]) if len(sys.argv) > 7 else 1e9; T0 = time.time(); only = {int(x) for x in sys.argv[8].split(",")} if len(sys.argv) > 8 else None
for name in shots:
    n = F.SHOTS[name]; d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
    span = range(1 + n * part // parts, 1 + n * (part + 1) // parts); todo = [f for f in span if not os.path.exists(f"{d}/{f:04d}.exr") and (only is None or f in only)]
    if not todo: continue
    sc = F.BUILD[name](1.0); r = sc.render; bpy.context.window.scene = sc
    r.resolution_x, r.resolution_y, r.resolution_percentage = width, round(width * 804 / 1920 / 2) * 2, 100
    r.threads_mode, r.threads, r.use_compositing, r.use_sequencer = "FIXED", thr, True, False
    sc.use_nodes = True; sc.node_tree.nodes.clear(); o = FG.detail(sc); sc.node_tree.links.new(o, sc.node_tree.nodes.new("CompositorNodeComposite").inputs[0])          # linear, ungraded
    sc.cycles.samples = spp; sc.cycles.adaptive_threshold = .02; sc.cycles.adaptive_min_samples = min(8, spp)
    im = r.image_settings; im.file_format, im.color_mode, im.color_depth, im.exr_codec = "OPEN_EXR", "RGB", "16", "DWAA"
    for f in todo:
        if time.time() - T0 > limit: print("TIME LIMIT", name, f, flush=True); sys.exit(0)
        t = time.time(); sc.frame_set(f); r.filepath = f"{d}/_{part}_{f:04d}.exr"; bpy.ops.render.render(write_still=True); os.rename(r.filepath, f"{d}/{f:04d}.exr")
        print(f"DONE {name} {f} {time.time() - t:.1f}s", flush=True)
    bpy.data.scenes.remove(sc)
print("ALL DONE", part, flush=True)
