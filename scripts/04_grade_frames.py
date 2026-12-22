"""EXR beauty -> FILM_LOOK compositor -> 1920x804 PNG.  python 04_grade_frames.py EXRDIR PNGDIR SHOT[,SHOT] THREADS [FRAMES]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import film_grade as G, film_shots as F

src, dst, shots, thr = sys.argv[1], sys.argv[2], sys.argv[3].split(","), int(sys.argv[4]); only = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
for name in shots:
    os.makedirs(f"{dst}/{name}", exist_ok=True); sc = bpy.data.scenes.new("G"); bpy.context.window.scene = sc; r = sc.render
    r.engine = "BLENDER_WORKBENCH"; r.resolution_x, r.resolution_y, r.threads_mode, r.threads = 1920, 804, "FIXED", thr; r.use_sequencer = False
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; r.image_settings.file_format = "PNG"; r.image_settings.compression = 20; r.dither_intensity = 1.0
    for f in only or range(1, F.SHOTS[name] + 1):
        p, o = f"{src}/{name}/{f:04d}.exr", f"{dst}/{name}/{f:04d}.png"
        if not os.path.exists(p) or (os.path.exists(o) and os.path.getmtime(o) > os.path.getmtime(p)): continue
        im = bpy.data.images.load(p); im.colorspace_settings.name = "Linear Rec.709"; s = G.apply(sc, im, name); T = sc.node_tree
        if im.size[0] != 1920:
            z = T.nodes.new("CompositorNodeScale"); z.space = "RENDER_SIZE"; z.frame_method = "STRETCH"; g = s.outputs[0].links[0].to_socket; T.links.new(s.outputs[0], z.inputs[0]); T.links.new(z.outputs[0], g)
        sc.frame_set(f); r.filepath = o; bpy.ops.render.render(write_still=True); bpy.data.images.remove(im)
    print("GRADED", name, flush=True)
