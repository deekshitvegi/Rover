"""Timeline: 720 frames, 24 fps. Overlaps are the transition lengths."""
import os
import bpy
import film_shots as F

ORDER = list(F.SHOTS)
OVERLAP = dict(zip(ORDER, (0, 8, 10, 0, 8, 10, 12)))        # frames shared with the previous shot
def starts():
    t, out = 1, {}
    for i, k in enumerate(ORDER):
        t -= OVERLAP[k]; out[k] = t; t += F.SHOTS[k]
    return out, t - 1


def build_edit(name="FILM_EDIT", frames_dir=None, sound=None, live=False):
    """frames_dir: graded PNG sequences <dir>/<shot>/####.png ; live=True uses the shot scenes themselves"""
    st, end = starts(); sc = bpy.data.scenes.get(name) or bpy.data.scenes.new(name); sc.sequence_editor_clear() if sc.sequence_editor else None
    se = sc.sequence_editor_create(); S = se.strips if hasattr(se, "strips") else se.sequences
    sc.frame_start, sc.frame_end = 1, end; r = sc.render; r.resolution_x, r.resolution_y, r.fps = 1920, 804, 24; r.use_sequencer = True; r.use_compositing = False
    sc.sequencer_colorspace_settings.name = "sRGB"; sc.view_settings.view_transform = "AgX" if live else "Standard"      # live scene strips are scene-linear, PNG frames already carry the look
    sc.view_settings.look = "AgX - Medium High Contrast" if live else "None"
    strips = {}
    for i, k in enumerate(ORDER):
        ch = 1 + i % 2
        if live:
            s = S.new_scene(k, bpy.data.scenes[k], ch, st[k]); s.frame_final_duration = F.SHOTS[k]
        else:
            d = os.path.join(frames_dir, k); fs = sorted(f for f in os.listdir(d) if f.endswith(".png")); assert len(fs) == F.SHOTS[k], (k, len(fs))
            s = S.new_image(k, os.path.join(d, fs[0]), ch, st[k], fit_method="FIT")
            for f in fs[1:]: s.elements.append(f)
        strips[k] = s; sc.timeline_markers.new(k, frame=st[k])
    for a, b in zip(ORDER, ORDER[1:]):
        if OVERLAP[b]:
            kw = dict(name=f"{a}>{b}", type="GAMMA_CROSS", channel=3, frame_start=st[b], frame_end=st[b] + OVERLAP[b])
            try: S.new_effect(**kw, seq1=strips[a], seq2=strips[b])
            except TypeError: S.new_effect(**kw, input1=strips[a], input2=strips[b])
    # picture fades from and to black
    col = S.new_effect(name="Fade", type="COLOR", channel=5, frame_start=1, frame_end=end + 1); col.color = (0, 0, 0); col.blend_type = "ALPHA_OVER"
    for f, v in ((1, 1.), (26, 0.), (end - 20, 0.), (end - 3, 1.)): col.blend_alpha = v; col.keyframe_insert("blend_alpha", frame=f)
    if sound and os.path.exists(sound): S.new_sound("Score", sound, 7, 1)
    return sc, end
