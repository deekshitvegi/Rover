"""Cut the graded frames together and encode.  python 07_encode_film.py PNGDIR OUT.mp4 [score.wav] [CRF]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, film_edit as ED

src, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]); wav = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else None
sc, end = ED.build_edit(frames_dir=src, sound=wav); bpy.context.window.scene = sc; r = sc.render; r.filepath = out; r.use_file_extension = False
im = r.image_settings; im.file_format = "FFMPEG"; f = r.ffmpeg; f.format, f.codec, f.constant_rate_factor, f.ffmpeg_preset, f.gopsize = "MPEG4", "H264", sys.argv[4] if len(sys.argv) > 4 else "HIGH", "BEST", 12
if wav: f.audio_codec, f.audio_bitrate, f.audio_mixrate = "AAC", 320, 48000
bpy.ops.render.render(animation=True); print("ENCODED", out, end, "frames", round(os.path.getsize(out) / 1e6, 1), "MB")
