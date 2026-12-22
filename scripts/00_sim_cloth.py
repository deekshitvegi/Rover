"""Cloth simulation of the airbag fabric (Blender cloth solver). Results are stored as plain meshes in ../assets/*.npz.

    python 00_sim_cloth.py lobe|pack|skin [index]

lobe : one pressurised airbag lobe. Gore seams and lacing are sewn 7-9 % short, so the skin puckers along them.
pack : a deflated bag on one petal. 12 % slack cloth is cinched by the webbing straps, billows between them and
       bunches past the free edges of the petal, the way retracted landing bags do.
skin : welds six lobes per face into one continuous skin with rounded valleys, flat where it is mounted on the panel and
       pressed flat against the three neighbouring bags. Four face assemblies, one of them on the underside.
"""
import math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets"); os.makedirs(OUT, exist_ok=True)


def mesh_object(name, v, f):
    me = bpy.data.meshes.new(name); me.from_pydata(v.tolist(), [], f.tolist()); me.update()
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); return o


def group(o, name, w):
    g = o.vertex_groups.new(name=name)
    lv = np.round(np.clip(w, 0, 1) * 40).astype(int)
    for k in np.unique(lv): g.add(np.nonzero(lv == k)[0].tolist(), k / 40, "REPLACE")
    return g.name


def run(o, frames, log=10):
    sc = bpy.context.scene; sc.frame_start, sc.frame_end = 1, frames; t = time.time()
    for f in range(1, frames + 1):
        sc.frame_set(f)
        if f % log == 0: print("  frame", f, f"{time.time() - t:.0f}s", flush=True)
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); me = e.to_mesh()
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); return co.reshape(-1, 3)


def quad_sphere(n):
    """evenly spaced quads on the unit sphere"""
    t = np.tan(np.linspace(-1, 1, n) * math.pi / 4); a, b = np.meshgrid(t, t, indexing="ij"); one = np.ones_like(a); V, F = [], []
    for k, (p, q, r) in enumerate(((a, b, one), (b, a, -one), (one, a, b), (-one, b, a), (b, one, a), (a, -one, b))):
        V.append(np.stack([p, q, r], -1).reshape(-1, 3)); i = np.arange(n * n).reshape(n, n) + k * n * n
        F.append(np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4))
    V, F = np.concatenate(V), np.concatenate(F); V /= np.linalg.norm(V, axis=1, keepdims=True)
    _, u, inv = np.unique(np.round(V, 6), axis=0, return_index=True, return_inverse=True); return V[u], inv.reshape(-1)[F]


def lobe(n=96, R=.43, gores=8, seed=0, frames=34):
    v, f = quad_sphere(n); th = np.arctan2(v[:, 1], v[:, 0]) + .12 * seed; ph = np.arccos(np.clip(v[:, 2], -1, 1))
    g = np.abs(((th / math.tau * gores) % 1) - .5) * 2; dist = (1 - g) * math.pi / gores * np.sin(ph) * R
    ring = np.abs(ph - 1.30) * R; meri = np.where(ph > .07, dist, 1.)
    seam = np.exp(-(np.minimum(meri, ring) / .012) ** 2)
    o = mesh_object("lobe", v * R, f); m = o.modifiers.new("Cloth", "CLOTH"); s = m.settings; c = m.collision_settings
    s.quality, s.mass, s.air_damping = 9, .0006, 2.5
    s.tension_stiffness = s.compression_stiffness = 28; s.shear_stiffness = 9; s.bending_stiffness = .010
    s.tension_damping = s.compression_damping = 8; s.shear_damping = 6; s.bending_damping = .3
    s.use_pressure, s.uniform_pressure_force, s.pressure_factor = True, 4.2, 1.0
    s.vertex_group_shrink = group(o, "seam", seam); s.shrink_min, s.shrink_max = -.012, .052
    s.vertex_group_mass = group(o, "pin", (ph > 2.75).astype(float)); s.effector_weights.gravity = 0
    c.use_collision = c.use_self_collision = False; m.point_cache.frame_end = frames
    co = run(o, frames); r = np.linalg.norm(co, axis=1); print("lobe radius", r.min(), r.mean(), r.max())
    np.savez_compressed(f"{OUT}/lobe_{seed}.npz", v=co.astype(np.float32), f=f.astype(np.int32), seam=seam.astype(np.float16), rest=(v * R).astype(np.float32), stitch=(np.where(meri < ring, ph, th) * R).astype(np.float32))


EDGE = 1.80; H_FACE = EDGE * math.sqrt(3) / 2
STRAPS = [((-.62, .0), (.31, .90)), ((.62, .0), (-.31, .90)), ((-.74, .30), (.74, .30)), ((-.20, .0), (.62, .45)), ((.20, .0), (-.62, .45)), ((-.40, .86), (.40, .86))]


def pack(i, res=.0080, slack=.12, ext=.050, frames=60, gas=1.6, bend=.040):
    """hinge frame: x along the hinge, y toward the tip, +z away from the panel's outer face"""
    frames = int(frames); c = H_FACE / 3; k = 1 + ext / c; T = [((x) * k, c + (y - c) * k) for x, y in ((-EDGE / 2, 0), (EDGE / 2, 0), (0, H_FACE))]
    rng = np.random.default_rng(20 + i); N = int(round(math.dist(T[0], T[1]) / res)); cut = int(round(.10 / res))
    I, J = np.meshgrid(np.arange(N + 1), np.arange(N + 1), indexing="ij"); K = N - I - J; ok = (K >= 0) & (np.maximum(np.maximum(I, J), K) <= N - cut)     # triangular lattice, corners cut
    idx = np.full((N + 2, N + 2), -1); idx[:-1, :-1][ok] = np.arange(ok.sum()); w = np.stack([K[ok], I[ok], J[ok]], -1) / N; X, Y = (w @ np.array(T)).T
    a_, b_ = I[ok], J[ok]; F = np.concatenate([np.stack([idx[a_, b_], idx[a_ + 1, b_], idx[a_, b_ + 1]], -1), np.stack([idx[a_ + 1, b_], idx[np.minimum(a_ + 1, N), b_ + 1], idx[a_, b_ + 1]], -1)]); F = F[(F >= 0).all(1)]
    d = np.full(len(X), 9.)
    for (x0, y0), (x1, y1) in STRAPS:
        L = math.dist((x0, y0), (x1, y1)); d = np.minimum(d, np.abs((X - x0) * -(y1 - y0) / L + (Y - y0) * (x1 - x0) / L))
    n = sum(np.sin(X * a + Y * b + p) for a, b, p in rng.uniform(-40, 40, (14, 3))) / 14 ** .5
    cnt = np.bincount(F.ravel(), minlength=len(X)); hem = cnt < 6; strap = d < .008
    z = .020 + .010 * n; z[strap] = .012; z[hem] = .002; V = np.stack([X, Y, z], -1)
    o = mesh_object("pack", V, F); m = o.modifiers.new("Cloth", "CLOTH"); s = m.settings; cs = m.collision_settings
    s.quality, s.mass, s.air_damping = 6, .0004, 1.5
    s.tension_stiffness = s.compression_stiffness = 12; s.shear_stiffness = 4; s.bending_stiffness = bend; s.tension_damping = s.compression_damping = 4; s.shear_damping = 3; s.bending_damping = .2
    s.vertex_group_mass = group(o, "pin", np.maximum(strap, hem).astype(float)); s.use_dynamic_mesh = True
    for f, a in ((1, 0.), (30, -slack)): s.shrink_min = a; s.keyframe_insert("shrink_min", frame=f)
    s.use_pressure = True
    for f, a in ((1, .4 * gas), (30, gas), (50, .16 * gas)): s.uniform_pressure_force = a; s.keyframe_insert("uniform_pressure_force", frame=f)
    s.effector_weights.gravity = .25
    cs.use_collision, cs.distance_min, cs.collision_quality, cs.use_self_collision, cs.self_distance_min = True, .004, 3, True, .004; m.point_cache.frame_end = frames
    fl = mesh_object("floor", np.array([[-2, -2, 0], [2, -2, 0], [2, 3, 0], [-2, 3, 0]], float), np.array([[0, 1, 2, 3]])); cm = fl.modifiers.new("c", "COLLISION"); fl.collision.thickness_outer = .004; fl.collision.cloth_friction = 12
    co = run(o, frames); print("pack z", co[:, 2].min(), co[:, 2].mean(), co[:, 2].max(), len(co))
    np.savez_compressed(f"{OUT}/pack_{i}.npz", v=co.astype(np.float32), f=F.astype(np.int32), seam=(np.exp(-((((X * 2.3 + .15 * i) % 1) - .5) / .02) ** 2)).astype(np.float16), rest=V.astype(np.float32), stitch=(Y * 1.4).astype(np.float32))


def skin(voxel=.0085, R=.43):
    import film_assets as A
    from scipy.spatial import cKDTree
    from mathutils.bvhtree import BVHTree
    Cn, Nn, C = A.lobe_centres(); FF, _ = A.face_frames(); n_all = np.array([f[3] for f in FF]); rng = np.random.default_rng(12); src = [np.load(f"{OUT}/lobe_{k}.npz") for k in range(3)]; out = dict(v=[], f=[], seam=[], stitch=[], crease=[], face=[]); n0 = 0
    for i, (cf, _, _, ni, _) in enumerate(FF):
        V, F, se, st, own = [], [], [], [], []; m = 0
        for j in range(6 * i, 6 * i + 6):
            d = src[j % 3]; t = rng.uniform(0, math.tau); a = np.cross(ni, (.3, .5, .81)); a /= np.linalg.norm(a); b = np.cross(ni, a); x = a * math.cos(t) + b * math.sin(t)
            v = d["v"] * (R / .425) @ np.stack([x, np.cross(ni, x), ni]) + Cn[j]; V.append(v); F.append(d["f"] + m); m += len(v); se.append(d["seam"]); st.append(d["stitch"]); own.append(np.full(len(v), j))
        V, F, se, st, own = [np.concatenate(k) for k in (V, F, se, st, own)]
        o = mesh_object(f"face{i}", V.astype(float), F); r = o.modifiers.new("r", "REMESH"); r.mode, r.voxel_size, r.adaptivity = "VOXEL", voxel, 0.; e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); me = e.to_mesh()
        co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3).astype(float); q = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", q); q = q.reshape(-1, 4)
        bvh = BVHTree.FromPolygons(V.tolist(), F.tolist()); hit = np.array([bvh.find_nearest(p, .02)[0] or p for p in co]); D2 = np.sort(((co[:, None] - Cn[None, 6 * i:6 * i + 6]) ** 2).sum(-1) ** .5, 1); val = np.exp(-np.clip(D2[:, 1] - D2[:, 0], 0, None) / .05)      # 1 in the valley between two lobes
        co = hit * (1 - val[:, None] ** 2) + co * val[:, None] ** 2; ed = np.concatenate([q[:, [k, (k + 1) % 4]] for k in range(4)]); ed = np.concatenate([ed, ed[:, ::-1]]); cnt = np.maximum(np.bincount(ed[:, 0], minlength=len(co)), 1)[:, None]
        for k in range(60): co += (.55 * val ** 1.5 if k > 2 else np.maximum(.25, .55 * val))[:, None] * (np.stack([np.bincount(ed[:, 0], co[ed[:, 1], c], len(co)) for c in range(3)], 1) / cnt - co)       # gusset the valleys, leave the lobes alone
        k_ = cKDTree(V).query(co)[1]; touch = np.zeros(len(co))
        for j in range(4):                                                  # contact with the neighbours: the symmetry plane through the shared edge
            if j == i: continue
            u = n_all[j] - ni; L = np.linalg.norm(u); u /= L; s_ = (co - C) @ u; w = .016; new = -w * np.logaddexp(0, -s_ / w); co += (new - s_)[:, None] * u; touch = np.maximum(touch, np.exp(np.clip(new, None, 0) / .035))
        h = (co - cf) @ ni; w = .010; co += (.019 + w * np.logaddexp(0, (h - .019) / w) - h)[:, None] * ni          # laid flat on the panel
        q = q[:, ::-1] if np.einsum("ij,ij->i", np.cross(co[q[:, 1]] - co[q[:, 0]], co[q[:, 2]] - co[q[:, 0]]), co[q[:, 0]] - co.mean(0)).sum() < 0 else q
        out["v"].append(co); out["f"].append(q + n0); out["seam"].append(se[k_] * (1 - val)); out["stitch"].append(st[k_]); out["crease"].append(np.maximum(val ** 2, touch)); out["face"].append(np.full(len(co), i)); n0 += len(co); print("skin", i, len(co), "verts", flush=True)
    c = {k: np.concatenate(v) for k, v in out.items()}; np.savez_compressed(f"{OUT}/skin.npz", v=c["v"].astype(np.float32), f=c["f"].astype(np.int32), seam=c["seam"].astype(np.float16), stitch=c["stitch"].astype(np.float16), crease=c["crease"].astype(np.float16), face=c["face"].astype(np.int8))
    print("extent", c["v"].min(0).round(3), c["v"].max(0).round(3))


if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if sys.argv[1] == "lobe": lobe(seed=k, n=int(sys.argv[3]) if len(sys.argv) > 3 else 96)
    elif sys.argv[1] == "skin": skin()
    else: pack(k, *[float(x) for x in sys.argv[3:]])
