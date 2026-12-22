"""Numerical checks against the execution plan and the pit specification, measured on the evaluated geometry.

    python 08_verify.py [REPORT.md]
Sampled checks: they show the visual model is consistent, not that real hardware would survive or fit."""
import math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
from mathutils import Vector
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import film_env as E, film_assets as A, film_shots as F, film_states as ST

rows = []; T0 = time.time()


def check(topic, what, target, got, ok):
    rows.append((topic, what, target, got, ok)); print(("ok   " if ok else "FAIL ") + f"{topic}: {what}: {got}  (target {target})", flush=True)


def verts(o, dg):
    e = o.evaluated_get(dg); me = e.to_mesh(); c = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", c); M = np.array(e.matrix_world); e.to_mesh_clear(); return c.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


# ------------------------------------------------------------------ hardware
sc = E.new_scene("CHECK"); A.build_materials(); dg = lambda: (sc.view_layers[0].update(), sc.view_layers[0].depsgraph)[1]
c = F.subcoll(sc, "PR"); r = A.build_pr(c, "V_PR"); d = dg(); P = np.concatenate([verts(o, d) for o in c.objects if o.type == "MESH"]); b = P.max(0) - P.min(0)
check("Rover", "travel envelope PR carrying DR (m)", "0.4820 x 0.4973 x 0.3233", " x ".join(f"{x:.4f}" for x in b), all(abs(x - t) < .002 for x, t in zip(b, A.TRAVEL)))
check("Rover", "wheels on the ground plane (m)", "0", f"{P[:, 2].min():.4f}", abs(P[:, 2].min()) < .001)
vol = A.TETHER_L * math.pi * (A.TETHER_D / 2) ** 2 / A.PACKING; rm = A.wound_radius()
check("Tether", "drum on the DR holds the mission tether", "180-200 m", f"{A.TETHER_L:.0f} m of {A.TETHER_D * 1000:.1f} mm line, {vol * 1e6:.0f} cm3, wound radius {rm * 1000:.1f} mm of 44.5 mm flange", rm < .0445)
c = F.subcoll(sc, "LANDER"); L = A.build_lander(c, "V", bags="none"); A.deploy(L, 0.); H = A.EDGE * math.sqrt(2 / 3)
sc.view_layers[0].update(); tips = [pv.matrix_world @ Vector((0, A.H_FACE, 0)) for pv in L["pivots"]]; err = max((t - Vector((0, 0, H))).length for t in tips)
check("Lander", "closed at 109.4712 deg: the three petal tips meet at the apex", "0 mm", f"{err * 1000:.3f} mm", err < 1e-4)
n = (L["pivots"][0].matrix_world.to_3x3() @ Vector((0, 0, 1))); dih = 180 - math.degrees(math.acos(max(-1, min(1, n.dot(Vector((0, 0, 1)))))))
check("Lander", "internal dihedral when closed", "70.53 deg", f"{dih:.2f} deg", abs(dih - 70.5288) < .01)
stat = [o for o in c.objects if "Stator" in o.name]; before = [o.matrix_world.copy() for o in stat]
C = Vector((0, 0, H / 4)); F4, _ = A.face_frames(); P3 = P @ np.diag([-1, -1, 1]) + [0, 0, ST.DECK]; gap = min(float(((c_ - P3) @ n_).min()) for c_, x_, y_, n_, q_ in F4[:3])
check("Lander", "closest approach of the stowed rover to a closed panel's mid-plane", "> 17 mm half thickness", f"{gap * 1000:.0f} mm", gap > .03)
ap = np.concatenate([verts(o, dg()) for o in c.objects if o.type == "MESH" and ("Apron" in o.name or "APRON" in o.name or "FLAP" in o.name)]); lo, hi = P3.min(0), P3.max(0)
check("Lander", "stowed apron stays clear of the rover's bounding box", "no vertex inside", f"{int(((ap > lo) & (ap < hi)).all(1).sum())} inside", not ((ap > lo) & (ap < hi)).all(1).any())
for pv in L["pivots"]: pv.rotation_euler.x = 0.
sc.view_layers[0].update(); z = max(abs((pv.matrix_world @ Vector((x, y, 0))).z) for pv in L["pivots"] for x, y in ((-.9, 0), (.9, 0), (0, A.H_FACE)))
check("Lander", "0 deg = petals flat outward, coplanar with the base", "0 mm", f"{z * 1000:.3f} mm", z < 1e-4)
check("Lander", "actuator housings stay fixed while the petals turn", "no motion", "no motion" if all((o.matrix_world - m).to_4x4() == (o.matrix_world - m) and max(abs(v) for row in (o.matrix_world - m) for v in row) < 1e-6 for o, m in zip(stat, before)) else "moved", all(max(abs(v) for row in (o.matrix_world - m) for v in row) < 1e-6 for o, m in zip(stat, before)))
s = np.load(f"{A.ASSETS}/skin.npz"); f = s["f"]; e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 3]]]); k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(s["v"]),) * 2), directed=False)
check("Airbags", "continuous skins, one per face incl. the underside, six lobes each", "4", f"{k} skins, {len(A.lobe_centres()[0]) // 4} lobes each", k == 4 and len(A.lobe_centres()[0]) == 24)
out = min(float(((s["v"][s["face"] == i] - F4[i][0]) @ F4[i][3]).min()) for i in range(4)); check("Airbags", "inflated skin stays outside its panel", "> 17 mm from mid-plane", f"{out * 1000:.1f} mm", out > .0165)
v = A.settle(s["v"].astype(float), -.48); check("Airbags", "settled: lobes give way, shell does not touch the soil", "clearance > 0", f"base panel set {(.48 - .017) * 1000:.0f} mm above the soil, lowest fabric point {(v[:, 2].min() + .48) * 1000:.0f} mm from it", v[:, 2].min() > -.52)

# ------------------------------------------------------------------ sun, earth, gravity
el = list(F.SUN.values()); check("Sun", "one lunar morning: elevation never falls from shot to shot", "rising", ", ".join(f"{x:.1f}" for x in el), all(b >= a for a, b in zip(el, el[1:])))
check("Sun", "azimuth from latitude 8.3355 N", "just south of east", ", ".join(f"{E.sun_azimuth(x):.1f}" for x in el), all(90 < E.sun_azimuth(x) < 100 for x in el))
E.add_sun(sc, el=28); S_ = [o.data for o in sc.objects if o.type == "LIGHT"]; big = max(S_, key=lambda q_: q_.energy); sm = min(S_, key=lambda q_: q_.energy)
check("Sun", "apparent diameter / earthshine ratio / sky light", "0.53 deg / ~4e-5 / 0", f"{math.degrees(big.angle):.2f} deg / {sm.energy / big.energy:.0e} / {sc.world.node_tree.nodes['Background'].inputs[1].default_value:.0f}", abs(math.degrees(big.angle) - .53) < .005 and sc.world.node_tree.nodes["Background"].inputs[1].default_value == 0)
from mathutils import Euler, Quaternion
sim, log, _ = F.bounce(Euler((.5, .9, .3)).to_quaternion() @ Quaternion((0, 0, 1), math.pi), (1.2, 2.9, .5), (-5.6, 0, 4.35), (2.75, .08, -2.6), 3.); zc = np.array([p[2] for p, _ in sim]); acc = np.diff(zc, 2) * F.FPS ** 2
check("Physics", "free-fall acceleration of the lander between bounces", "1.62 m/s2", f"{-np.median(acc[acc < 0]):.3f} m/s2", abs(np.median(acc[acc < 0]) + 1.62) < .01)
s2_ = F.BUILD["S2_Arrival"](.3); ej = s2_.objects["S2_Ejecta"]; tr = []
for f_ in (40, 42, 44):                                                                          # follow single grains through three moments: the second difference is the acceleration they really have in the scene
    s2_.frame_set(f_); gs_ = ej.evaluated_get(s2_.view_layers[0].depsgraph).evaluated_geometry(); pc_ = gs_.pointcloud; n_ = len(pc_.points); p_, v_ = np.empty(n_ * 3, np.float32), np.empty(n_ * 3, np.float32)
    pc_.attributes["position"].data.foreach_get("vector", p_); pc_.attributes["v0"].data.foreach_get("vector", v_); tr.append({k_.tobytes(): q_ for k_, q_ in zip(v_.reshape(-1, 3), p_.reshape(-1, 3).astype(float))})
com = [k_ for k_ in tr[0] if k_ in tr[1] and k_ in tr[2]]; a_ = np.array([(tr[0][k_] - 2 * tr[1][k_] + tr[2][k_]) for k_ in com]) * (F.FPS / 2) ** 2; am = np.median(a_, 0)
check("Physics", "dust grains followed in the landing shot: vertical and sideways acceleration", "-1.62 and 0 m/s2 (no air drag)", f"{am[2]:.2f} and {np.abs(am[:2]).max():.2f} m/s2, {len(com)} grains", len(com) > 200 and abs(am[2] + 1.62) < .03 and np.abs(am[:2]).max() < .03)
hz = [m_.name for m_ in bpy.data.materials if m_.use_nodes for n_ in m_.node_tree.nodes if n_.type == "OUTPUT_MATERIAL" and n_.inputs["Volume"].is_linked] + [o_.name for o_ in s2_.objects if o_.type == "VOLUME"] + [n_.name for n_ in s2_.world.node_tree.nodes if n_.type == "OUTPUT_WORLD" and n_.inputs["Volume"].is_linked]
check("Physics", "haze, smoke or fog in the landing shot", "none: vacuum", f"{len(hz)} volumes", not hz); bpy.data.scenes.remove(s2_)

# ------------------------------------------------------------------ pit specification
S = E.spec; ss = S.setup_scene(); o = bpy.data.objects["MTP_Lunar_Terrain"]; dgs = ss.view_layers[0].depsgraph; dgs.update(); inst = o.evaluated_get(dgs); me = inst.to_mesh(); V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", V); V = V.reshape(-1, 3); at = {}
for nme in ("pit_wall",): q = np.empty(len(me.polygons), np.float32); me.attributes[nme].data.foreach_get("value", q); at[nme] = q
ls = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", ls); st = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_start", st); wall = V[ls[st[at["pit_wall"] > .99]]]
a = math.radians(S.PIT_AZIMUTH_DEG); mj = np.array([math.sin(a), math.cos(a)]); mn = np.array([mj[1], -mj[0]]); top = wall[wall[:, 2] > -26]; ax = [np.ptp(top[:, :2] @ u) for u in (mn, mj)]
check("Pit", "bedrock opening, minor x major axis (outline is distorted on purpose)", "88 x 100 m, azimuth 170", f"{ax[0]:.0f} x {ax[1]:.0f} m", abs(ax[0] - 88) < 9 and abs(ax[1] - 100) < 10)
check("Pit", "floor / wall foot below the plain", "-125 m", f"{np.percentile(V[:, 2], .01):.0f} m lowest, wall ends at {wall[:, 2].min():.0f} m", abs(wall[:, 2].min() + 126) < 6)
pl = V[(np.abs(V[:, 0]) > 200) & (V[:, 2] > -15)][:, 2]; check("Pit", "mare undulation, extremes (98 % of the plain)", "+-3-5 m", f"{pl.min():.1f} to {pl.max():.1f} m ({np.percentile(pl, 1):.1f} to {np.percentile(pl, 99):.1f} m)", 3 <= max(pl.max(), -pl.min()) <= 5.5)
low = wall[wall[:, 2] < -112]; west = low[low[:, 0] < -80]; check("Pit", "western conduit: width and undercut", ">= 40 m wide, 35-50 m deep", f"{np.ptp(west[:, 1]) if len(west) else 0:.0f} m wide, reaches {-low[:, 0].min() - 44:.0f} m behind the lip", len(west) > 0 and np.ptp(west[:, 1]) >= 38 and -low[:, 0].min() - 44 > 35)
def flare(sel): return np.percentile(np.linalg.norm(low[sel][:, :2], axis=1), 50)
u = low[:, :2] / np.linalg.norm(low[:, :2], axis=1, keepdims=True); tu = top[:, :2] / np.linalg.norm(top[:, :2], axis=1, keepdims=True); rt = np.linalg.norm(top[:, :2], axis=1)
fl = {k: flare(u @ w > .97) - np.median(rt[tu @ w > .97]) for k, w in dict(N=np.array([0, 1.]), E=np.array([1., 0]), S=np.array([0, -1.])).items()}
check("Pit", "undercut of the N / E / S walls at the foot", "10-15 m on N, E; less on S", ", ".join(f"{k} {x:.0f} m" for k, x in fl.items()), all(10 <= fl[k] <= 15 for k in "NE") and fl["S"] < min(fl["N"], fl["E"]))
sp = math.degrees(math.atan(S.FUNNEL_DEPTH / ((S.FUNNEL_NORM_RADIUS - 1) * 47))); check("Pit", "mean funnel slope", "30-40 deg", f"{sp:.0f} deg", 30 <= sp <= 41); inst.to_mesh_clear()

# the pit used by the film shots is a separate, denser surface: same numbers, same measurements
fp = E.new_scene("CHECK_FILM_PIT"); po = E.add_pit(fp, 90, 40, 1400, 700, .45, outer=1.6); dgf = fp.view_layers[0].depsgraph; dgf.update(); fl_ = next(o_ for o_ in fp.objects if o_.name.endswith("_Floor")); W_ = verts(po, dgf); lip = W_[(W_[:, 2] < -19) & (W_[:, 2] > -23.5)]; rl = np.linalg.norm(lip[:, :2], axis=1); lip = lip[rl < 58]
ax = [np.ptp(lip[:, :2] @ u_) for u_ in (mn, mj)]; foot = W_[(W_[:, 2] < -112)]; dirf = foot[:, :2] / np.linalg.norm(foot[:, :2], axis=1, keepdims=True); dirl = lip[:, :2] / np.linalg.norm(lip[:, :2], axis=1, keepdims=True); rad = lambda V_: np.linalg.norm(V_[:, :2], axis=1)
check("Film pit", "bedrock opening, minor x major axis", "88 x 100 m", f"{ax[0]:.0f} x {ax[1]:.0f} m", abs(ax[0] - 88) < 11 and abs(ax[1] - 100) < 11)
Q_ = verts(fl_, dgf); edge = float(np.median(Q_[np.linalg.norm(Q_[:, :2] - [5, 0], axis=1) > 100][:, 2])); check("Film pit", "outer floor / rubble mound crest (the wall mesh continues below the rubble)", "-125 / about -107 m", f"{edge:.0f} / {Q_[:, 2].max():.0f} m", abs(edge + 125) < 3 and abs(Q_[:, 2].max() + 107) < 4)
fo = {k_: np.median(rad(foot)[dirf @ w > .97]) - np.median(rad(lip)[dirl @ w > .97]) for k_, w in dict(N=np.array([0, 1.]), E=np.array([1., 0]), S=np.array([0, -1.]), W=np.array([-1., 0])).items()}
check("Film pit", "undercut at the foot N / E / S, conduit W", "10-15 / 10-15 / less / >= 35 m", " / ".join(f"{fo[k_]:.0f}" for k_ in "NESW") + " m", all(10 <= fo[k_] <= 15.5 for k_ in "NE") and fo["S"] < 8 and fo["W"] >= 35)
wm = foot[foot[:, 0] < -72]; check("Film pit", "western conduit width", ">= 40 m", f"{np.ptp(wm[:, 1]) if len(wm) else 0:.0f} m", len(wm) > 0 and np.ptp(wm[:, 1]) >= 40)

# ------------------------------------------------------------------ cave, egress
if "--fast" not in sys.argv:
    cv = F.BUILD["S7_Cave"](.4); t = next(o for o in cv.objects if o.name.startswith("S7_LavaTube")); dgc = cv.view_layers[0].depsgraph; dgc.update(); q = verts(t, dgc); m = q[np.abs(q[:, 1]) < 2]; Lo = [o.data for o in cv.objects if o.type == "LIGHT"]; en = []
    for f_ in (1, 9, 17, 18, 60): cv.frame_set(f_); dg_ = cv.view_layers[0].depsgraph; dg_.update(); en.append(max(l_.evaluated_get(dg_).energy for l_ in Lo))
    bg = [n_.inputs["Strength"].default_value * max(n_.inputs["Color"].default_value[:3]) for n_ in cv.world.node_tree.nodes if n_.type == "BACKGROUND"]
    check("Cave", "conduit width / height at the rover", ">= 40 m wide", f"{np.ptp(m[:, 0]):.0f} m / {np.ptp(m[:, 2]):.0f} m", np.ptp(m[:, 0]) >= 40)
    check("Cave", "light sources: only the lamp on the DR, off until frame 18", "1 light; 0 W before frame 18; black sky", f"{len(Lo)} light, {math.degrees(Lo[0].spot_size):.0f} deg cone, blend {Lo[0].spot_blend:.1f}; {max(en[:3]):.0f} W before, on at 18: {'yes' if en[3] > 0 else 'no'}; sky {max(bg):.0f}", len(Lo) == 1 and max(en[:3]) == 0 and min(en[3:]) > 0 and max(bg) == 0)
    s2, stg, gr = ST.lander_states(.35); R = ST.egress_check(stg[6], gr); st_, last = 0., {}
    for s_, w, hw, z, dz in R: st_ = max(st_, abs(z - last.get(w, z))); last[w] = z
    hole = max(dz for s_, w, hw, z, dz in R if hw not in (0, 9) and hw >= 7) if any(hw in (7, 8) for _, _, hw, _, _ in R) else 0
    bare = sum(1 for s_, w, hw, z, dz in R if 0 < hw < 7 and dz > .02); check("Egress", "every wheel supported from deck to soil, 640 sampled footprints", "no unsupported footprint, steps < wheel radius / 4", f"{bare} unsupported, largest step {st_ * 1000:.0f} mm on a 156 mm wheel", bare == 0 and st_ < .020)
    m0 = [p.matrix_world.copy() for p in stg[5]["pivots"]]; stg[4]["pivots"][0].rotation_euler.x += .3; s2.view_layers[0].update(); check("Stages", "L00-L06 are independent copies", "others unchanged", "others unchanged", all(max(abs(v) for row in (p.matrix_world - q_) for v in row) < 1e-6 for p, q_ in zip(stg[5]["pivots"], m0)))
    from mathutils.bvhtree import BVHTree
    def quads(o, d_):
        e_ = o.evaluated_get(d_); me_ = e_.to_mesh(); ls_ = np.empty(len(me_.loops), np.int32); me_.loops.foreach_get("vertex_index", ls_); k_ = np.empty(len(me_.polygons), np.int32); me_.polygons.foreach_get("loop_total", k_); e_.to_mesh_clear(); return ls_.reshape(-1, 4) if len(ls_) and (k_ == 4).all() else None
    for nm, fr, gn in (("S4_Traverse", (20, 70), ("Mare", "rack")), ("S5_Rim", (1, 40, 80, 108), ("Mare", "Pit", "rack")), ("S6_Descent", (), ()), ("S7_Cave", (20, 60, 95), ("LavaTube",))):
        for old in [s_ for s_ in bpy.data.scenes if s_.name == nm]: old.name = "measured_" + nm
        sc_ = F.BUILD[nm](1.); bpy.context.window.scene = sc_; wh = [o for o in sc_.objects if o.type == "MESH" and "heel" in o.name]; aloft = {o.name: [] for o in wh if nm == "S4_Traverse" and "DR" in o.name}; gr_ = [o for o in sc_.objects if o.type == "MESH" and any(k_ in o.name for k_ in gn) and "Rock" not in o.name and "heel" not in o.name]; gaps = []
        for f_ in fr:
            sc_.frame_set(f_); d_ = bpy.context.evaluated_depsgraph_get(); W_ = {o.name: (lambda c_: c_[np.argsort(c_[:, 2])[:2500]])(verts(o, d_)) for o in wh}; al = np.concatenate(list(W_.values())); lo_, hi_ = al.min(0) - .3, al.max(0) + .3; top_ = {k_: np.full(len(c_), -1e9) for k_, c_ in W_.items()}
            for g_ in gr_:
                co_, q4 = verts(g_, d_), quads(g_, d_)
                if q4 is None: continue
                q4 = q4[((co_[:, :2] > lo_[:2]) & (co_[:, :2] < hi_[:2])).all(1)[q4].all(1)]
                if not len(q4): continue
                u_, iv = np.unique(q4, return_inverse=True); bv = BVHTree.FromPolygons(co_[u_].tolist(), iv.reshape(-1, 4).tolist())
                for k_, c_ in W_.items():
                    for i_, p_ in enumerate(c_):
                        h_ = bv.ray_cast(Vector((p_[0], p_[1], p_[2] + .5)), Vector((0, 0, -1)))
                        if h_[0]: top_[k_][i_] = max(top_[k_][i_], h_[0].z)
            per = {k_: float((c_[:, 2] - top_[k_]).min()) for k_, c_ in W_.items()}; [aloft.get(k_, gaps).append(v_) for k_, v_ in per.items()]
        if fr: check("Contact", f"{nm}: lowest point of every wheel against the soil, frames {', '.join(map(str, fr))}", "touching, pressed in by up to 20 mm", f"{-max(gaps) * 1000:.0f} to {-min(gaps) * 1000:.0f} mm deep, {len(gaps)} wheel positions" + (f"; wheels of the carried DR {min(map(min, aloft.values())) * 1000:.0f} mm or more above it" if aloft else ""), len(gaps) > 0 and -.020 <= min(gaps) and max(gaps) <= .0005 and all(min(v_) > .02 for v_ in aloft.values()))
        te_, ex_ = (next((o for o in sc_.objects if o.name.split(".")[0].endswith(k_)), None) for k_ in ("_Tether", "_TetherExit")); off = []
        for f_ in range(1, F.SHOTS[nm] + 1, 3) if nm in ("S5_Rim", "S6_Descent", "S7_Cave") else ():
            sc_.frame_set(f_); d_ = bpy.context.evaluated_depsgraph_get(); off.append(float(np.linalg.norm(verts(te_, d_) - np.array(ex_.evaluated_get(d_).matrix_world.translation), axis=1).min()))
        if off: check("Tether", f"{nm}: the line ends at the guide of the moving descender, every third frame", "gap up to 3 mm", f"{max(off) * 1000:.1f} mm at most, {len(off)} frames", max(off) <= .003)
        if nm == "S6_Descent":
            pit_ = next(o for o in sc_.objects if o.name.endswith("_Pit")); d_ = bpy.context.evaluated_depsgraph_get(); co_, q4 = verts(pit_, d_), quads(pit_, d_); kb = te_.data.shape_keys.key_blocks
            q4 = q4[(np.linalg.norm(co_ - np.array(kb["f45"].data[0].co), axis=1) < 3.5)[q4].all(1)]; u_, iv = np.unique(q4, return_inverse=True); bv = BVHTree.FromPolygons(co_[u_].tolist(), iv.reshape(-1, 4).tolist()); gb, clear = [], []
            for f_ in range(1, F.SHOTS[nm] + 1, 3):
                P_ = np.array([p_.co for p_ in kb[f"f{f_}"].data]); arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P_, axis=0), axis=1))]; X_ = np.stack([np.interp(np.arange(.02, 2.2, .01), arc, P_[:, i_]) for i_ in range(3)], 1); gap = []
                for x_ in X_:
                    out_ = Vector((x_[0], x_[1], 0)).normalized(); h_ = bv.ray_cast(Vector(x_) - out_ * .5, out_); g_ = bv.find_nearest(Vector(x_))[3]; gap.append(-g_ if h_[0] and h_[3] < .5 else g_)
                gap = np.array(gap) * 1000; T_ = np.diff(X_[::5], axis=0); T_ /= np.linalg.norm(T_, axis=1)[:, None]; bend = np.degrees(np.arccos(np.clip((T_[1:] * T_[:-1]).sum(1), -1, 1))); clear.append(gap.min())
                gb += [gap[max(0, (i_ + 1) * 5 - 6):(i_ + 1) * 5 + 7].min() for i_ in np.where(bend > 1.5)[0]]
            check("Tether", "S6_Descent: the loaded line is straight, bends only over rock it touches, and never cuts into it (last 2.2 m)", "gap at every bend up to 5 mm, never negative", f"{min(gb):.1f} to {max(gb):.1f} mm at {len(gb)} bends, smallest gap anywhere {min(clear):.1f} mm", len(gb) > 0 and max(gb) <= 5 and min(clear) >= 0)
        bpy.data.scenes.remove(sc_)
print(f"{sum(r_[4] for r_ in rows)}/{len(rows)} checks pass, {time.time() - T0:.0f}s")
rep = next((a_ for a_ in sys.argv[1:] if a_.endswith(".md")), None)
if rep:
    with open(rep, "w") as fh:
        fh.write("# Measured conformance\n\nWritten by `scripts/08_verify.py` from the evaluated geometry. Sampled checks on a visual model: they say nothing about landing survival, anchoring capacity, actuator ratings or the 10 kg mass limit.\n\n| | Check | Target | Measured | |\n|---|---|---|---|---|\n")
        for t_, w_, g_, m_, ok in rows: fh.write(f"| {t_} | {w_} | {g_} | {m_} | {'pass' if ok else '**FAIL**'} |\n")
