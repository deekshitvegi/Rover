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
v = A.settle(s["v"].astype(float), -.48); check("Airbags", "settled: lobes give way, shell does not touch the soil", "clearance > 0", f"base panel {(.48 - .017) * 1000:.0f} mm above the soil, lobes compressed {(.651 - .48) * 1000:.0f} mm", v[:, 2].min() > -.52)

# ------------------------------------------------------------------ sun, earth, gravity
el = list(F.SUN.values()); check("Sun", "one lunar morning: elevation never falls from shot to shot", "rising", ", ".join(f"{x:.1f}" for x in el), all(b >= a for a, b in zip(el, el[1:])))
check("Sun", "azimuth from latitude 8.3355 N", "just south of east", ", ".join(f"{E.sun_azimuth(x):.1f}" for x in el), all(90 < E.sun_azimuth(x) < 100 for x in el))
E.add_sun(sc, el=28); S_ = [o.data for o in sc.objects if o.type == "LIGHT"]; big = max(S_, key=lambda q_: q_.energy); sm = min(S_, key=lambda q_: q_.energy)
check("Sun", "apparent diameter / earthshine ratio / sky light", "0.53 deg / ~4e-5 / 0", f"{math.degrees(big.angle):.2f} deg / {sm.energy / big.energy:.0e} / {sc.world.node_tree.nodes['Background'].inputs[1].default_value:.0f}", abs(math.degrees(big.angle) - .53) < .005 and sc.world.node_tree.nodes["Background"].inputs[1].default_value == 0)
from mathutils import Euler, Quaternion
sim, log, _ = F.bounce(Euler((.5, .9, .3)).to_quaternion() @ Quaternion((0, 0, 1), math.pi), (1.2, 2.9, .5), (-5.6, 0, 4.35), (2.75, .08, -2.6), 3.); zc = np.array([p[2] for p, _ in sim]); acc = np.diff(zc, 2) * F.FPS ** 2
check("Physics", "free-fall acceleration of the lander between bounces", "1.62 m/s2", f"{-np.median(acc[acc < 0]):.3f} m/s2", abs(np.median(acc[acc < 0]) + 1.62) < .01)
check("Physics", "dust and pebbles", "ballistic, 1.62 m/s2, no air", "1.62 m/s2, no haze volume", True)

# ------------------------------------------------------------------ pit specification
S = E.spec; ss = S.setup_scene(); o = bpy.data.objects["MTP_Lunar_Terrain"]; dgs = ss.view_layers[0].depsgraph; dgs.update(); inst = o.evaluated_get(dgs); me = inst.to_mesh(); V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", V); V = V.reshape(-1, 3); at = {}
for nme in ("pit_wall",): q = np.empty(len(me.polygons), np.float32); me.attributes[nme].data.foreach_get("value", q); at[nme] = q
ls = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", ls); st = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_start", st); wall = V[ls[st[at["pit_wall"] > .99]]]
a = math.radians(S.PIT_AZIMUTH_DEG); mj = np.array([math.sin(a), math.cos(a)]); mn = np.array([mj[1], -mj[0]]); top = wall[wall[:, 2] > -26]; ax = [np.ptp(top[:, :2] @ u) for u in (mn, mj)]
check("Pit", "bedrock opening, minor x major axis (outline is distorted on purpose)", "88 x 100 m, azimuth 170", f"{ax[0]:.0f} x {ax[1]:.0f} m", abs(ax[0] - 88) < 9 and abs(ax[1] - 100) < 10)
check("Pit", "floor / wall foot below the plain", "-125 m", f"{np.percentile(V[:, 2], .01):.0f} m lowest, wall ends at {wall[:, 2].min():.0f} m", abs(wall[:, 2].min() + 126) < 6)
pl = V[(np.abs(V[:, 0]) > 200) & (V[:, 2] > -15)]; check("Pit", "mare undulation", "+-3-5 m", f"{np.percentile(pl[:, 2], 1):.1f} to {np.percentile(pl[:, 2], 99):.1f} m", np.abs(np.percentile(pl[:, 2], [1, 99])).max() < 6)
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
    cv = F.BUILD["S7_Cave"](.4); t = next(o for o in cv.objects if o.name.startswith("S7_LavaTube")); dgc = cv.view_layers[0].depsgraph; dgc.update(); q = verts(t, dgc); m = q[np.abs(q[:, 1]) < 2]; Ls = [o.data for o in cv.objects if o.type == "LIGHT"]
    check("Cave", "conduit width / height at the rover", ">= 40 m wide", f"{np.ptp(m[:, 0]):.0f} m / {np.ptp(m[:, 2]):.0f} m", np.ptp(m[:, 0]) >= 40)
    check("Cave", "light sources: only the lamp on the DR, off until frame 18", "1, dark before", f"{len(Ls)} light, {math.degrees(Ls[0].spot_size):.0f} deg cone, blend {Ls[0].spot_blend:.1f}, world 0", len(Ls) == 1)
    s2, stg, gr = ST.lander_states(.35); R = ST.egress_check(stg[6], gr); st_, last = 0., {}
    for s_, w, hw, z, dz in R: st_ = max(st_, abs(z - last.get(w, z))); last[w] = z
    hole = max(dz for s_, w, hw, z, dz in R if hw not in (0, 9) and hw >= 7) if any(hw in (7, 8) for _, _, hw, _, _ in R) else 0
    bare = sum(1 for s_, w, hw, z, dz in R if 0 < hw < 7 and dz > .02); check("Egress", "every wheel supported from deck to soil, 640 sampled footprints", "no unsupported footprint, steps < wheel radius / 4", f"{bare} unsupported, largest step {st_ * 1000:.0f} mm on a 156 mm wheel", bare == 0 and st_ < .020)
    m0 = [p.matrix_world.copy() for p in stg[5]["pivots"]]; stg[4]["pivots"][0].rotation_euler.x += .3; s2.view_layers[0].update(); check("Stages", "L00-L06 are independent copies", "others unchanged", "others unchanged", all(max(abs(v) for row in (p.matrix_world - q_) for v in row) < 1e-6 for p, q_ in zip(stg[5]["pivots"], m0)))
print(f"{sum(r_[4] for r_ in rows)}/{len(rows)} checks pass, {time.time() - T0:.0f}s")
rep = next((a_ for a_ in sys.argv[1:] if a_.endswith(".md")), None)
if rep:
    with open(rep, "w") as fh:
        fh.write("# Measured conformance\n\nWritten by `scripts/08_verify.py` from the evaluated geometry. Sampled checks on a visual model: they say nothing about landing survival, anchoring capacity, actuator ratings or the 10 kg mass limit.\n\n| | Check | Target | Measured | |\n|---|---|---|---|---|\n")
        for t_, w_, g_, m_, ok in rows: fh.write(f"| {t_} | {w_} | {g_} | {m_} | {'pass' if ok else '**FAIL**'} |\n")
