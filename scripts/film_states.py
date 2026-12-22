"""The three plan scenes: CONOPS_R5_Lander_States (L00-L06), CONOPS_R5_Overview_TetraLander, CONOPS_R5_Closed_Cave.
Every stage is an independent copy with its own transforms and cloth; only unchanged hardware meshes are shared."""
import math
import bpy, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import film_env as E, film_assets as A, film_shots as F

SHELL_UP = .088                    # base plate above the soil once the bags are retracted
DECK = .031                        # wheel contact height on the base deck
OPEN = (A.EGRESS_ANGLE, 2.0, 2.0)  # flat-out petals; petal A lies down to the ground
STAGES = ("L00_Arrival", "L01_Settled", "L02_Deflated", "L03_Retracted", "L04_Opening", "L05_Open", "L06_Egress")


class Support:
    """what a wheel stands on: lander decks where there are any, soil elsewhere"""
    def __init__(self, sc, gr, objs):
        dg = sc.view_layers[0].depsgraph; dg.update(); V, P, n = [], [], 0
        for o in objs:
            M = o.matrix_world; V += [M @ v.co for v in o.data.vertices]; P += [[i + n for i in p.vertices] for p in o.data.polygons]; n += len(o.data.vertices)
        self.bvh, self.gr = BVHTree.FromPolygons(V, P), gr
    def hit(self, x, y):
        g = self.gr.z(x, y); h = self.bvh.ray_cast(Vector((x, y, g + .9)), Vector((0, 0, -1))); return (h[0].z, True) if h[0] and h[0].z > g else (g, False)
    def z(self, x, y): return self.hit(x, y)[0]


def add_rover(c, L, name, s=None, sup=None):
    r = A.build_pr(c, name + "_PR"); root = r["root"]
    if s is None: root.parent = L["root"]; root.location = (0, 0, DECK); root.rotation_euler = (0, 0, math.pi); return r
    head = L["root"].rotation_euler.z + math.pi; F.drive(r, sup, Vector((L["root"].location.x, L["root"].location.y, 0)), head, lambda f: s, (1,), sink=0.); return r


def decks(L, name): return [o for o in L["coll"].objects if o.type == "MESH" and ("Petal_A" in o.name or "_Base" in o.name or "Apron" in o.name or "APRON" in o.name or "FLAP" in o.name)]


def stage(sc, gr, k, x, y, yaw, egress=1.02):
    """one stage of the landing sequence, k = 0..6"""
    nm = f"{sc.name[:9]}_{STAGES[k]}"; c = F.subcoll(sc, STAGES[k]); z = float(np.mean([gr.z(x + a, y + b) for a in (-.4, 0, .4) for b in (-.4, 0, .4)])); tag = f"{sc.name.split('_')[-1]}_{STAGES[k][:3]}"
    L = A.build_lander(c, tag, bags="retracted" if k >= 3 else "none"); L["coll"] = c; root = L["root"]; root.rotation_euler = (0, 0, yaw); up = SHELL_UP
    if k in (0, 1):
        lo = -.651; up = -lo + .45 if k == 0 else -lo - .17                                   # just above the ground / settled on the compressed lobes
        for i in range(4): o = bpy.data.objects.new(f"{tag}_BAG_{'ABC'[i] if i < 3 else 'BASE'}", A.inflated_bags(face=i, ground=None if k == 0 else -up)); c.objects.link(o); o.parent = root
    if k == 2:
        for i in range(4): o = bpy.data.objects.new(f"{tag}_BAG_{'ABC'[i] if i < 3 else 'BASE'}_deflated", A.retracted_bag(i, 1.75, False)); c.objects.link(o); o.parent = L["pivots"][i] if i < 3 else L["base"].parent
        up = .115
    root.location = (x, y, z + up); ang = (A.CLOSED,) * 3 if k < 4 else (75, 62, 50) if k == 4 else OPEN
    for pv, a in zip(L["pivots"], ang): pv.rotation_euler.x = math.radians(a)
    A.deploy(L, 1. if k == 6 else 0.)
    if k == 6: sc.view_layers[0].update(); L["support"] = Support(sc, gr, decks(L, tag)); L["rover"] = add_rover(c, L, tag, egress, L["support"])
    else: L["rover"] = add_rover(c, L, tag)
    L["rover"]["root"].name = f"{tag}_PAYLOAD_TRAVEL_ROOT"; return L


def lander_states(q=1.0):
    nm = "CONOPS_R5_Lander_States"; F.SHOTS[nm] = 7
    try: sc = F.begin(nm)
    finally: del F.SHOTS[nm]
    x0, y0 = F.flat_spot(*F.polar(20, 260).to_2d(), 30, 7.5); g = E.add_ground(sc, x0, y0, int(1500 * q), .022 / q); gr = E.Ground(sc, g, x0, y0, 16); out = []
    pos = [(-7.2, 5.2), (-2.4, 5.6), (2.0, 5.6), (6.0, 5.2), (-5.0, -.6), (.2, -1.2), (5.4, -1.2)]                        # sealed stages behind, opening and egress in front
    for k, (dx, dy) in enumerate(pos): out.append(stage(sc, gr, k, x0 + dx, y0 + dy, math.radians((25, 25, 25, 25, 35, 35, 50)[k])))
    E.add_rocks(sc, g, "Pebbles", 6, .02, .10, x0, y0, 16, 3, .3, 52); E.add_rocks(sc, g, "Stones", .25, .10, .7, x0, y0, 70, 5, .3, 53, clear=11)
    zc = gr.z(x0, y0); cams = (("Cam_All", 32, (1.4, -14.0, 5.6), (-.2, 1.6, .55)), ("Cam_L00", 45, (-10.4, -1.6, 1.5), (-7.2, 5.2, 1.05)), ("Cam_L01", 45, (-1.3, -1.0, 1.1), (-2.4, 5.6, .75)), ("Cam_L02_L03", 45, (3.4, -1.6, 1.7), (4.0, 5.4, .75)), ("Cam_L04", 40, (-7.6, -5.2, 1.6), (-5.0, -.6, .55)), ("Cam_L05", 40, (1.6, -5.9, 2.0), (.2, -1.2, .15)), ("Cam_L06", 40, (9.0, -4.9, 1.5), (6.1, -1.9, .10)))
    for i, (n_, lens, p, t) in enumerate(cams):
        cam = E.camera(sc, n_, lens); cam.location = (x0 + p[0], y0 + p[1], zc + p[2]); E.look(cam, Vector((x0 + t[0], y0 + t[1], zc + t[2]))); m = sc.timeline_markers.new(n_, frame=i + 1); m.camera = cam
    sc.camera = bpy.data.objects[next(o.name for o in sc.objects if o.name.startswith("Cam_All"))]; sc["stages"] = ", ".join(STAGES); return sc, out, gr


def egress_check(L, gr, step=.02):
    """drive the parent rover from the deck to the soil and look under every wheel. returns rows (s, wheel, on hardware, z, lateral tilt over the wheel width)"""
    sup = L["support"]; root = L["root"]; head = root.rotation_euler.z + math.pi; d = Vector((-math.sin(head), math.cos(head), 0)); n = Vector((math.cos(head), math.sin(head), 0)); O = Vector((root.location.x, root.location.y, 0)); rows = []
    for s in np.arange(0, 3.2, step):
        for w, sx, fy in (("FL", 1, 1), ("RL", 1, -1), ("FR", -1, 1), ("RR", -1, -1)):
            p = O + d * (s + fy * A.PR_WB) + n * sx * A.PR_TX; h = [sup.hit(*(p + n * e + d * f).to_2d()) for e in (-A.PR_W / 2, 0, A.PR_W / 2) for f in (-.02, 0, .02)]; rows.append((s, w, sum(b for _, b in h), max(z for z, _ in h), max(z for z, _ in h) - min(z for z, _ in h)))
    return rows


def overview(q=1.0):
    """anchoring and descent in front, traverse and landing stages behind. Every group is a different time, so only the anchored rover and its own descender share a cable"""
    nm = "CONOPS_R5_Overview_TetraLander"; F.SHOTS[nm] = 1
    try: sc = F.begin(nm)
    finally: del F.SHOTS[nm]
    O = F.OUT * F.RIM_R; head = math.radians(-F.RIM_AZ); W = lambda o, t, h=0.: O + F.OUT * o + F.TAN * t + Vector((0, 0, h))
    g = E.add_ground(sc, *W(5, 0).to_2d(), int(1900 * q), .012 / q, cut=1.24); E.add_pit(sc, 90 - F.RIM_AZ, 0, int(1900 * q), int(900 * q), .10 / q, outer=1.30, bench=1.4); sc.cycles.diffuse_bounces = 2; G = E.Ground(sc, g, *W(12, 0).to_2d(), 44)
    c = F.subcoll(sc, "PR_Anchor"); r = A.build_pr(c, "OV_PR_ANCHOR", with_dr=False); mods = F.tracks(sc, g, G, O, head, -.55, 3.4, .006 / max(q, .5), Depth=.0080, Berm=.0022); F.drive(r, G, O, head, lambda f: 0., (1,))
    for ob, md in mods: md[F.ident(md, "Progress")] = 9.
    s = 2.3; P = W(-s, 0); c = F.subcoll(sc, "DR_Descent"); D = A.build_dr(c, "OV_DR", left=199. - s); a = G.z(*W(-s - .1, 0).to_2d()); b = G.z(*W(-s + .16, 0).to_2d()); D["root"].location = (P.x, P.y, G.z(P.x, P.y) + A.DR_R - .005); D["root"].rotation_euler = (math.atan((a - b) / .26), 0, math.radians(-(F.RIM_AZ + 180))); sc.view_layers[0].update()
    e = D["exit"].matrix_world.translation; aw = r["root"].location + r["root"].rotation_quaternion @ Vector((0, -.199, A.PR_R + .052)); K = 160; L = [aw.lerp(e, i / (K - 1)) for i in range(K)]; zz = np.array([G.z(p.x, p.y) for p in L]) + .003; h = np.maximum([p.z for p in L], zz); h[0], h[-1] = aw.z, e.z
    for _ in range(4000): h[1:-1] = np.maximum(zz[1:-1], .5 * (h[:-2] + h[2:]))
    F.tether(sc, "OV_Tether", [(p.x, p.y, z) for p, z in zip(L, h)])
    c = F.subcoll(sc, "PR_Traverse"); T0 = W(4.3, -4.6); hd = head + math.pi - .75; r2 = A.build_pr(c, "OV_PR_TRAVERSE"); mods = F.tracks(sc, g, G, T0, hd, -5.5, .4, .008 / max(q, .5)); F.drive(r2, G, T0, hd, lambda f: 0., (1,))
    for ob, md in mods: md[F.ident(md, "Progress")] = A.PR_WB
    for k, o, t, yaw in ((6, 7.6, -9.6, 2.4), (4, 6.0, -15.5, .5), (1, 18.0, -5.0, .2), (0, 25.0, -4.6, .9)):
        S_ = stage(sc, G, k, *W(o, t).to_2d(), yaw)
        if k == 0: S_["root"].location.z += 1.5; S_["root"].rotation_euler = (.5, .35, yaw)
    p = W(1, 0); E.add_rocks(sc, g, "Pebbles", 45, .008, .05, p.x, p.y, 8, 3, .3, 62); E.add_rocks(sc, g, "Stones", .8, .05, .5, p.x, p.y, 50, 5, .3, 63, clear=6); E.add_rocks(sc, g, "Boulders", .008, .5, 3., p.x, p.y, 400, 5, .3, 64, clear=14)
    zp = G.z(O.x, O.y); cam = E.camera(sc, "Overview_Cam", 19); cam.location = W(-3.9, 2.3, zp + 1.5); E.look(cam, W(.2, -1.55, zp - .30)); return sc


def closed_cave():
    """the cave scene of the plan is the last shot under its plan name (linked copy: same objects, own scene settings)"""
    sc = bpy.data.scenes["S7_Cave"].copy(); sc.name = "CONOPS_R5_Closed_Cave"; sc.frame_set(60); return sc
