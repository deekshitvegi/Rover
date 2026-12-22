"""The seven shots of the film. Each shot is its own scene; frames are local (1..N)."""
import math, os
import bpy, numpy as np
from mathutils import Vector, Matrix, Quaternion, Euler
from PIL import Image
import film_env as E, film_assets as A
from film_env import GN, MT, META

FPS = 24
SHOTS = {"S1_Abyss": 130, "S2_Arrival": 118, "S3_Opening": 130, "S4_Traverse": 96, "S5_Rim": 110, "S6_Descent": 86, "S7_Cave": 98}
TRAVERSE_AZ = 278.0                              # S4 traverse, on the western approach: driving into the morning sun, raking light
EXPOSURE = dict.fromkeys(SHOTS, .45); EXPOSURE.update(S1_Abyss=.80, S2_Arrival=.70, S5_Rim=.45, S7_Cave=.58)      # stops, applied in colour management
SUN = dict(S1_Abyss=22.0, S2_Arrival=22.0, S3_Opening=22.4, S4_Traverse=23.0, S5_Rim=28.0, S6_Descent=28.4)      # one lunar morning: the sun climbs 0.5 deg an hour, azimuth follows from latitude
STATION = 332.84, 73.7                       # where the parent rover parks in S5: the most level spot near the tether azimuth (4 cm rms over 5 x 3 m)
RIM_AZ, RIM_R = 335.0, 72.9                      # tether station on the north-western rim: level, sunlit ground, and its wall gets raking morning sun
polar = lambda az, r: Vector((math.sin(math.radians(az)) * r, math.cos(math.radians(az)) * r, 0))
OUT = polar(RIM_AZ, 1.0); TAN = Vector((OUT.y, -OUT.x, 0))          # radial outward, clockwise tangent


# ------------------------------------------------------------------ animation helpers
def key(ob, path, frames, interp="BEZIER", index=-1):
    """frames = {frame: value}"""
    for f, v in frames.items():
        if path.startswith("["): ob[path[2:-2]] = v
        else:
            if index >= 0: getattr(ob, path)[index] = v
            else: setattr(ob, path, v)
        ob.keyframe_insert(path, frame=f, index=index)
    for fc in ob.animation_data.action.fcurves:
        if fc.data_path == path and (index < 0 or fc.array_index == index):
            for k in fc.keyframe_points:
                k.interpolation = interp
                if interp == "BEZIER": k.handle_left_type = k.handle_right_type = "AUTO_CLAMPED"
            fc.update()


def shake(ob, amp, scale, seed=0):
    for fc in ob.animation_data.action.fcurves:
        if fc.data_path == "location":
            m = fc.modifiers.new("NOISE"); m.strength, m.scale, m.phase, m.depth = amp, scale, seed + 37.3 * fc.array_index, 1


def rig_cam(sc, lens, locs, tgts, fstop=None, focus=None, shk=(.004, 26)):
    cam = E.camera(sc, sc.name + "_Cam", lens, fstop); t = A.empty(sc.collection, sc.name + "_CamTarget", size=.2)
    key(cam, "location", {f: Vector(v) for f, v in locs.items()}); key(t, "location", {f: Vector(v) for f, v in tgts.items()})
    if shk: shake(cam, shk[0], shk[1], 3); shake(t, shk[0] * 1.6, shk[1] * .8, 11)
    c = cam.constraints.new("TRACK_TO"); c.target, c.track_axis, c.up_axis = t, "TRACK_NEGATIVE_Z", "UP_Y"
    if fstop: cam.data.dof.focus_object = focus or t
    return cam, t


def subcoll(sc, name):
    c = bpy.data.collections.new(f"{sc.name}_{name}"); sc.collection.children.link(c); return c


def flat_spot(x, y, search, r, px=.6):
    """flattest sunlit place near (x, y) judged from the metre-scale crater map; crater floors are not used"""
    az = math.radians(E.sun_azimuth(22.)); far = np.arange(3., 60., .8); ring = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    m = META["meso_h"]; n = m["px"]; h = np.asarray(Image.open(os.path.join(E.TEX, "meso_h.png")))[::-1].astype(np.float32) / 65535 * (m["hi"] - m["lo"])
    k = int(r / m["tile"] * n); best = (1e9, x, y)
    for dx in np.arange(-search, search + .1, px):
        for dy in np.arange(-search, search + .1, px):
            i = int(((y + dy + 301) / m["tile"] % 1) * n); j = int(((x + dx + 118) / m["tile"] % 1) * n)
            w = h[np.ix_(np.arange(i - k, i + k + 1) % n, np.arange(j - k, j + k + 1) % n)]
            at = lambda u, v_: h[(((y + dy + v_ + 301) / m["tile"] % 1) * n).astype(int), (((x + dx + u + 118) / m["tile"] % 1) * n).astype(int)]
            c0 = w.mean(); rise = max(((at(far * math.sin(az) + s * r * math.cos(az), far * math.cos(az) - s * r * math.sin(az)) - c0) / far).max() for s in (-1., 0., 1.))
            v = w.std() + .004 * math.hypot(dx, dy) + .25 * max(0., at(14 * np.cos(ring), 14 * np.sin(ring)).mean() - c0 - .10) + 5. * max(0., rise - .24)        # sun at 22 deg = slope 0.40
            if v < best[0]: best = (v, x + dx, y + dy)
    return best[1], best[2]


# ------------------------------------------------------------------ dust: analytic ballistic grains, g = 1.62
def dust_group():
    ng = bpy.data.node_groups.get("Film_Ballistic_Dust_GN")
    if ng: return ng
    T = GN("Film_Ballistic_Dust_GN", {"Ground Z": 0., "Gravity": 1.62, "Material": bpy.data.materials["Film_Dust"]}); I = T.i
    age = T.sub(T.node("GeometryNodeInputSceneTime").outputs["Seconds"], T.named("t0"))
    v = T.named("v0", "FLOAT_VECTOR"); g = T.cxyz(0., 0., T.mul(I["Gravity"], -1.))
    off = T.vec("ADD", T.vec("SCALE", v, scale=age), T.vec("SCALE", g, scale=T.mul(age, age, .5)))
    geo = T.store(T.store(T.gi.outputs[0], "age", age), "velocity", T.vec("ADD", v, T.vec("SCALE", g, scale=age)), "FLOAT_VECTOR")
    geo = T.node("GeometryNodeSetPosition", {"Geometry": geo, "Offset": off})
    z = T.xyz(T.pos())[2]
    dead = T.node("FunctionNodeBooleanMath", {0: T.math("LESS_THAN", T.named("age"), 0.), 1: T.math("LESS_THAN", z, T.math("ADD", T.named("zg"), -.004))}, operation="OR")
    geo = T.node("GeometryNodeDeleteGeometry", {"Geometry": geo, "Selection": dead}, domain="POINT")
    pts = T.node("GeometryNodeMeshToPoints", {"Mesh": geo, "Radius": T.named("rad")})
    return T.finish(T.node("GeometryNodeSetMaterial", {"Geometry": pts, "Material": I["Material"]}))


def ejecta_group():
    """one vertex per airbag contact (time, penetration, velocity) -> an ejecta curtain: 30-45 deg, fast at the footprint edge, slow outside"""
    ng = bpy.data.node_groups.get("Film_Ejecta_Source_GN")
    if ng: return ng
    T = GN("Film_Ejecta_Source_GN", {"Grains": 1000000, "Speed": 1.05, "Grain Radius": .0013, "Lobe Radius": .43}); I = T.i
    rnd = lambda k, a=0., b=1.: T.out(T.node("FunctionNodeRandomValue", {2: a, 3: b, "Seed": k}, data_type="FLOAT"), "Value")
    nrm = lambda k: T.mul(T.sub(T.add(rnd(k), rnd(k + 1), rnd(k + 2)), 1.5), 2.)                                       # ~ unit normal
    g = T.node("GeometryNodeMeshToPoints", {"Mesh": T.gi.outputs[0], "Radius": .001})
    g = T.node("GeometryNodeDuplicateElements", {"Geometry": g, "Amount": T.mul(T.named("share"), I["Grains"])}, domain="POINT").outputs[0]
    A_ = lambda n: T.named(n)
    x = T.math("POWER", rnd(1), .6); th = rnd(2, 0., math.tau); vz = A_("vz"); key_ = A_("key")
    sn = lambda k, m: T.math("SINE", T.math("MULTIPLY_ADD", th, float(k), T.mul(key_, m)))
    ray = T.math("MINIMUM", T.math("MAXIMUM", T.add(.86, T.mul(sn(5, 1.), .26), T.mul(sn(13, 2.3), .22), T.mul(sn(29, 4.1), .18)), .12), 1.6)
    el = T.math("RADIANS", T.math("MINIMUM", T.math("MAXIMUM", T.add(34., T.mul(x, -9.), T.mul(sn(7, 3.1), 6.), T.mul(nrm(10), 5.)), 9.), 58.))
    sp = T.mul(T.add(vz, .5), I["Speed"], T.sub(1.05, T.mul(x, .82)), ray, T.add(.80, T.mul(T.math("COSINE", T.sub(th, T.math("ARCTAN2", A_("vy"), A_("vx")))), .42)), T.math("EXPONENT", T.mul(nrm(20), .16)))
    c, s = T.math("COSINE", th), T.math("SINE", th); h = T.mul(T.math("COSINE", el), sp)
    r0 = T.add(T.math("SQRT", T.math("MAXIMUM", T.mul(A_("pen"), I["Lobe Radius"], 2.), .004)), .02, T.mul(x, .16))
    big = T.math("LESS_THAN", rnd(30), .0006); rad = T.mix("FLOAT", big, T.add(I["Grain Radius"], T.mul(T.math("POWER", rnd(31), 4.), .0024)), T.add(.0025, T.mul(T.math("POWER", rnd(32), 3.), .006)))
    P_ = T.cxyz(T.mul(c, r0), T.mul(s, r0), .003); v = T.cxyz(T.add(T.mul(c, h), T.mul(A_("vx"), .30)), T.add(T.mul(s, h), T.mul(A_("vy"), .30)), T.mul(T.math("SINE", el), sp))
    g = T.store(T.store(T.store(g, "v0", v, "FLOAT_VECTOR"), "rad", rad), "t0", T.add(T.named("t0"), rnd(33, 0., .02)))
    g = T.node("GeometryNodeSetPosition", {"Geometry": g, "Offset": P_})
    return T.finish(T.node("GeometryNodePointsToVertices", {"Points": g}))


def dent_group():
    """footprints pressed by the bags: one vertex per lobe contact (t0, pen); those made before "Until" exist"""
    ng = bpy.data.node_groups.get("Film_Bag_Footprint_GN")
    if ng: return ng
    T = GN("Film_Bag_Footprint_GN", {"Depth": .020, "Lobe Radius": .43, "Until": 99.}); I = T.i
    T.ng.interface.new_socket("Contacts", in_out="INPUT", socket_type="NodeSocketObject"); con = next(o for o in T.gi.outputs if o.name == "Contacts")
    c = T.node("GeometryNodeObjectInfo", {"Object": con}, transform_space="RELATIVE").outputs["Geometry"]
    c = T.node("GeometryNodeDeleteGeometry", {"Geometry": c, "Selection": T.math("GREATER_THAN", T.named("t0"), I["Until"])}, domain="POINT").outputs[0]
    flat = T.vec("MULTIPLY", T.pos(), (1, 1, 0)); c = T.node("GeometryNodeSetPosition", {"Geometry": c, "Position": flat}); n_ = T.out(T.node("GeometryNodeAttributeDomainSize", {"Geometry": c}, component="MESH"), "Point Count")
    i = T.node("GeometryNodeSampleNearest", {"Geometry": c, "Sample Position": flat}, domain="POINT").outputs[0]
    sam = lambda v, ty: T.out(T.node("GeometryNodeSampleIndex", {"Geometry": c, "Value": v, "Index": i}, data_type=ty, domain="POINT"), "Value")
    P_, pen = sam(T.pos(), "FLOAT_VECTOR"), sam(T.named("pen"), "FLOAT")
    nz = T.sub(T.node("ShaderNodeTexNoise", {"Vector": flat, "Scale": 7., "Detail": 5.}).outputs[0], .5); d = T.math("ADD", T.vec("DISTANCE", flat, P_).outputs["Value"], T.mul(nz, .09))
    r0 = T.math("MINIMUM", T.mul(T.math("SQRT", T.mul(pen, I["Lobe Radius"], 2.)), .92), .46); k = T.mul(I["Depth"], T.math("MINIMUM", T.mul(pen, 4.), 1.))
    w = T.maprange(T.math("DIVIDE", d, r0), .74, 1.0, 1, 0, interp="SMOOTHSTEP"); rim = T.math("EXPONENT", T.mul(T.math("POWER", T.math("DIVIDE", T.sub(d, T.mul(r0, 1.10)), .050), 2.), -1.))
    g = T.node("GeometryNodeSetPosition", {"Geometry": T.gi.outputs[0], "Selection": T.math("GREATER_THAN", n_, 0.), "Offset": T.cxyz(0., 0., T.mul(k, T.add(T.mul(w, -1.), T.mul(rim, T.math("ADD", .38, T.mul(nz, 1.1))))))})
    return T.finish(T.store(g, "disturbed", T.mul(T.math("GREATER_THAN", n_, 0.), T.math("MINIMUM", T.mul(pen, 8.), 1.), T.maprange(T.math("DIVIDE", d, r0), .95, 1.35, .8, 0, interp="SMOOTHSTEP"))))


def dust_material():
    if not bpy.data.materials.get("Film_Dust"):
        T = MT("Film_Dust"); T.done(E.matte(T, (.215, .203, .188, 1), T.node("ShaderNodeNewGeometry").outputs["Normal"]))
    return bpy.data.materials["Film_Dust"]


def add_dust(sc, name, p, v, t0, rad, zg):
    dust_material()
    me = bpy.data.meshes.new(name); me.vertices.add(len(p)); me.vertices.foreach_set("co", np.asarray(p, np.float32).ravel())
    me.attributes.new("v0", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.asarray(v, np.float32).ravel())
    for k, a in (("t0", t0), ("rad", rad), ("zg", zg)): me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", np.asarray(a, np.float32))
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); md = ob.modifiers.new("Ballistic", "NODES"); md.node_group = dust_group()
    for it in md.node_group.interface.items_tree:
        if it.item_type == "SOCKET" and it.in_out == "INPUT" and it.name == "Material": md[it.identifier] = bpy.data.materials["Film_Dust"]
    return ob


# ------------------------------------------------------------------ rigid body: 24 airbag lobes on lunar soil
def bounce(q0, w0, p0, v0, T_end, dt=1 / 1200, k_m=66., zeta=.36, mu=.55, g=1.62, R=.43):
    """returns per-frame centre / quaternion and the contact log. mass-normalised spring-damper lobes"""
    Cn, _, C = A.lobe_centres(); L = Cn - C; I_m = .52                                     # inertia / mass (m^2)
    p, v, w, q = np.array(p0, float), np.array(v0, float), np.array(w0, float), Quaternion(q0)
    out, log = [], []; n = int(T_end / dt); c = 2 * zeta * math.sqrt(k_m)
    for i in range(n + 1):
        M = np.array(q.to_matrix()); r = L @ M.T; z = p[2] + r[:, 2] - R; pen = np.clip(-z, 0, None)
        if i % round(1 / (FPS * dt)) == 0: out.append((p.copy(), q.copy()))
        F, tq = np.array([0, 0, -g]), np.zeros(3)
        for j in np.nonzero(pen)[0]:
            rc = r[j] - np.array([0, 0, R - pen[j]]); vc = v + np.cross(w, rc)
            fn = max(0., k_m * pen[j] / (1 + .7 * (pen > 0).sum()) * 1.7 - c * vc[2] / max(1, (pen > 0).sum() ** .5)); vt = vc[:2]; s = np.linalg.norm(vt)
            ft = -mu * fn * vt / max(s, .12); f = np.array([ft[0], ft[1], fn]); F = F + f; tq = tq + np.cross(rc, f)
            if i % 12 == 0: log.append((i * dt, p[0] + rc[0], p[1] + rc[1], pen[j], vc[2], vt[0], vt[1]))
        v = v + F * dt; w = w + tq / I_m * dt; w *= 1 - .05 * dt; p = p + v * dt
        a = np.linalg.norm(w) * dt
        if a > 1e-9: q = (Quaternion(Vector(w / np.linalg.norm(w)), a) @ q).normalized()
    return out, np.array(log), C


def squash_group():
    """soft-soil contact: anything below the ground flattens and bulges outward"""
    ng = bpy.data.node_groups.get("Film_Airbag_Contact_GN")
    if ng: return ng
    T = GN("Film_Airbag_Contact_GN", {"Ground Z": 0., "Softness": .035}); I = T.i
    s = T.ng.interface.new_socket("Driver", in_out="INPUT", socket_type="NodeSocketObject"); drv = next(o for o in T.gi.outputs if o.name == "Driver")
    oi = T.node("GeometryNodeObjectInfo", {"Object": drv}, transform_space="RELATIVE")
    g = T.node("GeometryNodeTransform", {"Geometry": T.gi.outputs[0], "Translation": oi.outputs["Location"], "Rotation": oi.outputs["Rotation"]})
    p = T.pos(); x = T.xyz(p); d = T.sub(x[2], I["Ground Z"])
    st = T.node("GeometryNodeAttributeStatistic", {"Geometry": g, "Attribute": d}, data_type="FLOAT")
    pen = T.math("MAXIMUM", T.mul(T.out(st, "Min"), -1.), 0.)
    # the lowest 0.75 m of the bag is compressed: a third of the travel is taken up gradually, the rest ends in a broad flat footprint
    up = T.maprange(d, -.02, .75, 1, 0, interp="SMOOTHSTEP"); d2 = T.math("ADD", d, T.mul(pen, up, .35))
    k = I["Softness"]; sp = T.mul(k, T.math("LOGARITHM", T.math("ADD", 1., T.math("EXPONENT", T.math("MINIMUM", T.math("DIVIDE", d2, k), 40.))), math.e))
    z = T.math("ADD", I["Ground Z"], T.math("SUBTRACT", T.mix("FLOAT", T.math("GREATER_THAN", d2, .6), sp, d2), .010))
    # displaced gas swells the flanks just above the footprint
    c = T.xyz(oi.outputs["Location"]); rx, ry = T.sub(x[0], c[0]), T.sub(x[1], c[1])
    w = T.mul(T.math("EXPONENT", T.mul(T.math("POWER", T.math("DIVIDE", T.sub(d2, .16), .20), 2.), -1.)), pen, .42)
    g = T.node("GeometryNodeSetPosition", {"Geometry": g, "Position": T.cxyz(T.math("ADD", x[0], T.mul(rx, w)), T.math("ADD", x[1], T.mul(ry, w)), z)})
    return T.finish(g)


# ------------------------------------------------------------------ wheel tracks (animated strips let into the soil)
def track_group():
    ng = bpy.data.node_groups.get("Film_Wheel_Track_GN")
    if ng: return ng
    T = GN("Film_Wheel_Track_GN", {"Progress": 0., "Half Width": .028, "Depth": .0085, "Berm": .0034, "Cleat Pitch": .0204}); I = T.i
    u, v = T.named("u"), T.named("v")
    n = T.node("ShaderNodeTexNoise", {"Vector": T.pos(), "Scale": 95., "Detail": 4.}).outputs[0]; n2 = T.node("ShaderNodeTexNoise", {"Vector": T.pos(), "Scale": 22., "Detail": 3.}).outputs[0]
    on = T.maprange(T.sub(I["Progress"], u), -.004, .016, 0, 1, interp="SMOOTHSTEP")
    a = T.math("ABSOLUTE", v); hw = T.math("ADD", I["Half Width"], T.mul(T.sub(n, .5), .008))
    bed = T.maprange(T.sub(a, hw), -.004, .003, 1, 0, interp="SMOOTHSTEP")
    ph = T.math("DIVIDE", T.math("ADD", u, T.mul(a, .36)), I["Cleat Pitch"]); saw = T.math("PINGPONG", ph, .5)
    cleat = T.mul(T.maprange(saw, .0, .16, 1, 0, interp="SMOOTHSTEP"), T.maprange(a, .001, .004, .3, 1), T.maprange(n2, .35, .6, .45, 1.1))
    berm = T.mul(T.math("EXPONENT", T.mul(T.math("POWER", T.math("DIVIDE", T.sub(a, T.math("ADD", hw, .007)), .007), 2.), -1.)), T.mul(I["Berm"], T.math("ADD", 1., T.mul(T.sub(n, .42), 4.6))))
    dz = T.mul(on, T.add(T.mul(bed, T.mul(T.add(1., T.mul(T.sub(n, .5), .5)), I["Depth"], -1.)), T.mul(bed, cleat, I["Depth"], -.42), berm))
    # flatten existing micro relief under the wheel
    zf = T.mul(on, bed, T.sub(T.named("zs"), T.xyz(T.pos())[2]), .85)
    g = T.node("GeometryNodeSetPosition", {"Geometry": T.gi.outputs[0], "Offset": T.cxyz(0., 0., T.math("ADD", dz, zf))})
    return T.finish(T.store(g, "disturbed", T.mul(on, T.math("MAXIMUM", T.mul(bed, T.maprange(n2, .3, .7, .75, 1.)), T.mul(T.maprange(T.sub(a, hw), .004, .034, 1, 0, interp="SMOOTHSTEP"), .55)))))          # turned-up soil is darker than the weathered surface


def cut_group():
    ng = bpy.data.node_groups.get("Film_Cut_Rect_GN")
    if ng: return ng
    T = GN("Film_Cut_Rect_GN", {"X": 0., "Y": 0., "Heading": 0., "Half Length": 1., "Half Width": .05}); I = T.i
    p = T.node("ShaderNodeVectorRotate", {"Vector": T.vec("SUBTRACT", T.pos(), T.cxyz(I["X"], I["Y"], 0.)), "Angle": T.mul(I["Heading"], -1.)}, rotation_type="Z_AXIS")
    s = T.xyz(p); inn = T.node("FunctionNodeBooleanMath", {0: T.math("LESS_THAN", T.math("ABSOLUTE", s[0]), I["Half Width"]), 1: T.math("LESS_THAN", T.math("ABSOLUTE", s[1]), I["Half Length"])}, operation="AND")
    return T.finish(T.node("GeometryNodeSetPosition", {"Geometry": T.gi.outputs[0], "Selection": inn, "Offset": (0, 0, -.035)}))


def roll(mods, at):
    """key the wheel position along the tracks: {frame: metres}"""
    for ob, md in mods:
        idn = ident(md, "Progress")
        for f, u in at.items(): md[idn] = float(u); ob.keyframe_insert(f'modifiers["Track"]["{idn}"]', frame=f)
        for fc in ob.animation_data.action.fcurves:
            for k in fc.keyframe_points: k.interpolation = "LINEAR"


def set_mod(md, **k):
    for it in md.node_group.interface.items_tree:
        if it.item_type == "SOCKET" and it.in_out == "INPUT" and it.name in k: md[it.identifier] = k[it.name]


def ident(md, name): return next(i.identifier for i in md.node_group.interface.items_tree if i.item_type == "SOCKET" and i.in_out == "INPUT" and i.name == name)


def tracks(sc, ground, G, origin, head, u0, u1, res=.0035, half=.078, tx=None, tag="", **k_):
    """two strips from u0 to u1 metres along the heading. returns modifiers whose 'Progress' is the wheel position"""
    d = Vector((-math.sin(head), math.cos(head), 0)); n = Vector((math.cos(head), math.sin(head), 0)); mods = []; tx = tx or A.PR_TX
    for s in (-1, 1):
        us = np.arange(u0, u1, res); vs = np.arange(-half, half + 1e-6, res); V = []; Z = np.zeros((len(us), len(vs)))
        for i, u in enumerate(us):
            for j, v in enumerate(vs):
                p = origin + d * u + n * (s * tx + v); Z[i, j] = G.z(p.x, p.y); V.append((p.x, p.y, Z[i, j]))
        from scipy.ndimage import gaussian_filter
        Zs = gaussian_filter(Z, .022 / res, mode="nearest"); nu, nv = len(us), len(vs)
        F = [(i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j + 1, i * nv + j + 1) for i in range(nu - 1) for j in range(nv - 1)]
        me = bpy.data.meshes.new(f"{sc.name}_{tag}Track_{s}"); me.from_pydata(V, [], F); me.materials.append(bpy.data.materials["Film_Regolith"]); me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
        UU, VV = np.meshgrid(us, vs, indexing="ij")
        for k, a in (("u", UU), ("v", VV), ("zs", Zs), ("geo_meso", UU * 0 + 1), ("geo_micro", UU * 0 + 1), ("geo_mid", UU * 0 + 1), ("npd", UU * 0 + 3)): me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", a.ravel().astype(np.float32))
        me.update()
        if me.polygons[0].normal.z < 0: me.flip_normals()
        ob = bpy.data.objects.new(me.name, me); sc.collection.objects.link(ob); ob.cycles.use_motion_blur = False
        md = ob.modifiers.new("Track", "NODES"); md.node_group = track_group(); set_mod(md, **k_); mods.append((ob, md))
        c = origin + d * (u0 + u1) / 2 + n * (s * tx); cm = ground.modifiers.new("Cut", "NODES"); cm.node_group = cut_group()
        set_mod(cm, X=c.x, Y=c.y, Heading=float(head), **{"Half Length": (u1 - u0) / 2 - .05, "Half Width": min(.040, half - .010)})
    return mods


# ------------------------------------------------------------------ rover motion resolved against the rendered ground
def drive(r, G, origin, head, s_of_f, frames, sink=.0080):
    d = Vector((-math.sin(head), math.cos(head), 0)); n = Vector((math.cos(head), math.sin(head), 0)); root = r["root"]; root.rotation_mode = "QUATERNION"
    def gz(p): return sum(G.z(*(p + d * a + n * b).to_2d()) for a in (-.022, 0, .022) for b in (-.015, .015)) / 6 - sink
    for f in frames:
        s = s_of_f(f); o = origin + d * s
        z = {k: gz(o + n * (sx * A.PR_TX) + d * (fy * A.PR_WB)) for k, sx, fy in (("FL", 1, 1), ("RL", 1, -1), ("FR", -1, 1), ("RR", -1, -1))}
        m = sum(z.values()) / 4; pit = ((z["FL"] + z["FR"]) - (z["RL"] + z["RR"])) / 2 / (2 * A.PR_WB); rol = ((z["FL"] + z["RL"]) - (z["FR"] + z["RR"])) / 2 / (2 * A.PR_TX)
        q = Euler((math.atan(pit), -math.atan(rol), 0)).to_quaternion(); q = Quaternion((0, 0, 1), head) @ q
        root.location = (o.x, o.y, m); root.rotation_quaternion = q; root.keyframe_insert("location", frame=f); root.keyframe_insert("rotation_quaternion", frame=f)
        for sn, a, b in (("L", "FL", "RL"), ("R", "FR", "RR")):
            k = r["rockers"][sn]; k.rotation_euler.x = math.atan((z[a] - z[b]) / (2 * A.PR_WB)) - math.atan(pit); k.keyframe_insert("rotation_euler", frame=f, index=0)
        for w in r["wheels"].values(): w.rotation_euler.x = -s / A.PR_R; w.keyframe_insert("rotation_euler", frame=f, index=0)


def headlights(sc, r, lens_mat_on, energy=6.0):
    """two warm spots in the front fascia"""
    out = []
    for sx in (-1, 1):
        L = bpy.data.lights.new(f"{sc.name}_Headlight", "SPOT"); L.energy, L.color, L.spot_size, L.spot_blend, L.shadow_soft_size = energy, (1, .9, .76), math.radians(62), .5, .009
        o = bpy.data.objects.new(L.name, L); sc.collection.objects.link(o); o.parent = r["body"]; o.location = (sx * .062, .196, .048); o.rotation_euler = (math.radians(82), 0, 0); out.append(o)
    return out


def tether(sc, name, pts, r=A.TETHER_D / 2, res=6):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth, cu.bevel_resolution = r, 3; cu.materials.append(bpy.data.materials["HW_Tether"])
    sp = cu.splines.new("POLY"); sp.points.add(len(pts) - 1)
    for p, q in zip(sp.points, pts): p.co = (*q, 1)
    cu.use_fill_caps = True; o = bpy.data.objects.new(name, cu); sc.collection.objects.link(o); return o


def follow(t, line, ends, span, last=False, sig=2.5):
    """tether shape for every frame: the line is worked out from frame 0 on, smoothed in time, and its end is then put exactly on the guide of the moving rover (the correction fades out along the free `span` in metres)"""
    from scipy.ndimage import gaussian_filter1d
    L = np.array([line(e) for e in ends], float); E_ = np.array([tuple(e) for e in ends]); L = L[:, ::-1] if last else L
    S = gaussian_filter1d(L, sig, axis=0, mode="nearest") if sig else L.copy(); arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(S[0], axis=0), axis=1))]; w = np.clip(1 - arc / span, 0, 1)
    S += (E_ - S[:, 0])[:, None] * w[None, :, None]; S = S[:, ::-1] if last else S
    for q, co in zip(t.data.splines[0].points, S[0]): q.co = (*co, 1)
    t.shape_key_add(name="Basis"); n = len(ends)
    for f in range(1, n):
        sk = t.shape_key_add(name=f"f{f}"); sk.interpolation = "KEY_LINEAR"; [setattr(kp, "co", co) for kp, co in zip(sk.data, S[f])]
        for ff, vv in ((f - 1, 0.), (f, 1.), (f + 1, 0.)):
            if ff < n: sk.value = vv; sk.keyframe_insert("value", frame=ff)
    for fc in t.data.shape_keys.animation_data.action.fcurves:
        for kp in fc.keyframe_points: kp.interpolation = "LINEAR"


def begin(name, sun=True, **k):
    A.build_materials(); E.rock_collection(); sc = E.new_scene(name); sc.view_settings.exposure = 0.; sc.frame_start, sc.frame_end = 1, SHOTS[name]
    if sun: E.add_sun(sc, el=SUN.get(name, 28.), **k)
    return sc


def hero_stones(sc, G, spots, seed=1):
    """(x, y, size) stones placed by eye, half buried"""
    rng = np.random.default_rng(seed); lib = E.rock_collection().objects
    for x, y, d in spots:
        o = bpy.data.objects.new(f"{sc.name}_HeroStone", lib[int(rng.integers(len(lib)))].data); sc.collection.objects.link(o)
        o.scale = (d / 2,) * 3; o.location = (x, y, G.z(x, y) + d * .08); o.rotation_euler = (rng.normal(0, .3), rng.normal(0, .3), rng.uniform(0, 6.28))


# =================================================================== S1  flight over the mare into the pit
def s1(q=1.0):
    sc = begin("S1_Abyss")
    c = polar(5, 150)
    g = E.add_ground(sc, c.x, c.y, int(1900 * q), .22 / q); p = E.add_pit(sc, 235, 38, int(2400 * q), int(1100 * q), .115 / q); sc.cycles.diffuse_bounces = 2
    E.add_rocks(sc, g, "Boulders", .016, .30, 3.4, 0, 60, 420, 7., .42, 5); E.add_rocks(sc, g, "Stones", .30, .07, .60, c.x, c.y, 230, 6.5, .36, 8, even=.25)
    E.add_rocks(sc, p, "Funnel", .30, .12, 2.2, 0, 0, 100, 7, .34, 9, npd=1.56)
    a = polar(8, 1); b = polar(98, 1)                                                      # flight line heading south
    P = lambda along, side, z: a * along + b * side + Vector((0, 0, z))
    rig_cam(sc, 26, {1: P(330, 26, 15), 60: P(188, 14, 17), 100: P(92, 6, 33), 130: P(38, -2, 30)},
            {1: P(150, 10, 2), 45: P(60, 4, -6), 85: P(-12, -16, -28), 108: P(-14, -32, -44), 130: P(-12, -42, -62)}, shk=(.25, 40)); sc.render.motion_blur_shutter = .32
    return sc


# =================================================================== S2  airbag arrival
def s2(q=1.0):
    sc = begin("S2_Arrival")
    x0, y0 = flat_spot(*polar(352, 175).to_2d(), 14, 3.2); N = SHOTS[sc.name]
    g = E.add_ground(sc, x0, y0, int(1700 * q), .009 / q); G = E.Ground(sc, g, x0, y0, 12)
    sim, log, C = bounce(Euler((.5, .9, .3)).to_quaternion() @ Quaternion((0, 0, 1), math.pi), (1.2, 2.9, .5), (-5.6, 0, 4.35), (2.75, .08, -2.6), (N + 4) / FPS)
    head = math.radians(276); R = Matrix.Rotation(head, 3, "Z"); zg = np.median([G.z(x0 + dx, y0 + dy) for dx in (-1.5, 0, 1.5) for dy in (-1.5, 0, 1.5)])
    base = Vector((x0, y0, zg))
    drv = A.empty(sc.collection, "S2_Lander_Driver", size=1); drv.rotation_mode = "QUATERNION"; off = Vector(-C); prev = None
    for f, (p, qn) in enumerate(sim[:N + 3]):
        Q = (R.to_quaternion() @ qn); Q = Q if prev is None or Q.dot(prev) > 0 else -Q; prev = Q.copy()
        drv.location = base + R @ Vector(p) + Q @ off; drv.rotation_quaternion = Q
        drv.keyframe_insert("location", frame=f + 1); drv.keyframe_insert("rotation_quaternion", frame=f + 1)
    for fc in drv.animation_data.action.fcurves:
        for k in fc.keyframe_points: k.interpolation = "LINEAR"
    bag = bpy.data.objects.new("S2_Airbags", A.inflated_bags()); sc.collection.objects.link(bag); bag.cycles.shadow_terminator_geometry_offset = .25; bag.cycles.shadow_terminator_offset = .12
    md = bag.modifiers.new("Contact", "NODES"); md.node_group = squash_group(); set_mod(md, **{"Ground Z": float(zg)}); md[ident(md, "Driver")] = drv
    # ejecta from the contact log
    hit = log[log[:, 4] < -.45]; wt = hit[:, 3] ** .3 * (-hit[:, 4]) ** 1.2; Rn = np.array(R); vh = hit[:, 5:7] @ Rn[:2, :2].T; pc = np.c_[hit[:, 1:3], np.zeros(len(hit))] @ Rn.T + np.array(base); dust_material()
    me = bpy.data.meshes.new("S2_Contacts"); me.from_pydata(pc.tolist(), [], [])
    for k_, a_ in dict(share=wt / wt.sum(), t0=hit[:, 0], pen=hit[:, 3], vz=-hit[:, 4], vx=vh[:, 0], vy=vh[:, 1], zg=np.full(len(hit), zg), key=np.round(hit[:, 1] * 3) * 7.1 + np.round(hit[:, 2] * 3) * 3.3).items(): me.attributes.new(k_, "FLOAT", "POINT").data.foreach_set("value", np.asarray(a_, np.float32))
    ej = bpy.data.objects.new("S2_Ejecta", me); sc.collection.objects.link(ej); m1 = ej.modifiers.new("Ejecta source", "NODES"); m1.node_group = ejecta_group(); set_mod(m1, Grains=int(620000 * q)); m2 = ej.modifiers.new("Ballistic", "NODES"); m2.node_group = dust_group(); set_mod(m2, Material=bpy.data.materials["Film_Dust"])
    ky = np.round(hit[:, 1] / .42) * 1000 + np.round(hit[:, 2] / .42); best = [np.nonzero(ky == u)[0][np.argmax(hit[ky == u, 3])] for u in np.unique(ky)]; best = [i for i in best if hit[i, 3] > .035]        # deepest contact of every lobe print
    dm = bpy.data.meshes.new("S2_Footprints"); dm.from_pydata(pc[best].tolist(), [], []); dm.attributes.new("t0", "FLOAT", "POINT").data.foreach_set("value", hit[best, 0].astype(np.float32)); dm.attributes.new("pen", "FLOAT", "POINT").data.foreach_set("value", hit[best, 3].astype(np.float32))
    do = bpy.data.objects.new("S2_Footprints", dm); sc.collection.objects.link(do); print("S2 footprints", len(best), "max pen", round(float(hit[:, 3].max()), 2))
    c_ = (base + R @ Vector((4.5, -1.2, 0))); E.add_rocks(sc, g, "Stones", .9, .05, .40, c_.x, c_.y, 45, 5, .3, 3, clear=6.6); E.add_rocks(sc, g, "NearStones", 3.0, .02, .11, (base + R @ Vector((9, -2.4, 0))).x, (base + R @ Vector((9, -2.4, 0))).y, 5, 4, .35, 6); E.add_rocks(sc, g, "Boulders", .006, .5, 3, x0, y0, 400, 5, .3, 4, clear=9)
    imp = [f for f in range(2, N) if sim[f][0][2] < sim[f - 1][0][2] and sim[f][0][2] <= sim[f + 1][0][2]]
    # one ground per impact, swapped while the bag still covers the spot: geometry stays static between impacts and renders fast
    turn = [0] + imp + [N + 2]
    for k in range(len(imp) + 1):
        gk = g if k == 0 else g.copy(); gk.name = f"S2_Arrival_Mare_{k}"
        if k: gk.animation_data_clear(); sc.collection.objects.link(gk); m3 = gk.modifiers.new("Footprints", "NODES"); m3.node_group = dent_group(); set_mod(m3, Until=(turn[k + 1] - 12) / FPS); m3[ident(m3, "Contacts")] = do
        pb = E.add_clods(sc, gk, x0, y0, 7.5, 170, f"Pebbles_{k}", 2)
        for o_ in (gk, pb): key(o_, "hide_render", {1: k > 0, **({turn[k]: False} if k else {}), turn[k + 1]: True}, "CONSTANT")
    sc.render.motion_blur_shutter = .25
    W = lambda x, y, z: base + R @ Vector((x, y, z)); px = lambda f: sim[min(f, len(sim) - 1)][0]
    print("S2 impacts at frames", imp, "end", px(N), "ground", round(float(zg), 2))
    cam, t = rig_cam(sc, 32, {1: W(10.3, -2.75, 1.12), 60: W(10.25, -2.70, 1.10), N: W(9.95, -2.45, 1.02)},
                     {**{f: W(px(f)[0], px(f)[1], max(px(f)[2] * .80, .72)) for f in range(1, N - 14, 9)}, N: W(px(N)[0] + .25, px(N)[1], .92)}, shk=(.006, 18))
    for k, f in enumerate(imp[:3]):                                                         # ground shock reaching the camera
        for fc in cam.animation_data.action.fcurves:
            if fc.data_path == "location":
                m = fc.modifiers.new("NOISE"); m.strength, m.scale, m.phase, m.use_restricted_range = (.010, .022, .030)[k], 2.6, 9 * k + fc.array_index * 5, True
                m.frame_start, m.frame_end, m.blend_in, m.blend_out = f, f + 13, 1, 11
    return sc


# =================================================================== S3  petals open, rover revealed
def place_lander(sc, G, x, y, yaw, coll=None):
    c = coll or subcoll(sc, "Lander"); L = A.build_lander(c, sc.name[:2] + "_LANDER"); z = np.mean([G.z(x + a, y + b) for a in (-.4, 0, .4) for b in (-.4, 0, .4)])
    L["root"].location = (x, y, z + .088); L["root"].rotation_euler = (0, 0, yaw); L["z"] = z; return L


def s3(q=1.0):
    sc = begin("S3_Opening"); N = SHOTS[sc.name]
    x, y = flat_spot(*polar(346, 168).to_2d(), 16, 2.6)
    g = E.add_ground(sc, x, y, int(1700 * q), .010 / q); G = E.Ground(sc, g, x, y, 5); L = place_lander(sc, G, x, y, math.radians(117))
    for i, (pv, t0, t1) in enumerate(zip(L["pivots"], (12, 20, 27), (92, 98, 106))):
        o = A.CLOSED; key(pv, "rotation_euler", {1: math.radians(o), t0 - 6: math.radians(o), t0: math.radians(o - 1.2), (t0 + t1) // 2: math.radians(56 - 4 * i), t1: math.radians(1.5), t1 + 7: math.radians((A.EGRESS_ANGLE if i == 0 else 2.0) + .6), t1 + 14: math.radians(A.EGRESS_ANGLE if i == 0 else 2.0)}, index=0)
    A.deploy(L, 0.)
    c = subcoll(sc, "Rover"); r = A.build_pr(c, "S3_PR"); r["root"].parent = L["root"]; r["root"].location = (0, 0, .031); r["root"].rotation_euler = (0, 0, math.pi)                  # nose toward petal A, the way out
    for ob in list(c.objects) + [ob for ob in sc.objects if "LANDER" in ob.name and "BAG" not in ob.name]: ob["clean"] = .82                      # it has been sealed inside until now
    key(r["head"], "rotation_euler", {98: math.radians(-52), 124: math.radians(24)}, index=2)
    for h in headlights(sc, r, None, 45.0): key(h.data, "energy", {111: 0., 112: 45.}, "CONSTANT")                      # LEDs: one clean switch-on
    E.add_clods(sc, g, x, y, 6.5, 210, "Pebbles", 12); E.add_rocks(sc, g, "Stones", .9, .05, .42, x, y, 45, 5, .3, 13, clear=4.6); E.add_rocks(sc, g, "Boulders", .006, .5, 3, x, y, 400, 5, .3, 14, clear=9)
    z = L["z"]; o = lambda az, d, h: Vector((x, y, z + h)) + polar(az - 111, d)
    rig_cam(sc, 30, {1: o(300, 3.35, .55), 45: o(286, 3.75, .85), 90: o(270, 3.30, 1.10), N: o(258, 2.05, .62)}, {1: o(0, 0, .80), 45: o(0, 0, .62), 90: o(0, 0, .30), N: o(0, 0, .235)}, fstop=4.0, shk=(.006, 34))
    return sc


# =================================================================== S4  traverse, wheel level
def s4(q=1.0):
    sc = begin("S4_Traverse"); N = SHOTS[sc.name]
    x, y = flat_spot(*polar(TRAVERSE_AZ, 118).to_2d(), 14, 1.6); head = math.radians(-(TRAVERSE_AZ - 180))   # facing the pit
    g = E.add_ground(sc, x, y, int(1900 * q), .0055 / q); G = E.Ground(sc, g, x, y, 34); d = Vector((-math.sin(head), math.cos(head), 0)); n = Vector((math.cos(head), math.sin(head), 0)); O = Vector((x, y, 0))
    sp = .34; s_of = lambda f: sp * (f - 1) / FPS - .75
    c = subcoll(sc, "Rover"); r = A.build_pr(c, "S4_PR"); mods = tracks(sc, g, G, O, head, -1.9, 1.35, .0035 / max(q, .5))
    drive(r, G, O, head, s_of, range(0, N + 2))
    roll(mods, {f: s_of(f) + A.PR_WB + .004 for f in (0, N + 1)})
    key(r["head"], "rotation_euler", {1: math.radians(18), 40: math.radians(6), N: math.radians(-22)}, index=2)
    # grains shed by the cleats
    rng = np.random.default_rng(8); m = int(9000 * q); f = rng.uniform(-10, N, m); wh = rng.integers(0, 4, m); sx = np.where(wh % 2, 1, -1); fy = np.where(wh < 2, 1, -1)
    dd, nn = np.array(d), np.array(n); s = sp * (f - 1) / FPS - .75; ph = rng.uniform(.25, 1.25, m)
    p = np.array(O) + dd * (s + fy * A.PR_WB - A.PR_R * np.sin(ph))[:, None] + nn * (sx * A.PR_TX + rng.uniform(-.027, .027, m))[:, None]
    zg = np.array([G.z(*a[:2]) for a in p]); p[:, 2] = zg + A.PR_R * (1 - np.cos(ph)); v = dd * (rng.normal(-.06, .10, m))[:, None] + nn * rng.normal(0, .03, m)[:, None]; v[:, 2] = rng.uniform(.02, .30, m)
    add_dust(sc, "S4_Grains", p, v, (f - 1) / FPS, .0006 + .0016 * rng.random(m) ** 4, zg - .004)
    lx, ly = (O + n * 15.5 - d * 5.2).to_2d(); L = place_lander(sc, G, lx, ly, .4); A.deploy(L)
    for i, pv in enumerate(L["pivots"]): pv.rotation_euler.x = math.radians(A.EGRESS_ANGLE if i == 0 else 2)
    E.add_clods(sc, g, x, y, 5., 260, "Pebbles", 22, lens=((O - d * .10 - n * .95).to_2d(), (O + d * 1.05 - n * .62).to_2d()), lens_r=.42); E.add_rocks(sc, g, "Stones", 1.0, .05, .40, x, y, 45, 5, .3, 23, clear=2.0); E.add_rocks(sc, g, "Boulders", .007, .5, 3.2, x, y, 420, 5, .3, 24, clear=9)
    hero_stones(sc, G, [((O + d * a - n * b).x, (O + d * a - n * b).y, c_) for a, b, c_ in ((.10, .50, .025), (1.32, .30, .04), (-.55, -1.3, .16), (.9, -1.7, .24), (.25, -.75, .06), (1.6, -.62, .10))], 6)
    z = G.z(x, y); W = lambda u, v_, h: O + d * u - n * v_ + Vector((0, 0, z + h))
    rig_cam(sc, 32, {1: W(-.02, .92, .115), 50: W(.44, .80, .10), N: W(.98, .66, .13)}, {1: W(-.66, 0, .150), 50: W(-.02, 0, .150), N: W(.52, 0, .165)}, fstop=8.0, shk=(.0009, 30))
    return sc


# =================================================================== S5  the rim
def rim_station(G_pit, r_from=74.0):
    return r_from


def s5(q=1.0):
    sc = begin("S5_Rim"); N = SHOTS[sc.name]; RIM_AZ, RIM_R = STATION; OUT = polar(RIM_AZ, 1.0); TAN = Vector((OUT.y, -OUT.x, 0)); O = OUT * RIM_R; head = math.radians(-RIM_AZ)                                  # PR faces away, anchor toward the pit
    g = E.add_ground(sc, O.x, O.y, int(1700 * q), .008 / q, cut=1.24, relief=True)
    p = E.add_pit(sc, 90 - 197, 40, int(2200 * q), int(1000 * q), .125 / q, outer=1.30, bench=1.4); sc.cycles.diffuse_bounces = 2
    G = E.Ground(sc, g, O.x, O.y, 20); d = OUT; n = Vector((math.cos(head), math.sin(head), 0))
    c = subcoll(sc, "PR_Anchor"); r = A.build_pr(c, "S5_PR", with_dr=False); mods = tracks(sc, g, G, O, head, -.55, 2.6, .0045 / max(q, .5), Depth=.0080, Berm=.0022); drive(r, G, O, head, lambda f: 0.0, (1,))
    for ob, md in mods: md[ident(md, "Progress")] = 9.0
    for ob in c.objects: ob["clean"] = -.10                                                                              # it has driven here: more dust than the default
    headlights(sc, r, None, 20.0); dmods = tracks(sc, g, G, O, math.radians(-(RIM_AZ + 180)), .42, 1.98, .0030 / max(q, .5), .046, A.DR_TRACK, "DR_", Depth=.0052, Berm=.0018, **{"Half Width": .0215})
    ex = {}; c2 = subcoll(sc, "DR"); D = A.build_dr(c2, "S5_DR", left=199.); D["root"].rotation_mode = "QUATERNION"; hd = math.radians(-(RIM_AZ + 180)); prev = None
    s_of = lambda f: .98 + .36 * (f - 1) / FPS; pts = {}
    def sm(s, o=0.):                                                                                               # a wheel rides on the higher grains of its footprint
        h = [G.z(*(O - OUT * (s + a) + TAN * (o + b)).to_2d()) for a in (-.03, 0, .03) for b in (-.012, .012)]; return .6 * sum(h) / 6 + .4 * max(h)
    for f in range(0, N + 2):
        s = s_of(f); P = O - OUT * s; zl, zr = sm(s, -.101), sm(s, .101); z1 = sm(s + .10); z0 = sm(s - .16); pit = math.atan((z1 - z0) / .26)
        Q = Quaternion((0, 0, 1), hd) @ Euler((pit, math.atan((zr - zl) / .202), 0)).to_quaternion(); Q = Q if prev is None or Q.dot(prev) > 0 else -Q; prev = Q.copy()
        D["root"].location = (P.x, P.y, (zl + zr) / 2 + A.DR_R - .005); D["root"].rotation_quaternion = Q
        D["root"].keyframe_insert("location", frame=f); D["root"].keyframe_insert("rotation_quaternion", frame=f)
        ex[f] = D["root"].location + Q @ Vector((0, -.156, -.006))
        for w, sg in zip(D["wheels"], (-1, 1)): w.rotation_euler.x = sg * s / A.DR_R; w.keyframe_insert("rotation_euler", frame=f, index=0)
    roll(dmods, {f: s_of(f) + .004 for f in (0, N + 1)})
    # tether: taut line between anchor and winch, draped over the shoulder of the funnel (shape keys follow the DR)
    aw = r["root"].location + r["root"].rotation_quaternion @ Vector((0, -.199, A.PR_R + .052))                        # the bollard ring on the tilted rover
    def line(e):
        K = 60; P = [aw.lerp(e, i / (K - 1)) for i in range(K)]; zz = np.array([G.z(p.x, p.y) for p in P]) + .004; hull = np.maximum([p.z for p in P], zz); hull[0], hull[-1] = aw.z, e.z
        for _ in range(60): hull[1:-1] = np.maximum(zz[1:-1], .5 * (hull[:-2] + hull[2:]))                             # pull taut over contacts
        return [(p.x, p.y, z_) for p, z_ in zip(P, hull)]
    t = tether(sc, "S5_Tether", line(ex[0])); follow(t, line, [ex[f] for f in range(N + 2)], .45, last=True)
    E.add_clods(sc, g, O.x, O.y, 6.5, 230, "Pebbles", 32, even=.08); E.add_rocks(sc, g, "Stones", 1.1, .05, .45, O.x, O.y, 45, 5, .3, 33, clear=6.5); hero_stones(sc, G, [((O - OUT * a + TAN * b).x, (O - OUT * a + TAN * b).y, c_) for a, b, c_ in ((1.5, -1.1, .16), (3.4, 1.5, .22), (4.9, -.95, .13), (.7, 1.0, .05), (2.6, -.75, .07), (-.55, .25, .035))], 9); E.add_rocks(sc, g, "Boulders", .010, .5, 3.0, O.x, O.y, 380, 5, .3, 34, clear=9)
    E.add_rocks(sc, p, "Funnel", .34, .11, 1.9, 0, 0, 100, 7, .34, 35, npd=1.28)
    z = r["root"].location.z; W = lambda o, t_, h: O + OUT * o + TAN * t_ + Vector((0, 0, z + h))
    cams = {1: (.42, 1.18, .24), 40: (.80, 1.42, .42), 78: (1.35, 1.62, .95), N: (1.60, 1.60, 1.50)}; aim = {1: (43, -5.), 40: (34, -8.), 78: (25, -15.), N: (19, -21.5)}         # crane up beside the anchored rover while the descender leaves, until the shaft opens below
    tg = {f: W(cams[f][0] - 4 * math.cos(math.radians(a_)), cams[f][1] - 4 * math.sin(math.radians(a_)), cams[f][2] + 4 * math.tan(math.radians(p_))) for f, (a_, p_) in aim.items()}
    rig_cam(sc, 22, {f: W(*v) for f, v in cams.items()}, tg, shk=(.004, 30))
    return sc


# =================================================================== S6  descent on the basalt wall
class Wall:
    def __init__(self, sc, ob, ang, zc, r):
        dg = sc.view_layers[0].depsgraph; dg.update(); me = ob.evaluated_get(dg).to_mesh(); co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        ls = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", ls); f = ls.reshape(-1, 4); dirv = np.array([math.cos(ang), math.sin(ang)]); tn = np.array([-dirv[1], dirv[0]])
        keep = (np.abs(co[:, 2] - zc) < r) & (np.abs(co[:, :2] @ tn) < r) & (co[:, :2] @ dirv > 0); fk = f[keep[f].all(1)]; u, inv = np.unique(fk, return_inverse=True)
        from mathutils.bvhtree import BVHTree
        self.bvh = BVHTree.FromPolygons(co[u].tolist(), inv.reshape(-1, 4).tolist()); self.d = Vector((*dirv, 0)); self.t = Vector((*tn, 0)); ob.evaluated_get(dg).to_mesh_clear()
    def r(self, t, z, default=50.):
        h = self.bvh.ray_cast(self.t * t + Vector((0, 0, z)), self.d); return h[3] if h[0] else default


def s6(q=1.0):
    sc = begin("S6_Descent"); N = SHOTS[sc.name]; ang = math.radians(90 - RIM_AZ); dep = 11.5; sc.cycles.diffuse_bounces = 2
    kw = dict(outer=1.75, floor=False, relief=.20, fine=.60, butt=.40, ragged=.4, bench=0.); zc = -20 - dep
    p0 = E.add_pit(sc, 90 - RIM_AZ, dep, 900, 700, .05, **kw); w0 = Wall(sc, p0, ang, zc, 12)
    zz_ = np.arange(zc - 2.6, zc + 2.2, .10); tt = np.arange(-9, 9, .10); prof = np.array([[w0.r(t, z) for z in zz_] for t in tt]); best = (1e9, 0)
    for i in range(6, len(tt) - 6):
        blk = prof[i - 6:i + 7]; res = blk - blk.mean(); side = prof[max(0, i - 14):i + 15].mean() - blk.mean()       # smooth, vertical and slightly proud
        best = min(best, (res.std() + .5 * np.abs(np.diff(blk, axis=1)).max() - .25 * side, tt[i]))
    bpy.data.objects.remove(p0); ang += best[1] / 49.; print("S6 face offset", best)
    p = E.add_pit(sc, math.degrees(ang), dep, int(1900 * q), int(1500 * q), .011 / q, **kw)
    w = Wall(sc, p, ang, zc, 9); c = subcoll(sc, "DR"); D = A.build_dr(c, "S6_DR", left=157.); D["root"].rotation_mode = "QUATERNION"
    s_of = lambda f: .20 * (f - 1) / FPS; inn = -w.d
    def wr(t, z): return np.mean([w.r(t + a, z + b) for a in (-.014, 0, .014) for b in (-.028, 0, .028)])
    ts = np.arange(0, N + 2); zs = zc + .5 - np.array([s_of(f) for f in ts]); Lz = np.array([wr(-.101, z) for z in zs]); Rz = np.array([wr(.101, z) for z in zs]); T0 = np.array([min(w.r(t, z + .155) for t in (-.03, 0, .03)) for z in zs])
    from scipy.ndimage import gaussian_filter1d
    Lz, Rz, T0 = [gaussian_filter1d(a, 2.2) for a in (Lz, Rz, T0)]; prev = None; ex = []; Mz = np.zeros(len(ts))
    for f, z, l, r_, t0 in zip(ts, zs, Lz, Rz, T0):
        sl = max(-.24, min(.24, (r_ - l) / .202)); m = min(l + .101 * sl, r_ - .101 * sl); r_, l = m + .101 * sl, m - .101 * sl; Mz[f] = m             # it hangs square; the wheel on the prouder rock takes the contact
        pos = w.d * (m - A.DR_R + .004) + Vector((0, 0, z)); xax = (w.t * .202 + w.d * (r_ - l)).normalized()          # axle
        aft = Vector((0, 0, .155)) + w.d * ((t0 - .020) - (m - A.DR_R + .004)); y = -(aft - xax * aft.dot(xax)).normalized(); zz = xax.cross(y)
        if zz.dot(inn) < 0: xax = -xax; zz = xax.cross(y)
        Q = Matrix((xax, y, zz)).transposed().to_quaternion(); Q = Q if prev is None or Q.dot(prev) > 0 else -Q; prev = Q.copy(); D["root"].location, D["root"].rotation_quaternion = pos, Q
        D["root"].keyframe_insert("location", frame=int(f)); D["root"].keyframe_insert("rotation_quaternion", frame=int(f)); ex.append(pos + Q @ Vector((0, -.156, -.006)))
        for wl, sg in zip(D["wheels"], (-1, 1)): wl.rotation_euler.x = sg * s_of(f) / A.DR_R; wl.keyframe_insert("rotation_euler", frame=int(f), index=0)
    # tether up to the lip: a loaded line is straight and bends only where rock pushes on it. In the vertical plane that is the convex envelope of the rock face, so it is solved exactly
    def line(e):
        K = 400; off = (e - w.d * e.dot(w.d) - Vector((0, 0, e.z))).dot(w.t); ed_ = e.dot(w.d); H = -19.6 - e.z
        z = np.arange(-19.6, e.z + .004, -.005); rad = np.array([min(w.r(off * (-19.6 - zz) / H + dt, zz, 60.) for dt in (-.003, 0, .003)) for zz in z]) - .0025            # heights fixed on the rock, so a contact point stays where it is while the line is paid out
        zz, rr = np.r_[z, e.z], np.r_[rad, ed_]; rr[0] -= .02; hull = []
        for q_ in zip(zz, rr):                                                                                    # from the lip down
            while len(hull) > 1 and (hull[-1][1] - hull[-2][1]) * (hull[-2][0] - q_[0]) >= (q_[1] - hull[-2][1]) * (hull[-2][0] - hull[-1][0]): hull.pop()
            hull.append(q_)
        h = np.array(hull)[::-1]; u = np.linspace(0, 1, K) ** 1.6; zu = e.z + H * u; L = np.interp(zu, h[:, 0], h[:, 1])
        return [tuple(w.d * r_ + w.t * (off * (1 - i)) + Vector((0, 0, zz_))) for i, r_, zz_ in zip(u, L, zu)]
    t = tether(sc, "S6_Tether", line(ex[0])); follow(t, line, ex, 1.2, sig=0)
    rng = np.random.default_rng(4); m = int(2600 * q); f = rng.uniform(-24, N, m); i = f.clip(0, N).astype(int); side = rng.choice([-1, 1], m); pp = np.array([ex[j] for j in i]); td, dn = np.array(w.t), np.array(w.d)
    pp = pp + td * (side * .101 + rng.uniform(-.022, .022, m))[:, None] + np.array([0, 0, -.17]) - dn * rng.uniform(.0, .02, m)[:, None]; pp[:, 2] -= np.where(f < 0, 0, 0)
    v = -dn * np.abs(rng.normal(.05, .06, m))[:, None] + td * rng.normal(0, .05, m)[:, None]; v[:, 2] = rng.uniform(-.1, .08, m); add_dust(sc, "S6_Grains", pp, v, (f - 1) / FPS, .0004 + .0011 * rng.random(m) ** 6, np.full(m, -999.))
    W = lambda f, i_, t_, h: Vector(D_loc(f)) + inn * i_ + w.t * t_ + Vector((0, 0, h))
    def D_loc(f): return w.d * (Mz[f] - A.DR_R) + Vector((0, 0, zs[f]))
    foc = A.empty(sc.collection, "S6_Focus", D["root"], (0, 0, 0), .05)
    rig_cam(sc, 27, {1: W(1, .62, .56, .62), 40: W(40, .74, .52, .02), N: W(N, .66, .36, -.62)}, {1: W(1, -.05, -.05, -.10), 40: W(40, 0, -.05, .04), N: W(N, -.02, -.06, .20)}, fstop=5.6, focus=foc, shk=(.004, 24))      # on the side away from the sun: the light crosses the rock and the vehicle
    return sc


# =================================================================== S7  inside the lava tube
def lamp(sc, D, energy, cone=35):
    """DR inspection lamp: 35 deg cone, 0.3 blend"""
    L = bpy.data.lights.new(sc.name + "_DR_Lamp", "SPOT"); L.energy, L.color, L.spot_size, L.spot_blend, L.shadow_soft_size = energy, (1., .95, .88), math.radians(cone), .3, .016
    o = bpy.data.objects.new(L.name, L); sc.collection.objects.link(o); o.parent = D["lamp"]; o.rotation_euler = (math.radians(90), 0, 0)
    # beam optics like a car's low beam: intensity falls towards the ground so that near and far floor receive similar light (a bare lamp 5 cm up would burn out the first hand's breadth)
    L.use_nodes = True; T = E.Tree(L.node_tree); em = L.node_tree.nodes["Emission"]; y = T.node("ShaderNodeSeparateXYZ", {0: T.node("ShaderNodeTexCoord").outputs["Normal"]}).outputs[1]
    down = T.math("MAXIMUM", T.math("SUBTRACT", .17, T.math("MULTIPLY", y, BEAM_SIGN)), 0.); I = T.math("DIVIDE", 1., T.math("ADD", 1., T.math("POWER", T.math("DIVIDE", down, .13), 3.)))
    nv = T.node("ShaderNodeTexCoord").outputs["Normal"]; ax = T.math("ARCCOSINE", T.math("MINIMUM", T.math("ABSOLUTE", T.node("ShaderNodeSeparateXYZ", {0: nv}).outputs[2]), 1.)); hot = T.math("EXPONENT", T.math("MULTIPLY", T.math("POWER", T.math("DIVIDE", ax, math.radians(cone) * .34), 2.), -1.))
    mot = T.node("ShaderNodeTexNoise", {"Vector": T.vec("MULTIPLY", nv, (5., 5., 0.)), "Scale": 1.6, "Detail": 2.}).outputs[0]
    I = T.math("MULTIPLY", I, T.math("MULTIPLY", T.math("MULTIPLY_ADD", hot, 1.15, .16), T.maprange(mot, .3, .7, .72, 1.28)))
    L.node_tree.links.new(I.outputs[0] if hasattr(I, "outputs") else I, em.inputs["Strength"]); return o


BEAM_SIGN = 1.


def tube_group():
    ng = bpy.data.node_groups.get("Film_LavaTube_GN")
    if ng: return ng
    T = GN("Film_LavaTube_GN", {"Cells Around": 1500, "Cells Along": 1500, "Length": 46., "Half Width": 6.2, "Height": 5.6, "Material": bpy.data.materials["Film_CaveRock"]}); I = T.i
    g = T.node("GeometryNodeMeshGrid", {"Size X": 1., "Size Y": 1., "Vertices X": I["Cells Around"], "Vertices Y": I["Cells Along"]}); s = T.xyz(T.pos())
    # denser rings near the rover (y about 0), denser floor
    a = T.mul(s[0], math.tau); y = T.mul(T.math("ADD", T.mul(s[1], .22), T.mul(T.math("POWER", T.mul(T.math("ABSOLUTE", s[1]), 2.), 2.4), T.math("SIGN", s[1]), .39)), I["Length"])
    g = T.store(T.store(g.outputs[0], "a", a), "y", y); a, y = T.named("a"), T.named("y")
    cx = T.mul(T.math("SINE", T.mul(y, .11)), 1.7); wob = T.math("SUBTRACT", T.node("ShaderNodeTexNoise", {"Vector": T.cxyz(T.math("COSINE", a), T.math("SINE", a), T.mul(y, .16)), "Scale": 1.1, "Detail": 4.}).outputs[0], .5)
    k = T.math("ADD", 1., T.mul(wob, .75)); ca, sa = T.math("SINE", a), T.math("COSINE", a)                             # a = 0 at the crown
    sq = lambda v, e: T.mul(T.math("SIGN", v), T.math("POWER", T.math("ABSOLUTE", v), e))
    x = T.mul(sq(ca, .85), I["Half Width"], k); z = T.mul(sq(sa, .8), I["Height"], .5, k)
    # solidified-flow benches on the walls, breakdown floor
    bench = T.mul(T.math("PINGPONG", T.math("ADD", T.mul(z, 1.35), T.mul(wob, 1.2)), .5), T.maprange(z, 1.6, .2, 0, 1), T.maprange(T.math("ABSOLUTE", ca), .10, .40, 0, 1), T.maprange(x, .8, 1.7, 1, 0), .55)          # none on the floor, where the two edges of the tube meet
    x = T.math("SUBTRACT", x, T.mul(T.math("SIGN", ca), bench))
    fl = -1.55; w2 = T.maprange(z, fl + .25, fl - .55, 0, 1, interp="SMOOTHSTEP"); g = T.store(g, "floor", w2)
    # the conduit is over 40 m wide and about 9 m high: beyond the rover's surroundings the section opens out fast, so the fine cells stay near the lamp
    x = T.math("ADD", T.mul(x, T.add(.5, T.mul(T.math("EXPONENT", T.math("DIVIDE", T.math("MINIMUM", x, 0.), .6)), .5))), T.mul(T.math("POWER", T.math("MAXIMUM", T.sub(x, 2.1), 0.), 2.), 17.)); z = T.math("ADD", z, T.mul(T.math("POWER", T.math("MAXIMUM", T.sub(z, 1.25), 0.), 2.), 5.5))
    P = T.cxyz(T.math("ADD", x, cx), y, z); g = T.node("GeometryNodeSetPosition", {"Geometry": g, "Position": P})
    uv = T.cxyz(T.mul(T.named("a"), 5.09), T.named("y"), 0.); g = T.store(g, "wuv", uv, "FLOAT_VECTOR")
    p = T.pos(); fw = T.named("floor"); q3 = T.xyz(p)
    rub = T.node("ShaderNodeTexNoise", {"Vector": T.vec("MULTIPLY", p, (1, 1, 0)), "Scale": .55, "Detail": 7., "Roughness": .55}).outputs[0]
    zf = T.add(fl - .10, T.mul(T.sub(rub, .5), T.maprange(T.math("ABSOLUTE", T.sub(q3[0], T.mul(T.math("SINE", T.mul(q3[1], .11)), 1.7))), .7, 2.6, .26, 1.0)), T.mul(T.height("rock_h", T.vec("ADD", p, (4.7, 9.3, 0)), scale=2.6), T.maprange(T.math("ABSOLUTE", T.add(q3[0], .15)), .35, 1.5, .22, .90, interp="SMOOTHSTEP")), T.mul(T.height("micro_lo_h", p), 1.2), T.mul(T.math("POWER", T.math("DIVIDE", T.sub(q3[0], T.mul(T.math("SINE", T.mul(q3[1], .11)), 1.7)), 5.), 4.), .7))
    pw = T.vec("ADD", p, T.vec("SCALE", T.vec("SUBTRACT", T.node("ShaderNodeTexNoise", {"Vector": p, "Scale": .5, "Detail": 2.0}).outputs["Color"], (.5, .5, .5)), scale=.5))
    def facet(size, amp, off, rot, squash=1.):
        """broken basalt: flat fracture faces in 3D, the same at every distance (a map laid along the tube would stretch where it opens out)"""
        v = T.node("ShaderNodeVectorRotate", {"Vector": T.vec("MULTIPLY", pw, (1 / size, 1 / size, squash / size)), "Rotation": rot}, rotation_type="EULER_XYZ").outputs[0]
        d = T.node("ShaderNodeTexVoronoi", {"Vector": T.vec("ADD", v, (off, off * 1.7, off * .6)), "Scale": 1.0, "Randomness": 1.}, feature="F1", distance="CHEBYCHEV").outputs["Distance"]
        return T.mul(T.sub(.42, d), amp)
    swell = T.mul(T.math("SUBTRACT", T.node("ShaderNodeTexNoise", {"Vector": T.vec("MULTIPLY", p, (.5, .5, 1.6)), "Scale": .9, "Detail": 5.0, "Roughness": .6}).outputs[0], .5), 1.0)
    disp = T.vec("SCALE", T.node("GeometryNodeInputNormal"), scale=T.mul(T.add(swell, facet(1.25, .52, 3., (.2, .1, .5), 1.8), facet(.50, .22, 11., (1.0, .3, .2)), facet(.20, .085, 23., (.3, .8, 1.3)), facet(.08, .030, 37., (.7, .2, .5))), T.sub(1., fw), -1.))
    g = T.node("GeometryNodeSetPosition", {"Geometry": g, "Offset": disp})
    q4 = T.xyz(T.pos()); g = T.node("GeometryNodeSetPosition", {"Geometry": g, "Position": T.cxyz(q4[0], q4[1], T.mix("FLOAT", fw, q4[2], zf))})
    g = T.store(T.store(T.store(T.store(g, "geo_meso", 1.), "geo_micro", 0.9), "geo_mid", 1.), "npd", T.maprange(fw, .4, .6, 9., 0.)); g = T.node("GeometryNodeSetMaterial", {"Geometry": T.node("GeometryNodeSetShadeSmooth", {0: g}), "Material": I["Material"]})
    return T.finish(g)


def cave_material():
    if bpy.data.materials.get("Film_CaveRock"): return
    T = MT("Film_CaveRock"); w = T.attr("wuv", "Vector"); geo = T.node("ShaderNodeNewGeometry"); ps = geo.outputs["Position"]; al = T.tex("rock_a", ps, 3.1, box=.3); al2 = T.tex("rock_a", T.vec("ADD", ps, (2.2, 5.1, 0)), 1.1, box=.3); R_ = E.rng_of("rock_h")
    t = T.node("ShaderNodeTexNoise", {"Vector": geo.outputs["Position"], "Scale": .8, "Detail": 5., "Roughness": .6}).outputs[0]
    v = T.math("MULTIPLY", T.math("MULTIPLY_ADD", al, .9, .35), T.math("MULTIPLY_ADD", al2, 1.3, .30)); rc = T.mix("RGBA", T.maprange(t, .40, .62, 0, 1), (.060, .057, .055, 1), (.080, .066, .054, 1)).outputs[2]    # oxidised lava lining
    vs = T.node("ShaderNodeTexVoronoi", {"Vector": geo.outputs["Position"], "Scale": 62., "Randomness": 1.}, feature="F1").outputs["Distance"]; vm = T.maprange(T.node("ShaderNodeTexNoise", {"Vector": geo.outputs["Position"], "Scale": 5., "Detail": 4.}).outputs[0], .40, .62, .05, .42)
    ves = T.math("SUBTRACT", 1., T.maprange(T.math("DIVIDE", vs, vm), .55, 1., 0, 1)); fine = T.node("ShaderNodeTexNoise", {"Vector": geo.outputs["Position"], "Scale": 420., "Detail": 3., "Roughness": .7}).outputs[0]          # gas bubbles 2-8 mm, and the grain of the crystals
    v = T.math("MULTIPLY", T.math("MULTIPLY", v, T.math("SUBTRACT", 1., T.math("MULTIPLY", ves, .55))), T.maprange(fine, .3, .7, .66, 1.34))
    n = T.bump(T.tex("rock_h", T.vec("ADD", ps, (2.2, 5.1, 0)), 1.1, box=.3), R_ * 1.1 * .9); n = T.bump(T.tex("rock_h", T.vec("ADD", ps, (1.1, 7.3, 0)), .16, box=.3), R_ * .16, n); n = T.bump(T.math("SUBTRACT", T.math("MULTIPLY", fine, .30), ves), .0035, n)
    rock = E.principled(T, T.vec("SCALE", rc, scale=v).outputs[0], n, T.maprange(t, .35, .65, .42, .80), .45); fp = T.vec("MULTIPLY", geo.outputs["Position"], (1, 1, 0)); c, n2 = E.regolith(T, fp)
    of = T.vec("ADD", fp, (4.7, 9.3, 0)); ft = T.tex("rock_a", of, 2.6); f2 = T.tex("rock_a", fp, .55)          # breakdown slabs under a thin, uneven film of dust
    n3 = T.bump(T.tex("rock_h", fp, .30), R_ * .30, T.bump(T.tex("rock_h", of, 2.6), R_ * 2.6 * .30, n2)); fc_ = T.vec("SCALE", T.vec("SCALE", c, scale=T.math("MULTIPLY_ADD", ft, 1.1, .30)).outputs[0], scale=T.math("MULTIPLY_ADD", f2, 1.0, .5)).outputs[0]
    T.done(T.node("ShaderNodeMixShader", {0: T.attr("floor"), 1: rock, 2: E.matte(T, fc_, n3)}).outputs[0])


def s7(q=1.0):
    sc = begin("S7_Cave", sun=False); cave_material(); N = SHOTS[sc.name]; sc.cycles.diffuse_bounces = 3; sc.cycles.max_bounces = 4; sc.cycles.sample_clamp_indirect = 8.
    tb = E.add_gn(sc, "S7_LavaTube", tube_group(), {"Material": bpy.data.materials["Film_CaveRock"], "Cells Around": int(1500 * q), "Cells Along": int(1500 * q), "Length": 46., "Half Width": 3.6, "Height": 4.4})
    class GG(E.Ground):
        def z(self, x, y, default=0.):
            h = self.bvh.ray_cast(Vector((x, y, -.4)), Vector((0, 0, -1))); return h[0].z if h[0] else default
    G = GG(sc, tb, 0, 0, 9); c = subcoll(sc, "DR"); D = A.build_dr(c, "S7_DR", left=45.); D["root"].rotation_mode = "QUATERNION"; s_of = lambda f: -.55 + .27 * max(0, (f - 26)) / FPS * min(1, max(0, f - 26) / 30); yaw = .50; prev = None
    d = Vector((math.sin(-yaw), math.cos(yaw), 0)); n = Vector((math.cos(yaw), math.sin(yaw), 0)); X0 = Vector((.10, 0, 0))
    gz = lambda p: np.mean([G.z(p.x + a, p.y + b) for a in (-.02, 0, .02) for b in (-.03, 0, .03)]); ex = []
    from scipy.ndimage import gaussian_filter1d
    H = gaussian_filter1d(np.array([[gz(X0 + d * s_of(f) + n * .101), gz(X0 + d * s_of(f) - n * .101), gz(X0 + d * (s_of(f) - .14))] for f in range(0, N + 2)]), 3.0, axis=0)          # wheel and tail compliance
    for f in range(0, N + 2):
        s = s_of(f); o = X0 + d * s; zl, zr, zb = H[f]; m = (zl + zr) / 2; pit = math.atan((m + A.DR_R - (zb + .030)) / .14)
        Q = Quaternion((0, 0, 1), yaw) @ Euler((pit, -math.atan((zl - zr) / .202), 0)).to_quaternion(); Q = Q if prev is None or Q.dot(prev) > 0 else -Q; prev = Q.copy(); D["root"].location = (o.x, o.y, m + A.DR_R - .004); D["root"].rotation_quaternion = Q
        D["root"].keyframe_insert("location", frame=f); D["root"].keyframe_insert("rotation_quaternion", frame=f); ex.append(D["root"].location + Q @ Vector((0, -.156, -.006)))
        for w, sg in zip(D["wheels"], (-1, 1)): w.rotation_euler.x = sg * s / A.DR_R; w.keyframe_insert("rotation_euler", frame=f, index=0)
    def line(e):
        K = 70; b = X0 - d * 7.0 - n * .8; P = [e.lerp(b, (i / (K - 1)) ** 1.4) for i in range(K)]; out = [tuple(e)]
        for i, p in enumerate(P[1:]): out.append((p.x + .02 * math.sin(i * .5), p.y, max(G.z(p.x, p.y) + .003, e.z - .10 * i)))
        return out
    t = tether(sc, "S7_Tether", line(ex[0])); follow(t, line, ex, .35)
    E.add_rocks(sc, tb, "Breakdown", 5.0, .03, .60, 0, 11.2, 9.4, 5, .3, 41, npd=1.); E.add_rocks(sc, tb, "Gravel", 240, .005, .030, 0, .6, 4.5, 3, .35, 42, npd=1.); E.add_rocks(sc, tb, "Cobbles", 11, .04, .16, -.1, .7, 5., 3, .3, 43, npd=1., clear=1.35)
    L = lamp(sc, D, 0., 60); E0 = 3000.; on = 18                                                   # the only light in the scene: DR lamp, 0.3 blend, cone opened from the plan's 35 deg starting value to 60 deg so the lit floor begins at the wheels. Before it is switched on the frame is black
    key(L.data, "energy", {1: 0., on: E0}, "CONSTANT")
    key(L, "rotation_euler", {1: math.radians(79), N: math.radians(80)}, index=0); key(L, "rotation_euler", {1: math.radians(-60), 34: math.radians(-60), 80: math.radians(-3), N: math.radians(0)}, index=2)          # the lamp turns from the open conduit to the near wall
    D["led"].data = D["led"].data.copy(); D["led"].data.materials[0] = bpy.data.materials["HW_LED"]; D["led"].data.name = "DR_Lamp_Lit"; D["led"].hide_render = False; key(D["led"], "hide_render", {1: True, on: False}, "CONSTANT")
    z = G.z(-.25, 0); W = lambda u, v_, h: X0 + d * u + n * v_ + Vector((0, 0, z + h))
    rig_cam(sc, 19, {1: W(-1.00, .34, .13), 40: W(-.96, .32, .14), N: W(-.42, .12, .085)}, {1: W(.65, .16, .15), 40: W(.70, .15, .14), N: W(1.50, .02, .30)}, fstop=8.0, focus=D["root"], shk=(.003, 28))      # low behind the descender: it is a silhouette against the rock that its own lamp picks out
    return sc


def exposed(fn, name):
    """photographic exposure is applied to the lights, so shots, edit and any other view share one neutral colour pipeline"""
    def build(q=1.0):
        sc = fn(q); k = 2 ** EXPOSURE[name]
        for L in {o.data for o in sc.objects if o.type == "LIGHT"}:
            fcs = [fc for fc in L.animation_data.action.fcurves if fc.data_path == "energy"] if L.animation_data and L.animation_data.action else []
            for fc in fcs:
                for kp in fc.keyframe_points: kp.co.y *= k; kp.handle_left.y *= k; kp.handle_right.y *= k
                fc.update()
            L.energy *= k
        return sc
    return build


BUILD = {"S1_Abyss": s1, "S2_Arrival": s2, "S3_Opening": s3, "S4_Traverse": s4, "S5_Rim": s5, "S6_Descent": s6, "S7_Cave": s7}
BUILD = {k: exposed(f, k) for k, f in BUILD.items()}
