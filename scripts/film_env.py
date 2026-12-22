"""Film-grade Mare Tranquillitatis environment (same pit dimensions as 02_mtp_spec_terrain.py).

One continuous surface from 6 mm cells at the hero point to a curved lunar horizon 12 km away,
driven live by Geometry Nodes + packed 16-bit height maps.
"""
import importlib.util, json, math, os
import bpy, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "..", "textures")
_s = importlib.util.spec_from_file_location("mtp_spec", os.path.join(HERE, "02_mtp_spec_terrain.py"))
spec = importlib.util.module_from_spec(_s); _s.loader.exec_module(spec)
Tree = spec.Tree
META = json.load(open(os.path.join(TEX, "maps.json")))
MOON_R = 1737400.0
A, B = spec.PIT_SEMI_AXES
AZ = math.radians(-spec.PIT_AZIMUTH_DEG)
SUN_EL = 24.0                                # film lighting: one continuous lunar morning
LAT, LON = 8.3355, 33.222                    # Mare Tranquillitatis Pit


def sun_azimuth(el, dec=-1.0):
    """azimuth of the morning sun at this latitude when it stands el degrees high (dec = sub-solar latitude, always within 1.54 deg)"""
    p, d, e = [math.radians(v) for v in (LAT, dec, el)]
    return math.degrees(math.acos((math.sin(d) - math.sin(e) * math.sin(p)) / (math.cos(e) * math.cos(p))))


def earth_direction():
    """(azimuth, elevation) of the Earth: it hangs over the centre of the near side"""
    p, l = math.radians(LAT), math.radians(LON)
    return math.degrees(math.atan2(-math.sin(l), -math.sin(p) * math.cos(l))) % 360, 90 - math.degrees(math.acos(math.cos(p) * math.cos(l)))


def sun_dir(az, el):
    a, e = math.radians(az), math.radians(el)
    return Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))


def image(name):
    im = bpy.data.images.get(name)
    if not im:
        im = bpy.data.images.load(os.path.join(TEX, name + ".png")); im.name = name
        im.colorspace_settings.name = "Non-Color"
        im.pack()
    return im


def grade_k(n_half, d0, R):
    """k so that sum of n_half cells starting at d0 and growing exp(k i) spans R"""
    lo, hi = 1e-7, 1.0
    for _ in range(80):
        k = (lo + hi) / 2
        v = d0 * (math.exp(min(k * n_half, 700)) - 1) / k
        lo, hi = (k, hi) if v < R else (lo, k)
    return k


class GN(Tree):
    def __init__(self, name, params):
        ng = bpy.data.node_groups.new(name, "GeometryNodeTree"); ng.is_modifier = True
        super().__init__(ng)
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        for k, v in params.items():
            t = "NodeSocketMaterial" if isinstance(v, bpy.types.Material) else "NodeSocketInt" if isinstance(v, int) else "NodeSocketFloat"
            if isinstance(v, bpy.types.Collection): t = "NodeSocketCollection"
            s = ng.interface.new_socket(k, in_out="INPUT", socket_type=t)
            if t in ("NodeSocketInt", "NodeSocketFloat"): s.default_value = v
        self.ng = ng
        self.gi, self.go = self.node("NodeGroupInput"), self.node("NodeGroupOutput")
        self.i = {o.name: o for o in self.gi.outputs if o.name}

    def pos(self): return self.node("GeometryNodeInputPosition").outputs[0]
    def xyz(self, v): return self.node("ShaderNodeSeparateXYZ", {0: v}).outputs
    def cxyz(self, x=0., y=0., z=0.): return self.node("ShaderNodeCombineXYZ", {0: x, 1: y, 2: z}).outputs[0]
    def store(self, geo, name, v, dtype="FLOAT", domain="POINT"):
        return self.node("GeometryNodeStoreNamedAttribute", {"Geometry": geo, "Name": name, "Value": v}, data_type=dtype, domain=domain)
    def named(self, name, dtype="FLOAT"):
        return self.out(self.node("GeometryNodeInputNamedAttribute", {"Name": name}, data_type=dtype), "Attribute")
    def add(self, *a):
        r = a[0]
        for x in a[1:]: r = self.math("ADD", r, x)
        return r
    def mul(self, *a):
        r = a[0]
        for x in a[1:]: r = self.math("MULTIPLY", r, x)
        return r
    def sub(self, a, b): return self.math("SUBTRACT", a, b)

    def height(self, name, uv, scale=1.0, interp="Cubic"):
        """metres, mean-free height from a packed map; uv in metres"""
        m = META[name]
        v = self.vec("SCALE", uv, scale=1.0 / (m["tile"] * scale))
        im = self.node("GeometryNodeImageTexture", {"Image": image(name), "Vector": v}, interpolation=interp, extension="REPEAT")
        return self.math("MULTIPLY_ADD", im.outputs["Color"], (m["hi"] - m["lo"]) * scale, m["lo"] * scale)

    def finish(self, geo):
        self.put(self.go, 0, geo); self.layout(); return self.ng


def add_gn(sc, name, ng, params, coll=None):
    me = bpy.data.meshes.new(name); ob = bpy.data.objects.new(name, me)
    (coll or sc.collection).objects.link(ob)
    md = ob.modifiers.new(ng.name, "NODES"); md.node_group = ng
    for it in ng.interface.items_tree:
        if it.item_type == "SOCKET" and it.in_out == "INPUT" and it.name in params:
            md[it.identifier] = params[it.name]
    return ob


# --------------------------------------------------------------------- shared analytic pit shape
def lip_radius(T, ang, q=None, rough=None):
    """irregular elliptical outline: radius of the bedrock lip in direction ang (88 x 100 m, az 170).
    rough (0..1) adds block-scale raggedness. It also varies with depth q, so it never draws vertical flutes"""
    a = T.math("ADD", ang, AZ)
    c, s = T.math("COSINE", a), T.math("SINE", a)
    e = T.math("POWER", T.math("ADD", T.math("POWER", T.math("DIVIDE", c, A), 2.), T.math("POWER", T.math("DIVIDE", s, B), 2.)), -.5)
    ca, sa = T.math("COSINE", ang), T.math("SINE", ang)
    n = T.node("ShaderNodeTexNoise", {"Vector": T.cxyz(ca, sa, 0.), "Scale": 1.5, "Detail": 1.0, "Roughness": .4}).outputs[0]
    r = T.math("MULTIPLY", e, T.math("MULTIPLY_ADD", T.math("SUBTRACT", n, .5), .30, 1.0))
    if rough is not None:
        m = T.node("ShaderNodeTexNoise", {"Vector": T.cxyz(T.mul(ca, 47.), T.mul(sa, 47.), T.mul(q, .8)), "Scale": .16, "Detail": 5.0, "Roughness": .6}).outputs[0]
        r = T.math("ADD", r, T.mul(T.math("SUBTRACT", m, .5), 8.5, rough))
    return r


def funnel_z(T, npd):
    """0 on the plain, -20 at the lip, soft shoulder, no raised rim"""
    m = T.maprange(npd, 1.0, spec.FUNNEL_NORM_RADIUS, 0, 1)
    c = T.curve(m, [(0, 0), (.25, .28), (.55, .62), (.8, .885), (1, 1)], label="Funnel profile")
    return T.maprange(c, 0, 1, -spec.FUNNEL_DEPTH, 0), m


def ground_layers(T, p, cell, npd, level=False):
    """relief shared by plain and funnel. returns z, geo_meso, geo_micro weights"""
    fz, fm = funnel_z(T, npd)
    far = T.maprange(npd, 2.2, 9.0, 0, 1, interp="SMOOTHSTEP")
    zmac = T.mul(T.height("macro_h", T.vec("ADD", p, (1310., 540., 0))), far, .55)
    gm = T.math("MAXIMUM", T.maprange(cell, .25, 2.5, 1, .25), T.maprange(npd, 3.0, 5.0, 1, 0))
    gi = T.maprange(cell, .010, .045, 1, 0)
    creep = T.maprange(T.mul(fm, fm), 0, 1, .10, 1); cr2 = T.maprange(fm, .3, 1, .30, 1)                       # downslope creep erases craters on the funnel
    zmes = T.mul(T.height("meso_h", T.vec("ADD", p, (118., 301., 0))), gm, creep)
    zmic = T.mul(T.height("micro_lo_h", p), gi)
    gd = T.maprange(cell, .05, .20, 1, 0)
    hm = T.mul(T.height("micro_h", mid_uv(T, p), scale=MID), .8)
    if level: hm = T.math("MINIMUM", hm, T.add(T.mul(hm, .16), .030))                                          # the map's pebbles would grow into 20 cm cones at this scale: only the hollows keep their full height
    zmid = T.mul(hm, gd, cr2)
    keep = lambda w, k: T.sub(1., T.mul(T.sub(1., w), k))                                                      # what the bump map still has to add
    return T.add(fz, zmac, zmes, zmic, zmid), keep(gm, creep), gi, keep(gd, cr2), fm


MID = 4.37                                           # the centimetre map again at 4.37 x: 13 cm - 6.5 m craters and stones
def mid_uv(T, p):
    """rotated so the two scales never line up"""
    return T.vec("ADD", T.node("ShaderNodeVectorRotate", {"Vector": p, "Angle": .61}, rotation_type="Z_AXIS"), (7.3, 21.9, 0))


# --------------------------------------------------------------------- plain: graded grid to the horizon
def ground_group():
    ng = bpy.data.node_groups.get("Film_Mare_GN")
    if ng: return ng
    T = GN("Film_Mare_GN", {"Center X": 0., "Center Y": 0., "Cells": 1800, "First Cell": .006, "Growth": .004,
                            "Cut Below NPD": 1.55, "Mesh Relief": 1., "Material": bpy.data.materials["Film_Regolith"]})
    I = T.i
    g = T.node("GeometryNodeMeshGrid", {"Size X": 2., "Size Y": 2., "Vertices X": I["Cells"], "Vertices Y": I["Cells"]})
    s = T.xyz(T.pos()); half = T.math("DIVIDE", I["Cells"], 2.)
    def warp(u, c):
        n = T.mul(T.math("ABSOLUTE", u), half)
        e = T.math("EXPONENT", T.mul(n, I["Growth"]))
        r = T.mul(T.math("DIVIDE", I["First Cell"], I["Growth"]), T.sub(e, 1.))
        return T.math("ADD", T.mul(T.math("SIGN", u), r), c), T.mul(e, I["First Cell"])
    x, cx = warp(s[0], I["Center X"]); y, cy = warp(s[1], I["Center Y"])
    cell = T.math("MAXIMUM", cx, cy)
    g = T.store(g.outputs[0], "cell", T.mix("FLOAT", I["Mesh Relief"], 1e6, cell))                                                                        # before the points move: afterwards the field would be worked out from the new positions
    g = T.node("GeometryNodeSetPosition", {"Geometry": g, "Position": T.cxyz(x, y, 0.)})
    p = T.pos(); q = T.xyz(p)
    ang = T.math("ARCTAN2", q[1], q[0])
    npd = T.math("DIVIDE", T.vec("LENGTH", p).outputs["Value"], lip_radius(T, ang))
    g = T.store(g, "npd", npd)
    g = T.node("GeometryNodeDeleteGeometry", {"Geometry": g, "Selection": T.math("LESS_THAN", T.named("npd"), I["Cut Below NPD"])}, domain="POINT")
    p = T.pos()
    z, gm, gi, gd, fm = ground_layers(T, p, T.named("cell"), T.named("npd"), level=True)
    r2 = T.math("POWER", T.vec("DISTANCE", p, T.cxyz(I["Center X"], I["Center Y"], 0.)).outputs["Value"], 2.)
    z = T.sub(z, T.math("DIVIDE", r2, 2 * MOON_R))
    g = T.store(T.store(T.store(g, "geo_meso", gm), "geo_micro", gi), "geo_mid", gd)
    g = T.node("GeometryNodeSetPosition", {"Geometry": g, "Offset": T.cxyz(0., 0., z)})
    g = T.node("GeometryNodeSetMaterial", {"Geometry": T.node("GeometryNodeSetShadeSmooth", {0: g}), "Material": I["Material"]})
    return T.finish(g)


# --------------------------------------------------------------------- pit: polar sheet funnel -> lip -> wall
WALL_LEN = 118.0
NSIGN = 1.0                                          # +1 when the sheet's normals face the void
def pit_group():
    ng = bpy.data.node_groups.get("Film_Pit_GN")
    if ng: return ng
    T = GN("Film_Pit_GN", {"Theta Center": 90., "Depth Center": 0., "Cells Around": 2600, "Cells Down": 1500, "First Cell": .10,
                           "Growth Around": .0005, "Growth Down": .0005, "Outer NPD": 1.6, "Wall Relief": 1.0, "Fine Relief": 1.0, "Buttress": 1.0, "Lip Raggedness": 1.0, "Bench Relief": 1.0,
                           "Material": bpy.data.materials["Film_Wall"]})
    I = T.i
    g = T.node("GeometryNodeMeshGrid", {"Size X": 2., "Size Y": 2., "Vertices X": I["Cells Around"], "Vertices Y": I["Cells Down"]})
    s = T.xyz(T.pos())
    def warp(u, cells, k):
        n = T.mul(T.math("ABSOLUTE", u), T.math("DIVIDE", cells, 2.))
        e = T.math("EXPONENT", T.mul(n, k))
        return T.mul(T.math("SIGN", u), T.math("DIVIDE", I["First Cell"], k), T.sub(e, 1.)), T.mul(e, I["First Cell"])
    a_m, ca = warp(s[0], I["Cells Around"], I["Growth Around"])         # metres along the perimeter
    q_m, cd = warp(T.math("MULTIPLY", s[1], -1.), I["Cells Down"], I["Growth Down"])          # metres down the profile
    per = 288.0                                                          # = 9 tiles of the wall map
    a_m = T.math("MINIMUM", T.math("MAXIMUM", a_m, -per / 2), per / 2)
    ang = T.math("ADD", T.mul(a_m, math.tau / per), T.math("RADIANS", I["Theta Center"]))
    qmin = T.mul(T.sub(I["Outer NPD"], 1.0), -47.)
    q = T.math("MINIMUM", T.math("MAXIMUM", T.math("ADD", q_m, I["Depth Center"]), qmin), WALL_LEN)
    g = T.store(T.store(T.store(g.outputs[0], "ang", ang), "q", q), "cell", T.math("MAXIMUM", ca, cd))
    ang, q, cell = T.named("ang"), T.named("q"), T.named("cell")
    Rl = lip_radius(T, ang, q, T.mul(T.maprange(q, -4., .5, 0, 1, interp="SMOOTHSTEP"), T.maprange(q, 2., 14., 1, .35, interp="SMOOTHSTEP"), I["Lip Raggedness"])); c, sn = T.math("COSINE", ang), T.math("SINE", ang)
    # funnel part
    npd = T.math("SUBTRACT", 1.0, T.math("DIVIDE", T.math("MINIMUM", q, 0.), 47.))
    qq = T.math("MAXIMUM", q, 0.)
    v3 = T.cxyz(T.mul(c, 47.), T.mul(sn, 47.), T.mul(qq, .35))
    # benches: each lava flow stands back from the one below. arc length alternates tread (bench) and riser
    TH, RHO, FB = 3.1, .74, .44
    m2 = T.node("ShaderNodeTexNoise", {"Vector": T.cxyz(T.mul(c, 47.), T.mul(sn, 47.), 0.), "Scale": .075, "Detail": 2.0}).outputs[0]
    bm = T.mul(T.maprange(m2, .30, .68, .25, 1.45), I["Bench Relief"])
    w1 = T.node("ShaderNodeTexNoise", {"Vector": T.cxyz(T.mul(c, 9.), T.mul(sn, 9.), T.mul(qq, .22)), "Scale": .8, "Detail": 3.0}).outputs[0]
    qs = T.math("MAXIMUM", T.add(qq, T.mul(T.sub(w1, .5), T.maprange(qq, 0, 4, 0, 1.7)), T.mul(T.math("SINE", T.add(T.mul(qq, 1.31), 4.1)), T.maprange(qq, 0, 3, 0, .52))), 0.)          # flows 2-5 m thick that can be followed right round the pit
    u = T.math("DIVIDE", qs, TH); k = T.math("FLOOR", u); fr = T.math("FRACT", u)
    rk = T.math("POWER", RHO, k); fbk = T.mul(bm, FB, rk)
    tread = T.add(T.mul(T.math("DIVIDE", T.sub(1., rk), 1 - RHO), bm, FB, TH), T.mul(fbk, TH, T.maprange(T.math("DIVIDE", fr, T.math("MAXIMUM", fbk, .01)), 0, 1, 0, 1, interp="SMOOTHSTEP")))
    notch = T.mul(T.math("EXPONENT", T.mul(T.math("POWER", T.math("DIVIDE", T.sub(1., fr), .075), 2.), -1.)), .55, I["Bench Relief"])           # weak rubble at the foot of each flow
    rf = T.mul(Rl, npd); pf = T.cxyz(T.mul(c, rf), T.mul(sn, rf), 0.)
    zf, gm, gi, gd, fm = ground_layers(T, pf, cell, npd)
    # wall part
    t = T.math("DIVIDE", qq, spec.WALL_DEPTH, clamp=True)
    # overhang 10-15 m on N/E/W, recess 40 m below the surface, conduit undercut on the west
    fl = T.mul(T.curve(t, [(0, 0), (.20, .02), (.34, .30), (.6, .72), (1, 1)], label="Overhang"), 15.6, T.maprange(sn, -.85, -.25, .12, 1, interp="SMOOTHSTEP"))
    t0 = (40 - spec.FUNNEL_DEPTH) / spec.WALL_DEPTH
    rec = T.mul(T.math("EXPONENT", T.mul(T.math("POWER", T.math("DIVIDE", T.sub(t, t0), .022), 2.), -1.)), 2.6)
    con = T.mul(T.maprange(c, -.70, -.93, 0, 1, interp="SMOOTHSTEP"), T.maprange(t, .5, .85, 0, 1, interp="SMOOTHSTEP"), 38.0)
    but = T.math("SUBTRACT", T.node("ShaderNodeTexNoise", {"Vector": v3, "Scale": .06, "Detail": 2.0, "Roughness": .5}).outputs[0], .5)       # buttresses and alcoves
    wuv = T.cxyz(T.mul(T.math("DIVIDE", ang, math.tau), per), T.math("MULTIPLY", q, -1.), 0.)
    gw = T.maprange(cell, .012, .032, 1, 0)
    rw = T.add(Rl, T.mul(tread, -1.), fl, rec, con, notch, T.mul(but, T.maprange(q, 0., 9., 0, 1, interp="SMOOTHSTEP"), 9.0, I["Buttress"]))
    isw = T.math("GREATER_THAN", q, 0.)
    r = T.mix("FLOAT", isw, rf, rw)
    z = T.mix("FLOAT", isw, zf, T.sub(T.add(-spec.FUNNEL_DEPTH, T.sub(zf, funnel_z(T, npd)[0])), T.sub(qs, tread)))
    g = T.store(T.store(T.store(T.store(g, "geo_meso", gm), "geo_micro", gi), "geo_mid", gd), "npd", npd)
    g = T.store(T.store(g, "wuv", wuv, "FLOAT_VECTOR"), "geo_wall", gw); g = T.store(T.store(g, "flow", k), "flow_fr", fr)
    g = T.store(g, "pit_wall", T.maprange(q, -11., -3., 0, 1))
    g = T.node("GeometryNodeSetPosition", {"Geometry": g, "Position": T.cxyz(T.mul(c, r), T.mul(sn, r), z)})
    # jointed blocks: every Voronoi cell is a flat, tilted face in 3D, pushed along the surface normal -> no stretching on any slope
    p = T.pos(); nrm = T.node("GeometryNodeInputNormal").outputs[0]; nz = T.math("ABSOLUTE", T.xyz(nrm)[2]); steep = T.maprange(nz, .25, .75, 1, 0)
    pw = T.vec("ADD", p, T.vec("SCALE", T.vec("SUBTRACT", T.node("ShaderNodeTexNoise", {"Vector": p, "Scale": .45, "Detail": 1.0}).outputs["Color"], (.5, .5, .5)), scale=.40))
    px = T.xyz(pw); layer = T.add(T.mul(T.named("flow"), 5.37), T.mul(T.named("flow_fr"), .62)); edge_ = T.math("MINIMUM", T.named("flow_fr"), T.sub(1., T.named("flow_fr"))); inlay = T.maprange(edge_, .0, .09, 0, 1, interp="SMOOTHSTEP")
    def blocks(size, amp, tilt, crack, off, flow=False):
        v = T.vec("ADD", T.vec("MULTIPLY", pw, (1 / size, 1 / size, 1.75 / size)), (off, off * 1.7, off * .6)) if not flow else T.cxyz(T.add(T.mul(px[0], 1 / size), off), T.add(T.mul(px[1], 1 / size), off * 1.7), layer)        # flow: cooling joints stop at the top and foot of each flow
        f1 = T.node("ShaderNodeTexVoronoi", {"Vector": v, "Scale": 1.0, "Randomness": .92}, feature="F1"); ed = T.node("ShaderNodeTexVoronoi", {"Vector": v, "Scale": 1.0, "Randomness": .92}, feature="DISTANCE_TO_EDGE").outputs["Distance"]
        rc = T.vec("SUBTRACT", f1.outputs["Color"], (.5, .5, .5)); ti = T.vec("DOT_PRODUCT", T.vec("SUBTRACT", v, f1.outputs["Position"]), rc).outputs["Value"]
        soft = T.maprange(ed, 0., T.math("MAXIMUM", T.mul(cell, 1.6 / size), .022), 0, 1)             # faces meet in a joint a few mesh cells wide, so edges never alias
        return T.sub(T.mul(T.add(T.xyz(rc)[0], T.mul(ti, tilt)), amp, soft), T.mul(T.math("EXPONENT", T.mul(ed, -1 / crack)), amp, .55))
    def facet(size, amp, off, rot):
        """chiselled fracture: the Chebychev distance to scattered points is continuous and made of flat faces, so it breaks in straight, sharp edges"""
        v = T.node("ShaderNodeVectorRotate", {"Vector": T.vec("SCALE", pw, scale=1 / size), "Rotation": rot}, rotation_type="EULER_XYZ").outputs[0]
        d = T.node("ShaderNodeTexVoronoi", {"Vector": T.vec("ADD", v, (off, off * 1.7, off * .6)), "Scale": 1.0, "Randomness": 1.}, feature="F1", distance="CHEBYCHEV").outputs["Distance"]
        return T.mul(T.sub(.42, d), amp)
    big = T.add(T.mul(blocks(2.7, .95, .95, .020, 3., True), inlay), T.mul(facet(1.35, .85, 11., (.5, .3, .9)), T.maprange(cell, .30, .60, 1, 0)))
    small = T.add(T.mul(facet(.52, .30, 23., (1.1, .4, .2)), T.maprange(cell, .11, .22, 1, 0)), T.mul(facet(.19, .050, 37., (.3, .9, 1.4)), T.maprange(cell, .04, .08, 1, 0)), T.mul(facet(.07, .020, 51., (.8, .2, .6)), T.maprange(cell, .014, .028, 1, 0)))
    outc = T.node("ShaderNodeTexNoise", {"Vector": p, "Scale": .16, "Detail": 4.0, "Roughness": .6}).outputs[0]
    rock = T.math("MAXIMUM", T.mul(T.maprange(q, -.6, 1.0, 0, 1, interp="SMOOTHSTEP"), T.maprange(steep, 0, 1, .45, 1)), T.mul(T.maprange(T.add(outc, T.mul(q, .022)), .50, .60, 0, 1), T.maprange(q, -9., -2., 0, .55)))      # outcrops poke through the dust just above the lip
    hw = T.add(T.mul(T.height("wall_h", wuv), .20, I["Wall Relief"], steep), T.mul(T.height("rock_h", T.vec("ADD", wuv, (3.7, 1.9, 0))), gw, .6, I["Fine Relief"], steep))
    dn = T.mul(rock, T.add(T.mul(big, I["Wall Relief"]), T.mul(small, I["Fine Relief"]), T.mul(hw, T.maprange(q, 0., 2.2, 0, 1))))
    g = T.node("GeometryNodeSetPosition", {"Geometry": g, "Offset": T.vec("SCALE", nrm, scale=T.mul(dn, NSIGN))})
    # drop collapsed quads outside the parameter range
    g = T.node("GeometryNodeDeleteGeometry", {"Geometry": g, "Selection": T.math("LESS_THAN", T.node("GeometryNodeInputMeshFaceArea").outputs[0], 1e-9)}, domain="FACE")
    g = T.node("GeometryNodeSetMaterial", {"Geometry": T.node("GeometryNodeSetShadeSmooth", {0: g}), "Material": I["Material"]})
    return T.finish(g)


# --------------------------------------------------------------------- pit floor
def floor_group():
    ng = bpy.data.node_groups.get("Film_Floor_GN")
    if ng: return ng
    T = GN("Film_Floor_GN", {"Material": bpy.data.materials["Film_Regolith"]})
    g = T.node("GeometryNodeMeshGrid", {"Size X": 220., "Size Y": 200., "Vertices X": 900, "Vertices Y": 820})
    g = T.node("GeometryNodeTransform", {"Geometry": g.outputs[0], "Translation": (-20., 0, 0)})
    p = T.pos()
    r = T.vec("DISTANCE", p, (5., 0, 0)).outputs["Value"]
    n = T.node("ShaderNodeTexNoise", {"Vector": p, "Scale": .05, "Detail": 12.0, "Roughness": .6}).outputs[0]
    z = T.add(T.maprange(r, 0, 115, spec.MOUND_HEIGHT, 0, interp="SMOOTHSTEP"), T.mul(T.sub(n, .5), 9.), T.mul(T.height("wall_h", p), .5), spec.FLOOR_Z)
    g = T.store(T.store(T.store(g, "geo_meso", 1.0), "geo_micro", 0.0), "geo_mid", 0.0)
    g = T.node("GeometryNodeSetPosition", {"Geometry": g, "Offset": T.cxyz(0., 0., z)})
    g = T.node("GeometryNodeSetMaterial", {"Geometry": T.node("GeometryNodeSetShadeSmooth", {0: g}), "Material": T.i["Material"]})
    return T.finish(g)


# --------------------------------------------------------------------- rocks
def rock_collection():
    col = bpy.data.collections.get("ROCK_LIBRARY")
    if col: return col
    col = bpy.data.collections.new("ROCK_LIBRARY")
    import bmesh
    rng = np.random.default_rng(5)
    mat = bpy.data.materials["Film_Rock"]
    for k in range(10):
        bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=6, radius=1.0)
        me = bpy.data.meshes.new(f"rock_{k:02d}"); bm.to_mesh(me); bm.free()
        co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        el = np.array([1.0, rng.uniform(.66, .96), rng.uniform(.50, .82)])
        co *= el * (1 + .10 * np.sin(co @ rng.normal(size=3) * 2.1 + rng.uniform(0, 6.28)))[:, None]
        wear = rng.uniform(.012, .060)                                           # fresh and angular ... old and rounded
        for j in range(rng.integers(22, 36)):                   # split by random joint planes
            nrm = rng.normal(size=3); nrm /= np.linalg.norm(nrm)
            d = np.linalg.norm(nrm * el) * rng.uniform(.66, .97)
            soft = wear * rng.uniform(.6, 1.6); cut = soft * np.logaddexp(0, (co @ nrm - d) / soft)
            co -= cut[:, None] * nrm
        r = co / np.linalg.norm(co, axis=1, keepdims=True); dn = np.zeros(len(co))
        for size, amp in ((.42, .050), (.17, .018), (.07, .007)):                # chipped facets: Voronoi cells, each a flat tilted face
            c_ = rng.uniform(-1.1, 1.1, (int(10 / size ** 3 * .55), 3)); _, ix = cKDTree(c_).query(co + .15 * size * np.sin(co[:, [1, 2, 0]] * 7 / size)); of = rng.normal(0, 1, len(c_)); ti = rng.normal(0, 1, (len(c_), 3))
            dn += amp * (of[ix] * .5 + ((co - c_[ix]) * ti[ix]).sum(1) / size * .7)
        wp = co + .12 * np.sin(co[:, [2, 0, 1]] * 5.3 + rng.uniform(0, 6.28, 3))
        for f, a in ((6, .014), (13, .009), (27, .0055), (55, .003)):
            for _ in range(22): dn += a / 4.7 * np.sin(wp @ (rng.normal(size=3) * f) + rng.uniform(0, 6.28))
        co += r * dn[:, None]
        co -= (co.max(0) + co.min(0)) / 2
        co /= np.abs(co).max()
        me.vertices.foreach_set("co", co.ravel().astype(np.float32)); me.update()
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool)); me.materials.append(mat)
        col.objects.link(bpy.data.objects.new(me.name, me))
    return col


def scatter_group():
    ng = bpy.data.node_groups.get("Film_Rock_Scatter_GN")
    if ng: return ng
    T = GN("Film_Rock_Scatter_GN", {"Rocks": bpy.data.collections["ROCK_LIBRARY"], "Density": 1.0, "Min Size": .01, "Max Size": .1, "Power": 3.0,
                                    "Falloff X": 0., "Falloff Y": 0., "Radius": 10., "Sink": .3, "Seed": 1, "NPD Max": 1e6, "Clear Radius": 0., "Evenness": .03, "Lens A X": 1e6, "Lens A Y": 1e6, "Lens B X": 1e6, "Lens B Y": 1e6, "Lens Clearance": 0.})
    s = T.ng.interface.new_socket("Surface", in_out="INPUT", socket_type="NodeSocketObject")
    T.i["Surface"] = next(o for o in T.gi.outputs if o.name == "Surface")
    I = T.i
    surf = T.node("GeometryNodeObjectInfo", {"Object": I["Surface"]}, transform_space="RELATIVE").outputs["Geometry"]
    p = T.pos()
    d = T.vec("DISTANCE", T.vec("MULTIPLY", p, (1, 1, 0)), T.cxyz(I["Falloff X"], I["Falloff Y"], 0.)).outputs["Value"]
    dens = T.mul(I["Density"], T.maprange(T.math("DIVIDE", d, I["Radius"]), .35, 1.0, 1, 0, interp="SMOOTHSTEP"))
    clump = T.node("ShaderNodeTexNoise", {"Vector": T.vec("SCALE", p, scale=T.math("DIVIDE", 4.0, I["Radius"])), "Scale": 1.5, "Detail": 4.0}).outputs[0]
    dens = T.mul(dens, T.maprange(clump, .42, .66, I["Evenness"], 3.0))
    dens = T.mul(dens, T.math("LESS_THAN", T.named("npd"), I["NPD Max"]), T.math("GREATER_THAN", d, I["Clear Radius"]), T.math("GREATER_THAN", T.math("ABSOLUTE", T.xyz(T.node("GeometryNodeInputNormal").outputs[0])[2]), .70))          # nothing loose rests on a slope over 45 deg
    pa, pb = T.cxyz(I["Lens A X"], I["Lens A Y"], 0.), T.cxyz(I["Lens B X"], I["Lens B Y"], 0.); ab = T.vec("SUBTRACT", pb, pa); ap = T.vec("SUBTRACT", T.vec("MULTIPLY", p, (1, 1, 0)), pa); dot = lambda u, v: T.vec("DOT_PRODUCT", u, v).outputs["Value"]
    tt = T.math("DIVIDE", dot(ap, ab), T.math("MAXIMUM", dot(ab, ab), 1e-6), clamp=True); dens = T.mul(dens, T.math("GREATER_THAN", T.vec("LENGTH", T.vec("SUBTRACT", ap, T.vec("SCALE", ab, scale=tt))).outputs["Value"], I["Lens Clearance"]))          # no loose stone within a hand's reach of the camera path
    pts = T.node("GeometryNodeDistributePointsOnFaces", {"Mesh": surf, "Density": dens, "Seed": I["Seed"]}, distribute_method="RANDOM")
    seed = lambda k: T.math("ADD", I["Seed"], float(k))
    rv = T.out(T.node("FunctionNodeRandomValue", {"Seed": seed(3)}, data_type="FLOAT"), "Value")
    size = T.maprange(T.math("POWER", rv, I["Power"]), 0, 1, I["Min Size"], I["Max Size"])
    rot = T.out(T.node("FunctionNodeRandomValue", {0: (-.45, -.45, 0), 1: (.45, .45, math.tau), "Seed": seed(4)}, data_type="FLOAT_VECTOR"), "Value")
    sq = T.out(T.node("FunctionNodeRandomValue", {0: (.8, .8, .7), 1: (1.2, 1.2, 1.15), "Seed": seed(5)}, data_type="FLOAT_VECTOR"), "Value")
    ci = T.node("GeometryNodeCollectionInfo", {"Collection": I["Rocks"], "Separate Children": True, "Reset Children": True})
    half = T.mul(size, .5)
    pt = T.node("GeometryNodeSetPosition", {"Geometry": pts.outputs["Points"], "Offset": T.cxyz(0., 0., T.mul(half, T.sub(.55, T.mul(I["Sink"], 2.))))})
    inst = T.node("GeometryNodeInstanceOnPoints", {"Points": pt, "Instance": ci.outputs[0], "Pick Instance": True, "Rotation": rot,
                                                   "Scale": T.vec("SCALE", sq, scale=half)})
    return T.finish(inst)


# --------------------------------------------------------------------- materials (image based, fast on any device)
class MT(Tree):
    def __init__(self, name):
        self.mat = bpy.data.materials.new(name); self.mat.use_nodes = True
        super().__init__(self.mat.node_tree); self.n.clear()
    def attr(self, n, out="Fac"): return self.node("ShaderNodeAttribute", attribute_name=n).outputs[out]
    def tex(self, name, uv, scale=1.0, interp="Linear", offset=None, box=None):
        m = META.get(name) or META[name.replace("_a", "_h")]
        v = self.vec("SCALE", uv, scale=1 / (m["tile"] * scale))
        if offset: v = self.vec("ADD", v, offset)
        nd = self.node("ShaderNodeTexImage", {"Vector": v}, image=image(name), interpolation=interp)
        if box is not None: nd.projection, nd.projection_blend = "BOX", box
        return nd.outputs["Color"]
    def bump(self, h, amp, normal=None, strength=1.0):
        i = {"Height": h, "Distance": amp, "Strength": strength}
        if normal is not None: i["Normal"] = normal
        return self.node("ShaderNodeBump", i).outputs[0]
    def done(self, shader):
        self.node("ShaderNodeOutputMaterial", {"Surface": shader}); self.layout(); return self.mat


rng_of = lambda n: META[n]["hi"] - META[n]["lo"]


def regolith(T, uv):
    """returns colour + normal of dusty mare soil at world position uv"""
    a = T.tex("meso_a", T.vec("ADD", uv, (118., 301., 0)))
    mac = T.tex("meso_a", T.vec("ADD", uv, (40., 95., 0)), 7.3)
    micro = T.tex("micro_h", uv); mu = T.vec("ADD", T.node("ShaderNodeVectorRotate", {"Vector": uv, "Angle": .61}, rotation_type="Z_AXIS"), (7.3, 21.9, 0)); mid = T.tex("micro_h", mu, MID)
    dist = T.node("ShaderNodeCameraData").outputs["View Distance"]; near = T.maprange(dist, 18., 70., 1, 0); nmid = T.maprange(dist, 90., 330., 1, 0)      # tiles fade out before they can be seen repeating
    v = T.math("ADD", T.math("MULTIPLY_ADD", a, .75, .62 - .375), T.math("MULTIPLY", T.math("SUBTRACT", mac, .5), .55))
    tone = lambda h, k: T.math("MULTIPLY", T.math("MINIMUM", T.math("MAXIMUM", T.math("SUBTRACT", h, .62), .0), .25), k)          # stones a little lighter than the fines
    v = T.math("ADD", v, T.math("ADD", T.math("MULTIPLY", tone(micro, .8), near), T.math("MULTIPLY", tone(mid, .6), nmid)))
    v = T.math("MULTIPLY", v, T.math("SUBTRACT", 1.0, T.math("MULTIPLY", T.attr("disturbed"), .26)))          # wheel tracks and bag prints
    col = T.vec("SCALE", (.122, .115, .107), scale=v).outputs[0]
    gm = T.math("SUBTRACT", 1.0, T.attr("geo_meso")); rest = T.math("SUBTRACT", T.math("MULTIPLY", micro, rng_of("micro_h")), T.math("MULTIPLY", T.math("MULTIPLY", T.tex("micro_lo_h", uv), rng_of("micro_lo_h")), T.attr("geo_micro"))); gd = T.math("MULTIPLY", T.math("SUBTRACT", 1.0, T.attr("geo_mid")), nmid)
    n = T.bump(T.math("MULTIPLY", T.tex("meso_h", T.vec("ADD", uv, (118., 301., 0))), gm), rng_of("meso_h"))
    n = T.bump(T.math("MULTIPLY", mid, gd), rng_of("micro_h") * MID * 1.35, n)
    n = T.bump(T.math("MULTIPLY", rest, near), 1.0, n, .9)                                 # only what the mesh could not carry
    n = T.bump(T.math("MULTIPLY", T.tex("grain_h", uv), near), rng_of("grain_h"), n, .55)
    return col, n


def matte(T, col, n):
    return T.node("ShaderNodeBsdfDiffuse", {"Color": col, "Normal": n, "Roughness": 1.0}).outputs[0]


def principled(T, col, n, rough=1.0, spec_=.12, **k):
    return T.node("ShaderNodeBsdfPrincipled", {"Base Color": col, "Normal": n, "Roughness": rough, "Specular IOR Level": spec_, "Diffuse Roughness": 1.0, **k}).outputs[0]


def rock_colour(T, uv3, wall=None):
    n = T.node("ShaderNodeTexNoise", {"Vector": uv3, "Scale": 3.0, "Detail": 5.0, "Roughness": .65}).outputs[0]
    return n


def build_materials():
    if bpy.data.materials.get("Film_Regolith"): return
    T = MT("Film_Regolith")
    p = T.node("ShaderNodeNewGeometry").outputs["Position"]
    c, n = regolith(T, T.vec("MULTIPLY", p, (1, 1, 0)))
    T.done(matte(T, c, n))

    # funnel dust above, fractured basalt below, dust on ledges
    T = MT("Film_Wall")
    geo = T.node("ShaderNodeNewGeometry"); p = geo.outputs["Position"]
    c, n = regolith(T, T.vec("MULTIPLY", p, (1, 1, 0)))
    soil = matte(T, c, n)
    w = T.attr("wuv", "Vector")
    al = T.tex("wall_a", w); al2 = T.tex("rock_a", p, 1.0, box=.3)
    tone = T.node("ShaderNodeTexNoise", {"Vector": T.vec("MULTIPLY", w, (.05, .22, 0)), "Scale": 1., "Detail": 4.0}).outputs[0]
    v = T.math("MULTIPLY", T.math("MULTIPLY_ADD", al, 1.1, .25), T.math("MULTIPLY_ADD", al2, .9, .5))
    flow = T.node("ShaderNodeTexNoise", {"Vector": T.vec("MULTIPLY", w, (.018, .42, 0)), "Scale": 1., "Detail": 3.5, "Roughness": .7}).outputs[0]                        # lava flows: horizontal, metres thick, laterally continuous
    v = T.math("MULTIPLY", T.math("MULTIPLY", v, T.maprange(tone, .3, .7, .75, 1.25)), T.maprange(flow, .36, .64, .55, 1.45))
    v = T.math("MULTIPLY", v, T.maprange(T.node("ShaderNodeTexWhiteNoise", {"W": T.math("ROUND", T.attr("flow"))}, noise_dimensions="1D").outputs["Value"], 0, 1, .74, 1.26))      # every flow has its own tone
    rc = T.mix("RGBA", T.maprange(tone, .42, .62, 0, 1), (.088, .082, .077, 1), (.103, .091, .080, 1)).outputs[2]
    col = T.vec("SCALE", rc, scale=v).outputs[0]
    gw = T.math("SUBTRACT", 1.0, T.attr("geo_wall"))
    bn = T.bump(T.math("MULTIPLY", T.tex("wall_h", w), gw), rng_of("wall_h") * .30)
    bn = T.bump(T.math("MULTIPLY", T.tex("rock_h", p, 1.0, box=.3), T.math("MULTIPLY_ADD", gw, .75, .25)), rng_of("rock_h"), bn)
    bn = T.bump(T.tex("rock_h", p, .13, box=.3), rng_of("rock_h") * .13, bn, .8)
    rock = principled(T, col, bn, .82, .30)
    up = T.xyz_(geo.outputs["Normal"]) if hasattr(T, "xyz_") else T.node("ShaderNodeSeparateXYZ", {0: geo.outputs["Normal"]}).outputs["Z"]
    dust = T.maprange(T.math("ADD", up, T.math("MULTIPLY", T.math("SUBTRACT", al2, .5), .35)), .62, .90, 0, 1)
    f = T.math("MULTIPLY", T.attr("pit_wall"), T.math("SUBTRACT", 1.0, dust), clamp=True)
    T.done(T.node("ShaderNodeMixShader", {0: f, 1: soil, 2: rock}).outputs[0])

    # loose basalt blocks
    T = MT("Film_Rock")
    tc = T.node("ShaderNodeTexCoord").outputs["Object"]; oi = T.node("ShaderNodeObjectInfo")
    geo = T.node("ShaderNodeNewGeometry")
    n1 = T.node("ShaderNodeTexNoise", {"Vector": tc, "Scale": 2.2, "Detail": 7.0, "Roughness": .68}).outputs[0]
    n2 = T.node("ShaderNodeTexNoise", {"Vector": tc, "Scale": 26.0, "Detail": 3.0, "Roughness": .7}).outputs[0]
    v = T.math("MULTIPLY", T.maprange(n1, .3, .7, .75, 1.25), T.math("MULTIPLY_ADD", oi.outputs["Random"], .30, .88))
    v = T.math("MULTIPLY", v, T.maprange(n2, .3, .7, .8, 1.2))
    col = T.vec("SCALE", (.108, .101, .093), scale=v).outputs[0]
    size = T.vec("LENGTH", T.node("ShaderNodeVectorTransform", {"Vector": (1., 0., 0.)}, vector_type="VECTOR", convert_from="OBJECT", convert_to="WORLD").outputs[0]).outputs["Value"]
    bn = T.bump(T.math("ADD", n1, T.math("MULTIPLY", n2, .30)), T.math("MULTIPLY", size, .11))          # relief in proportion to the stone
    up = T.node("ShaderNodeSeparateXYZ", {0: geo.outputs["Normal"]}).outputs["Z"]
    skirt = T.maprange(T.math("ADD", T.node("ShaderNodeSeparateXYZ", {0: tc}).outputs["Z"], T.math("MULTIPLY", T.math("SUBTRACT", n1, .5), .6)), -.25, .10, .85, 0)      # soil banked against the foot
    dust = T.math("MAXIMUM", T.maprange(T.math("ADD", up, T.math("SUBTRACT", n1, .5)), .55, .95, 0, .75), skirt)
    col = T.mix("RGBA", dust, col, (.083, .078, .073, 1)).outputs[2]          # the same dust as the ground around them
    T.done(principled(T, col, bn, .85, .25))


# --------------------------------------------------------------------- scene assembly
def new_scene(name, cam_loc=(0, 0, 0)):
    sc = bpy.data.scenes.new(name)
    sc.unit_settings.system = "METRIC"
    r, c = sc.render, sc.cycles
    r.engine = "CYCLES"; r.resolution_x, r.resolution_y, r.fps = 1920, 804, 24
    r.use_persistent_data = True; r.use_motion_blur = True; r.motion_blur_shutter = .5
    r.film_transparent = False
    c.samples, c.use_adaptive_sampling, c.adaptive_threshold = 96, True, .03
    c.use_denoising, c.denoiser, c.denoising_input_passes, c.denoising_prefilter = True, "OPENIMAGEDENOISE", "RGB_ALBEDO_NORMAL", "NONE"
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.volume_bounces, c.transparent_max_bounces = 6, 3, 3, 4, 0, 8
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect = 4.0
    c.use_light_tree = True          # picks lights by strength: otherwise half the samples would go to the faint earthshine
    c.use_animated_seed = True         # what noise is left moves like film grain instead of standing still on the screen
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = .45
    w = bpy.data.worlds.get("Film_Vacuum")
    if not w:
        w = bpy.data.worlds.new("Film_Vacuum"); w.use_nodes = True
        b = w.node_tree.nodes["Background"]; b.inputs[0].default_value = (0, 0, 0, 1); b.inputs[1].default_value = 0
    sc.world = w
    return sc


def add_sun(sc, az=None, el=SUN_EL, energy=16.0, fill=4e-5):
    """fill = earthshine / sunlight. A half-lit Earth gives about 5 lx against 130 000 lx of sun: shadows are lit by the ground, not by the sky"""
    az = sun_azimuth(el) if az is None else az
    L = bpy.data.lights.new(sc.name + "_Sun", "SUN"); L.energy, L.angle, L.color = energy, math.radians(.53), (1., 1., 1.)
    o = bpy.data.objects.new(L.name, L); sc.collection.objects.link(o)
    o.rotation_euler = sun_dir(az, el).to_track_quat("Z", "Y").to_euler()
    if fill:                                       # earthshine: a real level, real position
        F = bpy.data.lights.new(sc.name + "_Earthshine", "SUN"); F.energy, F.angle, F.color = fill * energy, math.radians(1.9), (.62, .78, 1.0)
        F.specular_factor = .3
        f = bpy.data.objects.new(F.name, F); sc.collection.objects.link(f)
        f.rotation_euler = sun_dir(*earth_direction()).to_track_quat("Z", "Y").to_euler()
    return o


def add_ground(sc, cx, cy, cells=1800, d0=.006, extent=12000., cut=1.55, relief=False):
    """relief: craters from 13 cm to 6.5 m are real hollows in the mesh near the centre; without it they come from the bump map alone (flatter ground, for level landing and driving)"""
    build_materials()
    return add_gn(sc, sc.name + "_Mare", ground_group(), {"Center X": float(cx), "Center Y": float(cy), "Cells": cells, "First Cell": d0,
                  "Growth": grade_k(cells / 2, d0, extent), "Cut Below NPD": float(cut), "Mesh Relief": float(relief), "Material": bpy.data.materials["Film_Regolith"]})


def add_pit(sc, theta=90., depth=0., around=2600, down=1500, d0=.1, outer=1.6, relief=1.0, floor=True, fine=1.0, butt=1.0, ragged=1.0, bench=1.0):
    build_materials()
    o = add_gn(sc, sc.name + "_Pit", pit_group(), {"Theta Center": float(theta), "Depth Center": float(depth), "Cells Around": around, "Cells Down": down,
               "First Cell": d0, "Growth Around": grade_k(around / 2, d0, 146.), "Growth Down": grade_k(down / 2, d0, WALL_LEN + abs(depth) + 5),
               "Outer NPD": float(outer), "Wall Relief": float(relief), "Fine Relief": float(fine), "Buttress": float(butt), "Lip Raggedness": float(ragged), "Bench Relief": float(bench), "Material": bpy.data.materials["Film_Wall"]})
    if floor:
        add_gn(sc, sc.name + "_Floor", floor_group(), {"Material": bpy.data.materials["Film_Regolith"]})
    return o


def add_rocks(sc, surface, name, density, lo, hi, x, y, radius, power=3.0, sink=.3, seed=1, npd=1e6, clear=0., even=.03, lens=None, lens_r=0.):
    rock_collection()
    return add_gn(sc, f"{sc.name}_{name}", scatter_group(), {"Rocks": bpy.data.collections["ROCK_LIBRARY"], "Surface": surface, "Density": float(density),
                  "Min Size": float(lo), "Max Size": float(hi), "Power": float(power), "Falloff X": float(x), "Falloff Y": float(y), "Radius": float(radius),
                  "Sink": float(sink), "Seed": seed, "NPD Max": float(npd), "Clear Radius": float(clear), "Evenness": float(even), **(dict(zip(("Lens A X", "Lens A Y", "Lens B X", "Lens B Y"), map(float, (*lens[0], *lens[1])))) if lens else {}), "Lens Clearance": float(lens_r)})


def add_clods(sc, surface, x, y, radius=5.5, density=230, name="Clods", seed=61, even=.30, **k):
    """crumbs of regolith and small stones that cover the ground everywhere between the larger ones"""
    return add_rocks(sc, surface, name, density * 1.35, .004, .055, x, y, radius, 8., .36, seed, even=even, **k)


def camera(sc, name, lens=35, fstop=None, focus=None):
    c = bpy.data.cameras.new(name); c.lens = lens; c.clip_start, c.clip_end = .02, 40000; c.sensor_width = 36
    if fstop: c.dof.use_dof, c.dof.aperture_fstop, c.dof.focus_distance, c.dof.aperture_blades = True, fstop, focus or 3, 9
    o = bpy.data.objects.new(name, c); sc.collection.objects.link(o); sc.camera = o
    return o


def look(o, target, roll=0.0):
    o.rotation_mode = "QUATERNION"
    q = (Vector(target) - o.location).to_track_quat("-Z", "Y")
    if roll:
        from mathutils import Quaternion
        q = q @ Quaternion((0, 0, 1), roll)
    if o.rotation_quaternion.dot(q) < 0: q.negate()
    o.rotation_quaternion = q


class Ground:
    """Ray-cast the evaluated terrain so props sit exactly on the rendered surface."""
    def __init__(self, sc, ob, x, y, r):
        dg = sc.view_layers[0].depsgraph; dg.update()
        me = ob.evaluated_get(dg).to_mesh()
        co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        ls = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", ls); f = ls.reshape(-1, 4)
        keep = (np.abs(co[:, 0] - x) < r) & (np.abs(co[:, 1] - y) < r)
        fk = f[keep[f].all(1)]
        u, inv = np.unique(fk, return_inverse=True)
        self.co, self.f = co[u], inv.reshape(-1, 4)
        self.bvh = BVHTree.FromPolygons(self.co.tolist(), self.f.tolist())
        ob.evaluated_get(dg).to_mesh_clear()
    def z(self, x, y, default=0.0):
        h = self.bvh.ray_cast(Vector((x, y, 500)), Vector((0, 0, -1)))
        return h[0].z if h[0] else default
    def n(self, x, y):
        h = self.bvh.ray_cast(Vector((x, y, 500)), Vector((0, 0, -1)))
        return h[1] if h[1] else Vector((0, 0, 1))
