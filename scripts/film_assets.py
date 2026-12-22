"""Concept hardware: parent rover (PR), descender rover (DR), tetrahedral petal lander, airbags.

Original models, built from the execution plan's dimensions and layout because no CAD was supplied:
0.4973 x 0.4820 x 0.3233 m travel envelope, 1.80 m tetrahedron edge, winch and 200 m of tether on the DR, PR as anchor.
PR and DR drive toward local +Y; z = 0 is the wheel contact plane.
"""
import math, os
import bpy, bmesh, numpy as np
from mathutils import Matrix, Vector, Euler, noise as mn
import film_env as E
from film_env import MT

EDGE = 1.80
R_IN = EDGE / (2 * math.sqrt(3))            # base inradius = hinge line distance from centroid
H_FACE = EDGE * math.sqrt(3) / 2            # panel height, hinge line -> tip
CLOSED = math.degrees(math.pi - math.acos(1 / 3))     # 109.4712 deg from flat outward
TRAVEL = (0.4820, 0.4973, 0.3233)


# ===================================================================== materials
def dusty(T, shader, amount=.5, up=.5, seed=0.0, coord=None, scale=9.0, splash=.55, base=0.0, tone=(.125, .117, .108)):
    """layer of grey regolith dust: heavier on upward faces and in low-frequency patches"""
    geo = T.node("ShaderNodeNewGeometry"); tc = coord or T.node("ShaderNodeTexCoord").outputs["Object"]
    n = T.node("ShaderNodeTexNoise", {"Vector": T.vec("ADD", tc, (seed, 1.7, .3)), "Scale": scale, "Detail": 7.0, "Roughness": .66}).outputs[0]
    nz = T.node("ShaderNodeSeparateXYZ", {0: geo.outputs["Normal"]}).outputs["Z"]
    f = T.math("ADD", T.math("MULTIPLY", T.maprange(nz, -.1, 1, 0, 1), up), T.math("MULTIPLY", T.math("SUBTRACT", n, .5), 1.7))
    low = T.math("SUBTRACT", T.node("ShaderNodeSeparateXYZ", {0: geo.outputs["Position"]}).outputs["Z"], T.node("ShaderNodeSeparateXYZ", {0: T.node("ShaderNodeObjectInfo").outputs["Location"]}).outputs["Z"])
    f = T.math("ADD", T.math("MULTIPLY", T.maprange(f, .05, .85, 0, 1), amount), T.math("MULTIPLY", T.maprange(T.math("ADD", low, T.math("MULTIPLY", T.math("SUBTRACT", n, .5), .10)), .055, -.035, 0, 1), splash), clamp=True)
    if base: f = T.math("MAXIMUM", f, T.maprange(T.math("ADD", n, T.math("MULTIPLY", nz, .05)), .36, .66, base, .97))       # soil ground into every face, polished through in patches
    fine = T.node("ShaderNodeTexNoise", {"Vector": T.vec("ADD", tc, (seed, 4.1, 2.3)), "Scale": 420.0, "Detail": 2.0}).outputs[0]
    f = T.math("MULTIPLY", f, T.maprange(fine, .30, .62, .72, 1.0), clamp=True)
    clean = T.node("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="clean").outputs["Fac"]              # custom property on an object: 1 = straight out of the clean room
    f = T.math("MULTIPLY", f, T.math("SUBTRACT", 1.0, clean), clamp=True)
    d = T.node("ShaderNodeBsdfDiffuse", {"Color": (*tone, 1), "Roughness": 1.0})
    return T.node("ShaderNodeMixShader", {0: f, 1: shader, 2: d.outputs[0]}).outputs[0]


def P(T, **k):
    m = {"col": "Base Color", "rough": "Roughness", "metal": "Metallic", "n": "Normal", "spec": "Specular IOR Level", "coat": "Coat Weight",
         "coatr": "Coat Roughness", "sheen": "Sheen Weight", "em": "Emission Color", "ems": "Emission Strength", "aniso": "Anisotropic", "sss": "Subsurface Weight"}
    return T.node("ShaderNodeBsdfPrincipled", {m[a]: v for a, v in k.items()}).outputs[0]


def c4(*c): return (*c, 1.0)


def build_materials():
    if bpy.data.materials.get("HW_Aluminium"): return
    E.build_materials()
    def obj(T): return T.node("ShaderNodeTexCoord").outputs["Object"]
    def nse(T, v, s, d=4., r=.55): return T.node("ShaderNodeTexNoise", {"Vector": v, "Scale": s, "Detail": d, "Roughness": r}).outputs[0]

    for name, col, r0, r1, dust in (("HW_WheelAlloy", (.175, .170, .165), .34, .58, .74), ("HW_WheelCleat", (.215, .205, .195), .30, .55, .70), ("HW_Aluminium", (.24, .242, .247), .42, .62, .74), ("HW_Alodine", (.34, .27, .115), .30, .50, .45), ("HW_Titanium", (.27, .255, .24), .32, .55, .60), ("HW_DarkAnodised", (.045, .047, .052), .30, .5, .45)):
        T = MT(name); v = obj(T)
        s = nse(T, T.vec("MULTIPLY", v, (18, 420, 420)), 1.0, 3.0)          # machining marks
        k = nse(T, v, 30, 6, .65)
        rough = T.maprange(T.math("ADD", T.math("MULTIPLY", s, .45), T.math("MULTIPLY", k, .55)), .3, .7, r0, r1)
        T.done(dusty(T, P(T, col=c4(*col), metal=1.0, rough=rough, n=T.bump(s, .00012, strength=.5)), dust, .55, base=.16 if "Wheel" in name else 0., tone=(.082, .076, .069) if "Wheel" in name else (.125, .117, .108)))

    T = MT("HW_WhitePaint"); v = obj(T); k = nse(T, v, 60, 6, .7)
    T.done(dusty(T, P(T, col=T.mix("RGBA", T.maprange(k, .35, .75, 0, 1), c4(.175, .172, .166), c4(.120, .115, .107)).outputs[2], rough=.52, spec=.40, n=T.bump(k, .0002, strength=.4)), .76, .6))

    T = MT("HW_FramePaint"); v = obj(T); k = nse(T, v, 45, 6, .7)             # thermal grey paint, chipped along the edges: no mirror glints on a 30 mm rail
    T.done(dusty(T, P(T, col=T.mix("RGBA", T.maprange(k, .30, .70, 0, 1), c4(.150, .148, .144), c4(.095, .092, .086)).outputs[2], rough=.62, spec=.35, n=T.bump(k, .0004, strength=.6)), .62, .5))

    T = MT("HW_GoldMLI"); v = obj(T)                                        # crinkled aluminised Kapton
    w = T.mix("RGBA", .035, v, T.node("ShaderNodeTexNoise", {"Vector": v, "Scale": 22., "Detail": 3.}).outputs["Color"], blend="LINEAR_LIGHT").outputs[2]
    a = T.node("ShaderNodeTexVoronoi", {"Vector": w, "Scale": 38.0}, feature="DISTANCE_TO_EDGE").outputs["Distance"]
    b = T.node("ShaderNodeTexVoronoi", {"Vector": w, "Scale": 95.0}, feature="F1").outputs["Distance"]
    h = T.math("ADD", T.math("MULTIPLY", T.maprange(a, 0, .3, 0, 1), 1.0), T.math("MULTIPLY", b, .5))
    T.done(dusty(T, P(T, col=c4(.95, .62, .24), metal=1.0, rough=T.maprange(b, 0, .7, .14, .30), n=T.bump(h, .0045)), .34, .5))

    T = MT("HW_Carbon"); v = obj(T)
    ck = T.node("ShaderNodeTexChecker", {"Vector": T.node("ShaderNodeMapping", {"Vector": v, "Rotation": (0, 0, .785)}), "Scale": 260.0}).outputs["Fac"]
    T.done(dusty(T, P(T, col=T.mix("RGBA", ck, c4(.018, .019, .021), c4(.040, .042, .046)).outputs[2], rough=T.math("MULTIPLY_ADD", ck, .16, .30), spec=.5, coat=.5, coatr=.12), .42, .55))

    T = MT("HW_Solar"); v = obj(T)                                           # triple-junction cells with silver grid fingers
    br = T.node("ShaderNodeTexBrick", {"Vector": v, "Color1": c4(.0090, .0115, .0235), "Color2": c4(.0125, .0155, .0300), "Mortar": c4(.32, .33, .35), "Scale": 1.0,
                "Mortar Size": .0011, "Mortar Smooth": .0, "Brick Width": .080, "Row Height": .040}, offset=0.0)
    s = T.node("ShaderNodeSeparateXYZ", {0: v})
    fing = T.math("LESS_THAN", T.math("FRACT", T.math("MULTIPLY", s.outputs[0], 1 / .0040)), .10)
    col = T.mix("RGBA", T.math("MULTIPLY", fing, .55), br.outputs["Color"], c4(.30, .31, .34)).outputs[2]
    T.done(dusty(T, P(T, col=col, rough=.22, spec=.6, coat=1.0, coatr=.05, metal=.25), .46, .60, splash=0.))

    T = MT("HW_LensGlass"); T.done(P(T, col=c4(.004, .004, .008), rough=.03, spec=.9, coat=1.0, coatr=.0, n=T.node("ShaderNodeNewGeometry").outputs["Normal"]))
    T = MT("HW_LED")
    em = T.node("ShaderNodeEmission", {"Color": c4(1.0, .93, .82), "Strength": 60.0}); T.done(em.outputs[0])
    T = MT("HW_LED_Off"); T.done(P(T, col=c4(.75, .74, .68), rough=.12, coat=1.0, coatr=.02))
    T = MT("HW_Rubber"); v = obj(T); T.done(dusty(T, P(T, col=c4(.022, .022, .023), rough=.7, n=T.bump(nse(T, v, 300), .0002)), .5, .5))
    T = MT("HW_CableOrange"); T.done(dusty(T, P(T, col=c4(.62, .16, .025), rough=.5), .35, .4))
    T = MT("HW_Copper"); T.done(dusty(T, P(T, col=c4(.78, .38, .22), metal=1.0, rough=.3), .3, .4))
    T = MT("HW_Tether")                                                       # braided aramid sleeve
    uv = T.node("ShaderNodeTexCoord").outputs["UV"]; s = T.node("ShaderNodeSeparateXYZ", {0: uv})
    b1 = T.math("SINE", T.math("ADD", T.math("MULTIPLY", s.outputs[0], 1500.), T.math("MULTIPLY", s.outputs[1], 25.13)))
    b2 = T.math("SINE", T.math("SUBTRACT", T.math("MULTIPLY", s.outputs[0], 1500.), T.math("MULTIPLY", s.outputs[1], 25.13)))
    br = T.math("MAXIMUM", b1, b2)
    T.done(P(T, col=T.mix("RGBA", T.maprange(br, -.2, 1, 0, 1), c4(.30, .15, .045), c4(.60, .37, .145)).outputs[2], rough=.6, sheen=.3, n=T.bump(br, .0004)))

    T = MT("HW_Webbing"); v = obj(T); s = T.node("ShaderNodeSeparateXYZ", {0: v})
    rb = T.math("SINE", T.math("MULTIPLY", T.math("ADD", s.outputs[0], s.outputs[1]), 2600.))
    T.done(dusty(T, P(T, col=T.mix("RGBA", T.maprange(rb, -1, 1, 0, 1), c4(.040, .042, .046), c4(.085, .088, .092)).outputs[2], rough=.7, sheen=.3, n=T.bump(rb, .0006)), .45, .4))

    # airbag cloth: Vectran-like weave, reinforced seams (attribute), wrinkles are geometry
    T = MT("HW_Airbag"); v = T.attr("rest", "Vector")
    seam = T.attr("seam"); crease = T.attr("crease")
    wv = T.vec("SCALE", v, scale=1.0).outputs[0]
    s = T.node("ShaderNodeSeparateXYZ", {0: wv})
    wx = T.math("SINE", T.math("MULTIPLY", T.math("ADD", s.outputs[0], T.math("MULTIPLY", s.outputs[2], .8)), 1900.))
    wy = T.math("SINE", T.math("MULTIPLY", T.math("ADD", s.outputs[1], T.math("MULTIPLY", s.outputs[2], .6)), 1900.))
    weave = T.math("MULTIPLY", wx, wy)
    k = nse(T, v, 3.2, 8, .62); k2 = nse(T, v, 40, 5, .7)
    base = T.mix("RGBA", T.maprange(k, .35, .68, 0, 1), c4(.300, .268, .214), c4(.200, .176, .140)).outputs[2]
    base = T.mix("RGBA", T.math("MULTIPLY", seam, .60), base, c4(.110, .088, .062)).outputs[2]
    base = T.mix("RGBA", T.math("MULTIPLY", crease, .55), base, c4(.085, .074, .060)).outputs[2]
    # tension wrinkles: ridged, drawn out along the cloth, 2-6 cm apart; and soil picked up on earlier bounces
    wr = T.vec("ADD", T.vec("MULTIPLY", v, (7., 19., 11.)), T.vec("SCALE", T.node("ShaderNodeTexNoise", {"Vector": v, "Scale": 2.6, "Detail": 2.0}).outputs["Color"], scale=5.))
    ridge = lambda sc_, off: T.math("POWER", T.math("SUBTRACT", 1., T.math("ABSOLUTE", T.math("MULTIPLY", T.math("SUBTRACT", nse(T, T.vec("ADD", wr, (off, off, 0)), sc_, 2., .5), .5), 4.2)), clamp=True), 2.2)
    n = T.bump(T.math("ADD", ridge(1., 0.), T.math("MULTIPLY", ridge(2.3, 9.), .45)), T.math("MULTIPLY_ADD", T.attr("slack"), .0044, .0006), strength=.75)          # pressure pulls the cloth smooth; gathered cloth keeps its folds
    n = T.bump(T.math("ADD", T.math("MULTIPLY", k2, .7), T.math("MULTIPLY", weave, .04)), .0006, n)
    soil_ = T.math("MULTIPLY", T.maprange(T.math("ADD", nse(T, T.vec("ADD", v, (4.4, 1.9, 7.7)), 1.7, 3., .55), T.math("MULTIPLY", T.math("SUBTRACT", k2, .5), .55)), .47, .66, 0, .74), T.math("SUBTRACT", 1., T.math("MULTIPLY", crease, .6)))
    base = T.mix("RGBA", soil_, base, c4(.112, .104, .095)).outputs[2]
    st = T.math("GREATER_THAN", T.math("SINE", T.math("MULTIPLY", T.attr("stitch"), 700.)), .25)
    n = T.bump(T.math("MULTIPLY", seam, T.math("MULTIPLY_ADD", st, .5, .8)), .006, n)
    T.done(dusty(T, P(T, col=base, rough=.74, spec=.25, sheen=.25, n=n), .72, .30, coord=v, scale=2.2, splash=0.))


# ===================================================================== mesh kit
class Part:
    def __init__(self, name):
        self.name, self.bm, self.mats = name, bmesh.new(), []

    def _mi(self, m):
        if m not in self.mats: self.mats.append(m)
        return self.mats.index(m)

    def _emit(self, tmp, mat, M):
        tmp.transform(M); i = self._mi(mat); me = bpy.data.meshes.new("t"); 
        for f in tmp.faces: f.material_index = i
        tmp.to_mesh(me); tmp.free(); self.bm.from_mesh(me); bpy.data.meshes.remove(me)

    @staticmethod
    def M(loc=(0, 0, 0), rot=(0, 0, 0)):
        return Matrix.Translation(loc) @ Euler([math.radians(a) for a in rot]).to_matrix().to_4x4()

    def _bevel(self, b, w, seg=2, ang=30):
        if w <= 0: return
        ed = [e for e in b.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > math.radians(ang)]
        bmesh.ops.bevel(b, geom=ed, offset=w, segments=seg, profile=.6, affect="EDGES", clamp_overlap=True)

    def box(self, size, loc=(0, 0, 0), rot=(0, 0, 0), mat="HW_Aluminium", bevel=.002, seg=2, taper=None, pre=None):
        b = bmesh.new(); bmesh.ops.create_cube(b, size=1.0)
        for v in b.verts:
            v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
            if taper and v.co.z > 0: v.co.x *= taper[0]; v.co.y *= taper[1]
        self._bevel(b, bevel, seg); M = self.M(loc, rot); self._emit(b, mat, (pre @ M) if pre else M)

    def prism(self, pts, h, loc=(0, 0, 0), rot=(0, 0, 0), mat="HW_Aluminium", bevel=.0015, seg=2, pre=None):
        """extrude an XY polygon along z, centred"""
        b = bmesh.new(); vs = [b.verts.new((x, y, -h / 2)) for x, y in pts]; f = b.faces.new(vs)
        r = bmesh.ops.extrude_face_region(b, geom=[f]); bmesh.ops.translate(b, vec=(0, 0, h), verts=[g for g in r["geom"] if isinstance(g, bmesh.types.BMVert)])
        bmesh.ops.recalc_face_normals(b, faces=b.faces); self._bevel(b, bevel, seg); M = self.M(loc, rot); self._emit(b, mat, (pre @ M) if pre else M)

    def lathe(self, prof, loc=(0, 0, 0), rot=(0, 0, 0), mat="HW_Aluminium", seg=48, pre=None, closed=False):
        """revolve (r, z) profile about z"""
        b = bmesh.new(); rings = []
        for r, z in prof:
            rings.append([b.verts.new((0, 0, z))] if r < 1e-7 else [b.verts.new((r * math.cos(math.tau * i / seg), r * math.sin(math.tau * i / seg), z)) for i in range(seg)])
        pr = list(zip(rings, rings[1:])) + ([(rings[-1], rings[0])] if closed else [])
        for A, B in pr:
            for i in range(seg):
                j = (i + 1) % seg
                q = [A[i % len(A)], A[j % len(A)], B[j % len(B)], B[i % len(B)]]
                u = []; [u.append(v) for v in q if v not in u]
                if len(u) > 2: b.faces.new(u)
        bmesh.ops.recalc_face_normals(b, faces=b.faces); M = self.M(loc, rot); self._emit(b, mat, (pre @ M) if pre else M)

    def cyl(self, r, h, loc=(0, 0, 0), rot=(0, 0, 0), mat="HW_Aluminium", bevel=.0015, seg=40, pre=None):
        b = min(bevel, r * .45, h * .45); c = b * .35
        self.lathe([(0, -h / 2), (r - b, -h / 2), (r - c, -h / 2 + c), (r, -h / 2 + b), (r, h / 2 - b), (r - c, h / 2 - c), (r - b, h / 2), (0, h / 2)], loc, rot, mat, seg, pre)

    def ring(self, r0, r1, h, loc=(0, 0, 0), rot=(0, 0, 0), mat="HW_Aluminium", bevel=.001, seg=48, pre=None):
        b = bevel
        self.lathe([(r0 + b, -h / 2), (r1 - b, -h / 2), (r1, -h / 2 + b), (r1, h / 2 - b), (r1 - b, h / 2), (r0 + b, h / 2), (r0, h / 2 - b), (r0, -h / 2 + b)], loc, rot, mat, seg, pre, closed=True)

    def bolt(self, loc, rot=(0, 0, 0), r=.0026, h=.0024, mat="HW_Titanium", pre=None):
        self.cyl(r * 1.45, .0007, loc, rot, mat, .0002, 14, pre)
        M = self.M(loc, rot) @ Matrix.Translation((0, 0, h / 2))
        b = bmesh.new(); bmesh.ops.create_cone(b, cap_ends=True, segments=6, radius1=r, radius2=r * .94, depth=h)
        self._bevel(b, .0003, 1); self._emit(b, mat, (pre @ M) if pre else M)

    def bolts(self, pts, rot=(0, 0, 0), **k):
        for p in pts: self.bolt(p, rot, **k)

    def tube(self, pts, r, mat="HW_Rubber", seg=10, smooth=6, pre=None):
        P_ = [Vector(p) for p in pts]
        if smooth and len(P_) > 2:                                      # Catmull-Rom
            Q = [P_[0]] + P_ + [P_[-1]]; out = []
            for i in range(1, len(Q) - 2):
                for s in range(smooth):
                    t = s / smooth; a, b_, c, d = Q[i - 1:i + 3]
                    out.append(.5 * ((2 * b_) + (c - a) * t + (2 * a - 5 * b_ + 4 * c - d) * t * t + (3 * b_ - a - 3 * c + d) * t ** 3))
            P_ = out + [P_[-1]]
        b = bmesh.new(); rings = []; up = Vector((0, 0, 1))
        for i, p in enumerate(P_):
            t = (P_[min(i + 1, len(P_) - 1)] - P_[max(i - 1, 0)]).normalized()
            if abs(t.dot(up)) > .95: up = Vector((1, 0, 0)) if abs(t.x) < .9 else Vector((0, 1, 0))
            x = t.cross(up).normalized(); y = x.cross(t); up = y
            rings.append([b.verts.new(p + r * (math.cos(math.tau * k / seg) * x + math.sin(math.tau * k / seg) * y)) for k in range(seg)])
        for A, B in zip(rings, rings[1:]):
            for k in range(seg): b.faces.new((A[k], A[(k + 1) % seg], B[(k + 1) % seg], B[k]))
        b.faces.new(rings[0][::-1]); b.faces.new(rings[-1]); bmesh.ops.recalc_face_normals(b, faces=b.faces)
        self._emit(b, mat, pre or Matrix())

    def obj(self, coll, parent=None, loc=(0, 0, 0), angle=38):
        me = bpy.data.meshes.new(self.name); self.bm.to_mesh(me); self.bm.free()
        for m in self.mats: me.materials.append(bpy.data.materials[m])
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool)); me.set_sharp_from_angle(angle=math.radians(angle))
        o = bpy.data.objects.new(self.name, me); coll.objects.link(o); o.parent = parent; o.location = loc
        return o


def empty(coll, name, parent=None, loc=(0, 0, 0), size=.05):
    o = bpy.data.objects.new(name, None); o.empty_display_size = size; coll.objects.link(o); o.parent = parent; o.location = loc
    return o


# ===================================================================== wheel
def wheel_mesh(name, R, W, grousers, coll, spokes=8):
    """axle along x, outboard face toward +x"""
    p = Part(name); y = (0, 90, 0); w = W / 2; g = .0065
    r = R - g
    crown = [(r - .0035, -w), (r - .0005, -w + .0015), (r + .0008, -w * .5), (r + .0012, 0), (r + .0008, w * .5), (r - .0005, w - .0015), (r - .0035, w),
             (r - .0062, w - .001), (r - .0040, w * .8), (r - .0028, 0), (r - .0040, -w * .8), (r - .0062, -w + .001)]
    p.lathe(crown, rot=y, mat="HW_WheelAlloy", seg=96, closed=True)
    for i in range(grousers):                                       # chevron cleats
        a = 360 * i / grousers
        for s in (-1, 1):
            M = Matrix.Rotation(math.radians(a), 4, "X") @ Matrix.Translation((s * w * .47, 0, r + g / 2 - .0008)) @ Matrix.Rotation(math.radians(s * 20), 4, "Z")
            p.box((w * 1.02, .0030, g + .001), mat="HW_WheelCleat", bevel=.0007, seg=1, taper=(1, .6), pre=M)
    rh = R * .34
    for i in range(spokes):                                         # curved flexure spokes, two rows
        for sx in (-1, 1):
            a0 = math.tau * (i + (.5 if sx > 0 else 0)) / spokes; pts = []
            for t in np.linspace(0, 1, 9):
                rr = rh * .9 + (r - .004 - rh * .9) * t; aa = a0 + sx * .62 * math.sin(t * math.pi * .5)
                pts.append((sx * w * (.30 + .45 * t), rr * math.cos(aa), rr * math.sin(aa)))
            for q0, q1 in zip(pts, pts[1:]):
                q0, q1 = Vector(q0), Vector(q1); d = q1 - q0
                fwd = d.normalized(); xax = Vector((1, 0, 0)); xax = (xax - fwd * xax.dot(fwd)).normalized(); n = fwd.cross(xax)
                M = Matrix((( xax.x, fwd.x, n.x, 0), (xax.y, fwd.y, n.y, 0), (xax.z, fwd.z, n.z, 0), (0, 0, 0, 1))); M.translation = (q0 + q1) / 2
                p.box((w * .42, d.length * 1.12, .0016), mat="HW_WheelAlloy", bevel=.0004, seg=1, pre=M)
    p.cyl(rh, W * .78, rot=y, mat="HW_DarkAnodised", bevel=.0025)
    p.cyl(rh * .80, W * .90, rot=y, mat="HW_WheelAlloy", bevel=.002)
    p.cyl(rh * .42, W * 1.02, rot=y, mat="HW_WhitePaint", bevel=.002)
    for i in range(6):
        a = math.tau * i / 6; p.bolt((W * .45, rh * .61 * math.cos(a), rh * .61 * math.sin(a)), (0, 90, 0), r=.0021 * R / .07, h=.002)
    p.ring(r - .010, r - .0055, .004, loc=(w * .86, 0, 0), rot=y, mat="HW_DarkAnodised", bevel=.0006, seg=72)
    p.ring(r - .010, r - .0055, .004, loc=(-w * .86, 0, 0), rot=y, mat="HW_DarkAnodised", bevel=.0006, seg=72)
    return p.obj(coll)


# ===================================================================== descender rover
DR_R, DR_W, DR_TRACK = .064, .044, .101
TETHER_D, TETHER_L, DRUM_R, DRUM_W, PACKING = .0015, 200.0, .020, .104, .78        # 1.5 mm line, 200 m of it, on a 40 x 104 mm drum


def wound_radius(left=TETHER_L):
    """outer radius of the winding with `left` metres still on the drum"""
    return math.sqrt(DRUM_R ** 2 + left * math.pi * (TETHER_D / 2) ** 2 / PACKING / (math.pi * DRUM_W))


def build_dr(coll, name="DR", left=TETHER_L):
    """two-wheel tethered descender: winch between the wheels, sensor head forward, tail boom aft. origin = axle centre"""
    root = empty(coll, name + "_ROOT", size=.12)
    wm = wheel_mesh(name + "_Wheel_L", DR_R, DR_W, 20, coll, 6); wm.parent = root; wm.location = (DR_TRACK, 0, 0)
    wr = bpy.data.objects.new(name + "_Wheel_R", wm.data); coll.objects.link(wr); wr.parent = root; wr.location = (-DR_TRACK, 0, 0)
    wr.rotation_euler = (0, 0, math.pi)
    p = Part(name + "_Body"); y = (0, 90, 0)
    for s in (-1, 1):                                               # winch side plates
        p.cyl(.0500, .007, (s * .067, 0, 0), y, "HW_DarkAnodised", .0015, 64)
        p.cyl(.030, .010, (s * .072, 0, 0), y, "HW_Aluminium", .0015, 48)
        for i in range(10):
            a = math.tau * i / 10; p.bolt((s * .0705, .0370 * math.cos(a), .0370 * math.sin(a)), (0, 90 * s, 0), r=.0017, h=.0018)
    rw, h_, rt = wound_radius(left), DRUM_W / 2, TETHER_D / 2; p.lathe([(.012, -.060), (.0445, -.059), (.0445, -h_ - .001), (DRUM_R, -h_), (DRUM_R, h_), (.0445, h_ + .001), (.0445, .059), (.012, .060)], rot=y, mat="HW_Aluminium", seg=64)
    p.lathe([(rw - rt * 1.4, -h_), (rw - rt * 1.4, h_)], rot=y, mat="HW_Tether", seg=64)                                          # buried layers
    for i in range(int(DRUM_W / TETHER_D)):                         # top layer, wrap by wrap
        p.lathe([(rw - rt + rt * math.cos(t), -h_ + (i + .5) * TETHER_D + rt * math.sin(t)) for t in np.linspace(0, math.tau, 7)[:-1]], rot=y, mat="HW_Tether", seg=48, closed=True)
    for a in (35, 145, 215, 325):                                   # tie bars, clear of a full drum
        r = math.radians(a); p.cyl(.0022, .130, (0, .0462 * math.cos(r), .0462 * math.sin(r)), y, "HW_Titanium", .0004, 16)
    # avionics + sensor head (forward, +y)
    p.box((.104, .040, .050), (0, .066, .006), mat="HW_GoldMLI", bevel=.004, seg=3)
    p.box((.108, .010, .056), (0, .089, .006), mat="HW_WhitePaint", bevel=.0025)
    p.box((.100, .003, .048), (0, .0955, .006), mat="HW_DarkAnodised", bevel=.001)
    for s in (-1, 1):
        p.cyl(.0105, .012, (s * .026, .101, .012), (90, 0, 0), "HW_DarkAnodised", .0012, 36)
        p.ring(.0070, .0098, .003, (s * .026, .1075, .012), (90, 0, 0), "HW_Aluminium", .0005, 36)
        p.lathe([(0, .0035), (.003, .0032), (.0055, .002), (.0071, 0)], (s * .026, .1068, .012), (-90, 0, 0), "HW_LensGlass", 32)
        p.box((.012, .002, .034), (s * .058, .072, .006), (0, 0, 90), mat="HW_Aluminium", bevel=.0005)
        p.bolts([(s * .049, .094, z) for z in (-.016, .028)], (-90, 0, 0), r=.0016, h=.0016)
    p.box((.058, .006, .013), (0, .100, -.0105), mat="HW_Aluminium", bevel=.0012)
    p.box((.010, .012, .030), (0, .100, .030), mat="HW_Carbon", bevel=.001)
    # tail boom with tether fairlead
    for s in (-1, 1):
        p.box((.005, .118, .011), (s * .050, -.070, -.002), (-4, 0, s * -13), "HW_Carbon", .001)
    p.box((.096, .012, .014), (0, -.128, .000), mat="HW_Aluminium", bevel=.0015)
    for s in (-1, 1): p.box((.011, .022, .017), (s * .0385, -.121, .001), (-4, 0, s * -13), "HW_Titanium", .0012); p.cyl(.0032, .021, (s * .0385, -.1235, .001), (0, 0, 0), "HW_Aluminium", .0006, 16)      # clevis: strut end bolted to the crossbar
    p.box((.030, .012, .012), (0, -.134, -.005), mat="HW_Aluminium", bevel=.0012)
    p.tube([(.006, -.004, rw), (.0045, -.045, rw * .69 - .003), (.001, -.112, rw * .18 - .004), (0, -.150, -.006)], rt, "HW_Tether", smooth=4)                                                      # line leaving the drum
    for s in (-1, 1): p.cyl(.0062, .020, (s * .0075, -.140, -.006), (0, 0, 0), "HW_Titanium", .001, 24)
    p.ring(.0042, .0085, .006, (0, -.151, -.006), (90, 0, 0), "HW_DarkAnodised", .001, 32)
    p.tube([(.030, .046, .030), (.045, .030, .046), (.055, 0, .052), (.052, -.03, .044), (.048, -.052, .010)], .0018, "HW_Rubber")
    p.tube([(-.030, .046, .030), (-.046, .028, .047), (-.055, -.004, .051), (-.050, -.05, .008)], .0015, "HW_CableOrange")
    p.cyl(.0011, .065, (.044, .062, .0614), mat="HW_Aluminium", bevel=.0002, seg=10); p.cyl(.0022, .004, (.044, .062, .0948), mat="HW_Rubber", bevel=.0008, seg=12)
    b = p.obj(coll, root)
    led = Part(name + "_Lamp"); led.box((.050, .002, .0075), (0, .1035, -.0105), mat="HW_LED_Off", bevel=.0006); lo = led.obj(coll, root)
    drum_exit = empty(coll, name + "_TetherExit", root, (0, -.154, -.006), .02)
    lamp = empty(coll, name + "_LampMount", root, (0, .110, -.0105), .02)
    return dict(root=root, wheels=[wm, wr], body=b, led=lo, exit=drum_exit, lamp=lamp)


# ===================================================================== parent rover
PR_R, PR_W, PR_TX, PR_WB = .078, .056, .2124, .1709
def build_pr(coll, name="PR", with_dr=True):
    root = empty(coll, name + "_ROOT", size=.25); y = (0, 90, 0); out = dict(root=root)
    body = empty(coll, name + "_BODY", root, (0, 0, PR_R), .1); out["body"] = body
    w0 = wheel_mesh(name + "_Wheel_FL", PR_R, PR_W, 24, coll, 8); out["wheels"] = {}
    rock = {}
    for s, sn in ((1, "L"), (-1, "R")):
        rk = empty(coll, f"{name}_ROCKER_{sn}", body, (s * .150, 0, .042), .04); rock[sn] = rk
        p = Part(f"{name}_Rocker_{sn}")
        z0 = -.042
        p.cyl(.020, .024, (s * .004, 0, 0), y, "HW_DarkAnodised", .002, 40); p.cyl(.013, .030, (s * .004, 0, 0), y, "HW_Aluminium", .0015, 32); p.bolt((s * .019, 0, 0), (0, 90 * s, 0), r=.004, h=.003)
        for f in (-1, 1):                                             # machined arm with lightening pockets
            a = Vector((0, f * .012, 0)); b = Vector((0, f * (PR_WB - .004), z0 + .006)); d = b - a
            ang = math.degrees(math.atan2(d.z, d.y)); L = d.length
            pts = [(-L / 2, -.0125), (L / 2 - .004, -.0095), (L / 2, 0), (L / 2 - .004, .0095), (-L / 2, .0125)]
            pre = Matrix.Translation((a + b) / 2) @ Matrix.Rotation(math.radians(ang), 4, "X") @ Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
            p.prism(pts, .009, mat="HW_Aluminium", bevel=.0015, pre=pre)
            for k, u in enumerate((-.045, -.008, .029)):
                p.box((.028, .0105 - k * .001, .0098), (u, 0, 0), mat="HW_DarkAnodised", bevel=.003, seg=3, pre=pre)
            # drive motor + leg to the wheel hub
            p.cyl(.019, .036, (s * .012, f * PR_WB, z0), y, "HW_DarkAnodised", .002, 36); p.cyl(.0205, .006, (s * .000, f * PR_WB, z0), y, "HW_Aluminium", .001, 36)
            p.cyl(.013, .018, (s * -.012, f * PR_WB, z0), y, "HW_Titanium", .0015, 28)
            for i in range(4):
                t = math.tau * (i + .5) / 4; p.bolt((s * -.0035, f * PR_WB + .0165 * math.cos(t), z0 + .0165 * math.sin(t)), (0, -90 * s, 0), r=.0015, h=.0016)
            p.tube([(s * -.012, f * PR_WB, z0 + .012), (s * -.014, f * (PR_WB - .03), z0 + .024), (s * -.010, f * .08, -.004), (s * -.010, f * .03, .010), (s * -.022, f * .012, .012)], .0022, "HW_Rubber")
            nm = f"{'F' if f > 0 else 'R'}{sn}"
            wo = w0 if nm == "FL" else bpy.data.objects.new(f"{name}_Wheel_{nm}", w0.data)
            if nm != "FL": coll.objects.link(wo)
            spin = empty(coll, f"{name}_SPIN_{nm}", rk, (s * (PR_TX - .150), f * PR_WB, z0), .03)
            wo.parent = spin; wo.location = (0, 0, 0); wo.rotation_euler = (0, 0, 0 if s > 0 else math.pi)
            out["wheels"][nm] = spin
        p.obj(coll, rk)
    out["rockers"] = rock

    p = Part(name + "_Chassis")                                       # local z: 0 = axle height
    zb, h = .046, .074; L, W = .350, .262
    c = .030; oc = [(-W / 2, -L / 2 + c), (-W / 2 + c, -L / 2), (W / 2 - c, -L / 2), (W / 2, -L / 2 + c), (W / 2, L / 2 - c), (W / 2 - c, L / 2), (-W / 2 + c, L / 2), (-W / 2, L / 2 - c)]
    p.prism(oc, h, (0, 0, zb), mat="HW_GoldMLI", bevel=.005, seg=3)
    ins = [(x * .93, y_ * .95) for x, y_ in oc]
    p.prism(ins, .012, (0, 0, zb - h / 2 - .004), mat="HW_Carbon", bevel=.002)
    fr = [(x * 1.018, y_ * 1.014) for x, y_ in oc]
    p.prism(fr, .0075, (0, 0, zb + h / 2 - .0005), mat="HW_Aluminium", bevel=.0015)
    p.prism(fr, .0060, (0, 0, zb - h / 2 + .002), mat="HW_Aluminium", bevel=.0015)
    for sx in (-1, 1):
        for yy in (-.140, -.05, .05, .140): p.box((.0045, .010, h), (sx * (W / 2 + .0008), yy, zb), mat="HW_Aluminium", bevel=.001)
        for yy in np.linspace(-.150, .150, 11): p.bolt((sx * (W / 2 - .008), yy, zb + h / 2 + .0032), r=.0018, h=.0018)
        # side louvre radiator + access panel
        p.box((.004, .074, .046), (sx * (W / 2 + .0015), -.095, zb), mat="HW_WhitePaint", bevel=.001)
        for k in range(8): p.box((.006, .068, .0022), (sx * (W / 2 + .0045), -.095, zb - .018 + k * .0052), (0, sx * 28, 0), "HW_WhitePaint", .0004, 1)
        p.box((.0035, .072, .046), (sx * (W / 2 + .0012), .095, zb), mat="HW_Aluminium", bevel=.0012)
        p.bolts([(sx * (W / 2 + .003), .095 + a, zb + b) for a in (-.031, .031) for b in (-.018, .018)], (0, 90 * sx, 0), r=.0017, h=.0016)
    deck = zb + h / 2 + .0035
    p.prism([(x * .985, y_ * .985) for x, y_ in oc], .0030, (0, 0, deck), mat="HW_WhitePaint", bevel=.0008)
    # front deck solar tile, docking cradle aft
    p.box((.224, .098, .0045), (0, .112, deck + .0035), mat="HW_Solar", bevel=.0008)
    p.ring(.0085, .0145, .010, (0, .030, deck + .005), mat="HW_Aluminium", bevel=.0012)
    # front fascia: hazcams, headlights, grapple
    f0 = L / 2
    p.box((.170, .010, .050), (0, f0 + .001, zb), mat="HW_WhitePaint", bevel=.0025, seg=3)
    p.box((.158, .003, .040), (0, f0 + .0065, zb), mat="HW_DarkAnodised", bevel=.001)
    for sx in (-1, 1):
        p.cyl(.0115, .010, (sx * .030, f0 + .0105, zb + .004), (90, 0, 0), "HW_DarkAnodised", .0012, 36)
        p.ring(.0076, .0108, .003, (sx * .030, f0 + .0160, zb + .004), (90, 0, 0), "HW_Aluminium", .0005, 36)
        p.lathe([(0, .0040), (.0034, .0036), (.0060, .0022), (.0078, 0)], (sx * .030, f0 + .0152, zb + .004), (-90, 0, 0), "HW_LensGlass", 32)
        p.cyl(.0130, .008, (sx * .0620, f0 + .0100, zb + .002), (90, 0, 0), "HW_Aluminium", .0015, 40)
        p.lathe([(0, .0030), (.005, .0026), (.0088, .0014), (.0108, 0)], (sx * .0620, f0 + .0135, zb + .002), (-90, 0, 0), "HW_LED_Off", 36)
        p.bolts([(sx * .078, f0 + .0055, zb + z) for z in (-.018, .018)], (-90, 0, 0), r=.0016, h=.0016)
    p.box((.020, .008, .010), (0, f0 + .009, zb - .012), mat="HW_Titanium", bevel=.0015)
    # DR cradle: two saddle rails + latch
    for sx in (-1, 1):
        p.box((.010, .118, .020), (sx * .048, -.090, deck + .010), mat="HW_Aluminium", bevel=.0018)
        p.box((.012, .014, .046), (sx * .048, -.034, deck + .022), (14, 0, 0), "HW_Aluminium", .0018)
        p.box((.012, .014, .038), (sx * .048, -.147, deck + .018), (-16, 0, 0), "HW_Aluminium", .0018)
        p.bolts([(sx * .048, yy, deck + .0202) for yy in (-.125, -.09, -.055)], r=.0018, h=.0018)
    # tether anchor bollard + load cell at the rear edge (PR is the anchor)
    p.box((.060, .018, .022), (0, -L / 2 - .004, zb + .006), mat="HW_Titanium", bevel=.002); p.ring(.0055, .0110, .008, (0, -L / 2 - .0165, zb + .006), (90, 0, 0), "HW_Aluminium", .0012)
    # mast
    mz = deck + .002; my = .036
    p.cyl(.016, .012, (.0, my, mz + .006), mat="HW_DarkAnodised", bevel=.002); p.cyl(.0072, .086, (.0, my, mz + .050), mat="HW_Carbon", bevel=.001, seg=28)
    p.cyl(.0105, .012, (.0, my, mz + .096), mat="HW_Aluminium", bevel=.0015)
    p.tube([(.012, my, mz + .010), (.0125, my + .004, mz + .04), (.0115, my, mz + .07), (.011, my, mz + .094)], .0016, "HW_CableOrange")
    # antennas: low gain patch + whip, medium gain helix can
    p.box((.036, .036, .006), (-.095, .038, deck + .008), mat="HW_WhitePaint", bevel=.0012); p.box((.026, .026, .002), (-.095, .038, deck + .012), mat="HW_Copper", bevel=.0004)
    p.cyl(.0125, .040, (.098, .036, deck + .022), mat="HW_WhitePaint", bevel=.003); p.cyl(.0145, .004, (.098, .036, deck + .004), mat="HW_Aluminium", bevel=.001)
    p.cyl(.0012, .098, (-.112, -.150, deck + .049), mat="HW_Aluminium", bevel=.0002, seg=10); p.cyl(.0040, .010, (-.112, -.150, deck + .005), mat="HW_DarkAnodised", bevel=.001, seg=20)
    p.tube([(-.078, .030, deck + .004), (-.050, .018, deck + .006), (-.02, .012, deck + .005), (0, .022, deck + .005)], .0017, "HW_Rubber")
    p.tube([(.090, .020, deck + .004), (.075, -.01, deck + .005), (.074, -.09, deck + .005), (.07, -.15, deck + .004)], .0020, "HW_Rubber")
    p.obj(coll, body)

    # pan/tilt stereo head
    head = empty(coll, name + "_HEAD", body, (0, my, mz + .108), .04); out["head"] = head
    q = Part(name + "_Head")
    q.box((.088, .030, .026), (0, .002, .008), mat="HW_WhitePaint", bevel=.004, seg=3); q.box((.082, .004, .021), (0, .0175, .008), mat="HW_DarkAnodised", bevel=.001)
    q.cyl(.0085, .012, (0, 0, -.007), mat="HW_DarkAnodised", bevel=.001)
    for sx in (-1, 1):
        q.cyl(.0092, .014, (sx * .030, .0225, .008), (90, 0, 0), "HW_DarkAnodised", .001, 36); q.ring(.0064, .0090, .003, (sx * .030, .0300, .008), (90, 0, 0), "HW_Aluminium", .0005, 36)
        q.lathe([(0, .0036), (.003, .0032), (.005, .0021), (.0066, 0)], (sx * .030, .0292, .008), (-90, 0, 0), "HW_LensGlass", 32)
    q.cyl(.0042, .006, (0, .021, .010), (90, 0, 0), "HW_LensGlass", .0008, 24); q.bolts([(sx * .037, 0, .0212) for sx in (-1, 1)], r=.0016, h=.0014)
    q.obj(coll, head)
    out["anchor"] = empty(coll, name + "_TetherAnchor", body, (0, -L / 2 - .022, zb + .006), .02)
    out["deck_z"] = deck + PR_R
    if with_dr:
        dr = build_dr(coll, name + "_DR"); dr["root"].parent = body; dr["root"].location = (0, -.090, deck + .010 + DR_R - .012); out["dr"] = dr
    return out


# ===================================================================== lander
def tri(scale=1.0, base_y=0.0):
    """panel outline in the hinge frame: x along the hinge, y toward the tip"""
    c = H_FACE / 3
    pts = [(-EDGE / 2, 0), (EDGE / 2, 0), (0, H_FACE)]
    return [(x * scale, c + (y - c) * scale + base_y) for x, y in pts]


def cut_tri(inset, nose):
    """triangle inset by `inset` metres, corners truncated by `nose`"""
    s = 1 - inset / (H_FACE / 3); a, b, c = [Vector((*q, 0)) for q in tri(s)]
    out = []
    for P0, P1, P2 in ((c, a, b), (a, b, c), (b, c, a)):
        out += [P1 + (P0 - P1).normalized() * nose, P1 + (P2 - P1).normalized() * nose]
    return [(v.x, v.y) for v in out]


def ring_prism(p, outer, inner, h, z, mat, bevel=.0015):
    b = bmesh.new(); n = len(outer)
    v = [[b.verts.new((x, y, z + s * h / 2)) for x, y in pts] for s in (-1, 1) for pts in (outer, inner)]
    for i in range(n):
        j = (i + 1) % n; ob, ib, ot, it = v
        b.faces.new((ob[j], ob[i], ib[i], ib[j])); b.faces.new((ot[i], ot[j], it[j], it[i])); b.faces.new((ob[i], ob[j], ot[j], ot[i])); b.faces.new((it[i], it[j], ib[j], ib[i]))
    bmesh.ops.recalc_face_normals(b, faces=b.faces); p._bevel(b, bevel, 2); p._emit(b, mat, Matrix())


EGRESS_ANGLE = -2.6                                       # petal A lies down until its tip meets the ground


def panel(name, coll, parent, solar=True, egress=False):
    """structural petal; +z = inner face. Isogrid sandwich, perimeter beam, solar strings, harness"""
    p = Part(name)
    ring_prism(p, cut_tri(.012, .050), cut_tri(.050, .070), .034, .0, "HW_FramePaint", .003)
    ed = cut_tri(.012, .050); cen = Vector((sum(q_[0] for q_ in ed) / len(ed), sum(q_[1] for q_ in ed) / len(ed)))
    for a_, b_ in zip(ed, ed[1:] + ed[:1]):                                 # fasteners along the outer face of the frame
        a_, b_ = Vector(a_[:2]), Vector(b_[:2]); L_ = (b_ - a_).length
        if L_ < .3: continue
        no = Vector(((b_ - a_).y, -(b_ - a_).x)).normalized(); no = -no if no.dot((a_ + b_) / 2 - cen) < 0 else no; m_ = int(L_ / .115)
        for i_ in range(m_): c_ = a_.lerp(b_, (i_ + .5) / m_) + no * .0002; p.bolt((c_.x, c_.y, 0), (90, 0, math.degrees(math.atan2(no.y, no.x)) + 90), r=.0045, h=.004)
    p.prism(cut_tri(.049, .069), .010, (0, 0, -.008), mat="HW_Carbon", bevel=.0005, seg=1)
    c = Vector((0, H_FACE / 3)); inner = cut_tri(.055, .072)
    def inside(x, y, m=0.0):
        k = 1 - (.055 + m) / (H_FACE / 3); A_, B_, C_ = tri(k)
        f = lambda P0, P1: (P1[0] - P0[0]) * (y - P0[1]) - (P1[1] - P0[1]) * (x - P0[0])
        return f(A_, B_) > 0 and f(B_, C_) > 0 and f(C_, A_) > 0
    pitch = .118                                                     # isogrid ribs
    for d in (0, 60, 120):
        u = Vector((math.cos(math.radians(d)), math.sin(math.radians(d)))); n = Vector((-u.y, u.x))
        for k in range(-9, 10):
            ts = [t for t in np.linspace(-1.1, 1.1, 441) if inside(*(c + n * (k * pitch * math.sqrt(3) / 2 * 1.0) + u * t), .004)]
            if len(ts) > 8:
                a, b = ts[0], ts[-1]; m = c + n * (k * pitch * math.sqrt(3) / 2) + u * (a + b) / 2
                p.box((b - a + .008, .0045, .013), (m.x, m.y, .0022), (0, 0, d), "HW_Alodine", .0010, 1)
    if solar:                                                        # solar strings between ribs
        s0 = pitch
        for row in range(0, 12):
            yy = .098 + row * .108
            half = [x for x in np.linspace(0, .9, 181) if inside(x, yy + .045, .045) and inside(x, yy - .045, .045)]
            if not half or half[-1] < .07: continue
            w = half[-1] * 2
            p.box((w, .090, .0030), (0, yy, .0112), mat="HW_Solar", bevel=.0006, seg=1)
            for sx in (-1, 1): p.box((.012, .060, .004), (sx * (w / 2 + .010), yy, .0115), mat="HW_Copper", bevel=.0006, seg=1)
    for (x0, y0), (x1, y1) in zip(cut_tri(.031, .060), cut_tri(.031, .060)[1:] + cut_tri(.031, .060)[:1]):
        L = math.hypot(x1 - x0, y1 - y0); k = max(2, int(L / .075))
        for i in range(k): p.bolt((x0 + (x1 - x0) * (i + .5) / k, y0 + (y1 - y0) * (i + .5) / k, .0170), r=.0042, h=.0036)
    tip = H_FACE - .098                                              # tip latch
    p.box((.060, .040, .030), (0, tip, .012), mat="HW_Titanium", bevel=.004, seg=3); p.cyl(.010, .046, (0, tip, .012), (0, 90, 0), "HW_DarkAnodised", .0015)
    if egress:                                                       # wheel ways from the base to the apron
        for sx in (-1, 1):
            p.box((.120, .690, .004), (sx * PR_TX, .405, .0172), mat="HW_Aluminium", bevel=.0008)
            for k in range(17): p.box((.112, .005, .004), (sx * PR_TX, .075 + k * .041, .0205), mat="HW_DarkAnodised", bevel=.0008, seg=1)
    else: p.tube([(.05, .03, .020), (.30, .07, .020), (.36, .16, .020), (.20, .55, .020), (.05, 1.05, .020), (.015, tip - .03, .018)], .0045, "HW_Rubber")
    for x in (-.52, .52):                                            # hinge knuckles that move with the petal
        p.cyl(.020, .105, (x, 0, 0), (0, 90, 0), "HW_Titanium", .002); p.box((.085, .050, .016), (x, .030, 0), mat="HW_Aluminium", bevel=.002)
    p.cyl(.030, .070, (.125, 0, 0), (0, 90, 0), "HW_Aluminium", .003); p.box((.060, .060, .018), (.125, .036, 0), mat="HW_Aluminium", bevel=.003)   # rotating output hub
    return p.obj(coll, parent)


def build_apron(coll, name, pivot):
    """EGRESS_APRON: bifold bridge on petal A that keeps the full wheel track supported where the petal narrows.
    returns the hinges (object, axis, stowed angle, deployed angle)"""
    z0, w, x0 = .0265, .178, .160; hinges = []
    def plate(nm, par, x, y, wx, ly, z=0.):
        p = Part(nm); p.box((wx, ly, .006), (x, y, z), mat="HW_Aluminium", bevel=.001)
        for k in range(int(ly / .046)): p.box((wx * .94, .005, .0035), (x, y - ly / 2 + .028 + k * .046, z + .0045), mat="HW_DarkAnodised", bevel=.0008, seg=1)
        for sx in (-1, 1): p.box((.006, ly * .96, .012), (x + sx * (wx / 2 - .010), y, z - .008), mat="HW_Alodine", bevel=.001, seg=1)
        return p.obj(coll, par)
    root = empty(coll, name + "_EGRESS_APRON", pivot, (0, 0, z0), .1); plate(name + "_Apron_Inner", root, 0, .945, 2 * x0, .40)
    flip = empty(coll, name + "_APRON_FLIP", root, (0, 1.150, .0), .05); plate(name + "_Apron_Outer", flip, 0, .225, 2 * x0, .44); hinges.append((flip, 0, 176., 0.))
    lip = empty(coll, name + "_APRON_LIP", flip, (0, .448, 0), .03); plate(name + "_Apron_Lip", lip, 0, .092, 2 * (x0 + w), .175); hinges.append((lip, 0, 0., -13.))
    for par, y, ly in ((root, .945, .40), (flip, .225, .44)):
        for sx in (-1, 1):
            h = empty(coll, f"{name}_APRON_LEAF_{'LR'[sx > 0]}_{int(y * 1000)}", par, (sx * (x0 + .001), y, .0), .03); plate(h.name + "_Plate", h, sx * w / 2, 0, w, ly); hinges.append((h, 1, sx * -176., 0.))
    for o, ax, a0, a1 in hinges: o.rotation_euler[ax] = math.radians(a1)
    return hinges


def build_lander(coll, name="LANDER", bags="retracted", payload=True):
    """root at the fixed base centroid; base inner face up. Returns pivots with rotation_euler.x = petal angle (0 flat, 109.47 closed)"""
    root = empty(coll, name + "_ROOT", size=.4); out = dict(root=root, pivots=[], bags=[])
    base = empty(coll, name + "_BASE_FRAME", root, (0, -R_IN, 0), .05)
    b = panel(name + "_Base", coll, base, solar=False); out["base"] = b
    q = Part(name + "_BaseFittings")
    q.cyl(.300, .008, (0, 0, .020), mat="HW_WhitePaint", bevel=.002, seg=96); q.ring(.285, .312, .016, (0, 0, .022), mat="HW_Aluminium", bevel=.003, seg=96)
    for i in range(24): a = math.tau * i / 24; q.bolt((.298 * math.cos(a), .298 * math.sin(a), .0302), r=.0045, h=.004)
    out["chocks"] = []                                               # wheel chocks. Only the pair behind the rear wheels is fixed; the rest fold flat to clear the way out
    for sx in (-1, 1):
        q.box((.070, .009, .040), (sx * PR_TX, PR_WB + .064, .040), (14, 0, 0), "HW_Titanium", .002)
        for sy, side in ((-1, -1), (-1, 1), (1, -1)):
            hc = empty(coll, f"{name}_CHOCK_{'RF'[sy < 0]}{'RL'[sx < 0]}_{'fore' if side < 0 else 'aft'}", root, (sx * PR_TX, sy * PR_WB + side * .070, .0185), .02); k_ = Part(hc.name + "_Body"); k_.box((.070, .009, .040), (0, -side * .004, .020), (side * 14, 0, 0), "HW_Titanium", .002)
            k_.cyl(.0042, .080, (0, 0, 0), (0, 90, 0), "HW_Aluminium", .0008, 16); k_.obj(coll, hc); hc["fold"] = -side * 100.; out["chocks"].append(hc)
    for i in range(3):
        a = math.radians(120 * i - 90); d = Vector((math.cos(a), math.sin(a), 0)); t = Vector((-d.y, d.x, 0))
        for o, sz, m in ((.40, (.12, .09, .07), "HW_GoldMLI"), (-.40, (.13, .085, .045), "HW_DarkAnodised")):
            c_ = d * (R_IN - .13) + t * o; rz = math.degrees(a) + 90; q.box(sz, (c_.x, c_.y, .017 + sz[2] / 2), (0, 0, rz), m, .006, 3)
            pr_ = Part.M((c_.x, c_.y, .017 + sz[2]), (0, 0, rz)); q.box((sz[0] * 1.06, sz[1] * 1.06, .006), (0, 0, -.004), mat="HW_Aluminium", bevel=.0012, pre=pr_); q.box((sz[0] * .72, sz[1] * .70, .003), (0, 0, .0005), mat="HW_DarkAnodised", bevel=.0008, pre=pr_)
            if o < 0:
                for k_ in range(9): q.box((.003, sz[1] * .92, .016), ((k_ - 4) * .013, 0, .007), mat="HW_DarkAnodised", bevel=.0006, seg=1, pre=pr_)
            for bx in (-1, 1):
                for by in (-1, 1): q.bolt((bx * sz[0] * .46, by * sz[1] * .45, -.001), r=.0026, h=.0028, pre=pr_)
                q.cyl(.0075, .016, (bx * sz[0] * .25, sz[1] * .53, -sz[2] * .5), (90, 0, 0), "HW_Aluminium", .001, 20, pr_)
        if i == 0:                                                   # egress side: raised wheel ways from the turntable to the hinge, nothing else in the lanes
            for sx in (-1, 1):
                q.box((.120, .286, .004), (sx * PR_TX, -.333, .0225), mat="HW_Aluminium", bevel=.0008); q.box((.010, .270, .014), (sx * PR_TX, -.333, .0135), mat="HW_Alodine", bevel=.001)
                for k_ in range(4): q.box((.112, .005, .003), (sx * PR_TX, -.330 - k_ * .041, .0255), mat="HW_DarkAnodised", bevel=.0008, seg=1)
            continue
        q.tube([tuple(d * .31 + t * .02 + Vector((0, 0, .028))), tuple(d * .37 + t * .10 + Vector((0, 0, .030))), tuple(d * .392 + t * .26 + Vector((0, 0, .040))), tuple(d * (R_IN - .13) + t * .345 + Vector((0, 0, .048)))], .0045, "HW_CableOrange")
        c_ = d * (R_IN - .13) + t * .334; q.cyl(.0085, .022, (c_.x, c_.y, .048), (90, 0, math.degrees(a)), "HW_Aluminium", .0015, 24)
    q.obj(coll, root)
    for i in range(3):
        ang = 120 * i - 90
        hf = empty(coll, f"{name}_HINGE_FRAME_{'ABC'[i]}", root, (R_IN * math.cos(math.radians(ang)), R_IN * math.sin(math.radians(ang)), 0), .08)
        hf.rotation_euler = (0, 0, math.radians(ang - 90))            # local x along the edge, y outward
        s = Part(f"{name}_Stator_{'ABC'[i]}")
        s.cyl(.034, .150, (.0, 0, 0), (0, 90, 0), "HW_DarkAnodised", .004, 48)
        for k in range(9): s.ring(.034, .0375, .0035, (-.052 + k * .013, 0, 0), (0, 90, 0), "HW_DarkAnodised", .0008, 48)
        s.cyl(.026, .040, (-.092, 0, 0), (0, 90, 0), "HW_WhitePaint", .003, 40); s.box((.120, .060, .020), (0, -.036, -.004), mat="HW_Titanium", bevel=.003)
        for x in (-.62, -.42, .42, .62): s.cyl(.020, .040, (x, 0, 0), (0, 90, 0), "HW_Aluminium", .002); s.box((.036, .044, .016), (x, -.026, 0), mat="HW_Aluminium", bevel=.002)
        s.obj(coll, hf)
        pv = empty(coll, f"{name}_PETAL_PIVOT_{'ABC'[i]}", hf, (0, 0, 0), .1); pv.rotation_euler = (math.radians(CLOSED), 0, 0)
        panel(f"{name}_Petal_{'ABC'[i]}", coll, pv, solar=i > 0, egress=i == 0); out["pivots"].append(pv)
        if i == 0:
            out["apron"] = build_apron(coll, name, pv)
            for sx in (-1, 1):                                       # flaps that bridge the hinge gap once the petal is down
                h = empty(coll, f"{name}_HINGE_FLAP_{'LR'[sx > 0]}", hf, (sx * PR_TX, -.050, .0245), .03); k_ = Part(h.name + "_Plate"); k_.box((.120, .112, .004), (0, .058, 0), mat="HW_Aluminium", bevel=.0008); k_.cyl(.0035, .118, (0, 0, 0), (0, 90, 0), "HW_Titanium", .0006, 16)
                for m_ in range(3): k_.box((.112, .005, .003), (0, .022 + m_ * .036, .003), mat="HW_DarkAnodised", bevel=.0008, seg=1)
                k_.obj(coll, h); h.rotation_euler.x = math.radians(-1.5); out["apron"].append((h, 0, 176., -1.5))
        if bags == "retracted":
            m = retracted_bag(i); o = bpy.data.objects.new(f"{name}_BAG_{'ABC'[i]}_retracted", m); coll.objects.link(o); o.parent = pv; out["bags"].append(o)
    if bags == "retracted":
        o = bpy.data.objects.new(f"{name}_BAG_BASE_retracted", retracted_bag(3)); coll.objects.link(o); o.parent = base; out["bags"].append(o)
    return out


def deploy(L, t=1.0):
    """set apron and chocks: 0 = stowed / holding the rover, 1 = ready for egress"""
    for o, ax, a0, a1 in L["apron"]: o.rotation_euler[ax] = math.radians(a0 + (a1 - a0) * t)
    for o in L["chocks"]: o.rotation_euler.x = math.radians(o["fold"] * t)


# ===================================================================== airbags
def face_frames():
    """(origin, x, y, outward normal) of faces A, B, C and base in the lander base-centroid frame"""
    H = EDGE * math.sqrt(2 / 3); V = [np.array([R_IN * 2 * math.cos(math.radians(a)), R_IN * 2 * math.sin(math.radians(a)), 0]) for a in (90, 210, 330)] + [np.array([0, 0, H])]
    C = sum(V) / 4; F = []
    for i in range(4):
        q = [V[j] for j in range(4) if j != i]; c = sum(q) / 3; n = c - C; n /= np.linalg.norm(n); x = q[0] - c; x /= np.linalg.norm(x); F.append((c, x, np.cross(n, x), n, q))
    return F, C


def lobe_centres(off=.24, s=.86):
    """six lobes per face: three toward the corners, three on the edge midpoints"""
    F, C = face_frames(); out = []
    for c, x, y, n, q in F:
        pts = [c + (v - c) * .66 * s for v in q] + [c + ((q[i] + q[(i + 1) % 3]) / 2 - c) * 1.0 * s for i in range(3)]
        out += [(p + n * off, n) for p in pts]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out]), C


ASSETS = os.path.join(E.HERE, "..", "assets")


def _mesh(name, v, f, mats, at, mi=None):
    """fast mesh build; f = (n, 3 or 4) int array"""
    me = bpy.data.meshes.new(name); n, k = f.shape; me.vertices.add(len(v)); me.vertices.foreach_set("co", np.asarray(v, np.float32).ravel()); me.loops.add(n * k); me.loops.foreach_set("vertex_index", f.ravel().astype(np.int32))
    me.polygons.add(n); me.polygons.foreach_set("loop_start", np.arange(0, n * k, k, dtype=np.int32)); me.polygons.foreach_set("use_smooth", np.ones(n, bool))
    for m in mats: me.materials.append(bpy.data.materials[m])
    if mi is not None: me.polygons.foreach_set("material_index", mi)
    for q, x in at.items():
        x = np.asarray(x, np.float32); vec = x.ndim == 2; me.attributes.new(q, "FLOAT_VECTOR" if vec else "FLOAT", "POINT").data.foreach_set("vector" if vec else "value", x.ravel())
    me.update(calc_edges=True); me.validate(); return me


def inflated_bags(name="AIRBAG_Inflated", face=None, ground=None):
    """the four pressurised face assemblies (00_sim_cloth.py skin), each one continuous six-lobed skin. face = 0..3 returns one of them
    (3 = the underside bag). ground = z of the soil in the same frame: contact lobes settle and flatten on it"""
    name += "" if face is None else f"_{'ABC'[face] if face < 3 else 'BASE'}"; name += "" if ground is None else "_settled"
    if bpy.data.meshes.get(name): return bpy.data.meshes[name]
    d = np.load(f"{ASSETS}/skin.npz"); v, f, at = d["v"].astype(float), d["f"], {k: d[k].astype(np.float32) for k in ("seam", "stitch", "crease")}; at["rest"] = v.copy()
    if ground is not None: v = settle(v, ground)
    if face is not None:
        k = d["face"] == face; f = f[k[f[:, 0]]]; u, inv = np.unique(f, return_inverse=True); f = inv.reshape(-1, 4); v = v[u]; at = {n: a[u] for n, a in at.items()}
    return _mesh(name, v, f, ["HW_Airbag"], at)


def settle(v, gz, k=.035):
    """same contact law as the animated bags: the lowest 0.75 m takes up the travel, the rest ends in a flat footprint, displaced gas swells the flanks"""
    x = v.copy(); d = v[:, 2] - gz; pen = max(-d.min(), 0.); t = np.clip((.75 - d) / .77, 0, 1); d2 = d + pen * .62 * t * t * (3 - 2 * t); sp = k * np.logaddexp(0, np.minimum(d2 / k, 40)); w = np.exp(-((d2 - .16) / .20) ** 2) * pen * .42
    x[:, 2] = gz + np.where(d2 > .6, d2, sp) - .010; c = v[:, :2].mean(0); x[:, :2] += (v[:, :2] - c) * w[:, None]; return x


STRAPS = [((-.62, .0), (.31, .90)), ((.62, .0), (-.31, .90)), ((-.74, .30), (.74, .30)), ((-.20, .0), (.62, .45)), ((.20, .0), (-.62, .45)), ((-.40, .86), (.40, .86))]


def retracted_bag(i, puff=1.55, straps=True):
    """L03: slack cloth cinched against the outer (-z) face by webbing, bunching past the free edges (simulated by 00_sim_cloth.py)"""
    name = f"AIRBAG_Retracted_{i}" if straps else f"AIRBAG_Deflated_{i}"
    if bpy.data.meshes.get(name): return bpy.data.meshes[name]
    d = np.load(f"{ASSETS}/pack_{i}.npz"); v = d["v"].astype(float); e = np.concatenate([d["f"][:, [0, 1]], d["f"][:, [1, 2]], d["f"][:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); n_ = np.bincount(e[:, 0], minlength=len(v))[:, None]
    for w_ in (.55, .45): v += w_ * (np.stack([np.bincount(e[:, 0], v[e[:, 1], k], len(v)) for k in range(3)], 1) / n_ - v)                  # take the solver's one-vertex jitter out of the gathers
    v[:, 2] = -.016 - np.where(v[:, 2] > .012, .012 + (v[:, 2] - .012) * puff, v[:, 2]); f = d["f"][:, ::-1]; n0 = len(v); vs, fs = [], []
    for (x0, y0), (x1, y1) in STRAPS if straps else ():
        dv = np.array([x1 - x0, y1 - y0]); L = np.linalg.norm(dv); dv /= L; nn = np.array([-dv[1], dv[0]]); t = np.linspace(-.04, L + .04, int(L / .02)); c = np.array([x0, y0]) + t[:, None] * dv; b = n0 + len(vs)
        for cc in c:
            for s_, dz in ((-.013, 0.), (-.012, .0022), (.012, .0022), (.013, 0.)): vs.append([*(cc + nn * s_), -.016 - .0165 - dz])
        for k in range(len(c) - 1):
            for j in range(3): q = [b + k * 4 + j, b + k * 4 + j + 1, b + k * 4 + j + 5, b + k * 4 + j + 4]; fs += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    vs, fs = np.array(vs).reshape(-1, 3), np.array(fs, int).reshape(-1, 3); V = np.concatenate([v, vs]); F = np.concatenate([f, fs]); z = np.zeros(len(vs)); g = lambda k: np.concatenate([d[k], z])
    return _mesh(name, V, F, ["HW_Airbag", "HW_Webbing"], dict(slack=np.ones(len(V), np.float32), seam=g("seam") * .8, stitch=g("stitch"), crease=np.concatenate([np.exp(-d["v"][:, 2] / .012) * .8, z]), rest=np.concatenate([d["rest"], vs])), np.r_[np.zeros(len(f), np.int32), np.ones(len(fs), np.int32)])
