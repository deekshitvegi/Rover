"""
MARE TRANQUILLITATIS PIT (8.3355 N, 33.222 E) - procedural terrain, Blender 4.5 LTS, 1 BU = 1 m
Single-file build of the specification PDF: Geometry Nodes pit + rubble floor + boulders,
dual regolith / basalt shader, Cycles sun, two mission cameras.

    Blender UI : Scripting tab > open > Run
    headless   : blender -b -P 02_mtp_spec_terrain.py      (or python with the bpy module)
"""
import math
import bpy

# =============================================================== 1. MISSION PARAMETERS
TERRAIN_SIZE        = 800.0            # m, square mare patch centred on the pit
PIT_SEMI_AXES       = (44.0, 50.0)     # m, bedrock opening 88 x 100
FUNNEL_NORM_RADIUS  = 1.52             # outer funnel rim (140 x 146 m) in units of the pit ellipse
PIT_AZIMUTH_DEG     = 170.0            # major axis azimuth
FUNNEL_DEPTH        = 20.0             # m, plain -> cliff lip, no raised rim
CLIFF_DEPTH         = 105.0            # m, below the cliff lip
TOTAL_DEPTH_MODE    = False            # True: 105 m is measured from the plain instead of the lip
EXTRUDE_STEPS       = 53               # wall rings
RECESS_PER_STEP     = 0.35             # m/step around 40 m below the surface
OVERHANG_PER_STEP   = 0.55             # m/step outward flare (N, E, W)
CONDUIT_PER_STEP    = 1.35             # m/step, western lava-tube undercut
SUBDIV_BASE, VIEWPORT_SUBDIV_LEVEL, RENDER_SUBDIV_LEVEL = 6, 3, 4
COORD_DIVISOR       = 1600.0
SEED_OFFSET         = (0.0, 0.0, 0.0)
MOUND_HEIGHT        = 18.0
BOULDER_SCALE       = (0.35, 4.8)
FUNNEL_ROCK_SCALE   = (0.15, 0.9)
SITE_LATITUDE       = 8.3355           # deg N
LIGHTING_PRESET     = "HIGH_SUN"       # "OBLIQUE" (28 deg) or "HIGH_SUN" (58 deg)
SUN_ENERGY          = 4.0
SCENE_NAME          = "MTP_Terrain_Spec"

WALL_DEPTH = CLIFF_DEPTH - (FUNNEL_DEPTH if TOTAL_DEPTH_MODE else 0.0)
STEP_Z     = (WALL_DEPTH + 1.0) / EXTRUDE_STEPS          # 2.0 m by default
FLOOR_Z    = -(FUNNEL_DEPTH + WALL_DEPTH)                # -125 m by default


# =============================================================== 2. NODE HELPERS
class Tree:
    """Tiny wrapper: every call makes one node, wires its inputs and returns it."""
    def __init__(self, tree):
        self.t, self.n, self.l = tree, tree.nodes, tree.links

    def node(self, idname, inputs=None, label=None, **props):
        nd = self.n.new(idname)
        for k, v in props.items():
            setattr(nd, k, v)
        for k, v in (inputs or {}).items():
            self.put(nd, k, v)
        if label:
            nd.label = label
        return nd

    def put(self, nd, key, v):
        if isinstance(key, int):
            s = nd.inputs[key]
        else:                                             # skip hidden duplicates of the same name
            s = next(i for i in nd.inputs if i.name == key and i.enabled)
        if isinstance(v, bpy.types.Node):
            v = next(o for o in v.outputs if o.enabled)
        if isinstance(v, bpy.types.NodeSocket):
            self.l.new(v, s)
        else:
            s.default_value = v
        return s

    def out(self, nd, name):
        return next(o for o in nd.outputs if o.name == name and o.enabled)

    P = "ShaderNode"
    def math(self, op, a, b=None, c=None, clamp=False, label=None):
        nd = self.node("ShaderNodeMath", operation=op, use_clamp=clamp, label=label)
        for i, v in enumerate((a, b, c)):
            if v is not None:
                self.put(nd, i, v)
        return nd

    def vec(self, op, a, b=None, scale=None, label=None):
        nd = self.node("ShaderNodeVectorMath", operation=op, label=label)
        self.put(nd, 0, a)
        if b is not None:
            self.put(nd, 1, b)
        if scale is not None:
            self.put(nd, "Scale", scale)
        return nd

    def maprange(self, v, a, b, c, d, clamp=True, interp="LINEAR", label=None):
        return self.node("ShaderNodeMapRange", {"Value": v, "From Min": a, "From Max": b, "To Min": c, "To Max": d},
                         clamp=clamp, interpolation_type=interp, label=label)

    def mix(self, kind, fac, a, b, blend="MIX", label=None):
        """ShaderNodeMix with type-safe socket access. kind = RGBA | FLOAT | VECTOR"""
        nd = self.node("ShaderNodeMix", data_type=kind, label=label)
        if kind == "RGBA":
            nd.blend_type = blend
        for k, v in (("Factor", fac), ("A", a), ("B", b)):
            self.put(nd, k, v)
        return nd

    def curve(self, value, pts, vector=(), label=None):
        nd = self.node("ShaderNodeFloatCurve", {"Value": value}, label=label)
        c = nd.mapping.curves[0]
        while len(c.points) < len(pts):
            c.points.new(0.5, 0.5)
        for i, (p, xy) in enumerate(zip(c.points, pts)):
            p.location = xy
            p.handle_type = "VECTOR" if i in vector else "AUTO_CLAMPED"
        nd.mapping.update()
        return nd

    def ramp(self, fac, stops, label=None):
        nd = self.node("ShaderNodeValToRGB", {"Fac": fac}, label=label)
        e = nd.color_ramp.elements
        while len(e) < len(stops):
            e.new(0.5)
        for el, (p, col) in zip(e, stops):
            el.position, el.color = p, col
        return nd

    def layout(self):
        """Left-to-right layout by link depth so the tree is readable in the editor."""
        depth = {}
        preds = {n: set() for n in self.n}
        for l in self.l:
            preds[l.to_node].add(l.from_node)
        def d(n):
            if n not in depth:
                depth[n] = 0
                depth[n] = 1 + max((d(p) for p in preds[n]), default=-1)
            return depth[n]
        cols = {}
        for n in self.n:
            cols.setdefault(d(n), []).append(n)
        for x, col in cols.items():
            for y, n in enumerate(col):
                n.location = (x * 240, -y * 330)


def srgb(hexcol):
    c = [int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in c) + (1.0,)


# --------------------------------------------------------------- shared by Geometry Nodes and shader
def mare_layers(T, position):
    """coords/1600 -> hetero terrain -> linear-light distortion -> two crater chains (identical in GN and shader)"""
    p = T.vec("ADD", T.vec("DIVIDE", position, (COORD_DIVISOR,) * 3), SEED_OFFSET, label="Seed offset")
    het = T.node("ShaderNodeTexNoise", {"Vector": p, "Scale": 2.0, "Detail": 15.0, "Roughness": 0.62, "Offset": 0.5},
                 noise_type="HETERO_TERRAIN", label="Hetero terrain")
    hfac = het.outputs[0]
    warped = T.mix("RGBA", 0.005, p, het.outputs["Color"], blend="LINEAR_LIGHT", label="Organic distortion")
    def chain(scale, amp, name):
        v = T.node("ShaderNodeTexVoronoi", {"Vector": warped, "Scale": scale}, voronoi_dimensions="3D", feature="F1",
                   distance="EUCLIDEAN", label=name)
        x = T.maprange(T.math("SUBTRACT", v.outputs["Distance"], 0.1), 0.0, 0.2, 0.0, 1.0)
        prof = T.curve(x, [(0, 0), (.30, .28), (.55, .85), (.72, .42), (1, .25)], vector=(2,), label=name + " profile")
        # curve is 0.25 on the plain; centre it so craters neither lift nor sink the mare
        return T.math("MULTIPLY", T.math("SUBTRACT", prof, 0.25), amp)
    return hfac, chain(40.0, 0.025, "Medium craters"), chain(85.0, 0.012, "Micro craters")


def pit_distance(T, position):
    """Norm_Pit_Dist: 1 = bedrock lip (88 x 100 m), ~1.52 = funnel rim"""
    r = T.node("ShaderNodeVectorRotate", {"Vector": position, "Angle": math.radians(-PIT_AZIMUTH_DEG)}, rotation_type="Z_AXIS")
    flat = T.vec("MULTIPLY", r, (1, 1, 0))
    e = T.vec("DIVIDE", flat, (*PIT_SEMI_AXES, 1.0))
    n = T.node("ShaderNodeTexNoise", {"Vector": flat, "Scale": 0.015, "Detail": 4.0, "Roughness": 0.55}, label="Outline noise")
    e = T.mix("RGBA", 0.08, e, n.outputs["Color"], blend="LINEAR_LIGHT", label="Outline distortion")
    e = T.vec("MULTIPLY", e, (1, 1, 0))
    return T.vec("LENGTH", e, label="Norm_Pit_Dist").outputs["Value"]


# =============================================================== 3. GEOMETRY NODES
def build_geometry(material):
    ng = bpy.data.node_groups.new("MTP_Lunar_Terrain_GN", "GeometryNodeTree")
    ng.is_modifier = True
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    T = Tree(ng)
    gi, go = T.node("NodeGroupInput"), T.node("NodeGroupOutput")
    pos = lambda: T.node("GeometryNodeInputPosition")
    def store(geo, name, dtype, domain, value, sel=None):
        i = {"Geometry": geo, "Name": name, "Value": value}
        if sel is not None:
            i["Selection"] = sel
        return T.node("GeometryNodeStoreNamedAttribute", i, data_type=dtype, domain=domain, label=f'store "{name}"')
    def named(name, dtype="FLOAT"):
        return T.out(T.node("GeometryNodeInputNamedAttribute", {"Name": name}, data_type=dtype), "Attribute")

    # ---- Phase A: planar coordinates first, then two-stage subdivision
    g = store(gi.outputs[0], "Position", "FLOAT_VECTOR", "POINT", pos())
    g = T.node("GeometryNodeSubdivideMesh", {"Mesh": g, "Level": SUBDIV_BASE})
    lvl = T.node("GeometryNodeSwitch", {"Switch": T.node("GeometryNodeIsViewport"), "False": RENDER_SUBDIV_LEVEL,
                                        "True": VIEWPORT_SUBDIV_LEVEL}, input_type="INT", label="Viewport / render level")
    g = T.node("GeometryNodeSubdivideMesh", {"Mesh": g, "Level": lvl})

    # ---- the opening is cut while the plane is still flat. Not in the PDF: the cut follows the square grid, and its 0.78 m stair-steps would run
    #      down the whole wall, so the rim points are moved onto the true outline (Norm_Pit_Dist = 1) before anything is displaced
    d0 = pit_distance(T, pos())
    g = T.node("GeometryNodeDeleteGeometry", {"Geometry": g, "Selection": T.math("LESS_THAN", d0, 1.0)}, domain="FACE")
    k0 = T.math("DIVIDE", 1.0, d0)
    edge0 = T.node("FunctionNodeBooleanMath", {0: T.node("FunctionNodeCompare", {2: T.node("GeometryNodeInputMeshEdgeNeighbors").outputs[0], 3: 1}, data_type="INT", operation="EQUAL"),
                                              1: T.math("LESS_THAN", d0, 1.35)}, operation="AND", label="Edge of the cut")
    g = T.node("GeometryNodeStoreNamedAttribute", {"Geometry": g, "Name": "cut_edge", "Value": edge0}, data_type="BOOLEAN", domain="EDGE")      # kept on the edges: asked for on points, the neighbour count is averaged and misses the inner corners
    g = T.node("GeometryNodeSetPosition", {"Geometry": g, "Selection": named("cut_edge", "BOOLEAN"), "Position": T.vec("MULTIPLY", pos(), T.node("ShaderNodeCombineXYZ", {"X": k0, "Y": k0, "Z": 1.0}), label="Onto the outline")})

    # ---- Phase B: mare undulation, craters, funnel
    p = pos()
    hfac, cA, cB = mare_layers(T, p)
    npd = pit_distance(T, p)
    mask = T.maprange(npd, 1.0, FUNNEL_NORM_RADIUS, 0.0, 1.0, label="Funnel_Mask")
    prof = T.curve(mask, [(0, 0), (.45, .75), (1, 1)], label="Funnel profile (no raised rim)")
    funnel = T.maprange(prof, 0, 1, -FUNNEL_DEPTH, 0.0)
    het = T.math("MULTIPLY", T.math("SUBTRACT", hfac, 1.117), 0.028)          # 1.117 = measured mean over the plane; gives -2.5 .. +5 m
    # undulation fades to a quarter at the lip so the cliff edge stays near z = -20 m
    het = T.math("MULTIPLY", het, T.maprange(mask, 0, 1, .25, 1))
    cr = T.math("MULTIPLY", T.math("ADD", cA, cB), mask, label="Mass-wasting erasure")
    z = T.math("ADD", funnel, T.math("MULTIPLY", T.math("ADD", het, cr), 100.0))
    g = T.node("GeometryNodeSetPosition", {"Geometry": g, "Offset": T.node("ShaderNodeCombineXYZ", {"Z": z})})
    g = store(g, "NormPitDist", "FLOAT", "POINT", npd)     # evaluated once, reused below
    g = store(g, "pit_wall", "FLOAT", "FACE", 0.0)
    dist = named("NormPitDist")

    # ---- Phase C: extrude the overhanging wall ring by ring
    upper = g
    en = T.node("GeometryNodeInputMeshEdgeNeighbors")
    rim = T.node("FunctionNodeBooleanMath", {0: T.node("FunctionNodeCompare", {2: en.outputs[0], 3: 1}, data_type="INT", operation="EQUAL"),
                                            1: T.math("LESS_THAN", dist, 1.35)}, operation="AND", label="Inner rim loop")
    ri = T.node("GeometryNodeRepeatInput"); ro = T.node("GeometryNodeRepeatOutput")
    ri.pair_with_output(ro)
    ro.repeat_items.clear()
    for kind, name in (("GEOMETRY", "Geometry"), ("BOOLEAN", "Rim_Edges"), ("INT", "Step")):
        ro.repeat_items.new(kind, name)
    # the selection must live on the mesh: capture it on edges before entering the zone
    cap = T.node("GeometryNodeStoreNamedAttribute", {"Geometry": g, "Name": "rim_edge", "Value": rim}, data_type="BOOLEAN", domain="EDGE")
    T.put(ri, "Iterations", EXTRUDE_STEPS); T.put(ri, "Geometry", cap)
    T.put(ri, "Rim_Edges", named("rim_edge", "BOOLEAN")); T.put(ri, "Step", 0)

    down = T.node("ShaderNodeCombineXYZ", {"X": 0.0, "Y": 0.0, "Z": -STEP_Z}, label="One ring down")      # must be linked: an unlinked Offset socket means "along the normal"
    ex = T.node("GeometryNodeExtrudeMesh", {"Mesh": ri.outputs["Geometry"], "Selection": ri.outputs["Rim_Edges"],
                                            "Offset": down, "Offset Scale": 1.0}, mode="EDGES")
    w = store(ex.outputs["Mesh"], "pit_wall", "FLOAT", "FACE", 1.0, sel=ex.outputs["Side"])
    t = T.math("DIVIDE", ri.outputs["Step"], float(EXTRUDE_STEPS), label="t (0 lip, 1 base)")
    rad = T.vec("NORMALIZE", T.vec("MULTIPLY", pos(), (1, 1, 0)), label="Radial outward")
    sx = T.node("ShaderNodeSeparateXYZ", {0: rad})
    t0 = (40.0 - FUNNEL_DEPTH) / (WALL_DEPTH + 1)
    gauss = T.math("EXPONENT", T.math("MULTIPLY", T.math("POWER", T.math("DIVIDE", T.math("SUBTRACT", t, t0), 0.03), 2.0), -1.0))
    recess = T.math("MULTIPLY", gauss, RECESS_PER_STEP, label="Circumferential recess")
    # push out in the upper half of the band, back in below it -> a notch rather than a permanent step
    recess = T.math("MULTIPLY", recess, T.maprange(t, t0 - .03, t0 + .03, 1.0, -0.6, clamp=True))
    flare = T.curve(t, [(0, 0), (.25, 0), (.36, 1.0), (.55, .62), (1, .45)], label="Overhang profile")
    south = T.maprange(sx.outputs["Y"], -0.85, -0.25, 0.12, 1.0, interp="SMOOTHSTEP", label="Reduced on south wall")
    flare = T.math("MULTIPLY", T.math("MULTIPLY", flare, OVERHANG_PER_STEP), south)
    west = T.maprange(sx.outputs["X"], -0.70, -0.93, 0.0, 1.0, interp="SMOOTHSTEP", label="West arc, > 40 m")
    deep = T.maprange(t, 0.45, 0.58, 0.0, 1.0, interp="SMOOTHSTEP")
    cond = T.node("ShaderNodeCombineXYZ", {"X": T.math("MULTIPLY", T.math("MULTIPLY", west, deep), -CONDUIT_PER_STEP)}, label="Western conduit")
    off = T.vec("ADD", T.vec("SCALE", rad, scale=T.math("ADD", recess, flare)), cond)
    w = T.node("GeometryNodeSetPosition", {"Geometry": w, "Selection": ex.outputs["Top"], "Offset": off})
    T.put(ro, "Geometry", w); T.put(ro, "Rim_Edges", ex.outputs["Top"])
    T.put(ro, "Step", T.math("ADD", ri.outputs["Step"], 1))
    # not in the PDF: the 2 m rings are divided again (0.5 m in the render), because the lava-bed noise of Phase D has detail finer than 2 m and would turn into a comb
    sep = T.node("GeometryNodeSeparateGeometry", {"Geometry": ro.outputs["Geometry"], "Selection": T.math("GREATER_THAN", named("pit_wall"), .5)}, domain="FACE")
    fine = T.node("GeometryNodeSwitch", {"Switch": T.node("GeometryNodeIsViewport"), "False": 2, "True": 1}, input_type="INT", label="Wall detail, viewport / render")
    fine = T.node("GeometryNodeSubdivideMesh", {"Mesh": sep.outputs[0], "Level": fine})
    jw = T.node("GeometryNodeJoinGeometry")
    for x in (sep.outputs[1], fine.outputs[0]):
        T.l.new(x, jw.inputs[0])
    g = jw.outputs[0]

    inward = T.vec("MULTIPLY", pos(), (-1, -1, 0))
    bad = T.node("FunctionNodeBooleanMath", {
        0: T.math("GREATER_THAN", named("pit_wall"), 0.5),
        1: T.math("LESS_THAN", T.vec("DOT_PRODUCT", T.node("GeometryNodeInputNormal"), inward).outputs["Value"], 0.0)}, operation="AND")
    g = T.node("GeometryNodeFlipFaces", {"Mesh": g, "Selection": bad}, label="Wall normals face the pit")
    g = store(g, "WallPos", "FLOAT_VECTOR", "POINT", pos())

    # ---- Phase D: strata and cooling fractures
    p2 = pos()
    zz = T.node("ShaderNodeSeparateXYZ", {0: p2}).outputs["Z"]
    lip = T.math("MULTIPLY", named("pit_wall"), T.maprange(zz, -FUNNEL_DEPTH - 1, -FUNNEL_DEPTH - 8, 0, 1), label="Smooth lip mask")
    beds = T.node("ShaderNodeTexNoise", {"Vector": T.vec("MULTIPLY", p2, (.025, .025, .22)), "Scale": 1.0, "Detail": 8.0, "Roughness": .65}, label="Lava beds")
    beds = T.math("MULTIPLY", T.maprange(beds.outputs[0], .25, .75, -1, 1), 4.0)
    col = T.node("ShaderNodeTexVoronoi", {"Vector": T.vec("MULTIPLY", p2, (.09, .09, .045)), "Scale": 1.0}, feature="F1", label="Cooling fractures")
    col = T.math("MULTIPLY", T.math("SUBTRACT", col.outputs["Distance"], .5), 2.2)
    d = T.math("MULTIPLY", T.math("ADD", beds, col), lip)
    g = T.node("GeometryNodeSetPosition", {"Geometry": g, "Offset": T.vec("SCALE", T.node("GeometryNodeInputNormal"), scale=d)})

    # ---- Phase E: rubble floor, boulders
    grid = T.node("GeometryNodeMeshGrid", {"Size X": 280.0, "Size Y": 280.0, "Vertices X": 180, "Vertices Y": 180})
    fl = T.node("GeometryNodeTransform", {"Geometry": grid.outputs["Mesh"], "Translation": (-15.0, 0, 0)})
    p3 = pos()
    r = T.vec("DISTANCE", T.vec("MULTIPLY", p3, (1, 1, 0)), (5.0, 0, 0)).outputs["Value"]
    mound = T.maprange(r, 0, 115, MOUND_HEIGHT, 0, interp="SMOOTHSTEP", label="Talus mound")
    rub = T.node("ShaderNodeTexNoise", {"Vector": p3, "Scale": .03, "Detail": 10.0, "Roughness": .55, "Offset": .5}, noise_type="HETERO_TERRAIN", label="Rubble relief")
    fz = T.math("ADD", T.math("ADD", mound, T.math("MULTIPLY", T.math("SUBTRACT", rub.outputs[0], .5), 5.5)), FLOOR_Z)
    fl = T.node("GeometryNodeSetPosition", {"Geometry": fl, "Offset": T.node("ShaderNodeCombineXYZ", {"Z": fz})})
    fl = store(fl, "pit_wall", "FLOAT", "FACE", .35)
    fl = store(fl, "WallPos", "FLOAT_VECTOR", "POINT", pos())
    fl = store(fl, "Position", "FLOAT_VECTOR", "POINT", pos())

    def boulder():
        ico = T.node("GeometryNodeMeshIcoSphere", {"Radius": 1.0, "Subdivisions": 3})
        q = pos()
        v = T.node("ShaderNodeTexVoronoi", {"Vector": q, "Scale": 1.8, "Randomness": 1.0})
        n = T.node("ShaderNodeTexNoise", {"Vector": q, "Scale": 3.5, "Detail": 6.0})
        dd = T.math("ADD", T.math("MULTIPLY", T.math("SUBTRACT", v.outputs["Distance"], .5), .55),
                    T.math("MULTIPLY", T.math("SUBTRACT", n.outputs[0], .5), .18))
        b = T.node("GeometryNodeSetPosition", {"Geometry": ico.outputs["Mesh"], "Offset": T.vec("SCALE", T.node("GeometryNodeInputNormal"), scale=dd)})
        b = store(b, "WallPos", "FLOAT_VECTOR", "POINT", pos())
        return store(store(b, "is_boulder", "FLOAT", "FACE", 1.0), "pit_wall", "FLOAT", "FACE", .9)
    rock = boulder()

    def scatter(surface, dmin, dens, lo, hi, seed, sel=None):
        i = {"Mesh": surface, "Distance Min": dmin, "Density Max": dens, "Seed": seed}
        if sel is not None:
            i["Selection"] = sel
        pts = T.node("GeometryNodeDistributePointsOnFaces", i, distribute_method="POISSON")
        rnd = T.node("FunctionNodeRandomValue", {"Seed": seed + 1}, data_type="FLOAT")
        s = T.maprange(T.math("POWER", T.out(rnd, "Value"), 3.5), 0, 1, lo, hi, label="Power-law size")
        flat = T.node("FunctionNodeRandomValue", {0: (.7, .7, .4), 1: (1.3, 1.3, .85), "Seed": seed + 2}, data_type="FLOAT_VECTOR")
        rot = T.node("FunctionNodeRandomValue", {0: (0, 0, 0), 1: (math.tau,) * 3, "Seed": seed + 3}, data_type="FLOAT_VECTOR")
        inst = T.node("GeometryNodeInstanceOnPoints", {"Points": pts.outputs["Points"], "Instance": rock,
                      "Rotation": T.out(rot, "Value"), "Scale": T.vec("SCALE", T.out(flat, "Value"), scale=s)})
        return inst
    rocks = scatter(fl, 1.2, .35, *BOULDER_SCALE, 10)
    d2 = named("NormPitDist")
    band = T.node("FunctionNodeBooleanMath", {0: T.math("GREATER_THAN", d2, 1.02), 1: T.math("LESS_THAN", d2, 1.48)}, operation="AND")
    frocks = scatter(upper, 2.5, .08, *FUNNEL_ROCK_SCALE, 50, sel=band)

    j = T.node("GeometryNodeJoinGeometry")
    for x in (frocks, rocks, fl, g):
        T.l.new(x if isinstance(x, bpy.types.NodeSocket) else x.outputs[0], j.inputs[0])
    sm = T.node("GeometryNodeSetShadeSmooth", {0: j, "Selection": T.math("LESS_THAN", named("is_boulder"), .5)}, domain="FACE")
    m = T.node("GeometryNodeSetMaterial", {"Geometry": sm, "Material": material})
    T.put(go, 0, m)
    T.layout()
    return ng


# =============================================================== 4. DUAL SHADER
def build_material():
    mat = bpy.data.materials.new("MTP_Lunar_Dual_Mat")
    mat.use_nodes = True
    T = Tree(mat.node_tree)
    T.n.clear()
    attr = lambda n: T.node("ShaderNodeAttribute", attribute_name=n)
    # --- Branch A: regolith, same coordinates as the displacement
    hfac, cA, cB = mare_layers(T, attr("Position").outputs["Vector"])
    craters = T.math("ADD", cA, cB)
    f = T.mix("FLOAT", .065, T.math("ADD", T.math("MULTIPLY", craters, 40.0), .5), attr("NormPitDist").outputs["Fac"])
    f = T.mix("FLOAT", .45, f, hfac)
    alb = T.ramp(f, [(0.0, srgb("#1C1D1F")), (.22, srgb("#2B2C2F")), (.38, srgb("#36373A")), (.5, srgb("#404145")),
                     (.62, srgb("#47494C")), (.78, srgb("#505256")), (1.0, srgb("#5A5C60"))], label="Mare regolith greys")
    b1 = T.node("ShaderNodeBump", {"Height": hfac, "Distance": .35, "Strength": .85})
    b2 = T.node("ShaderNodeBump", {"Height": T.math("MULTIPLY", craters, 40.0), "Distance": .25, "Strength": .75, "Normal": b1})
    A = T.node("ShaderNodeBsdfPrincipled", {"Base Color": alb.outputs["Color"], "Roughness": 1.0, "Specular IOR Level": .15, "Normal": b2}, label="Regolith")
    # --- Branch B: stratified basalt
    wp = attr("WallPos").outputs["Vector"]
    wave = T.node("ShaderNodeTexWave", {"Vector": T.node("ShaderNodeMapping", {"Vector": wp, "Scale": (.03, .03, .35)}), "Scale": 1.0,
                  "Distortion": 6.5, "Detail": 8.0, "Detail Scale": 1.5}, wave_type="BANDS", bands_direction="Z", label="Lava strata")
    vor = T.node("ShaderNodeTexVoronoi", {"Vector": T.node("ShaderNodeMapping", {"Vector": wp, "Scale": (.12, .12, .06)}), "Scale": 1.0},
                 feature="DISTANCE_TO_EDGE", label="Columnar cracks")
    cracks = T.ramp(vor.outputs["Distance"], [(0, (0, 0, 0, 1)), (.08, (1, 1, 1, 1))])
    rock = T.math("MULTIPLY", wave.outputs["Fac"], cracks.outputs["Color"])
    balb = T.ramp(rock, [(0, srgb("#0F1012")), (1, srgb("#34363A"))], label="Basalt")
    fine = T.node("ShaderNodeTexNoise", {"Vector": wp, "Scale": 1.4, "Detail": 9.0, "Roughness": .62})
    bb1 = T.node("ShaderNodeBump", {"Height": wave.outputs["Fac"], "Distance": .6})
    bb2 = T.node("ShaderNodeBump", {"Height": T.math("ADD", cracks.outputs["Color"], fine.outputs[0]), "Distance": .25, "Normal": bb1})
    B = T.node("ShaderNodeBsdfPrincipled", {"Base Color": balb.outputs["Color"], "Roughness": .88, "Specular IOR Level": .35, "Normal": bb2}, label="Basalt")
    # --- blend, with dust settling on upward faces
    streak = T.math("MULTIPLY", T.math("SUBTRACT", T.node("ShaderNodeTexNoise", {"Vector": wp, "Scale": .35, "Detail": 6.0}).outputs[0], .5), .25)
    nz = T.node("ShaderNodeSeparateXYZ", {0: T.node("ShaderNodeNewGeometry").outputs["Normal"]}).outputs["Z"]
    dust = T.maprange(nz, .55, .85, 0, .85, label="Dust on upward faces")
    pw = attr("pit_wall").outputs["Fac"]
    fac = T.math("SUBTRACT", T.math("ADD", pw, T.math("MULTIPLY", streak, T.math("GREATER_THAN", pw, .01))), dust, clamp=True)
    ms = T.node("ShaderNodeMixShader", {0: fac, 1: A.outputs[0], 2: B.outputs[0]})
    T.node("ShaderNodeOutputMaterial", {"Surface": ms})
    T.layout()
    return mat


# =============================================================== 5. SCENE
def look_at(ob, target):
    from mathutils import Vector
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()


def setup_scene():
    sc = bpy.data.scenes.new(SCENE_NAME)
    sc.unit_settings.system, sc.unit_settings.scale_length = "METRIC", 1.0
    mat = build_material()
    h = TERRAIN_SIZE / 2
    me = bpy.data.meshes.new("MTP_Base_Plane")
    me.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(mat)
    ob = bpy.data.objects.new("MTP_Lunar_Terrain", me)
    sc.collection.objects.link(ob)
    ob.modifiers.new("MTP_Lunar_Terrain_GN", "NODES").node_group = build_geometry(mat)

    w = bpy.data.worlds.new("MTP_Vacuum"); w.use_nodes = True
    bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0, 0, 0, 1); bg.inputs[1].default_value = 0
    sc.world = w
    L = bpy.data.lights.new("Lunar_Sun", "SUN")
    L.energy, L.angle, L.color = SUN_ENERGY, math.radians(.53), (1, 1, 1)
    sun = bpy.data.objects.new("Lunar_Sun", L); sc.collection.objects.link(sun)
    elev = {"OBLIQUE": 28, "HIGH_SUN": 58}[LIGHTING_PRESET]
    p, e = math.radians(SITE_LATITUDE), math.radians(elev)
    azim = math.degrees(math.acos(-math.tan(p) * math.tan(e)))                    # where the morning sun really stands at that height (equinox)
    sun.rotation_euler = (math.radians(90 - elev), 0, math.radians(180 - azim))   # light comes from the given azimuth
    for name, loc, tgt in (("Cam_Rim_Overview", (74, -42, 34), (-14, 8, -36)), ("Cam_Descent_View", (24, 6, -45), (-30, 0, -118))):
        c = bpy.data.cameras.new(name); c.lens, c.clip_start, c.clip_end = 35, .1, 10000
        o = bpy.data.objects.new(name, c); o.location = loc; look_at(o, tgt); sc.collection.objects.link(o)
        sc.camera = sc.camera or o
    r, cy = sc.render, sc.cycles
    r.engine = "CYCLES"; r.resolution_x, r.resolution_y = 1920, 1080
    cy.samples, cy.use_denoising, cy.denoiser = 128, True, "OPENIMAGEDENOISE"
    cy.use_preview_denoising = True
    cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces, cy.volume_bounces = 8, 4, 2, 0, 0
    try:                                                         # GPU when present, otherwise CPU
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "METAL"):
            try:
                prefs.compute_device_type = kind
            except TypeError:
                continue
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == kind]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == kind
                cy.device = "GPU"
                break
        else:
            prefs.compute_device_type = "NONE"
    except (KeyError, AttributeError):
        pass
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = 0
    if not bpy.app.background:
        bpy.context.window.scene = sc
        for a in bpy.context.screen.areas:
            if a.type == "VIEW_3D":
                a.spaces.active.clip_end, a.spaces.active.clip_start = 10000, .1
    return sc


if __name__ == "__main__":
    setup_scene()
    print("Built", SCENE_NAME, "floor z =", FLOOR_Z)
