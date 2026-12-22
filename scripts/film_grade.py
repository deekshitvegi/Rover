"""Lens + film response, as an editable compositor group shared by every shot (Blender 4.5 compositor)."""
import math
import bpy

LOOK = dict(bloom=.10, threshold=1.6, size=.62, distort=-.012, dispersion=.010, vignette=.42, grain=.085)


SOFT = {"S1_Abyss": .88, "S5_Rim": .90, "S6_Descent": .92, "S7_Cave": .62, "CONOPS_R5_Closed_Cave": .70}        # log-contrast before the film curve (pivot .7): keeps light scattered into the shaft, and a lamp a hand-width above rock, inside the range of the film


def group():
    g = bpy.data.node_groups.get("FILM_LOOK")
    if g: return g
    g = bpy.data.node_groups.new("FILM_LOOK", "CompositorNodeTree"); N, L = g.nodes, g.links
    g.interface.new_socket("Image", in_out="INPUT", socket_type="NodeSocketColor"); g.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    gl = N.new("CompositorNodeGlare"); gl.glare_type = "BLOOM"; gl.quality = "MEDIUM"
    for k, v in (("Threshold", LOOK["threshold"]), ("Strength", LOOK["bloom"]), ("Size", LOOK["size"]), ("Smoothness", .4), ("Saturation", .8), ("Clamp", True), ("Maximum", 9.0)):
        if k in gl.inputs: gl.inputs[k].default_value = v
    L.new(gi.outputs[0], gl.inputs["Image"])
    ld = N.new("CompositorNodeLensdist"); ld.use_fit = True
    for i in ld.inputs:
        if i.name.startswith("Distort"): i.default_value = LOOK["distort"]
        if i.name.startswith("Dispers"): i.default_value = LOOK["dispersion"]
        if i.name == "Fit": i.default_value = True
    L.new(gl.outputs[0], ld.inputs[0])
    cb = N.new("CompositorNodeColorBalance"); cb.correction_method = "LIFT_GAMMA_GAIN"           # neutral sun, slightly cool shadows
    for nm, v in (("lift", (.988, .998, 1.016)), ("gamma", (.997, 1.0, 1.008)), ("gain", (1.012, 1.004, .990))):
        s = [i for i in cb.inputs if i.name.lower() == "color " + nm or i.name.lower() == nm]
        if s and s[-1].type == "RGBA": s[-1].default_value = (*v, 1)
        elif hasattr(cb, nm): setattr(cb, nm, v)
    L.new(ld.outputs[0], next(i for i in cb.inputs if i.name == "Image"))
    el = N.new("CompositorNodeEllipseMask"); el.mask_type = "ADD"
    if "Size" in el.inputs: el.inputs["Size"].default_value = (1.02, .42)[:len(el.inputs["Size"].default_value)]
    else: el.mask_width, el.mask_height = 1.02, .42
    bl = N.new("CompositorNodeBlur"); bl.filter_type = "FAST_GAUSS"
    try: bl.use_relative = True; bl.factor_x = bl.factor_y = 26
    except AttributeError: pass
    if "Size" in bl.inputs and hasattr(bl.inputs["Size"].default_value, "__len__"): bl.inputs["Size"].default_value = (420, 420)
    L.new(el.outputs[0], bl.inputs["Image"])
    def m(op, a, b):
        n = N.new("CompositorNodeMath"); n.operation = op
        for s, v in zip(n.inputs, (a, b)):
            if isinstance(v, (int, float)): s.default_value = v
            else: L.new(v, s)
        return n.outputs[0]
    vg = m("ADD", m("MULTIPLY", bl.outputs[0], LOOK["vignette"]), 1 - LOOK["vignette"])
    tx = bpy.data.textures.get("FilmGrain") or bpy.data.textures.new("FilmGrain", "NOISE"); t = N.new("CompositorNodeTexture"); t.texture = tx
    gb = N.new("CompositorNodeFilter"); gb.filter_type = "SOFTEN"; L.new(t.outputs["Value"], next(i for i in gb.inputs if i.name == "Image"))
    gr = m("ADD", m("MULTIPLY", m("SUBTRACT", gb.outputs[0], .5), LOOK["grain"] * 2.4), 1.0)
    mx = N.new("CompositorNodeMixRGB"); mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = 1.0
    L.new(cb.outputs[0], mx.inputs[1]); L.new(m("MULTIPLY", vg, gr), mx.inputs[2]); zc = N.new("CompositorNodeScale"); zc.space = "RELATIVE"; zc.inputs["X"].default_value = 1.002; zc.inputs["Y"].default_value = 1.004          # trims the empty pixel along the frame edge
    L.new(mx.outputs[0], zc.inputs["Image"]); L.new(zc.outputs[0], go.inputs[0])
    for i, n in enumerate(N): n.location = (240 * i, 0 if i % 2 else -260)
    return g


def detail(sc, keep=.40):
    """the denoiser also wipes sub-pixel grain, dust and rock texture. Sunlit surfaces carry little sampling noise, so part of the raw
    render is kept there; the denoised picture is used where the light is indirect. Returns the socket to grade (scene must use its own render layers)"""
    sc.use_nodes = True; T = sc.node_tree; vl = sc.view_layers[0]; vl.cycles.denoising_store_passes = True
    rl = T.nodes.new("CompositorNodeRLayers"); rl.scene = sc; N = lambda t: T.nodes.new("CompositorNode" + t); L = T.links.new
    if "Noisy Image" not in rl.outputs: return rl.outputs[0]
    bw = N("RGBToBW"); L(rl.outputs["Image"], bw.inputs[0]); mr = N("MapRange"); mr.use_clamp = True; L(bw.outputs[0], mr.inputs[0])
    for i, v in zip((1, 2, 3, 4), (.06, .30, 0., keep)): mr.inputs[i].default_value = v
    lim = N("MixRGB"); lim.blend_type = "ADD"; lim.inputs[0].default_value = 1.; L(rl.outputs["Image"], lim.inputs[1]); L(rl.outputs["Image"], lim.inputs[2])          # no sample brighter than twice its surroundings
    dk = N("MixRGB"); dk.blend_type = "DARKEN"; dk.inputs[0].default_value = 1.; L(rl.outputs["Noisy Image"], dk.inputs[1]); L(lim.outputs[0], dk.inputs[2])
    mx = N("MixRGB"); L(mr.outputs[0], mx.inputs[0]); L(rl.outputs["Image"], mx.inputs[1]); L(dk.outputs[0], mx.inputs[2])
    for i, n in enumerate((rl, bw, mr, lim, dk, mx)): n.location = (-1300 + 210 * i, 0 if i % 2 else -300)
    return mx.outputs[0]


def apply(sc, source=None, name=None):
    """source None: grade the scene's own render; else an image datablock"""
    sc.use_nodes = True; T = sc.node_tree; T.nodes.clear()
    if source is None: out = detail(sc); s = next(n for n in T.nodes if n.type == "R_LAYERS")
    else: s = T.nodes.new("CompositorNodeImage"); s.image = source; out = s.outputs[0]
    g = T.nodes.new("CompositorNodeGroup"); g.node_tree = group(); g.location = (320, 0)
    c = T.nodes.new("CompositorNodeComposite"); c.location = (620, 0)
    k = SOFT.get(name or sc.name)
    if k:
        gm = T.nodes.new("CompositorNodeGamma"); gm.inputs["Gamma"].default_value = k; ex = T.nodes.new("CompositorNodeExposure"); ex.inputs["Exposure"].default_value = (1 - k) * math.log2(.7)
        T.links.new(out, gm.inputs["Image"]); T.links.new(gm.outputs[0], ex.inputs["Image"]); out = ex.outputs[0]; gm.location, ex.location = (0, -260), (160, -260)
    T.links.new(out, g.inputs[0]); T.links.new(g.outputs[0], c.inputs[0]); sc.render.use_compositing = True
    return s
