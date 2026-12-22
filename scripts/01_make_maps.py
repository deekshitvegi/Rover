"""Generate every height / albedo map used by the film (numpy only, fully original, all tileable).

    python scripts/01_make_maps.py [outdir]

Heights are 16-bit PNG, 0..1 -> [lo, hi] metres; ranges are written to maps.json.
"""
import json, os, sys
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from PIL import Image

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "textures")
os.makedirs(OUT, exist_ok=True)
META = {}


BITS = dict(meso_h=13, micro_h=12, wall_h=14, macro_h=14, grain_h=12, rock_h=14)              # precision really needed; the rest would only store noise


def save16(name, h, tile):
    lo, hi = float(h.min()), float(h.max())
    k = 1 << (16 - BITS.get(name, 16)); a = (np.minimum(np.round((h - lo) / (hi - lo) * 65535 / k), 65535 // k) * k).astype(np.uint16)
    # image row 0 is the top (v = 1) in Blender, so flip to keep +y = +v
    Image.fromarray(a[::-1]).save(os.path.join(OUT, name + ".png"), optimize=True)
    META[name] = dict(lo=lo, hi=hi, tile=tile, px=h.shape[0])
    print(name, h.shape, "range %.4f..%.4f m" % (lo, hi), "%.1f MB" % (os.path.getsize(os.path.join(OUT, name + ".png")) / 1e6), flush=True)


def save8(name, a):
    Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)[::-1]).save(os.path.join(OUT, name + ".png"), optimize=True)
    print(name, a.shape, "%.1f MB" % (os.path.getsize(os.path.join(OUT, name + ".png")) / 1e6), flush=True)


def fbm(n, beta, lo_cyc, hi_cyc, rng, aniso=(1, 1)):
    """periodic gaussian fBm, unit std, power ~ f^-beta between lo_cyc and hi_cyc cycles per tile"""
    ky = np.fft.fftfreq(n)[:, None] * n * aniso[1]
    kx = np.fft.rfftfreq(n)[None, :] * n * aniso[0]
    f = np.hypot(kx, ky); f[0, 0] = 1
    amp = f ** (-beta / 2) * (1 / (1 + (lo_cyc / f) ** 6)) * np.exp(-(f / hi_cyc) ** 2)
    amp[0, 0] = 0
    ph = np.exp(2j * np.pi * rng.random(amp.shape))
    h = np.fft.irfft2(amp * ph, s=(n, n))
    return ((h - h.mean()) / h.std()).astype(np.float32)


def crater_field(n, tile, Dmin, Dmax, coef, rng, slope=2.0, fresh_pow=2.2, albedo=None, depth=0.20):
    """Stamp craters with N(>D) = coef * D^-slope per m^2, each with its own degradation state."""
    px = tile / n
    H = np.zeros((n, n), np.float32)
    N = rng.poisson(coef * tile * tile * (Dmin ** -slope - Dmax ** -slope))
    D = (Dmin ** -slope - rng.random(N) * (Dmin ** -slope - Dmax ** -slope)) ** (-1 / slope)
    D = np.sort(D)[::-1]                      # large first, small ones overprint
    X, Y = rng.random(N) * tile, rng.random(N) * tile
    F = rng.random(N) ** fresh_pow            # 0 = almost erased, 1 = fresh
    for d, x, y, f in zip(D, X, Y, F):
        R = d / 2
        ext = 2.6 * R if f > .35 else 1.9 * R
        m = int(np.ceil(ext / px)) + 1
        cx, cy = x / px, y / px
        ix = np.arange(int(cx) - m, int(cx) + m + 1); iy = np.arange(int(cy) - m, int(cy) + m + 1)
        dx = (ix - cx) * px; dy = ((iy - cy) * px)[:, None]
        th = np.arctan2(dy, dx) if m > 3 else 0
        a, b, c = rng.random(3) * 6.283
        wob = 1 + .05 * np.sin(2 * th + a) + .035 * np.sin(3 * th + b) + .02 * np.sin(7 * th + c)
        r = np.hypot(dx, dy) / (R * wob)
        dep = depth * d * (.10 + .90 * f) * .9
        rim = .038 * d * f ** 1.3
        bowl = -dep * np.clip(1 - r ** (2.0 + 1.0 * f), 0, None)
        k = 3.2
        rimz = rim * np.where(r < 1, np.clip(r, 0, 1) ** (4 + 4 * f), np.clip(r, 1, None) ** -k)
        fade = np.clip((ext / R - r) / .6, 0, 1)
        z = (bowl + rimz * fade)
        jx, jy = np.ix_(iy % n, ix % n)
        # overprinting: a crater partly resets what was inside it
        inner = np.clip(1 - r, 0, 1) * (.3 + .5 * f)
        old = H[jx, jy]                       # reset towards the local slope, so a small crater inside a big one never grows a mound
        w = (r < 1.15) & (r > .75) if m > 3 else np.ones_like(r, bool); q = old[w]; u, v = np.broadcast_to(dx, r.shape)[w] / R, np.broadcast_to(dy, r.shape)[w] / R
        ref = q.mean() + (u * q).mean() / max((u * u).mean(), 1e-6) * dx / R + (v * q).mean() / max((v * v).mean(), 1e-6) * dy / R
        H[jx, jy] = old + (ref - old) * inner + z
        if albedo is not None and f > .72 and m > 2:
            ray = .55 + .45 * np.sin(th * rng.integers(5, 11) + a) * np.sin(th * 3 + b)
            g = np.exp(-(np.clip(r - .8, 0, None)) * 2.0) * (f - .72) / .28 * ray * fade
            albedo[jx, jy] += (.55 * g).astype(np.float32)
    print("  craters:", N, flush=True)
    return H


def clods(H, tile, amin, amax, count, slope, rng, hfac=(.35, .9)):
    """Angular soil clods / pebbles: faceted caps, max-blended onto the surface"""
    n = H.shape[0]; px = tile / n
    A = (amin ** -slope - rng.random(count) * (amin ** -slope - amax ** -slope)) ** (-1 / slope)
    out = np.zeros_like(H)
    for a in np.sort(A):
        cx, cy = rng.random(2) * n
        m = int(np.ceil(a * 1.35 / px)) + 1
        ix = np.arange(int(cx) - m, int(cx) + m + 1); iy = np.arange(int(cy) - m, int(cy) + m + 1)
        dx = (ix - cx) * px / a; dy = ((iy - cy) * px / a)[:, None]
        # intersection of a few random half spaces -> angular outline & facets
        K = 6
        t = rng.random() * 6.283 + np.arange(K) * 6.283 / K + rng.normal(0, .25, K)
        o = rng.uniform(.65, 1.05, K); s = rng.uniform(.9, 2.6, K)
        z = np.full((iy.size, ix.size), rng.uniform(.55, 1.0), np.float32)
        z += dx * rng.normal(0, .2) + dy * rng.normal(0, .2)
        for i in range(K):
            z = np.minimum(z, (o[i] - (dx * np.cos(t[i]) + dy * np.sin(t[i]))) * s[i])
        z = np.clip(z, 0, None) * a * rng.uniform(*hfac)
        jx, jy = np.ix_(iy % n, ix % n)
        out[jx, jy] = np.maximum(out[jx, jy], z)
    return out


def cell_planes(n, tile, cell, rng, aniso=(1., 1.), off=1., tilt=.5, warp=None, jitter=1.0):
    """Fractured rock: periodic Voronoi cells, each a randomly offset + tilted plane. Returns height, edge distance."""
    nx = max(2, int(round(tile / (cell * aniso[0])))); ny = max(2, int(round(tile / (cell * aniso[1]))))
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny))
    P = np.stack([(gx + .5 + (rng.random(gx.shape) - .5) * jitter + (gy % 2) * .5) / nx, (gy + .5 + (rng.random(gx.shape) - .5) * jitter) / ny], -1).reshape(-1, 2) % 1
    M = len(P)
    sh = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    Q = (P[None] + sh[:, None]).reshape(-1, 2)
    idx = np.tile(np.arange(M), 9)
    keep = np.all((Q > -.25) & (Q < 1.25), 1)
    Q, idx = Q[keep], idx[keep]
    S = np.array([nx, ny], float)             # metric that makes cells isotropic
    tree = cKDTree(Q * S)
    v, u = np.meshgrid((np.arange(n) + .5) / n, (np.arange(n) + .5) / n, indexing="ij")
    if warp is not None:
        u = u + warp[0]; v = v + warp[1]
    q = np.stack([u % 1, v % 1], -1).reshape(-1, 2)
    d, i = tree.query(q * S, k=2, workers=-1)
    c = idx[i[:, 0]]
    z0 = rng.normal(0, off, M)[c]
    tx, ty = rng.normal(0, tilt, M)[c], rng.normal(0, tilt, M)[c]
    r = (q - Q[i[:, 0]]) * S
    h = z0 + tx * r[:, 0] + ty * r[:, 1]
    return h.reshape(n, n).astype(np.float32), (d[:, 1] - d[:, 0]).reshape(n, n).astype(np.float32)


def shade(h, px, el=18, az=135):
    gy, gx = np.gradient(h, px)
    nrm = np.sqrt(gx ** 2 + gy ** 2 + 1)
    e, a = np.radians(el), np.radians(az)
    return np.clip((-gx * np.cos(e) * np.cos(a) - gy * np.cos(e) * np.sin(a) + np.sin(e)) / nrm, 0, 1)


def preview(name, h, px, crop=1024, **k):
    s = shade(h, px, **k)[:crop, :crop]
    Image.fromarray((s ** .6 * 255).astype(np.uint8)[::-1]).save(os.path.join(OUT, "_prev_" + name + ".jpg"), quality=85)


only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
want = lambda k: only is None or k in only
if only and os.path.exists(os.path.join(OUT, "maps.json")):
    META = json.load(open(os.path.join(OUT, "maps.json")))

# --- M0: regional mare relief, 8192 m tile ----------------------------------------------------
if want("macro"):
    rng = np.random.default_rng(11); n, T = 2048, 8192.
    h = fbm(n, 3.2, 2, 500, rng) * 9
    h += crater_field(n, T, 40, 700, 1.0e-2, rng, slope=1.9, fresh_pow=2.5, depth=.16)
    h = ndi.gaussian_filter(h, .7, mode="wrap")
    save16("macro_h", h, T); preview("macro", h, T / n, 2048, el=10)

# --- M1: 1-40 m craters, 640 m tile -------------------------------------------------------------
if want("meso"):
    rng = np.random.default_rng(23); n, T = 4096, 640.
    alb = np.zeros((n, n), np.float32)
    h = fbm(n, 3.0, 3, 900, rng) * .55
    h += crater_field(n, T, .9, 42, .085, rng, slope=2.0, fresh_pow=2.0, albedo=alb)
    h = ndi.gaussian_filter(h, .6, mode="wrap")
    save16("meso_h", h, T); preview("meso", h, T / n, 2048, el=14)
    var = fbm(n, 2.2, 3, 700, rng)
    a = .46 + .055 * var + .5 * np.clip(alb, 0, .7) - .035 * ndi.gaussian_filter(h, 6, mode="wrap")
    a = ndi.zoom(a, .5, order=1)
    save8("meso_a", a)

# --- M2: centimetre regolith, 12 m tile ---------------------------------------------------------
if want("micro"):
    rng = np.random.default_rng(37); n, T = 4096, 12.
    h = fbm(n, 3.3, 3, 900, rng) * .011
    h += crater_field(n, T, .030, 1.5, .11, rng, slope=1.95, fresh_pow=2.0, depth=.17)
    h = ndi.gaussian_filter(h, 1.0, mode="wrap")
    c = clods(h, T, .0045, .055, 95000, 2.7, rng, (.35, .85))
    lump = fbm(n, 2.0, 40, 1300, rng)
    dens = np.clip(.55 + .5 * fbm(n, 2.5, 3, 40, rng), .08, 1)   # clods cluster in patches
    h = h + c * np.clip(dens * 1.35, .22, 1.25) + lump * .00042
    save16("micro_h", h, T); preview("micro", h, T / n, 2048, el=20)
    lo = ndi.gaussian_filter(h, 4.5, mode="wrap")                 # what a centimetre mesh can carry; the shader adds the difference
    save16("micro_lo_h", lo.reshape(n // 4, 4, n // 4, 4).mean((1, 3)), T)

# --- M3: grain, 1 m tile ------------------------------------------------------------------------
if want("grain"):
    rng = np.random.default_rng(41); n, T = 2048, 1.
    h = fbm(n, 1.4, 20, 900, rng) * .0006
    h += clods(h, T, .0011, .007, 60000, 2.6, rng, (.35, .8))
    save16("grain_h", h, T); preview("grain", h, T / n, 1024, el=25)

# --- R: hand-specimen scale basalt, 4 m tile: broken faces, chips, vesicles, sandy break ------------
if want("rock"):
    rng = np.random.default_rng(71); n, T = 2048, 4.
    w1 = (fbm(n, 3.0, 5, 160, rng) * .0050, fbm(n, 3.0, 5, 160, rng) * .0050); w2 = (fbm(n, 2.8, 20, 260, rng) * .0011, fbm(n, 2.8, 20, 260, rng) * .0011)
    A, _ = cell_planes(n, T, .52, rng, (1.25, .8), .034, .040, w1); B, _ = cell_planes(n, T, .19, rng, (1.1, .9), .013, .017, w1)
    C, _ = cell_planes(n, T, .070, rng, (1., 1.), .0042, .0062, w2); D, _ = cell_planes(n, T, .026, rng, (1., 1.), .0013, .0021, w2)
    B2, _ = cell_planes(n, T, .30, rng, (.9, 1.1), .020, .024, w1); patch = np.clip(.5 + .8 * fbm(n, 2.8, 2, 30, rng), 0, 1)
    h = A + np.maximum(B, B2 - .012) + C * (.35 + 1.1 * patch) + D * (.4 + .9 * patch) + fbm(n, 3.0, 4, 220, rng) * .0060 + fbm(n, 2.0, 60, 700, rng) * .00032 * (.4 + 1.2 * patch)
    pits = np.zeros((n, n), np.float32); N = 26000; R = (.0022 ** -1.9 - rng.random(N) * (.0022 ** -1.9 - .016 ** -1.9)) ** (-1 / 1.9)      # gas vesicles in patches
    for r in R:
        cx, cy = rng.random(2) * n; m = int(np.ceil(r * n / T)) + 1; ix = np.arange(int(cx) - m, int(cx) + m + 1); iy = np.arange(int(cy) - m, int(cy) + m + 1)
        d2 = (((ix - cx) * T / n / r) ** 2)[None] * rng.uniform(.7, 1.3) + (((iy - cy) * T / n / r) ** 2)[:, None]; j = np.ix_(iy % n, ix % n); pits[j] = np.maximum(pits[j], np.sqrt(np.clip(1 - d2, 0, 1)) * r * .8)
    ves = np.clip(1.6 * fbm(n, 2.6, 2, 20, rng), 0, 1); h -= pits * (.15 + ves); h = ndi.gaussian_filter(h, .55, mode="wrap"); h -= h.mean()
    save16("rock_h", h, T); preview("rock", h, T / n, 1400, el=35, az=60)
    a = .5 + .085 * fbm(n, 1.9, 6, 900, rng) + 5. * (C + D) + 1.2 * B - 22. * pits * (.15 + ves) + .10 * (patch - .5)
    save8("rock_a", a)

# --- W: fractured, layered mare basalt cliff, 32 m x 32 m tile ----------------------------------
if want("wall"):
    rng = np.random.default_rng(53); n, T = 4096, 32.
    w1 = (fbm(n, 3.0, 3, 200, rng) * .010, fbm(n, 3.0, 3, 200, rng) * .010)
    w2 = (fbm(n, 2.6, 8, 500, rng) * .0032, fbm(n, 2.6, 8, 500, rng) * .0032)
    w3 = (fbm(n, 2.4, 20, 900, rng) * .0012, fbm(n, 2.4, 20, 900, rng) * .0012)
    A, eA = cell_planes(n, T, 3.4, rng, (1.25, .75), .34, .22, w1)       # big blocks
    B, eB = cell_planes(n, T, 1.15, rng, (.95, 1.05), .13, .10, w2)      # joint blocks
    C, eC = cell_planes(n, T, .38, rng, (1.1, .9), .036, .036, w3)       # spalled facets
    D, eD = cell_planes(n, T, .12, rng, (1.1, .9), .0085, .010, w3)      # chips
    # lava-flow layering: ledges of varying resistance, waviness from w1
    v = ((np.arange(n) + .5) / n)[:, None] + w1[1] * 1.1
    beds = np.sort(rng.random(9)); amp = rng.normal(0, .42, 10); L = np.zeros((n, n), np.float32)
    vv = v % 1
    k = np.searchsorted(beds, vv.ravel()).reshape(n, n) % 9
    L = amp[k].astype(np.float32)
    L = ndi.gaussian_filter(L, (5, 9), mode="wrap")
    dist = np.min(np.abs(((vv[..., None] - beds + .5) % 1) - .5), -1) * T  # metres to nearest contact
    notch = -np.exp(-(dist / .14) ** 2) * (.30 + .12 * fbm(n, 2.4, 6, 200, rng))
    crack = lambda e, w, a: -a * np.exp(-(e / w) ** 1.2)
    h = L + A + B + C * (.7 + .5 * (np.abs(fbm(n, 2.5, 3, 30, rng)))) + D
    h += notch + crack(eA, .035, .30) + crack(eB, .05, .10) + crack(eC, .08, .018)
    h += fbm(n, 2.3, 30, 1700, rng) * .012
    h = ndi.gaussian_filter(h, .8, mode="wrap")
    h -= h.mean()
    save16("wall_h", h, T); preview("wall", h, T / n, 2048, el=35, az=60)
    a = .50 + .10 * fbm(n, 2.2, 4, 900, rng) + .9 * (C + D) + .10 * amp[k] - .30 * np.exp(-(eB / .05) ** 1.2) - .25 * np.exp(-(eA / .05)) - .18 * np.exp(-(dist / .2) ** 2)
    save8("wall_a", ndi.zoom(a, .5, order=1))

json.dump(META, open(os.path.join(OUT, "maps.json"), "w"), indent=1)
