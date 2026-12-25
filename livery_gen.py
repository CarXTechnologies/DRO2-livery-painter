"""
DRO2 livery generator: turns a picture into livery layers (ellipses, rectangles, triangles, lines and masks)
and saves them as JSON for the game's generated-sticker import. The heavy steps run on all processor cores in a small
compiled engine (cpu_engine.py, engine/LiveryEngine.cs); this file prepares the picture and leads the run.

Pipeline:
  1. importance map: transparent areas ~0, edges/detail up, user face boxes x5
  2. greedy init (search of the best next shape, weighted)  -> N * overshoot layers
  3. joint optimisation of ALL layers at once (differentiable soft rasteriser, Adam)
  4. prune back to N with exact removal costs + colour refit
  5. joint optimisation again, quantisation to integers, save JSON

usage:
  python livery_gen.py source.png -n 900 --face 600,40,870,370 -o out.json
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))   # the embedded Python doesn't look next to the script
import cpu_engine
import flat_palette as fpal

ME = sys.modules[__name__]       # the engine's bridge reads the sticker bank and the constants from here
A_MIN, A_MAX = 0.12, 0.995
FLAT = {"pal": None, "onehot": None}   # flat-colour mode: palette [K,3] -> every layer opaque, colour strictly from it;
                                      # onehot [K,H,W] = where each palette colour is in the (snapped) picture
LUM = np.array([0.299, 0.587, 0.114], np.float32)
EXIT_NO_ENGINE = 3       # the engine is missing or something (an antivirus) doesn't let it start


# ------------------------------------------------------------------ maps

def area(x, size):
    """Resize the last two axes to size=(h, w): every output pixel is the mean of the input pixels it covers."""
    x = np.asarray(x, np.float32)
    for ax, n in ((-2, size[0]), (-1, size[1])):
        m = x.shape[ax]
        if m == n:
            continue
        a, b = np.arange(n) * m // n, -(-(np.arange(1, n + 1) * m) // n)
        c = np.cumsum(x, axis=ax, dtype=np.float64)
        c = np.concatenate([np.zeros_like(np.take(c, [0], ax)), c], ax)
        cnt = (b - a).reshape((-1, 1) if ax == -2 else (-1,))
        x = ((np.take(c, b, ax) - np.take(c, a, ax)) / cnt).astype(np.float32)
    return x


def bilinear(x, size):
    """Smooth resize of an [h, w] map (pixel centres aligned)."""
    x = np.asarray(x, np.float32)
    for ax, n in ((0, size[0]), (1, size[1])):
        m = x.shape[ax]
        p = np.clip((np.arange(n) + 0.5) * m / n - 0.5, 0, m - 1)
        i = np.floor(p).astype(int)
        w = (p - i).astype(np.float32).reshape((-1, 1) if ax == 0 else (1, -1))
        x = np.take(x, i, ax) * (1 - w) + np.take(x, np.minimum(i + 1, m - 1), ax) * w
    return x


def max_pool(x, k):
    """Largest value in the k x k window around every pixel."""
    for ax in (0, 1):
        src, x = x, x.copy()
        for s in range(1, k // 2 + 1):
            lo, hi = (slice(None),) * ax + (slice(None, -s),), (slice(None),) * ax + (slice(s, None),)
            np.maximum(x[lo], src[hi], out=x[lo])
            np.maximum(x[hi], src[lo], out=x[hi])
    return x


def mean_pool(x, k):
    """Mean of the k x k window, pixels outside the map count as 0."""
    r = k // 2
    for ax in (0, 1):
        c = np.cumsum(np.pad(x, [(r + 1, r) if a == ax else (0, 0) for a in (0, 1)]), axis=ax, dtype=np.float64)
        n = x.shape[ax]
        x = ((np.take(c, np.arange(k, n + k), ax) - np.take(c, np.arange(n), ax)) / k).astype(np.float32)
    return x


def slopes(x):
    """Horizontal and vertical derivative of an [h, w] map (Sobel)."""
    p = np.pad(x, 1, mode="edge")
    d, s = p[:, 2:] - p[:, :-2], p[2:] - p[:-2]
    return (d[:-2] + 2 * d[1:-1] + d[2:]) / 4, (s[:, :-2] + 2 * s[:, 1:-1] + s[:, 2:]) / 4


def dilate(mask, r, outside):
    """Pixels with any True within r px; `outside` = what lies beyond the border."""
    h, w = mask.shape
    c = np.cumsum(np.pad(mask, r, constant_values=outside), axis=1, dtype=np.int32)
    c = np.pad(c, ((0, 0), (1, 0)))
    out = np.zeros((h, w), bool)
    for dy in range(-r, r + 1):
        e = int(math.isqrt(r * r - dy * dy))
        rows = c[r + dy:r + dy + h]
        out |= rows[:, r + e + 1:r + e + 1 + w] > rows[:, r - e:r - e + w]
    return out


# ------------------------------------------------------------------ images

def load_target(path, canvas, bg, straight=False):
    # only these decoders for the source picture, whatever its extension says
    im = Image.open(path, formats=("PNG", "JPEG", "WEBP")).convert("RGBA").resize((canvas, canvas), Image.LANCZOS)
    a = np.asarray(im, np.float32) / 255
    alpha = a[..., 3:4]
    rgb = a[..., :3] * alpha + np.asarray(bg, np.float32) * (1 - alpha)
    if straight:
        return rgb, alpha[..., 0], a[..., :3]
    return rgb, alpha[..., 0]


def score_transparent(shapes_json, straight, alpha, faces, canvas_px, size=700, lows=None):
    """PSNR over black and white backdrops (averaged) + spill = mean coverage where the source is transparent."""
    Pm, Tr = cpu_engine.render_json(ME, shapes_json, (0, 0, canvas_px, canvas_px), (size, size), 0.35)
    Pm = Pm.transpose(1, 2, 0)
    rs = lambda x: np.asarray(Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS), np.float32) / 255
    st, al = rs(straight), rs(alpha)
    keep = ~_box_mask(al.shape, lows, size / canvas_px) if lows else np.ones(al.shape, bool)
    out = {}
    for name, m in [("all", np.ones(al.shape, bool)), ("object", (al > 0.5) & keep)] + (
            [("face", _box_mask(al.shape, faces, size / canvas_px))] if faces else []):
        e = 0
        for b in (0.0, 1.0):
            img = Pm + Tr[..., None] * b
            tgt = st * al[..., None] + (1 - al[..., None]) * b
            e += ((img - tgt) ** 2).mean(-1)[m].mean() / 2
        out[name] = 10 * math.log10(1 / max(e, 1e-12))
    out["spill"] = float((1 - Tr)[al < 0.05].mean()) if (al < 0.05).any() else 0.0
    out["contours"] = sum(contour_f(Pm + Tr[..., None] * b, st * al[..., None] + (1 - al[..., None]) * b, keep=keep)
                          for b in (0.0, 1.0)) / 2
    return out


def _edge_map(img):
    """Thin edges (local maxima of the luminance gradient) of an [h,w,3] float image -> bool map."""
    gx, gy = slopes(img @ LUM)
    g = np.sqrt(gx ** 2 + gy ** 2)
    return (g > 0.06) & (g >= max_pool(g, 3) - 1e-6)


def contour_f(img, tgt, tol=2, keep=None):
    """Boundary F-score: share of source edges reproduced (recall) and of result edges that are real (precision)."""
    er, es = _edge_map(img), _edge_map(tgt)
    if keep is not None:
        er, es = er & keep, es & keep
    rec = float((es & max_pool(er, 2 * tol + 1)).sum() / max(es.sum(), 1))
    prec = float((er & max_pool(es, 2 * tol + 1)).sum() / max(er.sum(), 1))
    return 2 * prec * rec / max(prec + rec, 1e-9)


class Zone(tuple):
    """(x0, y0, x1, y1) in canvas px plus a .shape: 'rect' or 'ellipse'. Iterates like a plain box."""

    def __new__(cls, box, shape="rect", strength=1.0):
        z = tuple.__new__(cls, tuple(float(v) for v in box))
        z.shape = shape
        z.strength = float(strength)
        return z


def parse_zone(text, default_strength=1.0):
    """[ellipse:]x0,y0,x1,y1[@strength 0.1..1]"""
    text, _, st = text.partition("@")
    strength = min(1.0, max(0.1, float(st))) if st.strip() else default_strength
    shape, _, rest = text.rpartition(":")
    shape = {"e": "ellipse", "ellipse": "ellipse", "r": "rect", "rect": "rect", "": "rect"}[shape.strip().lower()]
    return Zone([float(v) for v in rest.split(",")], shape, strength)


def zone_mask(hw, zones, k, feather=0.0, weighted=False):
    """Union mask of zones on an (h,w) grid with k grid px per canvas px.
    feather > 0: soft edge, 0 at the outline rising to 1 at `feather` x min(zone w,h) inside."""
    h, w = hw
    m = np.zeros(hw, np.float32)
    ys = (np.arange(h, dtype=np.float32) + 0.5)[:, None]
    xs = (np.arange(w, dtype=np.float32) + 0.5)[None, :]
    for z in zones:
        x0, y0, x1, y1 = (v * k for v in z)
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        if getattr(z, "shape", "rect") == "ellipse":
            cx, cy, a, b = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
            r = np.sqrt(((xs - cx) / a) ** 2 + ((ys - cy) / b) ** 2)
            d = (1 - r) * min(a, b)                      # ~distance inside the outline
        else:
            d = np.minimum(np.minimum(xs - x0, x1 - xs), np.minimum(ys - y0, y1 - ys))
        f = feather * min(x1 - x0, y1 - y0)
        zm = (d > 0).astype(np.float32) if f <= 0 else np.clip(d / f, 0, 1)
        if weighted:
            zm = zm * getattr(z, "strength", 1.0)
        m = np.maximum(m, zm)
    return m


# a figure cut by the edge of the picture: without this the layers stick out past that edge, unseen in the preview.
# greedy = width of the watched strip (share of the canvas), size = raster of the polishing view (canvas / 4 on every side)
FRAME = {"on": False, "greedy": 0.08, "size": 384, "weight": 1.0}
MASK_BOX = []         # x0, y0, x1, y1 in canvas px: masks don't reach further (set for every picture)
ZONE_MAX_CROPS = 6   # joint optimisation renders every close-up on every step: dozens of zones would cost hours


def zone_crops(faces, max_crops=ZONE_MAX_CROPS):
    """Close-up boxes for the joint optimisation. Up to max_crops zones: one close-up each, as always. More: the pair
    of similar-size zones whose common box adds the least extra area is merged, again and again (a small zone inside
    a big one is never merged: e.g. the eyes would be seen from further away); if still too many, the biggest weakest
    ones drop out. Every zone keeps its own strength on the importance map anyway."""
    area = lambda b: max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    bs = [(list(z), getattr(z, "strength", 1.0)) for z in faces]
    while len(bs) > max_crops:
        best = None
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                (a, _), (b, _) = bs[i], bs[j]
                aa, ab = area(a), area(b)
                if min(aa, ab) / max(aa, ab) < 0.4:
                    continue
                inter = (max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))
                u = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                bloat = area(u) / (aa + ab - inter)          # 1 = the two zones fill their common box
                if bloat <= 1.5 and (best is None or bloat < best[0]):
                    best = (bloat, i, j, u)
        if best is None:
            break
        _, i, j, u = best
        bs[i] = (u, max(bs[i][1], bs[j][1]))
        del bs[j]
    if len(bs) > max_crops:
        bs = sorted(bs, key=lambda e: (-e[1], area(e[0])))[:max_crops]
    return [tuple(b) for b, _ in bs]


def _box_mask(shape, faces, k):
    return zone_mask(shape, faces, k) > 0.5


LOW_FEATHER = 0.25    # soft edge of low-detail zones (share of the zone's smaller side)
FACE_FEATHER = 0.08
LIVE = {"path": None, "over": []}     # unfinished work for the window (the engine draws it); finished layers above it


def background_mode(log):
    """Let other programs go first: lower processor priority (the engine starts with a lower one too)."""
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        if not k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000):       # BELOW_NORMAL_PRIORITY_CLASS
            log("background mode: priority not set")
    except Exception as e:
        log(f"background mode: priority not set ({e})")


def effective_masks(hw, faces, lows, k, feather=True, weighted=False):
    """Soft quality / low-detail masks; where a quality and a low-detail zone overlap they cancel out.
    weighted=True scales every zone by its own strength (used for the importance map and the blur)."""
    zero = np.zeros(hw, np.float32)
    ff, lf = (FACE_FEATHER, LOW_FEATHER) if feather else (0.0, 0.0)
    mf = zone_mask(hw, faces, k, ff) if faces else zero
    ml = zone_mask(hw, lows, k, lf) if lows else zero
    keep = 1 - np.minimum(mf, ml)          # overlap of the raw zones
    if weighted:
        mf = zone_mask(hw, faces, k, ff, True) if faces else zero
        ml = zone_mask(hw, lows, k, lf, True) if lows else zero
    return mf * keep, ml * keep


def strong_lows(lows):
    """Low-detail zones strong enough (>= 70 %) for the 'ellipses only' rule."""
    return [z for z in lows if getattr(z, "strength", 1.0) >= 0.7]


def outline_map(straight, alpha, canvas):
    """Dark thin lines (ink outlines / cel-shading lines) and their direction.
    Returns (sampling weights [canvas*canvas], line direction angle [canvas, canvas]) or None."""
    L = straight @ LUM
    L = L * alpha + (1 - alpha)                           # outside the character counts as light
    clo = -max_pool(-max_pool(L, 9), 9)                   # morphological closing removes thin dark lines
    bh = clo - L                                          # black-hat: how much darker than the surroundings
    w = np.clip((bh - 0.10) / 0.2, 0, 1) * (L < 0.45)
    if float(w.sum()) < 50:
        return None
    gx, gy = slopes(mean_pool(bh, 5))
    jxx, jyy, jxy = mean_pool(gx * gx, 9), mean_pool(gy * gy, 9), mean_pool(gx * gy, 9)
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + math.pi / 2   # along the line
    return w.ravel(), theta


def importance_map(rgb, alpha, faces, canvas, edge_w, face_w, bg_w, lows=(), low_w=0.15):
    lum = rgb @ LUM
    gy, gx = np.gradient(lum)
    edge = np.sqrt(gx ** 2 + gy ** 2)
    edge = edge / (np.percentile(edge, 99) + 1e-6)
    edge = max_pool(np.clip(edge, 0, 1), 5)                # widen thin lines a bit
    mf, low = effective_masks(alpha.shape, faces, lows, 1.0, weighted=True)
    if lows:
        edge = edge * (1 - low)
    w = 1.0 + edge_w * edge
    w = w * (bg_w + (1 - bg_w) * np.clip(alpha * 4, 0, 1))  # transparent -> low weight
    if faces:
        w = w * (1 + (face_w - 1) * mf)
    if lows:
        w = w * (1 - (1 - low_w) * low)
    return (w / w.mean()).astype(np.float32)


def simplify_zones(straight, alpha, lows, canvas, faces=()):
    """Blur the colours (not the silhouette) inside low-priority zones so their details drop out of the task."""
    if not lows:
        return straight
    from PIL import ImageFilter
    r = max(4, int(canvas * 0.02))
    prem = (straight * alpha[..., None] * 255).astype(np.uint8)
    a8 = (alpha * 255).astype(np.uint8)
    bp = np.asarray(Image.fromarray(prem).filter(ImageFilter.GaussianBlur(r)), np.float32) / 255
    ba = np.asarray(Image.fromarray(a8).filter(ImageFilter.GaussianBlur(r)), np.float32)[..., None] / 255
    blurred = np.clip(bp / np.maximum(ba, 1e-3), 0, 1)       # un-premultiply: no dark fringe from transparency
    m = effective_masks(alpha.shape, faces, lows, 1.0, weighted=True)[1][..., None]
    return straight * (1 - m) + blurred * m           # fades in from the zone outline


# ------------------------------------------------------------ sticker bank

BANK = {"ids": [None], "paths": ["(analytic ellipse)"], "type": [0], "ext": [[-1.0, 1.0, -1.0, 1.0]], "arc": [[0.0] * 5]}
ANALYTIC = {"Primitives/kvadrat_1": 2, "Primitives/treugolnik_1": 3, "Primitives/Lineart_1": 4,
            "Primitives/Lineart_2": 5, "Primitives/Lineart_5": 5, "Primitives/Lineart_7": 5}
LINE_PATHS = ["Primitives/Lineart_1", "Primitives/Lineart_2", "Primitives/Lineart_5", "Primitives/Lineart_7"]
ARC_FIT = {"Primitives/Lineart_2": (385, 2100, 1864),      # circle centre x, y and radius in texture px
           "Primitives/Lineart_5": (255, 658, 439),
           "Primitives/Lineart_7": (255, 1208, 968)}
ARC_T = 8.25 / 256                                      # half thickness of the arc strokes (texture units)


def _arc_params(path):
    """(uc, vc, R, phi_left, phi_right) in texture units; the stroke is the upper part of the circle,
    its round-capped ends sit 8 px inside the left / right texture border."""
    cx, cy, R = ARC_FIT[path]
    to_uv = lambda t: (t + 0.5) / 256 - 1
    ends = []
    for x in (8.5, 503.5):
        y = cy - math.sqrt(max(R * R - (x - cx) ** 2, 0.0))
        ends.append(math.atan2(to_uv(y) - to_uv(cy), to_uv(x) - to_uv(cx)))
    return [to_uv(cx), to_uv(cy), R / 256, ends[0], ends[1]]
# Lineart_1.png: horizontal stroke through the centre, 16 px thick of 512, round caps touching both sides
LINE_T = 8 / 256           # half thickness in texture units (v)
LINE_L = 1 - LINE_T        # half length of the straight part (u)
LINE_MAX_VALUE = 0.4       # lines are ink: their brightest channel may not exceed this (any dark hue is fine)
# a line must stay a line: stroke thickness (2*ry*LINE_T) <= LINE_MAX_RATIO x its length (2*rx) and <= LINE_MAX_THICK px.
# Without it a Lineart stroke was blown up into a thick bar across its own length (a "rectangle" made of a line) and its
# invisible texture square grew to thousands of px - past the game's 4 m sticker limit.
LINE_MAX_RATIO = 0.33
LINE_MAX_THICK = 24.0


TRI_APEX_V, TRI_BASE_V = 24 / 512 * 2 - 1, 469 / 512 * 2 - 1  # treugolnik_1.png: apex at row 24 (centre), base at row 468
MASK_SHAPES = ["Primitives/kvadrat_1", "Primitives/treugolnik_1"]


def load_bank(asset_root, catalog_path, names):
    """Tintable stickers: game vinyl ids, their formulas and the visible part of each texture. Kind 0 = ellipse (krug_1)."""
    cat = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    for tp in names:
        if tp not in cat:
            continue
        a = np.asarray(Image.open(Path(asset_root) / (tp + ".png")).convert("RGBA").getchannel("A")) > 5
        ys, xs = np.where(a)
        n = a.shape[0]
        uv = lambda i0, i1: (i0 / n * 2 - 1 - 2 / n, (i1 + 1) / n * 2 - 1 + 2 / n)   # +1 px safety
        BANK["ext"].append(np.clip([*uv(xs.min(), xs.max()), *uv(ys.min(), ys.max())], -1, 1).tolist())
        BANK["type"].append(ANALYTIC[tp])
        BANK["arc"].append(_arc_params(tp) if tp in ARC_FIT else [0.0] * 5)
        BANK["ids"].append(cat[tp]["id"]); BANK["paths"].append(tp)


def kind_of(vinyl):
    return 0 if not vinyl or vinyl == "PrimitivesA_krug_1" else BANK["ids"].index(vinyl)


def kind_of_path(pth):
    return BANK["paths"].index(pth) if pth in BANK["paths"] else None


# ------------------------------------------------------------------ layers

def _logit(v):
    v = np.clip(v, 0.002, 0.998)
    return np.log(v / (1 - v)).astype(np.float32)


def _sigmoid(v):
    return 1 / (1 + np.exp(-v))


class Shapes:
    """A stack of layers as the polishing sees it: cx, cy in canvas px; radii in px (log); rotation in rad; colour/alpha via logits."""

    def __init__(self, cx, cy, rx, ry, th, col, a, kind=None):
        f = lambda v: np.array(v, np.float32)
        self.kind = np.zeros(len(cx), np.int32) if kind is None else np.array(kind, np.int32)
        self.cx, self.cy, self.th = f(cx), f(cy), f(th)
        self.lrx, self.lry = f(np.log(np.maximum(rx, 0.6))), f(np.log(np.maximum(ry, 0.6)))
        self.col = _logit(np.asarray(col, np.float64)).reshape(-1, 3)
        self.al = _logit((np.asarray(a, np.float64) - A_MIN) / (A_MAX - A_MIN))

    def __len__(self):
        return len(self.cx)

    def values(self):
        return (self.cx, self.cy, np.exp(self.lrx), np.exp(self.lry), self.th,
                _sigmoid(self.col), A_MIN + (A_MAX - A_MIN) * _sigmoid(self.al), self.kind)


# ------------------------------------------------------------------ masks

def place_masks(alpha, wmap, canvas_px, n_masks, res=256, damage=4.0, seed=0, log=print, hole=None, min_gain=0.0, painted_tr=None):
    """Greedy subtract masks: cover painted pixels where the source is transparent, avoid the figure.
    hole (canvas-res map): place masks before any paint, over the holes / notches of the figure;
    painted_tr [res, res]: transmittance of the layers painted so far, the masks go on top of them."""
    al, W = area(alpha, (res, res)), area(wmap, (res, res))
    if hole is not None:
        good = area(hole, (res, res)) * (1 - al) ** 2     # hole area to erase (plain area: edges must not attract masks)
        bad = al * W * damage                             # figure we must not cut
    else:
        cov = 1 - painted_tr
        good, bad = cov * (1 - al) ** 2 * W, cov * al * W * damage
    out, cut = cpu_engine.place_masks(ME, good, bad, canvas_px, n_masks, seed, min_gain, 0.005 if hole is not None else 0.01)
    n = len(out["cx"])
    log(f"  masks placed: {n}  (spill cut {100 * cut:.0f}%)")
    return Shapes(**out, col=np.ones((n, 3)), a=np.full(n, A_MAX)) if n else None


def hole_map(alpha, canvas_px, radius=0.035):
    """Transparent pixels inside the figure's 'closed' silhouette: holes, gaps between strands, deep notches."""
    g = 700                                               # morphology on a smaller grid is fast enough
    r = max(2, int(radius * canvas_px * (g / canvas_px)))
    dil = dilate(area(alpha > 0.5, (g, g)) > 0.5, r, False)
    ero = ~dilate(~dil, r, True)
    return ((bilinear(ero, alpha.shape) > 0.5) & (alpha < 0.5)).astype(np.float32)


def masked_weights(wmap, masks, canvas_px, size=700, alpha=None):
    """Importance with weight removed where the masks erase (paint there is free: it gets cut anyway).
    alpha given: only transparent pixels become free (the figure under a mask keeps its weight, so the layers
    painted over the mask to repair the figure are not pruned as useless)."""
    if masks is None:
        return wmap
    m = np.clip(bilinear(1 - cpu_engine.render(ME, [(masks, False)], (0, 0, canvas_px, canvas_px), (size, size), 0.35, solid=True)[1],
                         wmap.shape), 0, 1)
    if alpha is not None:
        m = m * (1 - alpha)
    return (wmap * (1 - m)).astype(np.float32)


# --------------------------------------------------------- joint optimise

def crop_views(faces, canvas_px, target_px, face_res):
    """Close-ups of the quality zones: (box in canvas px, raster size, the same box in target pixels)."""
    out = []
    for box in zone_crops(faces):
        x0, y0, x1, y1 = (min(max(v, 0.0), float(canvas_px)) for v in box)   # zones may stick out of the picture
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        s = canvas_px / target_px
        out.append(((x0, y0, x1, y1), (face_res, max(8, int(round(face_res * (x1 - x0) / (y1 - y0))))),
                    tuple(int(v / s) for v in (x0, y0, x1, y1))))
    return out


def joint_opt(shapes, target, wmap, canvas_px, faces, iters, res, lr=1.0, log=print, tag="", masks=None, mask_at=None):
    return cpu_engine.joint_opt(ME, shapes, target, wmap, canvas_px, faces, iters, res, 384, lr=lr, log=log, tag=tag, masks=masks, mask_at=mask_at)


# -------------------------------------------------------- JSON conversion

def ellipses_in_low_zones(js, lows, canvas_px, faces=()):
    """Non-ellipse layers whose whole footprint lies inside a low-detail zone are turned into ellipses."""
    lows = strong_lows(lows)
    if not lows:
        return js, 0
    hard = effective_masks((canvas_px, canvas_px), faces, lows, 1.0, False)[1] > 0.5
    n = 0
    for sh in js:
        if not sh.get("vinyl") or str(sh["vinyl"]).startswith("PrimitivesA_Lineart_"):
            continue
        cx, cy, rx, ry, rot = sh["data"][:5]
        th = math.radians(rot); c, s_ = abs(math.cos(th)), abs(math.sin(th))
        ex, ey = rx * c + ry * s_, rx * s_ + ry * c
        pts = [(cx + dx, cy + dy) for dx in (-ex, 0, ex) for dy in (-ey, 0, ey)]
        if all(0 <= x < canvas_px and 0 <= y < canvas_px and hard[int(y), int(x)] for x, y in pts):
            del sh["vinyl"]; n += 1
    return js, n


def to_json_shapes(shapes: Shapes):
    cx, cy, rx, ry, th, col, a, kind = shapes.values()
    if FLAT["pal"] is not None:
        pal = FLAT["pal"]
        col = pal[((col[:, None, :] - pal[None]) ** 2).sum(-1).argmin(1)]
        a = np.ones_like(a)
    out = []
    for i in range(len(cx)):
        sh = {"type": 16,
                    "data": [round(float(cx[i]), 1), round(float(cy[i]), 1), max(0.5, round(float(rx[i]), 1)), max(0.5, round(float(ry[i]), 1)),
                             round(math.degrees(th[i]) % 360, 1)],
                    "color": [int(round(v * 255)) for v in col[i]] + [int(round(a[i] * 255))],
                    "score": 0}
        if kind[i] > 0:
            sh["vinyl"] = BANK["ids"][kind[i]]   # importer: catalog vinyl, quad = 2*data[2] x 2*data[3]
        out.append(sh)
    return out


def from_json_shapes(shs):
    d = np.array([s["data"] for s in shs], np.float64)
    c = np.array([s.get("color", [255, 255, 255, 255]) for s in shs], np.float64) / 255   # masks have no colour
    k = np.array([kind_of(s.get("vinyl")) for s in shs], np.int64)
    return dict(cx=d[:, 0], cy=d[:, 1], rx=d[:, 2], ry=d[:, 3], th=np.radians(d[:, 4]), col=c[:, :3], a=c[:, 3], kind=k)


def darken_json_lines(js):
    for sh in js:
        if str(sh.get("vinyl", "")).startswith("PrimitivesA_Lineart_"):
            m = max(sh["color"][:3]) / 255
            if m > LINE_MAX_VALUE:
                sh["color"] = [int(round(c * LINE_MAX_VALUE / m)) for c in sh["color"][:3]] + [sh["color"][3]]
    return js


def prune(shapes_json, target_np, wmap_np, bg, canvas_px, n_keep, work=560, log=print):
    """Exact-cost pruning + colour refit."""
    ref = np.asarray(Image.fromarray((target_np * 255).astype(np.uint8)).resize((work, work), Image.LANCZOS), np.float32) / 255
    wm = np.asarray(Image.fromarray(wmap_np).resize((work, work), Image.BILINEAR), np.float32)
    placed = shapes_json
    if FRAME["on"]:         # paint past the edge of the picture counts too
        m = int(round(work * FRAME["greedy"]))
        M = m * canvas_px / work
        framed = np.empty((work + 2 * m, work + 2 * m, 3), np.float32)
        framed[:] = bg
        framed[m:-m, m:-m] = ref
        ref = framed
        wm = np.pad(wm, m, constant_values=FRAME["weight"] * float(np.median(wm)))
        placed = [{**sh, "data": [sh["data"][0] + M, sh["data"][1] + M, *sh["data"][2:]]} for sh in shapes_json]
        canvas_px = canvas_px + 2 * M
    out = [{**shapes_json[i], "color": [int(round(float(v) * 255)) for v in c] + [int(shapes_json[i]["color"][3])]}
           for i, c in cpu_engine.prune(ME, placed, ref, wm, bg, canvas_px, n_keep, FLAT["pal"] is None)]
    log(f"  pruned {len(shapes_json)} -> {len(out)}")
    return darken_json_lines(out)


def masks_to_json(masks):
    """Game format: {"type":16, "data":[...], "mask":true} (+ "vinyl" for square/triangle), no colour."""
    out = []
    for m in to_json_shapes(masks):
        m.pop("color", None); m.pop("score", None)
        m["mask"] = True
        out.append(m)
    return out


def split_masks(shapes_json):
    return [s for s in shapes_json if not s.get("mask")], [s for s in shapes_json if s.get("mask")]


def render_np(shapes_json, bg, canvas_px, size):
    """The layers over the backdrop colour, [size, size, 3]."""
    P, Tr = cpu_engine.render_json(ME, shapes_json, (0, 0, canvas_px, canvas_px), (size, size), 0.35)
    return P.transpose(1, 2, 0) + Tr[..., None] * np.asarray(bg, np.float32)


# ------------------------------------------------------------------ main

def main(argv=None):
    if "--probe" in (sys.argv[1:] if argv is None else argv):   # quick check for the window
        print("probe engine " + ("yes" if cpu_engine.available() else "no"), flush=True)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("-n", "--layers", type=int, default=900)
    ap.add_argument("-o", "--output")
    ap.add_argument("--canvas", type=int, default=1400)
    ap.add_argument("--bg", default="64,40,40", help="background RGB the livery will sit on")
    ap.add_argument("--face", action="append", default=[],
                    help="quality zone x0,y0,x1,y1 in canvas px, or ellipse:x0,y0,x1,y1 (repeatable)")
    ap.add_argument("--face-weight", type=float, default=5.0)
    ap.add_argument("--low", action="append", default=[], help="low-detail zone x0,y0,x1,y1 or ellipse:x0,y0,x1,y1 (repeatable): no detail spent there")
    ap.add_argument("--low-weight", type=float, default=0.15)
    ap.add_argument("--low-strength", type=float, default=1.0, help="0.1..1: default strength of low-detail zones given without @strength")
    ap.add_argument("--edge-weight", type=float, default=2.0)
    ap.add_argument("--bg-weight", type=float, default=None, help="weight of transparent areas (default 1 transparent / 0.15 opaque)")
    ap.add_argument("--analyze", default="750,600,450,300",
                    help="after generating, prune to these layer counts and report quality ('' to skip)")
    ap.add_argument("--analyze-tol", type=float, default=1.0, help="dB loss accepted for the recommendation")
    ap.add_argument("--masks", type=int, default=0,
                    help="max mask layers (game limit, set by the developers; now 128). Masks are part of -n: "
                         "the picture gets -n minus K shapes + up to K masks that erase paint spilled into transparent holes")
    ap.add_argument("--mask-damage", type=float, default=3.0, help="how much a mask may cut the figure (detail layers repair it)")
    ap.add_argument("--hole-radius", type=float, default=0.05, help="notches narrower than this share of the canvas count as holes for masks")
    ap.add_argument("--hole-weight", type=float, default=8.0,
                    help="painting over transparent holes / notches inside the silhouette costs this many times more")
    ap.add_argument("--mask-base", type=float, default=0.3, help="share of the layers painted under the masks")
    ap.add_argument("--preview-bg", default="190,30,30", help="backdrop for the preview png (car paint)")
    ap.add_argument("--overshoot", type=float, default=1.8, help="greedy places N*overshoot, then prunes to N")
    ap.add_argument("--iters", type=int, default=2500)
    ap.add_argument("--res", type=int, default=512, help="joint optimisation raster")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spill-penalty", type=float, default=1.0, help="greedy: extra cost of painting transparent pixels")
    ap.add_argument("--greedy-res", type=int, default=256)
    ap.add_argument("--line-max-value", type=float, default=0.4, help="brightest channel allowed for line colours (ink)")
    ap.add_argument("--no-lines-in-zones", action="store_true", help="do not start lines inside quality zones")
    ap.add_argument("--max-line-share", type=float, default=0.3, help="lines may take at most this share of the layers")
    ap.add_argument("--shapes", default="ellipse", help="ellipse | ellipse,rect | ellipse,rect,tri | ...,line (analytic shapes; line = Lineart_1 stroke)")
    ap.add_argument("--assets", default=str(Path(__file__).parent / "data" / "textures"),
                    help="sticker textures root (square, triangle and line-art textures)")
    ap.add_argument("--catalog", default=str(Path(__file__).parent / "data" / "vinyl_catalog.json"))
    ap.add_argument("--flat-colors", type=float, default=None, metavar="MERGE",
                    help="flat-colour mode: opaque layers in the picture's own palette; MERGE 0..100 = how strongly similar colours are merged")
    ap.add_argument("--open-edge", action="store_true", help="paint may go past the edge of the picture (figures cut by it)")
    ap.add_argument("--stack-dump", help="file for periodic stack dumps (diagnosing a stuck run)")
    ap.add_argument("--live", help="file for pictures of the unfinished work (rewritten about once a second)")
    ap.add_argument("--no-background", action="store_true", help="don't yield to other programs")
    args = ap.parse_args(argv)
    if args.stack_dump:   # every 3 minutes write where the program currently is (cheap; shows the spot if it hangs)
        import faulthandler
        dump = open(args.stack_dump, "w", encoding="utf-8")
        faulthandler.enable(file=dump)   # a hard crash also writes where it happened
        faulthandler.dump_traceback_later(180, repeat=True, file=dump)
    log = lambda m: print(m, flush=True)
    t0 = time.time()
    if not cpu_engine.available():
        log("NO ENGINE: LiveryEngine.exe is missing or can't be started (an antivirus may be blocking it)")
        return EXIT_NO_ENGINE
    if not args.no_background:
        background_mode(log)
    LIVE["path"] = args.live
    if args.live:       # the exchange files go next to it: the window cleans that folder up whatever happens
        cpu_engine.TMP[0] = str(Path(args.live).resolve().parent)
    global LINE_MAX_VALUE
    LINE_MAX_VALUE = args.line_max_value
    extra = [{"rect": "Primitives/kvadrat_1", "tri": "Primitives/treugolnik_1", "line": "LINES"}[k.strip()]
             for k in args.shapes.split(",") if k.strip() in ("rect", "tri", "line")]
    if "LINES" in extra:
        extra = [x for x in extra if x != "LINES"] + LINE_PATHS
    if extra:
        load_bank(args.assets, args.catalog, extra)
        log(f"shapes: ellipse + {', '.join(p_.split('/')[-1] for p_ in extra)}")
    log(f"processor engine: {cpu_engine.THREADS} threads")

    P = args.canvas
    bg = [float(v) / 255 for v in args.bg.split(",")]
    faces = [parse_zone(f) for f in args.face]
    lows = [parse_zone(f, min(1.0, max(0.1, args.low_strength))) for f in args.low]
    n_masks = max(0, min(args.masks, args.layers // 2))
    n_post = n_masks // 3 if n_masks >= 3 else 0   # clean-up masks on top: cut paint left in holes / outside the outline
    n_shapes = args.layers - n_masks      # masks come out of the same layer budget
    target, alpha, straight = load_target(args.source, P, bg, straight=True)
    straight_orig = straight
    if lows:
        straight = simplify_zones(straight, alpha, lows, P, faces)
        target = straight * alpha[..., None] + np.asarray(bg, np.float32) * (1 - alpha[..., None])
        log(f"low-priority zones: {len(lows)}")
    ys, xs = np.nonzero(alpha.max(1) > 0.1)[0], np.nonzero(alpha.max(0) > 0.1)[0]
    if len(xs):       # canvas px = target px here
        MASK_BOX[:] = [xs[0] - 0.02 * P, ys[0] - 0.02 * P, xs[-1] + 1 + 0.02 * P, ys[-1] + 1 + 0.02 * P]
    rim = np.concatenate([alpha[:2].max(0), alpha[-2:].max(0), alpha[:, :2].max(1), alpha[:, -2:].max(1)])
    FRAME["on"] = not args.open_edge and int((rim > 0.1).sum()) >= 6
    if FRAME["on"]:
        log("the figure touches the edge of the picture: the outside is kept clean")
    if args.flat_colors is not None:   # flat colours: palette + the target snapped to it (no in-between shades)
        global A_MAX
        A_MAX = 1.0
        palette = fpal.extract_palette(straight, alpha, fpal.merge_tol(args.flat_colors))
        straight = fpal.snap(straight, palette, alpha=alpha)
        target = straight * alpha[..., None] + np.asarray(bg, np.float32) * (1 - alpha[..., None])
        FLAT["pal"] = np.asarray(palette, np.float32)
        idx = ((straight[..., None, :] - palette[None, None]) ** 2).sum(-1).argmin(-1)
        FLAT["onehot"] = ((idx[None] == np.arange(len(palette))[:, None, None]) & (alpha[None] >= 0.5)).astype(np.float32)
        log(f"flat colours: {len(palette)} - " + " ".join("#%02x%02x%02x" % tuple(int(v * 255 + .5) for v in c) for c in palette))
    bgw = args.bg_weight if args.bg_weight is not None else 1.0
    wmap = importance_map(target, alpha, faces, P, args.edge_weight, args.face_weight, bgw, lows, args.low_weight)
    hole = hole_map(alpha, P, args.hole_radius)
    if args.hole_weight != 1.0:   # layers must keep holes / narrow gaps transparent (paint there can only be erased by
        # masks); only narrow ones: penalising wide notches (e.g. under a chin) makes the layers along them break up
        narrow = hole_map(alpha, P, min(args.hole_radius, 0.025))
        wmap = (wmap * (1 + (args.hole_weight - 1) * narrow)).astype(np.float32)
    prem = straight * alpha[..., None]
    target4 = np.concatenate([prem, alpha[..., None]], -1).transpose(2, 0, 1)      # premultiplied colour + alpha
    greedy_target = [(prem, [0.0, 0.0, 0.0]), (prem + (1 - alpha[..., None]), [1.0, 1.0, 1.0])]
    # pruning works on one backdrop: pick a colour far from the figure so spill is expensive there
    prune_bg = list(np.clip(1 - straight[alpha > 0.5].mean(0), 0, 1)) if (alpha > 0.5).any() else [1.0, 0.0, 1.0]
    prune_target = straight * alpha[..., None] + np.asarray(prune_bg, np.float32) * (1 - alpha[..., None])
    log(f"canvas {P}, faces {faces}")
    if len(zone_crops(faces)) < len(faces):
        log(f"quality zones: {len(faces)} -> {len(zone_crops(faces))} close-ups (overlapping ones merged - faster)")

    masks, n_base = None, None
    if n_masks:   # masks first: shapes may then paint straight across holes, the masks cut them out
        log(f"holes / notches: {100 * hole.mean():.1f}% of the canvas")
        masks = place_masks(alpha, wmap, P, n_masks - n_post, hole=hole, damage=args.mask_damage, min_gain=4.0, log=log)
        n_shapes = args.layers - (len(masks) if masks is not None else 0) - n_post
    wmap_g = masked_weights(wmap, masks, P)

    n0 = int(n_shapes * args.overshoot)
    log(f"greedy init: {n0} layers")
    # paint can't be erased later: make covering transparent pixels more expensive
    wg = (wmap_g * (1 + (args.spill_penalty - 1) * (alpha < 0.5))).astype(np.float32)
    nfam = 1 + sum(1 for pth in BANK["paths"][1:] if pth not in LINE_PATHS) + (1 if any(pth in LINE_PATHS for pth in BANK["paths"]) else 0)
    share = 1.0 / nfam
    outline, gres = None, args.greedy_res
    if "Primitives/Lineart_1" in BANK["paths"]:
        outline = outline_map(straight, alpha, P)
        gres = max(gres, 384)            # thin ink lines vanish on a 256 px raster
        log(f"outline lines: {'found' if outline is not None else 'none found'}; greedy raster {gres}")
    gk = dict(res=gres, seed=args.seed, log=log, ellipse_share=share,
              lows=lows, outline=outline, no_line_zones=faces if args.no_lines_in_zones else (), faces=faces)
    nb = int(n0 * args.mask_base) if masks is not None else 0
    max_lines = int(args.max_line_share * args.layers)
    if masks is None:
        p = cpu_engine.greedy(ME, greedy_target, wg / wg.mean(), n0, P, max_lines=max_lines, **gk)
    else:
        # base layers paint the silhouette straight across the holes (free there), then the masks cut the holes,
        # then the detail layers go on top of the masks (they are not cut, so they also repair mask edges)
        log(f"  base layers under the masks: {nb}")
        pb = cpu_engine.greedy(ME, greedy_target, wg / wg.mean(), nb, P, max_lines=0, **gk)
        m = int(round(gres * FRAME["greedy"])) if FRAME["on"] else 0
        M = m * P / gres
        Pb, Tb = cpu_engine.render(ME, [(Shapes(**pb), False), (masks, True)], (-M, -M, P + M, P + M), (gres + 2 * m,) * 2, 0.5)
        start = [Pb + Tb * np.asarray(b_, np.float32)[:, None, None] for _, b_ in greedy_target]
        wd = (wmap * (1 + (args.spill_penalty - 1) * (alpha < 0.5))).astype(np.float32)
        pd = cpu_engine.greedy(ME, greedy_target, wd / wd.mean(), n0 - nb, P, max_lines=max_lines, start=start, **gk)
        p = {k: np.concatenate([pb[k], pd[k]]) for k in pb}
        n_base = nb
    shapes = Shapes(**p)
    joint_opt(shapes, target4, wmap, P, faces, args.iters, args.res, log=log, tag="#1", masks=masks, mask_at=n_base)
    js = to_json_shapes(shapes)
    if n_base is not None:
        for i, sh in enumerate(js):
            sh["_b"] = i < n_base
    js, nconv = ellipses_in_low_zones(js, lows, P, faces)
    if nconv:
        log(f"  {nconv} rectangles/triangles inside low-detail zones -> ellipses")
    post = []
    if n_post:   # clean-up masks on top of everything: erase paint that still covers holes / spills past the outline;
        # placed before the final prune, so the reserve they don't use goes back to the paint layers
        stack = js[:n_base] + masks_to_json(masks) + js[n_base:] if masks is not None else js
        Trp = cpu_engine.render_json(ME, stack, (0, 0, P, P), (256, 256), 0.4)[1]
        pm = place_masks(alpha, wmap, P, n_post, damage=args.mask_damage * 2, min_gain=4.0, log=log, painted_tr=Trp)
        post = masks_to_json(pm) if pm is not None else []
        n_shapes += n_post - len(post)
    if len(js) > n_shapes:
        js = prune(js, prune_target, masked_weights(wmap, masks, P, alpha=alpha), prune_bg, P, n_shapes, log=log)
        if n_base is not None:
            n_base = sum(1 for sh in js if sh.get("_b"))
        shapes = Shapes(**from_json_shapes(js))
        LIVE["over"] = post
        joint_opt(shapes, target4, wmap, P, faces, args.iters // 3, args.res, lr=0.5, log=log, tag="#2", masks=masks, mask_at=n_base)
        js = to_json_shapes(shapes)
    out = Path(args.output or Path(args.source).with_suffix(f".gen{args.layers}.json"))
    pbg = [float(v) / 255 for v in args.preview_bg.split(",")]
    for sh in js:
        sh.pop("_b", None)
    mjs = []
    if masks is not None:
        mjs = masks_to_json(masks)
        js = js[:n_base] + mjs + js[n_base:]      # base layers, masks, detail layers (game: a mask erases only what is below)
    if post:
        js = js + post
        mjs = mjs + post

    bgshape = {"type": 1, "data": [0, 0, P, P], "color": [int(round(v * 255)) for v in bg] + [0], "score": 0}
    out.write_text(json.dumps({"shapes": [bgshape] + js}, indent=2), encoding="utf-8")
    img = render_np(js, pbg, P, P)
    Image.fromarray((np.clip(img, 0, 1) * 255 + .5).astype(np.uint8)).save(out.with_suffix(".png"))
    sc = score_transparent(js, straight_orig, alpha, faces, P, lows=lows)
    log(f"saved {out}  layers={len(js)} (shapes {len(js) - len(mjs)} + masks {len(mjs)})  PSNR(black+white backdrop) all {sc['all']:.2f} / object {sc['object']:.2f}"
        + (f" / face {sc['face']:.2f}" if 'face' in sc else "") + f" / contours {sc['contours'] * 100:.1f}% / spill {sc['spill'] * 100:.1f}%  [{time.time() - t0:.0f}s]")
    if args.analyze:
        levels = [int(v) for v in args.analyze.split(",") if v.strip()]
        analyze(js, levels, args.analyze_tol, out,
                (straight_orig, alpha, faces, P, wmap, target4, prune_target, prune_bg, args.res, pbg, lows), log=log, n_top=len(post), iters=max(150, args.iters // 5))
        log(f"total {time.time() - t0:.0f}s")


def analyze(js, levels, tol, out, ctx, log=print, n_top=0, iters=500):
    """Quality vs layer count: prune the finished livery step by step (+ short re-optimisation).
    n_top: clean-up masks at the very end of js - they stay on top of every pruned variant."""
    straight, alpha, faces, P, wmap, target4, prune_target, prune_bg, res, pbg, lows = ctx
    base = score_transparent(js, straight, alpha, faces, P, lows=lows)
    rows = [(len(js), base, js)]
    top = js[len(js) - n_top:] if n_top else []
    js = js[:len(js) - n_top] if n_top else js
    at = next((i for i, s_ in enumerate(js) if s_.get("mask")), len(js))
    cur, mks = split_masks(js)     # masks stay; only shapes are pruned (a smaller level = fewer shapes, same masks)
    for i, sh_ in enumerate(cur):
        sh_["_b"] = i < at
    msh = Shapes(**from_json_shapes(mks)) if mks else None
    wpr = masked_weights(wmap, msh, P, alpha=alpha)
    for n in sorted([l for l in levels if l < rows[0][0]], reverse=True):
        cur = prune(cur, prune_target, wpr, prune_bg, P, max(1, n - len(mks) - len(top)), log=lambda m: None)
        nb = sum(1 for sh_ in cur if sh_.get("_b"))
        sh = Shapes(**from_json_shapes(cur))
        joint_opt(sh, target4, wmap, P, faces, iters, res, lr=0.5, log=lambda m: None, tag="#a",
                  masks=msh, mask_at=nb if msh is not None else None)
        cur = to_json_shapes(sh)
        for i, sh_ in enumerate(cur):
            sh_["_b"] = i < nb
        clean = [{k: v for k, v in sh_.items() if k != "_b"} for sh_ in cur]
        full = clean[:nb] + (masks_to_json(msh) if msh is not None else []) + clean[nb:] + top
        rows.append((n, score_transparent(full, straight, alpha, faces, P, lows=lows), full))
    key = "face" if faces else "object"
    log("")
    log(f"  {'layers':>6} | {'object dB':>9} | {'contours':>8} | {'face dB':>7} | {'spill':>5}")
    rec = rows[0][0]
    for n, sc, j in rows:
        ok = base[key] - sc[key] <= tol and base["object"] - sc["object"] <= tol
        if ok:
            rec = n
        log(f"  {n:>6} | {sc['object']:9.2f} | {sc['contours'] * 100:7.1f}% | {sc.get('face', float('nan')):7.2f} | {sc['spill'] * 100:4.1f}%" + ("   ok" if ok else ""))
        if n != rows[0][0]:
            bgshape = {"type": 1, "data": [0, 0, P, P], "color": [0, 0, 0, 0], "score": 0}
            fn = out.with_name(f"{out.stem}.{n}.json")
            fn.write_text(json.dumps({"shapes": [bgshape] + j}, indent=2), encoding="utf-8")
    log(f"  recommendation: {rec} layers (loses <= {tol:.1f} dB vs {rows[0][0]})"
        + ("  -> two such pictures fit in one livery" if rec * 2 <= rows[0][0] else ""))
    # preview grid
    from PIL import ImageDraw, ImageFont
    S = 420
    tiles = [render_np(j, pbg, P, S) for _, _, j in rows]
    g = Image.new("RGB", (S * len(tiles), S + 28), (20, 20, 20))
    d = ImageDraw.Draw(g)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    for i, ((n, sc, _), im) in enumerate(zip(rows, tiles)):
        g.paste(Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)), (i * S, 28))
        d.text((i * S + 6, 5), f"{n} layers  face {sc.get('face', sc['object']):.1f} dB" + ("  <- rec." if n == rec else ""),
               fill=(240, 240, 240), font=font)
    g.save(out.with_name(out.stem + ".analysis.png"))
    summary = {"recommended": rec, "rows": []}
    for (n, sc, _), im in zip(rows, tiles):
        f_json = out if n == rows[0][0] else out.with_name(f"{out.stem}.{n}.json")
        f_png = f_json.with_suffix(".png")
        if n != rows[0][0]:
            Image.fromarray((np.clip(render_np(_, pbg, P, P), 0, 1) * 255 + .5).astype(np.uint8)).save(f_png)
        summary["rows"].append({"layers": n, "json": str(f_json), "png": str(f_png),
                                **{k: round(float(v), 3) for k, v in sc.items()}})
    out.with_name(out.stem + ".analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"  analysis preview: {out.with_name(out.stem + '.analysis.png')}")
    return rec


if __name__ == "__main__":
    sys.exit(main())
