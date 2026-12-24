"""
DRO2 livery generator: turns a picture into livery layers (ellipses, rectangles, triangles, lines and masks)
and saves them as JSON for the game's generated-sticker import. Runs on an NVIDIA GPU (CUDA) or on the processor: there
the heavy steps are done by a small compiled engine (cpu_engine.py, engine/), PyTorch alone is the last resort.

Pipeline:
  1. importance map: transparent areas ~0, edges/detail up, user face boxes x10
  2. greedy init on GPU (batched random search of the best next shape, weighted)  -> N * overshoot layers
  3. joint optimisation of ALL layers at once (differentiable soft rasteriser, Adam)
  4. prune back to N with exact removal costs + colour refit (livery_optimizer)
  5. joint optimisation again, quantisation to integers, colour polish, save JSON

usage:
  python livery_gen.py source.png -n 900 --face 600,40,870,370 -o out.json
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))   # the embedded Python doesn't look next to the script
import cpu_engine
import flat_palette as fpal
import livery_optimizer as lo

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ENGINE = [False]   # True: the heavy steps run in the fast processor engine (cpu_engine.py)
A_MIN, A_MAX = 0.12, 0.995
FLAT = {"pal": None, "onehot": None}   # flat-colour mode: palette [K,3] (torch) -> every layer opaque, colour strictly from it;
                                      # onehot [K,H,W] = where each palette colour is in the (snapped) picture
FLAT_MIN_SHARE = 0.25   # a layer may only take a colour that fills at least this share of the area under it
GREEDY_CHUNK_PX = 256 * 256 * 512   # greedy scores candidates in portions of this many coverage pixels (VRAM cap)
RENDER_TILE_BUDGET = 1 << 24        # render_tiled: at most this many layer-pixels per step (tiles x layers x tile px)
# the CPU preset (also forced when there is no usable GPU): ~3x faster than Balanced on the CPU, a bit simpler result
CPU_LIGHT = {"iters": 600, "res": 384, "greedy_batch": 256, "greedy_rounds": 1, "overshoot": 1.2}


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
    Pm, Tr = render_json(shapes_json, (0, 0, canvas_px, canvas_px), (size, size), 0.35)
    Pm, Tr = Pm.permute(1, 2, 0).cpu().numpy(), Tr.cpu().numpy()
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
    with torch.no_grad():
        out["contours"] = sum(contour_f(Pm + Tr[..., None] * b, st * al[..., None] + (1 - al[..., None]) * b, keep=keep)
                              for b in (0.0, 1.0)) / 2
    return out


def _edge_map(img):
    """Thin edges (local maxima of the luminance gradient) of an [h,w,3] float image -> bool tensor."""
    t = torch.as_tensor(np.ascontiguousarray(img), device=DEV, dtype=torch.float32)
    l = (t @ torch.tensor([0.299, 0.587, 0.114], device=DEV))[None, None]
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=DEV, dtype=torch.float32)[None, None] / 4
    lp = F.pad(l, (1, 1, 1, 1), mode="replicate")
    g = torch.sqrt(F.conv2d(lp, kx) ** 2 + F.conv2d(lp, kx.transpose(2, 3)) ** 2)
    return ((g > 0.06) & (g >= F.max_pool2d(g, 3, 1, 1) - 1e-6))[0, 0]


def contour_f(img, tgt, tol=2, keep=None):
    """Boundary F-score: share of source edges reproduced (recall) and of result edges that are real (precision)."""
    er, es = _edge_map(img), _edge_map(tgt)
    if keep is not None:
        k = torch.as_tensor(keep, device=DEV)
        er, es = er & k, es & k
    dil = lambda e: F.max_pool2d(e.float()[None, None], 2 * tol + 1, 1, tol)[0, 0] > 0
    rec = float((es & dil(er)).sum() / es.sum().clamp(min=1))
    prec = float((er & dil(es)).sum() / er.sum().clamp(min=1))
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
LOW_STRENGTH = [1.0]  # 0.1..1: how strongly low-detail zones are simplified (set from --low-strength)


_VRAM = {"low": False, "last": 0.0, "log": print}


def vram_check(force=False):
    """Every ~15 s: if video memory was short (e.g. a game) and has been freed, give the cached blocks back to the
    driver so the next steps allocate real video memory again instead of slow system-memory fallback."""
    if DEV != "cuda":
        return
    now = time.time()
    if not force and now - _VRAM["last"] < 15:
        return
    _VRAM["last"] = now
    free, total = torch.cuda.mem_get_info()
    ours = torch.cuda.memory_reserved()
    others = total - free - ours                  # what the rest of the system (a game, the browser, Windows) holds
    if free < 1 * 2**30 and others < 3 * 2**30:   # it is our own footprint: the settings are too heavy for this card
        if not _VRAM.get("heavy"):
            _VRAM["heavy"] = True
            _VRAM["log"](f"HEAVY VRAM: these settings need almost all video memory ({total / 2**30:.0f} GB) "
                         "- if it gets slow, choose fewer layers or the Balanced preset")
    if free < 3 * 2**30 and others >= 3 * 2**30:
        if not _VRAM["low"]:
            _VRAM["low"] = True
            _VRAM["log"](f"LOW VRAM: another program (a game?) holds {others / 2**30:.1f} GB of video memory "
                         "- generation may be many times slower")
        torch.cuda.empty_cache()
    elif _VRAM["low"] and others < 2 * 2**30:
        _VRAM["low"] = False
        torch.cuda.empty_cache()
        _VRAM["log"]("video memory is free again - back to full speed")


# -------------------------------------------------------- background mode and recovery points

_BACKGROUND = {"on": False, "t": 0.0}
CKPT_SECONDS = 10.0      # how often a recovery point is written while a stage is running


def background_mode(log):
    """Let other programs go first: lower CPU and graphics-card priority of this process, short pauses between steps."""
    _BACKGROUND.update(on=True, t=time.perf_counter())
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes
        k32, gdi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("gdi32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        gdi.D3DKMTSetProcessSchedulingPriorityClass.argtypes = [wintypes.HANDLE, ctypes.c_int]
        me = k32.GetCurrentProcess()
        cpu = k32.SetPriorityClass(me, 0x4000)                              # BELOW_NORMAL_PRIORITY_CLASS
        gpu = gdi.D3DKMTSetProcessSchedulingPriorityClass(me, 1)             # D3DKMT_..._BELOW_NORMAL, 0 = success
        log(f"background mode: processor {'ok' if cpu else 'not set'}, graphics card {'ok' if gpu == 0 else 'not set'}")
    except Exception as e:
        log(f"background mode: priorities not set ({e})")


def breathe():
    """Finish the queued graphics-card work and pause for a moment, so other programs' drawing gets in between."""
    if not _BACKGROUND["on"]:
        return
    if DEV == "cuda":
        torch.cuda.synchronize()
    busy = time.perf_counter() - _BACKGROUND["t"]
    if busy >= 0.01:
        time.sleep(min(0.02, busy * 0.04))
        _BACKGROUND["t"] = time.perf_counter()


LIVE = {"path": None, "last": 0.0, "over": []}     # unfinished work for the window; finished layers above it


def live_due():
    return LIVE["path"] is not None and time.time() - LIVE["last"] >= 1.0


def live_frame(P, T, shown=0):
    """One picture of the unfinished work (premultiplied colour [3,h,w], transmittance [h,w]); same file as Live in the engine."""
    LIVE["last"] = time.time()
    a = (1 - T).clamp(0, 1)
    im = (torch.cat([torch.minimum(P.clamp(min=0), a[None]), a[None]]).permute(1, 2, 0) * 255 + 0.5).byte().cpu().contiguous().numpy()
    tmp = str(LIVE["path"]) + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(np.array([im.shape[1], im.shape[0], shown], np.int32).tobytes() + im.tobytes())
        os.replace(tmp, LIVE["path"])
    except OSError:         # the window is reading the previous picture: skip this one
        pass


class Checkpoint:
    """Recovery point of a run: a graphics driver reset kills the whole process, the window then starts it again
    with --resume. `common` holds what every later stage needs (masks, layer counts...)."""

    def __init__(self, path, log):
        self.path, self.log, self.last, self.common = path, log, time.time(), {}

    def due(self):
        return bool(self.path) and time.time() - self.last >= CKPT_SECONDS

    def save(self, stage, **state):
        if not self.path:
            return
        self.last = time.time()
        tmp = str(self.path) + ".tmp"
        try:
            torch.save({"stage": stage, **self.common, **state}, tmp)
            os.replace(tmp, self.path)      # never leaves a half-written file behind
        except OSError as e:
            self.log(f"recovery point not written: {e}")

    @staticmethod
    def load(path, log):
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except FileNotFoundError:
            log("resume: no recovery point yet - starting over")
        except Exception as e:
            log(f"resume: the recovery point can't be read ({type(e).__name__}) - starting over")
        return None


def pack_shapes(shapes):
    return None if shapes is None else {"kind": shapes.kind.cpu(), **{k: v.detach().cpu() for k, v in shapes.named_parameters()}}


def unpack_shapes(d):
    if d is None:
        return None
    n = len(d["kind"])
    one = np.ones(n)
    s = Shapes(one, one, one, one, one, np.ones((n, 3)), one, kind=d["kind"].numpy())
    with torch.no_grad():
        for k, v in s.named_parameters():
            v.copy_(d[k])
    return s


def vram_peak():
    """' VRAM 7.4 GB' - peak video memory of this run so far (for logs players send), or '' on the CPU."""
    return f"  VRAM {torch.cuda.max_memory_reserved() / 2**30:.1f} GB" if DEV == "cuda" else ""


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
FACE_FEATHER = 0.08


def outline_map(straight, alpha, canvas):
    """Dark thin lines (ink outlines / cel-shading lines) and their direction.
    Returns (sampling weights [canvas*canvas], line direction angle [canvas, canvas]) on the GPU, or None."""
    L = torch.as_tensor(straight @ np.array([0.299, 0.587, 0.114], np.float32), device=DEV)
    A = torch.as_tensor(alpha, device=DEV)
    L = L * A + (1 - A)                                   # outside the character counts as light
    x = L[None, None]
    clo = -F.max_pool2d(-F.max_pool2d(x, 9, 1, 4), 9, 1, 4)  # morphological closing removes thin dark lines
    bh = (clo - x)[0, 0]                                  # black-hat: how much darker than the surroundings
    w = ((bh - 0.10) / 0.2).clamp(0, 1) * (L < 0.45).float()
    if float(w.sum()) < 50:
        return None
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=DEV, dtype=torch.float32)[None, None] / 4
    b = F.avg_pool2d(bh[None, None], 5, 1, 2)
    gx, gy = F.conv2d(F.pad(b, (1, 1, 1, 1), mode="replicate"), kx), F.conv2d(F.pad(b, (1, 1, 1, 1), mode="replicate"), kx.transpose(2, 3))
    blur = lambda t: F.avg_pool2d(t, 9, 1, 4)
    jxx, jyy, jxy = blur(gx * gx), blur(gy * gy), blur(gx * gy)
    theta = (0.5 * torch.atan2(2 * jxy, jxx - jyy) + math.pi / 2)[0, 0]   # along the line
    return w.flatten(), theta


def importance_map(rgb, alpha, faces, canvas, edge_w, face_w, bg_w, lows=(), low_w=0.15):
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    gy, gx = np.gradient(lum)
    edge = np.sqrt(gx ** 2 + gy ** 2)
    edge = edge / (np.percentile(edge, 99) + 1e-6)
    t = torch.from_numpy(np.clip(edge, 0, 1))[None, None]
    edge = F.max_pool2d(t, 5, 1, 2)[0, 0].numpy()          # widen thin lines a bit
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


# ------------------------------------------------------------- texture bank

TEXRES = 256
BANK = {"ids": [None], "paths": ["(analytic ellipse)"], "tex": None, "levels": None, "level": 0, "stype": None}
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


def line_ry_cap(rx):
    """Largest allowed ry (texture-square half size across the stroke) for line layers with half length rx."""
    return torch.clamp(LINE_MAX_RATIO * 2 * rx, max=LINE_MAX_THICK) / (2 * LINE_T)


def darken_lines(col, is_line, vmax=None):
    """Scale line colours down so max(r,g,b) <= vmax (keeps the hue)."""
    vmax = LINE_MAX_VALUE if vmax is None else vmax
    m = col.max(-1, keepdim=True).values.clamp(min=1e-6)
    return torch.where(is_line[..., None], col * (vmax / m).clamp(max=1.0), col)
# treugolnik_1.png: apex at row 24 (centre), base at row 468 spanning the full width (512 px texture)
LINE_K = [None]   # kind index of the line sticker once the bank is loaded
TRI_APEX_V, TRI_BASE_V = 24 / 512 * 2 - 1, 469 / 512 * 2 - 1  # kind 0 = analytic ellipse (PrimitivesA_krug_1)


MASK_SHAPES = ["Primitives/kvadrat_1", "Primitives/treugolnik_1"]


def load_bank(asset_root, catalog_path, names):
    """Load tintable sticker masks (alpha channel) + their game vinyl ids."""
    cat = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    texs = [np.zeros((TEXRES, TEXRES), np.float32)]
    ext = [[-1.0, 1.0, -1.0, 1.0]]          # kind 0 = ellipse fills the square
    for tp in names:
        if tp == "Primitives/krug_1" or tp not in cat:
            continue
        im = Image.open(Path(asset_root) / (tp + ".png")).convert("RGBA")
        texs.append(np.asarray(im.getchannel("A").resize((TEXRES, TEXRES), Image.LANCZOS), np.float32) / 255)
        a_ = np.asarray(im.getchannel("A")) > 5
        ys_, xs_ = np.where(a_)
        if len(xs_):
            n_ = a_.shape[0]
            uv = lambda i0, i1: (i0 / n_ * 2 - 1 - 2 / n_, (i1 + 1) / n_ * 2 - 1 + 2 / n_)   # +1 px safety
            ext.append([*uv(xs_.min(), xs_.max()), *uv(ys_.min(), ys_.max())])
        else:
            ext.append([-1.0, 1.0, -1.0, 1.0])
        BANK["ids"].append(cat[tp]["id"]); BANK["paths"].append(tp)
    BANK["tex"] = torch.as_tensor(np.stack(texs)[:, None], device=DEV)
    BANK["stype"] = torch.as_tensor([0] + [ANALYTIC.get(pth, 1) for pth in BANK["paths"][1:]], device=DEV)
    BANK["ext"] = torch.as_tensor(np.clip(np.array(ext), -1, 1), device=DEV, dtype=torch.float32)
    BANK["arc"] = torch.as_tensor([_arc_params(pth) if pth in ARC_FIT else [0.0] * 5 for pth in BANK["paths"]],
                                  device=DEV, dtype=torch.float32)
    BANK["line_kinds"] = torch.as_tensor([i for i, pth in enumerate(BANK["paths"]) if pth in LINE_PATHS],
                                         device=DEV, dtype=torch.long)
    LINE_K[0] = BANK["line_kinds"] if len(BANK["line_kinds"]) else None
    # blurred copies for coarse-to-fine optimisation (hard texture edges give gradients only in a 1px band)
    BANK["levels"] = [BANK["tex"]]
    for sigma in (1.5, 3.0, 6.0):
        k = int(sigma * 3) * 2 + 1
        x = torch.arange(k, device=DEV, dtype=torch.float32) - k // 2
        g = torch.exp(-x ** 2 / (2 * sigma ** 2)); g = g / g.sum()
        t = F.conv2d(F.pad(BANK["tex"], (k // 2, k // 2, 0, 0)), g.view(1, 1, 1, k))
        t = F.conv2d(F.pad(t, (0, 0, k // 2, k // 2)), g.view(1, 1, k, 1))
        BANK["levels"].append(t)
    return len(BANK["ids"])


def kind_of(vinyl):
    return 0 if not vinyl or vinyl == "PrimitivesA_krug_1" else BANK["ids"].index(vinyl)


# ------------------------------------------------------------- rasteriser

class Shapes(torch.nn.Module):
    """cx, cy in canvas px; radii in px (log); rotation in rad; colour/alpha via logits."""

    def __init__(self, cx, cy, rx, ry, th, col, a, kind=None):
        super().__init__()
        self.kind = torch.as_tensor(np.zeros(len(cx), np.int64) if kind is None else np.asarray(kind), dtype=torch.long, device=DEV)
        t = lambda v: torch.nn.Parameter(torch.as_tensor(np.asarray(v), dtype=torch.float32, device=DEV))
        self.cx, self.cy = t(cx), t(cy)
        self.lrx, self.lry = t(np.log(np.maximum(rx, 0.6))), t(np.log(np.maximum(ry, 0.6)))
        self.th = t(th)
        c = np.clip(np.asarray(col), 0.002, 0.998)
        self.col = t(np.log(c / (1 - c)))
        aa = np.clip((np.asarray(a) - A_MIN) / (A_MAX - A_MIN), 0.002, 0.998)
        self.al = t(np.log(aa / (1 - aa)))

    def __len__(self):
        return self.cx.shape[0]

    def values(self):
        return (self.cx, self.cy, self.lrx.exp(), self.lry.exp(), self.th,
                torch.sigmoid(self.col), A_MIN + (A_MAX - A_MIN) * torch.sigmoid(self.al), self.kind)


def _cov_ellipse(u, v, rx, ry, px, soft, e):
    q = u * u + v * v
    g = 2 * torch.sqrt((u / e(rx)) ** 2 + (v / e(ry)) ** 2 + 1e-12)
    return torch.sigmoid((1 - q) / (g + 1e-6) / px / soft)          # signed distance in output pixels


def _cov_rect(u, v, rx, ry, px, soft, e):     # distance to the nearest side (exact inside, good enough outside)
    xr, yr = u * e(rx), v * e(ry)
    return torch.sigmoid(torch.minimum(e(rx) - xr.abs(), e(ry) - yr.abs()) / px / soft)


def _cov_tri(u, v, rx, ry, px, soft, e):      # isosceles triangle, apex up: min over the three edge half-planes
    xr, yr = u * e(rx), v * e(ry)
    ya, yb = TRI_APEX_V * e(ry), TRI_BASE_V * e(ry)
    h_, w_ = yb - ya, e(rx)
    nl = torch.sqrt(h_ * h_ + w_ * w_)
    d = torch.minimum(yb - yr, torch.minimum((h_ * xr + w_ * (yr - ya)) / nl, (-h_ * xr + w_ * (yr - ya)) / nl))
    return torch.sigmoid(d / px / soft)


def _cov_line(u, v, rx, ry, px, soft, e):     # capsule with constant thickness (exact across the stroke)
    uu = (u.abs() - LINE_L).clamp(min=0) / LINE_T
    vv = v / LINE_T
    r4 = torch.sqrt(uu * uu + vv * vv + 1e-12)
    g4 = torch.sqrt((uu / (LINE_T * e(rx))) ** 2 + (vv / (LINE_T * e(ry))) ** 2 + 1e-12) / r4
    return torch.sigmoid((1 - r4) / (g4 + 1e-6) / px / soft)


def _cov_arc(u, v, rx, ry, px, soft, e, kind):   # circular arc stroke with round caps (Lineart_2 / 5 / 7)
    ap = BANK["arc"][kind]
    uc, vc, R, pa, pb = (e(ap[..., i]) for i in range(5))
    du, dv = u - uc, v - vc
    r = torch.sqrt(du * du + dv * dv + 1e-12)
    phi = torch.atan2(dv, du)
    d_ring = (ARC_T - (r - R).abs()) / (torch.sqrt((du / r / e(rx)) ** 2 + (dv / r / e(ry)) ** 2) + 1e-9)
    best = None
    for ang in (pa, pb):
        eu, ev = u - (uc + R * torch.cos(ang)), v - (vc + R * torch.sin(ang))
        el = torch.sqrt(eu * eu + ev * ev + 1e-12)
        dc = (ARC_T - el) / (torch.sqrt((eu / el / e(rx)) ** 2 + (ev / el / e(ry)) ** 2) + 1e-9)
        best = dc if best is None else torch.maximum(best, dc)
    return torch.sigmoid(torch.where((phi >= pa) & (phi <= pb), d_ring, best) / px / soft)


def _cov_texture(u, v, kind):
    tex = BANK["levels"][BANK["level"]][kind]                         # [n,1,T,T]
    return F.grid_sample(tex, torch.stack([u, v], -1), mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]


def coverage(cx, cy, rx, ry, th, X, Y, px, soft, kind=None):
    """Coverage [..., h, w]. kind 0: analytic antialiased ellipse; other kinds: analytic rectangle / triangle /
    line / arc or a sticker texture (the texture square spans [-rx,rx] x [-ry,ry] in its own axes, rotated by th).
    Every formula runs only on the layers of its own kind."""
    e = lambda t: t[..., None, None]
    dx = X - e(cx)
    dy = Y - e(cy)
    c, s = torch.cos(e(th)), torch.sin(e(th))
    u = (dx * c + dy * s) / e(rx)
    v = (-dx * s + dy * c) / e(ry)
    if kind is None or not bool((kind > 0).any()):
        return _cov_ellipse(u, v, rx, ry, px, soft, e)
    lead, (hh, ww) = u.shape[:-2], u.shape[-2:]
    uf, vf = u.reshape(-1, hh, ww), v.reshape(-1, hh, ww)
    rxf, ryf, kf = rx.expand(lead).reshape(-1), ry.expand(lead).reshape(-1), kind.expand(lead).reshape(-1)
    st = BANK["stype"][kf]
    out = uf.new_zeros(uf.shape)
    for t_ in torch.unique(st).tolist():
        idx = (st == t_).nonzero().squeeze(1)
        a, b, r1, r2 = uf[idx], vf[idx], rxf[idx], ryf[idx]
        if t_ == 0:
            val = _cov_ellipse(a, b, r1, r2, px, soft, e)
        elif t_ == 2:
            val = _cov_rect(a, b, r1, r2, px, soft, e)
        elif t_ == 3:
            val = _cov_tri(a, b, r1, r2, px, soft, e)
        elif t_ == 4:
            val = _cov_line(a, b, r1, r2, px, soft, e)
        elif t_ == 5:
            val = _cov_arc(a, b, r1, r2, px, soft, e, kf[idx])
        else:
            val = _cov_texture(a, b, kf[idx])
        out = out.index_put((idx,), val)
    return out.reshape(*lead, hh, ww)


TILE = 32


def render(shapes: Shapes, bg, box, size, soft=0.5, chunk=96):
    """Composite all layers (bottom -> top) inside canvas window box=(x0,y0,x1,y1) at size=(h,w)."""
    if size[0] * size[1] >= 128 * 128 and len(shapes) > 64:
        return render_tiled(shapes, bg, box, size, soft)
    x0, y0, x1, y1 = box
    h, w = size
    px = (x1 - x0) / w
    X = (torch.arange(w, device=DEV, dtype=torch.float32) + 0.5) * px + x0
    Y = (torch.arange(h, device=DEV, dtype=torch.float32) + 0.5) * ((y1 - y0) / h) + y0
    X, Y = X[None, :].expand(h, w), Y[:, None].expand(h, w)
    cx, cy, rx, ry, th, col, a, kind = shapes.values()
    transparent = bg is None
    canvas = (torch.zeros(3, h, w, device=DEV) if transparent else
              torch.as_tensor(bg, dtype=torch.float32, device=DEV)[:, None, None].expand(3, h, w))
    logT = torch.zeros(h, w, device=DEV)

    def step(canvas, logT, cx, cy, rx, ry, th, col, a, kind):
        al = (coverage(cx, cy, rx, ry, th, X, Y, px, soft, kind) * a[:, None, None]).clamp(max=0.9999)
        L = torch.log1p(-al)                                     # [k,h,w]
        tot = L.sum(0)
        suffix = tot[None] - torch.cumsum(L, 0)                  # sum_{j>k}
        contrib = torch.einsum("khw,kc->chw", al * suffix.exp(), col)
        return canvas * tot.exp()[None] + contrib, logT + tot

    n = len(shapes)
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        args = (canvas, logT, cx[sl], cy[sl], rx[sl], ry[sl], th[sl], col[sl], a[sl], kind[sl])
        if torch.is_grad_enabled():
            canvas, logT = torch.utils.checkpoint.checkpoint(step, *args, use_reentrant=False)
        else:
            canvas, logT = step(*args)
    if transparent:
        return canvas, logT.exp()  # premultiplied rgb [3,h,w], transmittance [h,w] (1 = untouched)
    return canvas  # [3,h,w]


def render_tiled(shapes: Shapes, bg, box, size, soft=0.5, tile=TILE, kc=48):
    """Same maths as render(), but every tile only evaluates the layers whose bbox touches it."""
    x0, y0, x1, y1 = box
    h, w = size
    pxx, pxy = (x1 - x0) / w, (y1 - y0) / h
    ty, tx = -(-h // tile), -(-w // tile)
    T = ty * tx
    Xg = (torch.arange(tx * tile, device=DEV, dtype=torch.float32) + 0.5) * pxx + x0
    Yg = (torch.arange(ty * tile, device=DEV, dtype=torch.float32) + 0.5) * pxy + y0
    Xt = Xg.view(1, tx, 1, tile).expand(ty, tx, tile, tile).reshape(T, 1, tile, tile)
    Yt = Yg.view(ty, 1, tile, 1).expand(ty, tx, tile, tile).reshape(T, 1, tile, tile)
    cx, cy, rx, ry, th, col, a, kind = shapes.values()
    with torch.no_grad():  # which layers touch which tile
        cs, sn = torch.cos(th), torch.sin(th)
        if BANK.get("ext") is not None:   # visible part of the texture, e.g. a line is 1/32 of its square
            ex_ = BANK["ext"][kind]
            uo, hu = (ex_[:, 0] + ex_[:, 1]) / 2 * rx, (ex_[:, 1] - ex_[:, 0]) / 2 * rx
            vo, hv = (ex_[:, 2] + ex_[:, 3]) / 2 * ry, (ex_[:, 3] - ex_[:, 2]) / 2 * ry
            cx_b, cy_b = cx + cs * uo - sn * vo, cy + sn * uo + cs * vo     # u axis = (c, s), v axis = (-s, c)
        else:
            hu, hv, cx_b, cy_b = rx, ry, cx, cy
        c_, s_ = cs.abs(), sn.abs()
        ex = hu * c_ + hv * s_ + (4 * soft + 1.5) * pxx
        ey = hu * s_ + hv * c_ + (4 * soft + 1.5) * pxy
        c0 = torch.floor((cx_b - ex - x0) / pxx / tile); c1 = torch.floor((cx_b + ex - x0) / pxx / tile)
        r0 = torch.floor((cy_b - ey - y0) / pxy / tile); r1 = torch.floor((cy_b + ey - y0) / pxy / tile)
        ti = torch.arange(ty, device=DEV).repeat_interleave(tx)[:, None].float()
        tj = torch.arange(tx, device=DEV).repeat(ty)[:, None].float()
        ov = (ti >= r0[None]) & (ti <= r1[None]) & (tj >= c0[None]) & (tj <= c1[None])     # [T,N]
        n = cx.shape[0]
        K = int(ov.sum(1).max())
        ar = torch.arange(n, device=DEV)
        key = torch.sort(torch.where(ov, ar[None], n + ar[None]), 1).values[:, :max(K, 1)]
        valid = key < n
        idx = torch.where(valid, key, torch.zeros_like(key))
    # big renders (full-size previews: ~1900 tiles) take fewer layers per step: same result, bounded video memory
    # (48 layers x every tile of a 1400 px canvas held ~5 GB and left ~11-14 GB reserved after the analysis)
    kc = max(4, min(kc, RENDER_TILE_BUDGET // (T * tile * tile)))
    transparent = bg is None
    canvas = torch.zeros(T, 3, tile, tile, device=DEV) if transparent else \
        torch.as_tensor(bg, dtype=torch.float32, device=DEV)[None, :, None, None].expand(T, 3, tile, tile)
    logT = torch.zeros(T, tile, tile, device=DEV)

    def step(canvas, logT, cx, cy, rx, ry, th, col, a, kind, vd):
        al = coverage(cx, cy, rx, ry, th, Xt, Yt, pxx, soft, kind) * (a * vd)[..., None, None]
        al = al.clamp(max=0.9999)
        L = torch.log1p(-al)                                     # [T,k,t,t]
        tot = L.sum(1)
        suffix = tot[:, None] - torch.cumsum(L, 1)
        contrib = torch.einsum("tkhw,tkc->tchw", al * suffix.exp(), col)
        return canvas * tot.exp()[:, None] + contrib, logT + tot

    for k0 in range(0, idx.shape[1], kc):
        ii, vd = idx[:, k0:k0 + kc], valid[:, k0:k0 + kc].float()
        args = (canvas, logT, cx[ii], cy[ii], rx[ii], ry[ii], th[ii], col[ii], a[ii], kind[ii], vd)
        if torch.is_grad_enabled():
            canvas, logT = torch.utils.checkpoint.checkpoint(step, *args, use_reentrant=False)
        else:
            canvas, logT = step(*args)
    img = canvas.view(ty, tx, 3, tile, tile).permute(2, 0, 3, 1, 4).reshape(3, ty * tile, tx * tile)[:, :h, :w]
    if transparent:
        Tr = logT.exp().view(ty, tx, tile, tile).permute(0, 2, 1, 3).reshape(ty * tile, tx * tile)[:h, :w]
        return img, Tr
    return img


# ---------------------------------------------------------------- greedy

@torch.no_grad()
def greedy(target, wmap, bg, n_shapes, canvas_px, res=256, batch=1536, rounds=3, seed=0, log=print, ellipse_share=0.3, per_step=4, lows=(), outline=None, max_lines=None, no_line_zones=(), faces=(), start=None, ck=None, part="", resume=None):
    """Batched greedy init on GPU (best of many random shapes, layer by layer). Returns numpy arrays of params."""
    if ENGINE[0]:
        return cpu_engine.greedy(sys.modules[__name__], target, wmap, bg, n_shapes, canvas_px, res=res, seed=seed, log=log,
                                 ellipse_share=ellipse_share, per_step=per_step, lows=lows, outline=outline, max_lines=max_lines,
                                 no_line_zones=no_line_zones, faces=faces, start=start)
    g = torch.Generator(device=DEV).manual_seed(seed)
    # target: [h,w,3] (opaque, over bg) or list of (target_over_backdrop [h,w,3], backdrop rgb) pairs
    pairs = target if isinstance(target, list) else [(target, bg)]
    rs = lambda im: torch.as_tensor(np.array(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((res, res), Image.BILINEAR)),
                                    device=DEV, dtype=torch.float32).permute(2, 0, 1) / 255
    Ts = [rs(t) for t, _ in pairs]
    Cs = [torch.as_tensor(b, device=DEV, dtype=torch.float32)[:, None, None].repeat(1, res, res) for _, b in pairs]
    if start is not None:     # continue on top of already painted layers (canvas per backdrop, [3,res,res])
        Cs = [c.clone() for c in start]
    Wm = F.interpolate(torch.as_tensor(wmap, device=DEV)[None, None], (res, res), mode="area")[0, 0]
    lows_s = strong_lows(lows)
    lowm = (torch.as_tensor(effective_masks((res, res), faces, lows_s, res / canvas_px, False)[1] > 0.5, device=DEV)
            if lows_s else None)
    nk = BANK["tex"].shape[0] if BANK["tex"] is not None else 1
    lk = BANK.get("line_kinds")
    line_k = lk if lk is not None and len(lk) else None          # tensor of line-family kinds (or None)
    is_line = (lambda k: torch.isin(k, line_k)) if line_k is not None else (lambda k: torch.zeros_like(k, dtype=torch.bool))
    other_k = [i for i in range(1, nk) if line_k is None or i not in line_k.tolist()]
    nolm = (torch.as_tensor(effective_masks((res, res), no_line_zones, lows, res / canvas_px, False)[0] > 0.5, device=DEV)
            if no_line_zones else None)
    n_lines = 0
    px = canvas_px / res
    X = ((torch.arange(res, device=DEV) + 0.5) * px)[None, :].expand(res, res)
    Y = ((torch.arange(res, device=DEV) + 0.5) * px)[:, None].expand(res, res)
    opac = torch.tensor([0.35, 0.55, 0.75, 0.95], device=DEV)
    pal = FLAT["pal"]
    if pal is not None:
        pal_dark = pal.max(1).values <= LINE_MAX_VALUE + 1e-6     # palette colours allowed for ink lines
        OH = F.interpolate(torch.as_tensor(FLAT["onehot"], device=DEV)[None], (res, res), mode="area")[0].reshape(len(pal), -1)
    # sample centres proportionally to weighted error
    out = {k: [] for k in ("cx", "cy", "rx", "ry", "th", "col", "a", "kind")}
    t0 = time.time()
    # candidates are scored in portions with a fixed pixel budget: peak video memory no longer grows with the batch
    # (1024 candidates at once on the 384 raster filled a 16 GB card and spilled into slow system memory)
    chunk = max(32, min(1024, GREEDY_CHUNK_PX // (res * res)))

    def evaluate(P):
        """All sums reduce to matmuls of the coverage matrix with a few per-pixel maps."""
        cx, cy, rx, ry, th, kd = P
        Wf = Wm.reshape(-1)
        m1, m2 = [], []
        for T, C in zip(Ts, Cs):
            R = (T - C).reshape(3, -1)
            Cf = C.reshape(3, -1)
            m1.append(torch.cat([R, (R * Cf).sum(0, keepdim=True)], 0) * Wf)                              # [4,hw]
            m2.append(torch.cat([torch.ones_like(Wf)[None], Cf, (Cf * Cf).sum(0, keepdim=True)], 0) * Wf)  # [5,hw]
        maps1, maps2 = torch.cat(m1, 0), torch.cat(m2, 0)
        npair = len(Ts)
        gains, cols, ops = [], [], []
        for i in range(0, cx.shape[0], chunk):
            sl = slice(i, i + chunk)
            m = coverage(cx[sl], cy[sl], rx[sl], ry[sl], th[sl], X, Y, px, 0.5, kd[sl]).reshape(-1, res * res)
            S1 = (m @ maps1.T).view(-1, npair, 4)          # per pair: sum W m R_c, sum W m R.C
            S2 = ((m * m) @ maps2.T).view(-1, npair, 5)    # per pair: sum W m^2, sum W m^2 C_c, sum W m^2 |C|^2
            A1, A2 = S1[..., :3], S1[..., 3]
            B0, B1, B2 = S2[..., 0] + 1e-6, S2[..., 1:4], S2[..., 4]
            bg_, bc, bo = None, None, None
            if pal is not None:   # flat colours: opaque layer, best palette colour by exact gain
                gk_ = (2 * (torch.einsum("npc,kc->npk", A1, pal) - A2[..., None])
                       - ((pal * pal).sum(1)[None, None] * B0[..., None] - 2 * torch.einsum("npc,kc->npk", B1, pal)
                          + B2[..., None])).sum(1)                                        # [n, K]
                if line_k is not None:
                    gk_ = torch.where(is_line(kd[sl])[:, None] & ~pal_dark[None], torch.full_like(gk_, -1e9), gk_)
                # no compromise colours: only one that really fills a good part of the area under the shape
                share = (m @ OH.T) / (m.sum(1, keepdim=True) + 1e-6)
                gk_ = torch.where(share >= FLAT_MIN_SHARE, gk_, torch.full_like(gk_, -1e9))
                best = gk_.argmax(1)
                gains.append(gk_.gather(1, best[:, None])[:, 0]); cols.append(pal[best])
                ops.append(torch.ones_like(best, dtype=torch.float32))
                continue
            for o in opac:
                # one colour shared by all backdrops: least squares over the pairs
                col = ((A1 + o * B1).sum(1) / (o * B0.sum(1)[:, None])).clamp(0, 1)
                if line_k is not None:
                    col = darken_lines(col, is_line(kd[sl]))
                c_ = col[:, None, :]
                # gain = sum W [2 o m R.(col-C) - o^2 m^2 |col-C|^2], summed over pairs
                gain = (2 * o * ((c_ * A1).sum(2) - A2)
                        - o * o * ((c_ * c_).sum(2) * B0 - 2 * (c_ * B1).sum(2) + B2)).sum(1)
                if bg_ is None:
                    bg_, bc, bo = gain, col, o.expand_as(gain).clone()
                else:
                    better = gain > bg_
                    bg_ = torch.where(better, gain, bg_)
                    bc = torch.where(better[:, None], col, bc)
                    bo = torch.where(better, o.expand_as(gain), bo)
            gains.append(bg_); cols.append(bc); ops.append(bo)
            breathe()
        return torch.cat(gains), torch.cat(cols), torch.cat(ops)

    placed, next_log = 0, 200
    if resume is not None:
        out = {k: [np.array(c, np.float32) for c in v] if k == "col" else list(v) for k, v in resume["out"].items()}
        Cs = [c.to(DEV) for c in resume["canvas"]]
        placed, next_log, n_lines = resume["placed"], resume["next_log"], resume["n_lines"]
        g.set_state(resume["rng"])
    while placed < n_shapes:
        vram_check()
        err = (sum(((T - C) ** 2).sum(0) for T, C in zip(Ts, Cs)) * Wm).flatten()
        idx = torch.multinomial(err + 1e-9, batch, replacement=True, generator=g)
        cy = ((idx // res).float() + torch.rand(batch, device=DEV, generator=g)) * px
        cx = ((idx % res).float() + torch.rand(batch, device=DEV, generator=g)) * px
        r = canvas_px * torch.exp(torch.empty(batch, device=DEV).uniform_(math.log(0.004), math.log(0.25), generator=g))
        asp = torch.exp(torch.empty(batch, device=DEV).uniform_(-1.8, 1.8, generator=g))
        fams = [torch.tensor([k], device=DEV) for k in other_k] + ([line_k] if line_k is not None else [])
        if fams:
            fi = torch.randint(0, len(fams), (batch,), device=DEV, generator=g)
            kd = torch.zeros(batch, dtype=torch.long, device=DEV)
            for j, fam in enumerate(fams):
                pick = fam[torch.randint(0, len(fam), (batch,), device=DEV, generator=g)]
                kd = torch.where(fi == j, pick, kd)
        else:
            kd = torch.zeros(batch, dtype=torch.long, device=DEV)
        kd = torch.where(torch.rand(batch, device=DEV, generator=g) < ellipse_share, torch.zeros_like(kd), kd)
        if line_k is not None and max_lines is not None and n_lines >= max_lines:   # line budget used up
            kd = torch.where(is_line(kd), torch.zeros_like(kd), kd)
        if line_k is not None and nolm is not None:   # no lines inside quality zones
            kd = torch.where(is_line(kd) & nolm[(cy / px).long().clamp(0, res - 1), (cx / px).long().clamp(0, res - 1)],
                             torch.zeros_like(kd), kd)
        if lowm is not None:  # inside low-detail zones only ellipses
            kd = torch.where(lowm[(cy / px).long().clamp(0, res - 1), (cx / px).long().clamp(0, res - 1)], torch.zeros_like(kd), kd)
        rxc, ryc, thc = r * asp.sqrt(), r / asp.sqrt(), torch.rand(batch, device=DEV, generator=g) * 2 * math.pi
        if line_k is not None:
            isl = is_line(kd)
            # lines: thickness 1.5..14 px, length 10..300 px (thickness lives in ry, length in rx)
            thick = torch.exp(torch.empty(batch, device=DEV).uniform_(math.log(1.5), math.log(14.0), generator=g))
            length = torch.exp(torch.empty(batch, device=DEV).uniform_(math.log(10.0), math.log(300.0), generator=g))
            rxc = torch.where(isl, length / 2, rxc)
            ryc = torch.where(isl, torch.minimum(thick / (2 * LINE_T), line_ry_cap(length / 2)), ryc)
            if outline is not None:   # most line candidates start on a detected ink line, aligned with it
                ow, oth = outline
                on = isl & (torch.rand(batch, device=DEV, generator=g) < 0.75)
                oi = torch.multinomial(ow, batch, replacement=True, generator=g)
                ox = (oi % canvas_px).float() + 0.5
                oy = (oi // canvas_px).float() + 0.5
                cx, cy = torch.where(on, ox, cx), torch.where(on, oy, cy)
                thc = torch.where(on, oth.flatten()[oi], thc)
        P = [cx, cy, rxc, ryc, thc, kd]
        gain, col, o = evaluate(P)
        for rd in range(rounds):  # local refinement: mutate the top candidates
            top = torch.topk(gain, 16).indices
            rep = top.repeat_interleave(batch // 16)
            sc = 0.5 ** rd
            Q = [P[0][rep] + torch.randn(rep.shape[0], device=DEV, generator=g) * P[2][rep] * 0.3 * sc,
                 P[1][rep] + torch.randn(rep.shape[0], device=DEV, generator=g) * P[3][rep] * 0.3 * sc,
                 P[2][rep] * torch.exp(torch.randn(rep.shape[0], device=DEV, generator=g) * 0.25 * sc),
                 P[3][rep] * torch.exp(torch.randn(rep.shape[0], device=DEV, generator=g) * 0.25 * sc),
                 P[4][rep] + torch.randn(rep.shape[0], device=DEV, generator=g) * 0.3 * sc,
                 P[5][rep]]
            Q[2], Q[3] = Q[2].clamp(min=0.8), Q[3].clamp(min=0.8)
            if line_k is not None:   # mutations must not turn a line into a bar
                Q[3] = torch.where(is_line(Q[5]), torch.minimum(Q[3], line_ry_cap(Q[2])), Q[3])
            g2, c2, o2 = evaluate(Q)
            P = [torch.cat([a_, b_]) for a_, b_ in zip(P, Q)]
            gain, col, o = torch.cat([gain, g2]), torch.cat([col, c2]), torch.cat([o, o2])
        # take the best candidate plus up to per_step-1 more that do not overlap it (independent -> exact)
        top = torch.argsort(gain, descending=True)[:256]
        tc = torch.stack([P[0][top], P[1][top], torch.maximum(P[2], P[3])[top], gain[top]], 1).cpu().numpy()
        top = top.cpu().numpy()
        chosen, ci = [], []
        for t_, (x_, y_, r_, g_) in enumerate(tc):
            if len(chosen) >= min(per_step, n_shapes - placed) or g_ <= 0:
                break
            if all(math.hypot(x_ - tc[c][0], y_ - tc[c][1]) > r_ + tc[c][2] + 2 * px for c in ci):
                chosen.append(int(top[t_])); ci.append(t_)
        order = [int(top[0])]
        if not chosen:
            chosen = [order[0]]
        for b in chosen:
            cx_, cy_, rx_, ry_, th_, kd_ = (p[b] for p in P)
            m = coverage(cx_[None], cy_[None], rx_[None], ry_[None], th_[None], X, Y, px, 0.5, kd_[None])[0]
            Cs = [C + o[b] * m[None] * (col[b][:, None, None] - C) for C in Cs]
            for key, val in zip(("cx", "cy", "rx", "ry", "th"), (cx_, cy_, rx_, ry_, th_)):
                out[key].append(float(val))
            out["kind"].append(int(kd_))
            out["col"].append(col[b].cpu().numpy()); out["a"].append(float(o[b]))
        placed += len(chosen)
        if line_k is not None:
            n_lines += int(is_line(P[5][torch.as_tensor(chosen, device=DEV)]).sum())
        if ck is not None and ck.due():
            ck.save("greedy", part=part, greedy=dict(
                out={k: [[float(x) for x in c] for c in v] if k == "col" else list(v) for k, v in out.items()},
                canvas=[C.cpu() for C in Cs], placed=placed, next_log=next_log, n_lines=n_lines, rng=g.get_state()))
        if len(Cs) == 2 and live_due():      # the same layers over black and over white: colour and coverage
            live_frame(Cs[0], (Cs[1] - Cs[0]).mean(0), placed)
        if placed >= next_log:
            next_log += 200
            e = float(sum((((T - C) ** 2).mean(0) * Wm).mean() for T, C in zip(Ts, Cs)) / len(Ts))
            log(f"  greedy {placed}/{n_shapes}  weighted PSNR {10 * math.log10(1 / e):.2f} dB  [{time.time() - t0:.0f}s]{vram_peak()}")
    kinds = np.bincount(np.array(out["kind"]), minlength=nk)
    log("  greedy shape usage: " + ", ".join(f"{BANK['paths'][i].split('/')[-1]}={c}" for i, c in sorted(enumerate(kinds), key=lambda x: -x[1]) if c))
    return {k: np.array(v) for k, v in out.items()}


@torch.no_grad()
def place_masks(shapes, alpha, wmap, canvas_px, n_masks, res=256, batch=2048, damage=4.0, seed=0, log=print, hole=None, min_gain=0.0, painted_tr=None):
    """Greedy subtract masks: cover painted pixels where the source is transparent, avoid the figure.
    hole (canvas-res map) instead of shapes: place masks before any paint, over the holes / notches of the figure."""
    g = torch.Generator(device=DEV).manual_seed(seed + 7)
    if DEV == "cpu":
        batch = min(batch, 512)
    al = F.interpolate(torch.as_tensor(alpha, device=DEV)[None, None], (res, res), mode="area")[0, 0]
    Wm = F.interpolate(torch.as_tensor(wmap, device=DEV)[None, None], (res, res), mode="area")[0, 0]
    if hole is not None:
        cov = F.interpolate(torch.as_tensor(hole, device=DEV, dtype=torch.float32)[None, None], (res, res), mode="area")[0, 0]
        good = (cov * (1 - al) ** 2).reshape(-1)         # hole area to erase (plain area: edges must not attract masks)
        bad = (al * Wm).reshape(-1) * damage              # figure we must not cut
    else:
        Tr = painted_tr if painted_tr is not None else render(shapes, None, (0, 0, canvas_px, canvas_px), (res, res), soft=0.4)[1]
        cov = 1 - Tr
        good = (cov * (1 - al) ** 2 * Wm).reshape(-1)        # spill we want to cut
        bad = (cov * al * Wm).reshape(-1) * damage            # figure we must not cut
    if ENGINE[0]:
        out, cut = cpu_engine.place_masks(sys.modules[__name__], good.reshape(res, res).numpy(), bad.reshape(res, res).numpy(), canvas_px,
                                          n_masks, seed, min_gain, 0.005 if hole is not None else 0.01)
        n = len(out["cx"])
        log(f"  masks placed: {n}  (spill cut {100 * cut:.0f}%)")
        return Shapes(**out, col=np.ones((n, 3)), a=np.full(n, A_MAX)) if n else None
    px = canvas_px / res
    X = ((torch.arange(res, device=DEV) + 0.5) * px)[None, :].expand(res, res)
    Y = ((torch.arange(res, device=DEV) + 0.5) * px)[:, None].expand(res, res)
    kinds = [0] + [kind_of_path(pth) for pth in MASK_SHAPES if kind_of_path(pth) is not None]
    out = {k: [] for k in ("cx", "cy", "rx", "ry", "th", "kind")}
    keep = torch.ones(res * res, device=DEV)
    for k in range(n_masks):
        weight = good * keep
        if float(weight.sum()) < 1e-3:
            break
        idx = torch.multinomial(weight + 1e-12, batch, replacement=True, generator=g)
        cy = ((idx // res).float() + 0.5) * px
        cx = ((idx % res).float() + 0.5) * px
        r = canvas_px * torch.exp(torch.empty(batch, device=DEV).uniform_(math.log(0.005 if hole is not None else 0.01), math.log(0.35), generator=g))
        asp = torch.exp(torch.empty(batch, device=DEV).uniform_(-2.0, 2.0, generator=g))
        th = torch.rand(batch, device=DEV, generator=g) * 2 * math.pi
        kd = torch.as_tensor(kinds, device=DEV)[torch.randint(0, len(kinds), (batch,), device=DEV, generator=g)]
        Q = [cx, cy, r * asp.sqrt(), r / asp.sqrt(), th, kd]

        def evaluate(Q):
            gs = []
            for i in range(0, Q[0].shape[0], 512):
                sl = slice(i, i + 512)
                m = coverage(*(q[sl] for q in Q[:5]), X, Y, px, 0.5, Q[5][sl]).reshape(-1, res * res)
                gs.append(m @ (good * keep) - m @ (bad * keep))
            return torch.cat(gs)

        gain = evaluate(Q)
        if True:     # local refinement (as for paint layers): narrow notches need a precise fit
            for rd in range(3):
                top = torch.topk(gain, 16).indices
                rp = top.repeat_interleave(batch // 16)
                sc, nr = 0.5 ** rd, rp.shape[0]
                rnd = lambda: torch.randn(nr, device=DEV, generator=g)
                Q2 = [Q[0][rp] + rnd() * Q[2][rp] * 0.3 * sc, Q[1][rp] + rnd() * Q[3][rp] * 0.3 * sc,
                      (Q[2][rp] * torch.exp(rnd() * 0.25 * sc)).clamp(min=2.0), (Q[3][rp] * torch.exp(rnd() * 0.25 * sc)).clamp(min=2.0),
                      Q[4][rp] + rnd() * 0.3 * sc, Q[5][rp]]
                gain = torch.cat([gain, evaluate(Q2)])
                Q = [torch.cat([a_, b_]) for a_, b_ in zip(Q, Q2)]
        j = int(torch.argmax(gain))
        if float(gain[j]) <= min_gain:
            break
        mj = coverage(*(q[j:j + 1] for q in Q[:5]), X, Y, px, 0.5, Q[5][j:j + 1]).reshape(-1)
        keep = keep * (1 - mj)
        for key, val in zip(("cx", "cy", "rx", "ry", "th", "kind"), (q[j] for q in Q)):
            out[key].append(float(val) if key != "kind" else int(val))
    n = len(out["cx"])
    log(f"  masks placed: {n}  (spill cut {100 * (1 - float((good * keep).sum() / good.sum().clamp(min=1e-9))):.0f}%)")
    if n == 0:
        return None
    return Shapes(cx=np.array(out["cx"]), cy=np.array(out["cy"]), rx=np.array(out["rx"]), ry=np.array(out["ry"]),
                  th=np.array(out["th"]), col=np.ones((n, 3)), a=np.full(n, A_MAX), kind=np.array(out["kind"]))


def hole_map(alpha, canvas_px, radius=0.035):
    """Transparent pixels inside the figure's 'closed' silhouette: holes, gaps between strands, deep notches."""
    k = 700 / canvas_px                                   # morphology on a 700 px grid (fast enough on GPU)
    fig = F.interpolate(torch.as_tensor((alpha > 0.5).astype(np.float32), device=DEV)[None, None], (700, 700), mode="area")
    r = max(2, int(radius * canvas_px * k))
    yy, xx = torch.meshgrid(torch.arange(-r, r + 1, device=DEV), torch.arange(-r, r + 1, device=DEV), indexing="ij")
    disk = ((xx ** 2 + yy ** 2) <= r * r).float()[None, None]
    dil = F.conv2d(F.pad((fig > 0.5).float(), (r, r, r, r)), disk) > 0.5                  # dilation
    ero = F.conv2d(F.pad((~dil).float(), (r, r, r, r), value=1.0), disk) < 0.5            # erosion = not dilation of the outside
    closed = F.interpolate(ero.float(), alpha.shape, mode="bilinear", align_corners=False)[0, 0].cpu().numpy() > 0.5
    return (closed & (alpha < 0.5)).astype(np.float32)


def masked_weights(wmap, masks, canvas_px, size=700, alpha=None):
    """Importance with weight removed where the masks erase (paint there is free: it gets cut anyway).
    alpha given: only transparent pixels become free (the figure under a mask keeps its weight, so the layers
    painted over the mask to repair the figure are not pruned as useless)."""
    if masks is None:
        return wmap
    with torch.no_grad():
        box = (0, 0, canvas_px, canvas_px)
        P0 = torch.zeros((3, size, size), device=DEV); T0 = torch.zeros((size, size), device=DEV)
        _, Tr = apply_masks(P0, T0, masks, box, (size, size), 0.35)    # Tr = mask coverage
        m = F.interpolate(Tr[None, None], wmap.shape, mode="bilinear", align_corners=False)[0, 0].clamp(0, 1).cpu().numpy()
    if alpha is not None:
        m = m * (1 - alpha)
    return (wmap * (1 - m)).astype(np.float32)


def kind_of_path(pth):
    return BANK["paths"].index(pth) if pth in BANK["paths"] else None


# --------------------------------------------------------- joint optimise

def apply_masks(P, Tr, masks, box, size, soft):
    """Subtract masks on top of everything: every layer below loses (1 - mask coverage)."""
    if masks is None or len(masks) == 0:
        return P, Tr
    x0, y0, x1, y1 = box
    h, w = size
    px = (x1 - x0) / w
    X = ((torch.arange(w, device=DEV, dtype=torch.float32) + 0.5) * px + x0)[None, :].expand(h, w)
    Y = ((torch.arange(h, device=DEV, dtype=torch.float32) + 0.5) * ((y1 - y0) / h) + y0)[:, None].expand(h, w)
    cx, cy, rx, ry, th, _, _, kind = masks.values()
    m = coverage(cx, cy, rx, ry, th, X, Y, px, soft, kind).clamp(max=0.9999)
    keep = torch.exp(torch.log1p(-m).sum(0))
    return P * keep[None], 1 - (1 - Tr) * keep


class SubShapes:
    """Layers [i0:i1) of a Shapes stack, renderable like Shapes."""
    def __init__(self, shapes, i0, i1):
        self.s, self.sl = shapes, slice(i0, i1)

    def __len__(self):
        return len(range(*self.sl.indices(len(self.s))))

    def values(self):
        return tuple(v[self.sl] for v in self.s.values())


def render_stack(shapes, masks, mask_at, box, size, soft):
    """Transparent render with the masks inserted after layer mask_at (they erase only the layers below them)."""
    if masks is None or len(masks) == 0:
        return render(shapes, None, box, size, soft)
    n = len(shapes)
    at = n if mask_at is None else min(mask_at, n)
    if at > 0:
        P1, T1 = render(SubShapes(shapes, 0, at) if at < n else shapes, None, box, size, soft)
    else:
        P1, T1 = torch.zeros((3, *size), device=DEV), torch.ones(size, device=DEV)
    P1, T1 = apply_masks(P1, T1, masks, box, size, soft)
    if at >= n:
        return P1, T1
    P2, T2 = render(SubShapes(shapes, at, n), None, box, size, soft)
    return P2 + T2[None] * P1, T2 * T1


def img_loss(shapes, bg, box, size, soft, T, W, masks=None, mask_at=None):
    """T: [3,h,w] target over bg, or [4,h,w] = premultiplied rgb + alpha when bg is None.
    Transparent mode = error over a black AND a white backdrop -> colour and coverage both matter."""
    if bg is None:
        P, Tr = render_stack(shapes, masks, mask_at, box, size, soft)
        eb = P - T[:3]
        ew = eb + Tr[None] - (1 - T[3:4])
        return ((((eb ** 2) + (ew ** 2)).mean(0) * 0.5) * W).mean()
    img = render(shapes, bg, box, size, soft)
    return (((img - T) ** 2).mean(0) * W).mean()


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


def joint_opt(shapes, target_t, wmap_t, bg, canvas_px, faces, iters, res, face_res, lr=1.0, log=print, tag="", masks=None, coarse=False, mask_at=None, ck=None, resume=None):
    if ENGINE[0] and bg is None:
        return cpu_engine.joint_opt(sys.modules[__name__], shapes, target_t, wmap_t, canvas_px, faces, iters, res, face_res,
                                    lr=lr, log=log, tag=tag, masks=masks, mask_at=mask_at)
    params = [
        {"params": [shapes.cx, shapes.cy], "lr": lr * canvas_px / 1400},
        {"params": [shapes.lrx, shapes.lry], "lr": 0.01 * lr},
        {"params": [shapes.th], "lr": 0.01 * lr},
    ]
    if FLAT["pal"] is None:
        params.append({"params": [shapes.col, shapes.al], "lr": 0.03 * lr})
    if masks is not None:
        params += [{"params": [masks.cx, masks.cy], "lr": lr * canvas_px / 1400},
                   {"params": [masks.lrx, masks.lry, masks.th], "lr": 0.01 * lr}]
    opt = torch.optim.Adam(params, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.0)
    full_res = res
    levels = {}
    for f in (0.5, 0.75, 1.0):
        r = int(full_res * f)
        levels[f] = (r, F.interpolate(target_t[None], (r, r), mode="area")[0],
                     F.interpolate(wmap_t[None, None], (r, r), mode="area")[0, 0])
    crops = [(box, size, F.interpolate(target_t[None, :, Y0:Y1, X0:X1], size, mode="area")[0],
              F.interpolate(wmap_t[None, None, Y0:Y1, X0:X1], size, mode="area")[0, 0])
             for box, size, (X0, Y0, X1, Y1) in crop_views(faces, canvas_px, target_t.shape[-1], face_res)]
    t0 = time.time()
    first = 0
    if resume is not None:
        opt.load_state_dict(resume["opt"]); sched.load_state_dict(resume["sched"])
        first = resume["it"]
    for it in range(first, iters):
        vram_check()
        prog = it / max(iters - 1, 1)
        soft = 1.0 - 0.6 * prog  # anneal edge softness 1.0 -> 0.4 px
        if BANK["levels"] is not None:  # texture blur 6 -> 3 -> 1.5 -> 0 texels
            BANK["level"] = 3 - min(3, int(prog * 4)) if tag.endswith("1") else max(0, 2 - min(2, int(prog * 3)))
        opt.zero_grad(set_to_none=True)
        r, Tfull, Wfull = levels[(0.5 if prog < 0.4 else 0.75 if prog < 0.8 else 1.0) if coarse else 1.0]  # coarse-to-fine
        loss = img_loss(shapes, bg, (0, 0, canvas_px, canvas_px), (r, r), soft, Tfull, Wfull, masks, mask_at)
        breathe()
        loss.backward()
        loss = loss.detach()
        breathe()
        for box, size, Tc, Wc in crops:     # one by one (gradients add up): shorter portions of work, less video memory
            part = 0.5 * img_loss(shapes, bg, box, size, soft, Tc, Wc, masks, mask_at)
            part.backward()
            loss = loss + part.detach()
            breathe()
        opt.step(); sched.step()
        with torch.no_grad():
            shapes.lrx.clamp_(min=math.log(1.0)); shapes.lry.clamp_(min=math.log(1.0))
            if LINE_K[0] is not None:   # keep lines thin relative to their length (see LINE_MAX_RATIO)
                il = torch.isin(shapes.kind, LINE_K[0])
                if bool(il.any()):
                    shapes.lry.copy_(torch.where(il, torch.minimum(shapes.lry, torch.log(line_ry_cap(shapes.lrx.exp()))), shapes.lry))
            if FLAT["pal"] is None and LINE_K[0] is not None and bool(torch.isin(shapes.kind, LINE_K[0]).any()):   # keep lines dark
                c = darken_lines(torch.sigmoid(shapes.col), torch.isin(shapes.kind, LINE_K[0])).clamp(0.002, 0.998)
                shapes.col.copy_(torch.log(c / (1 - c)))
            if masks is not None:
                masks.lrx.clamp_(min=math.log(2.0)); masks.lry.clamp_(min=math.log(2.0))
        if tag.startswith("#") and tag[1:2].isdigit() and live_due():
            with torch.no_grad():
                live_frame(*render_stack(shapes, masks, mask_at, (0, 0, canvas_px, canvas_px), (res, res), soft))
        if it % 100 == 0 or it == iters - 1:
            log(f"  joint{tag} {it:4d}/{iters}  loss {loss.item():.6f}  [{time.time() - t0:.0f}s]{vram_peak() if it % 500 == 0 else ''}")
        if ck is not None and ck.due() and math.isfinite(loss.item()):
            ck.save("joint" + tag, shapes=pack_shapes(shapes), masks=pack_shapes(masks), it=it + 1,
                    opt=opt.state_dict(), sched=sched.state_dict())
    BANK["level"] = 0
    return shapes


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
    cx, cy, rx, ry, th, col, a, kind = (t.detach().cpu().numpy() for t in shapes.values())
    if FLAT["pal"] is not None:
        pal = FLAT["pal"].cpu().numpy()
        col = pal[((col[:, None, :] - pal[None]) ** 2).sum(-1).argmin(1)]
        a = np.ones_like(a)
    out = []
    for i in range(len(cx)):
        sh = {"type": 16,
                    "data": [int(round(cx[i])), int(round(cy[i])), max(1, int(round(rx[i]))), max(1, int(round(ry[i]))),
                             int(round(math.degrees(th[i]))) % 360],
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


@torch.no_grad()
def raster_one(sh, s, W, H):
    """bbox + coverage crop (numpy) of one JSON shape at scale s; textures via the GPU sampler."""
    if not sh.get("vinyl") or kind_of(sh["vinyl"]) == 0:
        return lo.rasterize(sh, s, W, H)
    cx, cy, rx, ry, rot = (float(v) for v in sh["data"][:5])
    th = math.radians(rot); c_, s_ = abs(math.cos(th)), abs(math.sin(th))
    ex, ey = (rx * c_ + ry * s_) * s + 1, (rx * s_ + ry * c_) * s + 1
    x0, x1 = max(0, int(cx * s - ex)), min(W, int(cx * s + ex) + 2)
    y0, y1 = max(0, int(cy * s - ey)), min(H, int(cy * s + ey) + 2)
    if x0 >= x1 or y0 >= y1:
        return None
    X = ((torch.arange(x0, x1, device=DEV, dtype=torch.float32) + 0.5) / s)[None, :].expand(y1 - y0, x1 - x0)
    Y = ((torch.arange(y0, y1, device=DEV, dtype=torch.float32) + 0.5) / s)[:, None].expand(y1 - y0, x1 - x0)
    t = lambda v: torch.tensor([v], device=DEV, dtype=torch.float32)
    cov = coverage(t(cx), t(cy), t(rx), t(ry), t(th), X, Y, 1 / s, 0.5,
                   torch.tensor([kind_of(sh["vinyl"])], device=DEV))[0].cpu().numpy()
    if cov.max() <= 0.01:
        return None
    return (y0, y1, x0, x1), cov.astype(np.float32)


def darken_json_lines(js):
    for sh in js:
        if str(sh.get("vinyl", "")).startswith("PrimitivesA_Lineart_"):
            m = max(sh["color"][:3]) / 255
            if m > LINE_MAX_VALUE:
                sh["color"] = [int(round(c * LINE_MAX_VALUE / m)) for c in sh["color"][:3]] + [sh["color"][3]]
    return js


def prune(shapes_json, target_np, wmap_np, bg, canvas_px, n_keep, work=560, log=print):
    """Exact-cost pruning + colour refit, reusing livery_optimizer on a numpy raster."""
    s = work / canvas_px
    H = W = work
    if ENGINE[0]:
        ref = np.asarray(Image.fromarray((target_np * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS), np.float32) / 255
        wm = np.asarray(Image.fromarray(wmap_np).resize((W, H), Image.BILINEAR), np.float32)
        out = [{**shapes_json[i], "color": [int(round(float(v) * 255)) for v in c] + [int(shapes_json[i]["color"][3])]}
               for i, c in cpu_engine.prune(sys.modules[__name__], shapes_json, ref, wm, bg, canvas_px, n_keep, FLAT["pal"] is None)]
        log(f"  pruned {len(shapes_json)} -> {len(out)}")
        return darken_json_lines(out)
    layers = []
    for idx, sh in enumerate(shapes_json):
        r = raster_one(sh, s, W, H)
        if r is None:
            continue
        bb, cov = r
        layers.append(lo.Layer(idx, sh, bb, cov * (sh["color"][3] / 255.0), np.array(sh["color"][:3], np.float32) / 255))
    bgimg = np.broadcast_to(np.asarray(bg, np.float32), (H, W, 3)).copy()
    ref = np.asarray(Image.fromarray((target_np * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS), np.float32) / 255
    wm = np.asarray(Image.fromarray(wmap_np).resize((W, H), Image.BILINEAR), np.float32)
    lo.optimize(layers, bgimg, ref, wm, n_keep, float("inf"), 0.01, FLAT["pal"] is None, lambda m: None)
    out = []
    for ly in layers:
        sh = dict(ly.shape)
        sh["color"] = [int(round(float(v) * 255)) for v in ly.col] + [int(sh["color"][3])]
        out.append(sh)
    log(f"  pruned {len(shapes_json)} -> {len(out)}")
    return darken_json_lines(out)


def score(img, target, wmap, alpha, faces, canvas_px):
    """PSNR: whole image, object only (alpha>0.5), face boxes."""
    def ps(a, b, m=None):
        d = ((a - b) ** 2).mean(-1)
        e = d.mean() if m is None else d[m].mean()
        return 10 * math.log10(1 / max(e, 1e-12))
    s = img.shape[0] / canvas_px
    r = {"all": ps(img, target), "object": ps(img, target, alpha > 0.5)}
    if faces:
        m = np.zeros(alpha.shape, bool)
        for (x0, y0, x1, y1) in faces:
            m[max(0, int(y0 * s)):max(0, int(y1 * s)), max(0, int(x0 * s)):max(0, int(x1 * s))] = True
        r["face"] = ps(img, target, m)
    return r


def masks_to_json(masks):
    """Game format: {"type":16, "data":[...], "mask":true} (+ "vinyl" for square/triangle), no colour."""
    out = []
    for m in to_json_shapes(masks):
        m.pop("color", None); m.pop("score", None)
        m["mask"] = True
        out.append(m)
    return out


def json_stack(shapes_json):
    """-> (Shapes of the paint layers, Shapes of the masks or None, mask_at). Masks must form one block."""
    layers, mks = split_masks(shapes_json)
    at = next((i for i, s_ in enumerate(shapes_json) if s_.get("mask")), len(shapes_json))
    return Shapes(**from_json_shapes(layers)), (Shapes(**from_json_shapes(mks)) if mks else None), at


@torch.no_grad()
def render_json(shapes_json, box, size, soft):
    """Transparent render of a JSON layer list in game order; masks may form several blocks (each erases everything
    below it). -> premultiplied rgb [3,h,w], transmittance [h,w]."""
    if ENGINE[0]:
        return cpu_engine.render_json(sys.modules[__name__], shapes_json, box, size, soft)
    P, T = torch.zeros((3, *size), device=DEV), torch.ones(size, device=DEV)
    i = 0
    while i < len(shapes_json):
        m = bool(shapes_json[i].get("mask"))
        j = i
        while j < len(shapes_json) and bool(shapes_json[j].get("mask")) == m:
            j += 1
        blk = Shapes(**from_json_shapes(shapes_json[i:j]))
        if m:
            P, T = apply_masks(P, T, blk, box, size, soft)
        else:
            Pb, Tb = render(blk, None, box, size, soft)
            P, T = Pb + Tb[None] * P, Tb * T
        i = j
    return P, T


def split_masks(shapes_json):
    return [s for s in shapes_json if not s.get("mask")], [s for s in shapes_json if s.get("mask")]


@torch.no_grad()
def render_np(shapes_json, bg, canvas_px, size):
    P, Tr = render_json(shapes_json, (0, 0, canvas_px, canvas_px), (size, size), 0.35)
    img = P + Tr[None] * torch.as_tensor(bg, device=DEV, dtype=torch.float32)[:, None, None]
    return img.permute(1, 2, 0).cpu().numpy()


# ------------------------------------------------------------------ main

def probe_device():
    """'cuda <name>' if the graphics card really runs our kernels, else 'cpu' (none / not NVIDIA / too old)."""
    if not torch.cuda.is_available():
        return "cpu"
    try:
        x = torch.ones(256, device="cuda")
        float((x * 2).sum())
        return "cuda " + torch.cuda.get_device_name(0)
    except Exception:
        return "cpu"


def main(argv=None):
    if "--probe" in (sys.argv[1:] if argv is None else argv):   # quick hardware check for the window
        print("probe engine " + ("yes" if cpu_engine.available() else "no"))
        print("probe gpu " + ("yes" if probe_device() != "cpu" else "no"), flush=True)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("-n", "--layers", type=int, default=900)
    ap.add_argument("-o", "--output")
    ap.add_argument("--canvas", type=int, default=1400)
    ap.add_argument("--bg", default="64,40,40", help="background RGB the livery will sit on")
    ap.add_argument("--face", action="append", default=[],
                    help="quality zone x0,y0,x1,y1 in canvas px, or ellipse:x0,y0,x1,y1 (repeatable)")
    ap.add_argument("--face-weight", type=float, default=8.0)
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
    ap.add_argument("--overshoot", type=float, default=1.35, help="greedy places N*overshoot, then prunes to N")
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--res", type=int, default=512, help="joint optimisation raster")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spill-penalty", type=float, default=1.0, help="greedy: extra cost of painting transparent pixels")
    ap.add_argument("--greedy-res", type=int, default=256)
    ap.add_argument("--greedy-batch", type=int, default=512)
    ap.add_argument("--greedy-rounds", type=int, default=2)
    ap.add_argument("--line-max-value", type=float, default=0.4, help="brightest channel allowed for line colours (ink)")
    ap.add_argument("--no-lines-in-zones", action="store_true", help="do not start lines inside quality zones")
    ap.add_argument("--max-line-share", type=float, default=0.3, help="lines may take at most this share of the layers")
    ap.add_argument("--shapes", default="ellipse", help="ellipse | ellipse,rect | ellipse,rect,tri | ...,line (analytic shapes; line = Lineart_1 stroke)")
    ap.add_argument("--assets", default=str(Path(__file__).parent / "data" / "textures"),
                    help="sticker textures root (square, triangle and line-art textures)")
    ap.add_argument("--catalog", default=str(Path(__file__).parent / "data" / "vinyl_catalog.json"))
    ap.add_argument("--flat-colors", type=float, default=None, metavar="MERGE",
                    help="flat-colour mode: opaque layers in the picture's own palette; MERGE 0..100 = how strongly similar colours are merged")
    ap.add_argument("--stack-dump", help="file for periodic stack dumps (diagnosing a stuck run)")
    ap.add_argument("--no-engine", action="store_true", help="processor: use PyTorch instead of the fast engine")
    ap.add_argument("--checkpoint", help="file for the recovery point (rewritten as the run goes on)")
    ap.add_argument("--resume", action="store_true", help="continue from the --checkpoint file (same other options!)")
    ap.add_argument("--live", help="file for pictures of the unfinished work (rewritten about once a second)")
    ap.add_argument("--no-background", action="store_true", help="full speed: don't yield to other programs")
    ap.add_argument("--device", choices=("auto", "cpu"), default="auto", help="cpu = ignore the graphics card")
    args = ap.parse_args(argv)
    global DEV
    if args.device == "cpu":
        DEV = "cpu"
    if args.stack_dump:   # every 3 minutes write where the program currently is (cheap; shows the spot if it hangs)
        import faulthandler
        dump = open(args.stack_dump, "a" if args.resume else "w", encoding="utf-8")
        faulthandler.enable(file=dump)   # a hard crash (driver / access violation) also writes where it happened
        faulthandler.dump_traceback_later(180, repeat=True, file=dump)
    log = lambda m: print(m, flush=True)
    t0 = time.time()
    if not args.no_background:
        background_mode(log)
    ck = Checkpoint(args.checkpoint, log)
    LIVE["path"] = args.live
    R = Checkpoint.load(args.checkpoint, log) if args.resume and args.checkpoint else None
    stage = R["stage"] if R else None       # None | greedy | joint#1 | joint#2 | analyze
    if R:
        log(f"resumed from the recovery point: {stage}")
    global LINE_MAX_VALUE
    LINE_MAX_VALUE = args.line_max_value
    LOW_STRENGTH[0] = min(1.0, max(0.1, args.low_strength))
    extra = [{"rect": "Primitives/kvadrat_1", "tri": "Primitives/treugolnik_1", "line": "LINES"}[k.strip()]
             for k in args.shapes.split(",") if k.strip() in ("rect", "tri", "line")]
    if "LINES" in extra:
        extra = [x for x in extra if x != "LINES"] + LINE_PATHS
    if extra:
        load_bank(args.assets, args.catalog, extra)
        log(f"shapes: ellipse + {', '.join(p_.split('/')[-1] for p_ in extra)}")
    ENGINE[0] = DEV == "cpu" and not args.no_engine and cpu_engine.supported(sys.modules[__name__]) and cpu_engine.available()
    if ENGINE[0]:
        log(f"processor engine: {cpu_engine.THREADS} threads")
        if args.checkpoint:
            cpu_engine.TMP[0] = str(Path(args.checkpoint).resolve().parent)
    if DEV == "cpu" and not ENGINE[0]:   # no usable graphics card, no engine: never run the GPU presets here (hours) - cap them to the CPU preset
        changed = [k for k, v in CPU_LIGHT.items() if getattr(args, k) > v]
        for k in changed:
            setattr(args, k, CPU_LIGHT[k])
        if changed:
            log("CPU mode: light settings (" + ", ".join(f"{k}={CPU_LIGHT[k]}" for k in changed) + ")")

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
    if args.flat_colors is not None:   # flat colours: palette + the target snapped to it (no in-between shades)
        global A_MAX
        A_MAX = 1.0
        palette = fpal.extract_palette(straight, alpha, fpal.merge_tol(args.flat_colors))
        straight = fpal.snap(straight, palette, alpha=alpha)
        target = straight * alpha[..., None] + np.asarray(bg, np.float32) * (1 - alpha[..., None])
        FLAT["pal"] = torch.as_tensor(palette, device=DEV)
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
    wmap_t = torch.as_tensor(wmap, device=DEV)
    prem = straight * alpha[..., None]
    target_t = torch.as_tensor(np.concatenate([prem, alpha[..., None]], -1), device=DEV).permute(2, 0, 1).contiguous()
    greedy_target = [(prem, [0.0, 0.0, 0.0]), (prem + (1 - alpha[..., None]), [1.0, 1.0, 1.0])]
    opt_bg = None
    # pruning works on one backdrop: pick a colour far from the figure so spill is expensive there
    prune_bg = list(np.clip(1 - straight[alpha > 0.5].mean(0), 0, 1)) if (alpha > 0.5).any() else [1.0, 0.0, 1.0]
    prune_target = straight * alpha[..., None] + np.asarray(prune_bg, np.float32) * (1 - alpha[..., None])
    log(f"device {DEV}, canvas {P}, faces {faces}")
    if len(zone_crops(faces)) < len(faces):
        log(f"quality zones: {len(faces)} -> {len(zone_crops(faces))} close-ups (overlapping ones merged - faster)")
    if DEV == "cuda":
        free, total = torch.cuda.mem_get_info()
        log(f"video memory free {free / 2**30:.1f} of {total / 2**30:.1f} GB")
        _VRAM["log"] = log
        vram_check(force=True)

    masks, n_base = None, None
    if R:
        masks, n_shapes = unpack_shapes(R["masks"]), R["n_shapes"]
    elif n_masks:   # masks first: shapes may then paint straight across holes, the masks cut them out
        log(f"holes / notches: {100 * hole.mean():.1f}% of the canvas")
        masks = place_masks(None, alpha, wmap, P, n_masks - n_post, hole=hole, damage=args.mask_damage, min_gain=4.0, log=log)
        n_shapes = args.layers - (len(masks) if masks is not None else 0) - n_post
    ck.common = {"masks": pack_shapes(masks), "n_shapes": n_shapes}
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
    gk = dict(res=gres, batch=args.greedy_batch, rounds=args.greedy_rounds, seed=args.seed, log=log, ellipse_share=share,
              lows=lows, outline=outline, no_line_zones=faces if args.no_lines_in_zones else (), faces=faces)
    nb = int(n0 * args.mask_base) if masks is not None else 0
    if stage in (None, "greedy"):
        Rg = {R["part"]: R["greedy"]} if stage == "greedy" else {}
        if masks is None:
            p = greedy(greedy_target, wg / wg.mean(), bg, n0, P, max_lines=int(args.max_line_share * args.layers),
                       ck=ck, part="all", resume=Rg.get("all"), **gk)
        else:
            # base layers paint the silhouette straight across the holes (free there), then the masks cut the holes,
            # then the detail layers go on top of the masks (they are not cut, so they also repair mask edges)
            log(f"  base layers under the masks: {nb}")
            as_lists = lambda d: {k: v.tolist() for k, v in d.items()}
            if "detail" in Rg:
                pb = {k: np.array(v) for k, v in R["base"].items()}
            else:
                pb = greedy(greedy_target, wg / wg.mean(), bg, nb, P, max_lines=0, ck=ck, part="base", resume=Rg.get("base"), **gk)
            ck.common["base"] = as_lists(pb)
            with torch.no_grad():
                Pb, Tb = render_stack(Shapes(**pb), masks, None, (0, 0, P, P), (gres, gres), 0.5)
            start = [Pb + Tb[None] * torch.as_tensor(b_, device=DEV, dtype=torch.float32)[:, None, None] for _, b_ in greedy_target]
            wd = (wmap * (1 + (args.spill_penalty - 1) * (alpha < 0.5))).astype(np.float32)
            pd = greedy(greedy_target, wd / wd.mean(), bg, n0 - nb, P, max_lines=int(args.max_line_share * args.layers), start=start,
                        ck=ck, part="detail", resume=Rg.get("detail"), **gk)
            p = {k: np.concatenate([np.asarray(pb[k]), np.asarray(pd[k])]) for k in pb}
            ck.common.pop("base")
        shapes = Shapes(**p)
    else:
        shapes = unpack_shapes(R.get("shapes"))
    if stage in (None, "greedy", "joint#1"):
        n_base = nb if masks is not None else None
        joint_opt(shapes, target_t, wmap_t, opt_bg, P, faces, args.iters, args.res, 384, log=log, tag="#1", masks=masks, mask_at=n_base,
                  ck=ck, resume=R if stage == "joint#1" else None)
    again = False
    if stage == "joint#2":
        n_base, post, again = R["n_base"], R["post"], True
    elif stage == "analyze":       # the main result is already saved, only the smaller variants are left
        js, post = R["js"], R["post"]
    else:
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
            with torch.no_grad():
                _, Trp = render_json(stack, (0, 0, P, P), (256, 256), 0.4)
            pm = place_masks(None, alpha, wmap, P, n_post, damage=args.mask_damage * 2, min_gain=4.0, log=log, painted_tr=Trp)
            post = masks_to_json(pm) if pm is not None else []
            n_shapes += n_post - len(post)
        if len(js) > n_shapes:
            js = prune(js, prune_target, masked_weights(wmap, masks, P, alpha=alpha), prune_bg, P, n_shapes, log=log)
            if n_base is not None:
                n_base = sum(1 for sh in js if sh.get("_b"))
            shapes = Shapes(**from_json_shapes(js))
            again = True
    if again:
        ck.common.update(n_base=n_base, post=post)
        LIVE["over"] = post
        joint_opt(shapes, target_t, wmap_t, opt_bg, P, faces, args.iters // 3, args.res, 384, lr=0.5, log=log, tag="#2", masks=masks, mask_at=n_base,
                  ck=ck, resume=R if stage == "joint#2" else None)
        js = to_json_shapes(shapes)
    out = Path(args.output or Path(args.source).with_suffix(f".gen{args.layers}.json"))
    pbg = [float(v) / 255 for v in args.preview_bg.split(",")]
    if stage != "analyze":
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
        ck.common = {"masks": None, "n_shapes": n_shapes, "js": js, "post": post}
        analyze(js, levels, args.analyze_tol, out,
                (straight_orig, alpha, faces, P, wmap, target_t, wmap_t, prune_target, prune_bg, args.res, pbg, lows), log=log,
                n_top=len(post), ck=ck, resume=R if stage == "analyze" else None)
        log(f"total {time.time() - t0:.0f}s")


def analyze(js, levels, tol, out, ctx, log=print, n_top=0, ck=None, resume=None):
    """Quality vs layer count: prune the finished livery step by step (+ short re-optimisation).
    n_top: clean-up masks at the very end of js - they stay on top of every pruned variant."""
    straight, alpha, faces, P, wmap, target_t, wmap_t, prune_target, prune_bg, res, pbg, lows = ctx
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
    if resume is not None:
        rows += [tuple(r) for r in resume["rows"]]
        if resume["cur"] is not None:       # masks are polished together with every variant: keep them too
            cur, msh = resume["cur"], unpack_shapes(resume["msh"])
    done = {n for n, _, _ in rows}

    def remember():
        if ck is not None:
            ck.save("analyze", rows=[(n, {k: float(v) for k, v in sc.items()}, j) for n, sc, j in rows[1:]],
                    cur=cur if len(rows) > 1 else None, msh=pack_shapes(msh))
    remember()
    for n in sorted([l for l in levels if l < rows[0][0] and l not in done], reverse=True):
        cur = prune(cur, prune_target, wpr, prune_bg, P, max(1, n - len(mks) - len(top)), log=lambda m: None)
        nb = sum(1 for sh_ in cur if sh_.get("_b"))
        sh = Shapes(**from_json_shapes(cur))
        joint_opt(sh, target_t, wmap_t, None, P, faces, 150, res, 384, lr=0.3, log=lambda m: None, tag="#a",
                  masks=msh, mask_at=nb if msh is not None else None)
        cur = to_json_shapes(sh)
        for i, sh_ in enumerate(cur):
            sh_["_b"] = i < nb
        clean = [{k: v for k, v in sh_.items() if k != "_b"} for sh_ in cur]
        full = clean[:nb] + (masks_to_json(msh) if msh is not None else []) + clean[nb:] + top
        rows.append((n, score_transparent(full, straight, alpha, faces, P, lows=lows), full))
        remember()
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
    main()
