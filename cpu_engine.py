"""
Bridge to engine/LiveryEngine.exe - the engine that does the heavy work on all processor cores: greedy(), place_masks(),
joint_opt(), prune(), render(). Arrays travel through small binary files in a temp folder; the engine is a separate
program without any libraries of its own. `g` = the livery_gen module (sticker bank, constants).
"""
from __future__ import annotations

import os
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXE = next((p for p in (HERE / "LiveryEngine.exe", HERE / "engine" / "bin" / "LiveryEngine.exe") if p.exists()), None)
# a short search on purpose: a longer one crowds the layers into the quality zones, the rest of the picture suffers
GREEDY = {"islands": 12, "tries": 16, "climb": 40}
THREADS = max(1, (os.cpu_count() or 2) - 1)
TMP = [None]        # folder for the exchange files (None = the system one)


def available():
    """The engine exists and really starts here (an antivirus may block it)."""
    if EXE is None or os.name != "nt":
        return False
    try:
        return subprocess.run([str(EXE)], capture_output=True, text=True, timeout=20,
                              creationflags=subprocess.CREATE_NO_WINDOW).stdout.startswith("engine 1")
    except (OSError, subprocess.SubprocessError):
        return False


def _run(job, arrays, log, live=()):
    arrays = {"job": np.array([job, THREADS], np.int32), **arrays}
    with tempfile.TemporaryDirectory(prefix="livery_", dir=TMP[0]) as d:
        src, dst = os.path.join(d, "job.bin"), os.path.join(d, "result.bin")
        with open(src, "wb") as f:
            f.write(struct.pack("<i", len(arrays)))
            for k, v in arrays.items():
                v = np.asarray(v)
                v = v.astype(np.int32 if v.dtype.kind in "iub" else np.float32).ravel()
                f.write(struct.pack("<i", len(k)) + k.encode() + struct.pack("<ii", int(v.dtype == np.int32), len(v)))
                f.write(v.tobytes())
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        p = subprocess.Popen([str(EXE), src, dst, *live], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, creationflags=flags)
        tail = []
        for line in p.stdout:
            tail = (tail + [line.rstrip()])[-8:]
            log(line.rstrip())
        if p.wait() != 0:
            raise RuntimeError("the processor engine failed: " + " | ".join(tail))
        raw = Path(dst).read_bytes()
    out, at = {}, 4
    for _ in range(struct.unpack_from("<i", raw, 0)[0]):
        n = struct.unpack_from("<i", raw, at)[0]
        name = raw[at + 4:at + 4 + n].decode()
        ints, size = struct.unpack_from("<ii", raw, at + 4 + n)
        at += 12 + n
        out[name] = np.frombuffer(raw, np.int32 if ints else np.float32, size, at).copy()
        at += size * 4
    return out


def _bank(g):
    b = g.BANK
    return {"bank_type": np.array(b["type"], np.int32), "bank_ext": np.array(b["ext"], np.float32), "bank_arc": np.array(b["arc"], np.float32),
            "bank_line": np.array([p in g.LINE_PATHS for p in b["paths"]], np.int32),
            "consts": np.array([g.LINE_T, g.TRI_APEX_V, g.TRI_BASE_V, g.ARC_T, g.LINE_MAX_RATIO, g.LINE_MAX_THICK, g.LINE_MAX_VALUE], np.float32)}


def _stack(g, js):
    """Finished layers and masks (game format) -> parameters for the engine's renderer, kinds, mask flags."""
    d = g.from_json_shapes(js)
    mask = np.array([bool(s.get("mask")) for s in js], np.int32)
    a = np.where(mask, 1.0, np.clip(d["a"], g.A_MIN + 0.002 * (g.A_MAX - g.A_MIN), g.A_MAX - 0.002 * (g.A_MAX - g.A_MIN)))   # like Shapes()
    p = np.concatenate([np.stack([d["cx"], d["cy"], np.maximum(d["rx"], 0.6), np.maximum(d["ry"], 0.6), d["th"]], 1),
                        np.clip(d["col"], 0.002, 0.998), a[:, None]], 1)
    return p, d["kind"].astype(np.int32), mask


def _live(g):
    """Extra arrays and argument for polishing: it shows the unfinished work in the window."""
    if not g.LIVE["path"]:
        return {}, ()
    js = g.LIVE["over"]
    p, kind, mask = _stack(g, js) if js else (np.zeros(0, np.float32), np.zeros(0, np.int32), np.zeros(0, np.int32))
    return {"over": p, "over_kind": kind, "over_mask": mask}, (str(g.LIVE["path"]),)


def greedy(g, target, wmap, n_shapes, canvas_px, res=256, seed=0, log=print, ellipse_share=0.3, per_step=4, lows=(),
           outline=None, max_lines=None, no_line_zones=(), faces=(), start=None):
    """target: [(the picture over a backdrop [h,w,3], the backdrop colour), ...]; start: what is already painted over each of them."""
    from PIL import Image
    ts = [np.asarray(Image.fromarray((np.clip(t, 0, 1) * 255).astype(np.uint8)).resize((res, res), Image.BILINEAR), np.float32).transpose(2, 0, 1) / 255
          for t, _ in target]
    if start is not None:
        cs = start
    else:
        cs = [np.broadcast_to(np.asarray(b, np.float32)[:, None, None], (3, res, res)) for _, b in target]
    strong = g.strong_lows(lows)
    m = int(round(res * g.FRAME["greedy"])) if g.FRAME["on"] else 0       # the strip around the picture that must stay clean
    k = res / canvas_px
    low = g.effective_masks((res, res), faces, strong, k, False)[1] > 0.5 if strong else np.zeros(0, bool)
    noline = g.effective_masks((res, res), no_line_zones, lows, k, False)[0] > 0.5 if no_line_zones else np.zeros(0, bool)
    lines = [i for i, p in enumerate(g.BANK["paths"]) if p in g.LINE_PATHS]
    fams = [[i] for i in range(1, len(g.BANK["paths"])) if i not in lines] + ([lines] if lines else [])
    ol = np.zeros(0, np.float32)
    if outline is not None:         # points on the picture's ink lines + their direction
        ow, oth = (v.ravel() for v in outline)
        rng = np.random.default_rng(seed)
        idx = np.searchsorted(np.cumsum(ow, dtype=np.float64), rng.random(20000) * float(ow.sum(dtype=np.float64)))
        idx = np.minimum(idx, len(ow) - 1)
        ol = np.stack([idx % canvas_px + 0.5, idx // canvas_px + 0.5, oth[idx]], 1)
    pal, maps = np.zeros(0, np.float32), np.zeros(0, np.float32)
    if g.FLAT["pal"] is not None:
        pal = g.FLAT["pal"]
        maps = g.area(g.FLAT["onehot"], (res, res))
    w, target_, canvas_, low, noline = g.area(wmap, (res, res)), np.stack(ts), np.stack(cs), low.astype(np.int32), noline.astype(np.int32)
    M = m / k
    if m:
        around = lambda a, v: np.pad(a, [(0, 0)] * (a.ndim - 2) + [(m, m), (m, m)], constant_values=v)
        back = [np.broadcast_to(np.asarray(b, np.float32)[:, None, None], (3, res + 2 * m, res + 2 * m)) for _, b in target]
        inside = around(np.ones((res, res), bool), False)
        target_ = np.where(inside, around(target_, 0), np.stack(back))
        if start is None:           # a given start already includes the strip
            canvas_ = np.where(inside, around(canvas_, 0), np.stack(back))
        w = around(w, g.FRAME["weight"] * float(np.median(w)))
        low, noline, maps = (around(a, 0) if a.size else a for a in (low, noline, maps))
        ol = ol + np.array([M, M, 0], np.float32) if ol.size else ol
        res, canvas_px = res + 2 * m, canvas_px + 2 * M
    r = _run(0, {**_bank(g), "ints": np.array([res, n_shapes, GREEDY["islands"], GREEDY["tries"], GREEDY["climb"], per_step,
                                               10 ** 9 if max_lines is None else max_lines, seed], np.int32),
                 "floats": np.array([canvas_px, ellipse_share], np.float32), "target": target_, "canvas": canvas_,
                 "weight": w, "low": low, "noline": noline, "outline": ol,
                 "fams": np.array([k_ for f in fams for k_ in f], np.int32),
                 "famstart": np.cumsum([0] + [len(f) for f in fams]).astype(np.int32), "pal": pal, "palmaps": maps}, log)
    r["col"] = r["col"].reshape(-1, 3)
    if m:
        r["cx"], r["cy"] = r["cx"] - M, r["cy"] - M
    n = np.bincount(r["kind"], minlength=len(g.BANK["paths"]))
    log("  greedy shape usage: " + ", ".join(f"{g.BANK['paths'][i].split('/')[-1]}={c}" for i, c in sorted(enumerate(n), key=lambda x: -x[1]) if c))
    return r


def _pack(s, flat, mask=False):
    col, al = s.values()[5:7] if flat and not mask else (s.col, s.al)
    return np.concatenate([np.stack([s.cx, s.cy, s.lrx, s.lry, s.th], 1), col, al[:, None]], 1)


def joint_opt(g, shapes, target, wmap, canvas_px, faces, iters, res, face_res, lr=1.0, log=print, tag="", masks=None, mask_at=None):
    """Polish all layers (and masks, which sit above the first mask_at layers) together; `shapes` and `masks` are updated.
    target [4,h,w] = premultiplied colour + alpha, wmap [h,w]."""
    flat = g.FLAT["pal"] is not None
    n, nm = len(shapes), len(masks) if masks is not None else 0
    at = min(mask_at, n) if mask_at is not None and nm else n
    p, kind = _pack(shapes, flat), shapes.kind
    if nm:
        p = np.concatenate([p[:at], _pack(masks, flat, True), p[at:]])
        kind = np.concatenate([kind[:at], masks.kind, kind[at:]])
    job = {}

    def view(box, size, t, w, share):
        k = len(job) // 3
        job[f"view{k}"] = np.array([*size, *box, share], np.float32)
        job[f"target{k}"] = g.area(t, size)
        job[f"weight{k}"] = g.area(w, size)
    view((0, 0, canvas_px, canvas_px), (res, res), target, wmap, 1.0)
    for box, size, (X0, Y0, X1, Y1) in g.crop_views(faces, canvas_px, target.shape[-1], face_res):
        view(box, size, target[:, Y0:Y1, X0:X1], wmap[Y0:Y1, X0:X1], 0.5)
    if g.FRAME["on"]:        # everything around the picture: transparent, the picture itself doesn't count here
        s, q = g.FRAME["size"], g.FRAME["size"] // 6
        w = np.full((s, s), g.FRAME["weight"] * float(np.median(wmap)), np.float32)
        w[q:-q, q:-q] = 0
        M = canvas_px / 4
        view((-M, -M, canvas_px + M, canvas_px + M), (s, s), np.zeros((4, s, s), np.float32), w, 1.5 ** 2)
    extra, live = _live(g)
    r = _run(1, {**_bank(g), **job, **extra, "ints": np.array([n, nm, at, iters, flat, not tag.startswith(("#1", "#2")), ord(tag[-1]) if tag else 48], np.int32),
                 "floats": np.array([canvas_px, lr, g.A_MIN, g.A_MAX], np.float32), "params": p, "kind": kind,
                 "mask_box": _mask_box(g, canvas_px)}, log, live)["params"].reshape(-1, 9)
    parts = [(shapes, np.concatenate([r[:at], r[at + nm:]]), not flat)] + ([(masks, r[at:at + nm], False)] if nm else [])
    for s, v, colours in parts:
        s.cx, s.cy, s.lrx, s.lry, s.th = (v[:, i].copy() for i in range(5))
        if colours:
            s.col, s.al = v[:, 5:8].copy(), v[:, 8].copy()
    return shapes


def prune(g, shapes_json, target, wmap, bg, canvas_px, n_keep, refit, frac=0.01):
    """target [s,s,3], wmap [s,s] already at the working size. -> [(index, rgb 0..1)] of the layers that stay."""
    d = g.from_json_shapes(shapes_json)
    p = np.concatenate([np.stack([d["cx"], d["cy"], d["rx"], d["ry"], d["th"]], 1), d["col"], d["a"][:, None]], 1)
    s = target.shape[0]
    r = _run(2, {**_bank(g), "ints": np.array([s, len(p), n_keep, refit], np.int32), "floats": np.array([canvas_px, frac], np.float32),
                 "bg": np.broadcast_to(np.asarray(bg, np.float32), target.shape), "target": target, "weight": wmap,
                 "params": p, "kind": d["kind"].astype(np.int32)}, print)
    return list(zip(r["id"].tolist(), r["col"].reshape(-1, 3)))


def _mask_box(g, canvas_px):
    """Masks stay inside this box (x0, y0, x1, y1): the figure and a little around it."""
    return np.array(g.MASK_BOX or (0, 0, canvas_px, canvas_px), np.float32)


def place_masks(g, good, bad, canvas_px, n_masks, seed, min_gain, min_size):
    """good / bad [res, res]: what the masks should erase and what they must not touch. -> shapes, share of `good` erased."""
    res, total = good.shape[0], float(good.sum())
    kinds = [0] + [g.kind_of_path(p) for p in g.MASK_SHAPES if g.kind_of_path(p) is not None]
    r = _run(3, {**_bank(g), "ints": np.array([res, n_masks, 48, 60, 300, seed], np.int32),
                 "floats": np.array([canvas_px, min_gain, min_size], np.float32), "good": good, "bad": bad, "mask_box": _mask_box(g, canvas_px),
                 "kinds": np.array(kinds, np.int32)}, print)
    return {k: r[k] for k in ("cx", "cy", "rx", "ry", "th", "kind")}, 1 - float(r["good"].sum()) / max(total, 1e-9)


def _render(g, p, kind, mask, box, size, soft):
    h, w = size
    r = _run(4, {**_bank(g), "ints": np.array([h, w, len(p)], np.int32),
                 "floats": np.array([box[0], box[1], (box[2] - box[0]) / w, (box[3] - box[1]) / h, soft], np.float32),
                 "params": p, "kind": kind, "mask": mask}, print)
    return r["rgb"].reshape(3, h, w), r["tr"].reshape(h, w)


def render(g, stacks, box, size, soft, solid=False):
    """stacks: [(Shapes, are they masks), ...] bottom -> top, in the window box=(x0, y0, x1, y1), size=(h, w).
    -> premultiplied colour [3,h,w], transmittance [h,w] (1 = untouched). solid: ignore the layers' transparency."""
    p = [np.stack(s.values()[:5], 1) for s, _ in stacks]
    a = [np.ones(len(s)) if m or solid else s.values()[6] for s, m in stacks]
    p = np.concatenate([np.concatenate([v, s.values()[5], b[:, None]], 1) for v, b, (s, _) in zip(p, a, stacks)])
    return _render(g, p, np.concatenate([s.kind for s, _ in stacks]), np.concatenate([np.full(len(s), int(m), np.int32) for s, m in stacks]), box, size, soft)


def render_json(g, shapes_json, box, size, soft):
    """The same for finished layers and masks in the game format."""
    return _render(g, *_stack(g, shapes_json), box, size, soft)
