"""
Flat-colour mode: find the few flat colours of a picture and snap every pixel to them.

The palette is built only from "flat" pixels (uniform 3x3 neighbourhood), so anti-aliased edges and upscaler noise
do not become colours of their own. Colours closer than `tol` (CIE Lab delta E) are merged; the user controls tol
with one slider ("merge similar colours"). numpy only: used by the generator and by the window for a live preview.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def merge_tol(strength):
    """Slider 0..100 % -> delta E (Lab) under which two colours count as one."""
    return 4.0 + 0.36 * float(np.clip(strength, 0, 100))


def to_lab(rgb):
    """sRGB 0..1 [...,3] -> CIE Lab (D65)."""
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]], np.float32)
    xyz = xyz / np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _cluster(px, tol):
    """Greedy clustering of colours px [N,3] in Lab (biggest 5-bit bins first) -> centres [K,3], counts [K]."""
    q = np.clip((px * 31 + 0.5).astype(np.int32), 0, 31)
    b = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    cnt = np.bincount(b, minlength=32768).astype(np.float64)
    sums = np.stack([np.bincount(b, px[:, c], minlength=32768) for c in range(3)], -1)
    used = np.nonzero(cnt)[0]
    used = used[np.argsort(-cnt[used])]
    cent_rgb, cent_n = [], []
    for k in used:
        rgb = sums[k] / cnt[k]
        if cent_rgb:
            C = np.array(cent_rgb) / np.array(cent_n)[:, None]
            d = np.linalg.norm(to_lab(C.astype(np.float32)) - to_lab(rgb.astype(np.float32))[None], axis=1)
            j = int(d.argmin())
            if d[j] < tol:
                cent_rgb[j] = cent_rgb[j] + sums[k]; cent_n[j] += cnt[k]
                continue
        cent_rgb.append(sums[k].copy()); cent_n.append(cnt[k])
    return np.array(cent_rgb) / np.array(cent_n)[:, None], np.array(cent_n)


def _merge(C, n, tol):
    """Merge centres that ended up closer than tol."""
    while len(C) > 1:
        L = to_lab(C.astype(np.float32))
        d = np.linalg.norm(L[:, None] - L[None], axis=-1) + np.eye(len(C)) * 1e9
        i, j = np.unravel_index(d.argmin(), d.shape)
        if d[i, j] >= tol:
            break
        C[i] = (C[i] * n[i] + C[j] * n[j]) / (n[i] + n[j]); n[i] += n[j]
        C, n = np.delete(C, j, 0), np.delete(n, j)
    return C, n


def _box3(m):
    """Count of True in each 3x3 neighbourhood."""
    p = np.pad(m.astype(np.int32), 1)
    return sum(p[dy:dy + m.shape[0], dx:dx + m.shape[1]] for dy in range(3) for dx in range(3))


def extract_palette(straight, alpha, tol, work=600, min_share=0.0003, flat_thr=0.06):
    """straight [H,W,3] 0..1, alpha [H,W] -> palette [K,3] 0..1 (most used first).
    Pass 1: colours of flat areas. Pass 2: areas (not thin seams) that no palette colour explains, e.g. a small
    shaded eye, get their own colour."""
    h, w = alpha.shape
    s = min(1.0, work / max(h, w))
    size = (max(8, int(w * s)), max(8, int(h * s)))
    im = np.asarray(Image.fromarray((np.clip(straight, 0, 1) * 255).astype(np.uint8)).resize(size, Image.BOX), np.float32) / 255
    al = np.asarray(Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8)).resize(size, Image.BOX), np.float32) / 255
    # flat pixel: opaque, and its 3x3 neighbourhood differs by less than flat_thr in every channel
    pad = np.pad(im, ((1, 1), (1, 1), (0, 0)), mode="edge")
    lo_, hi_ = im.copy(), im.copy()
    for dy in range(3):
        for dx in range(3):
            n_ = pad[dy:dy + size[1], dx:dx + size[0]]
            lo_, hi_ = np.minimum(lo_, n_), np.maximum(hi_, n_)
    opaque = al > 0.9
    flat = opaque & ((hi_ - lo_).max(-1) < flat_thr)
    px = im[flat] if flat.sum() > 50 else im[al > 0.5]
    if len(px) == 0:
        return np.zeros((1, 3), np.float32)
    C, n = _merge(*_cluster(px, tol), tol)
    keep = n >= min_share * n.sum()
    if keep.any():
        C, n = C[keep], n[keep]
    # pass 2: unexplained areas, at least 3x3 px here (anti-aliased seams between colours are thinner)
    L = to_lab(im)
    dmin = np.sqrt(((L[..., None, :] - to_lab(C.astype(np.float32))[None, None]) ** 2).sum(-1)).min(-1)
    core = _box3(opaque & (dmin > tol)) == 9
    if core.sum() >= 6:
        C2, n2 = _merge(*_cluster(im[core], tol), tol)
        big = n2 >= max(6, 0.0002 * opaque.sum())
        if big.any():
            C, n = _merge(np.concatenate([C, C2[big]]), np.concatenate([n, n2[big]]), tol)
    order = np.argsort(-n)
    return np.clip(C[order], 0, 1).astype(np.float32)


def fill_edges(straight, alpha, solid=0.9, steps=6):
    """Semi-transparent edge pixels often carry a light 'matte' halo colour: give them the colour of their solid
    neighbours (grown inwards-out a few px), so the outline keeps the figure's own colour."""
    known = alpha >= solid
    if known.all() or not known.any():
        return straight
    col = np.where(known[..., None], straight, 0).astype(np.float32)
    k = known.astype(np.float32)
    for _ in range(steps):
        pc, pk = np.pad(col * k[..., None], ((1, 1), (1, 1), (0, 0))), np.pad(k, 1)
        s = sum(pc[dy:dy + col.shape[0], dx:dx + col.shape[1]] for dy in range(3) for dx in range(3))
        n = sum(pk[dy:dy + k.shape[0], dx:dx + k.shape[1]] for dy in range(3) for dx in range(3))
        grow = (k == 0) & (n > 0)
        col[grow] = s[grow] / n[grow][:, None]
        k = np.where(grow, 1.0, k)
    edge = (~known) & (k > 0) & (alpha > 0.02)
    out = straight.copy()
    out[edge] = col[edge]
    return out


def _antialias(x, idx, palette, h, w, skip):
    """Hard snapping turns a smooth edge into a staircase. A pixel on the border of two palette colours gets the mix
    of exactly those two that the original had there (no new shades inside the fills)."""
    out = palette[idx].astype(np.float32)
    i2 = idx.reshape(h, w)
    p = np.pad(i2, 1, mode="edge")
    nb = [p[dy:dy + h, dx:dx + w].reshape(-1) for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2))]
    b = np.zeros(h * w, bool)
    for n in nb:
        b |= n != idx
    b &= ~skip
    if not b.any():
        return out
    xb, Ci = x[b], palette[idx[b]]
    best_r = np.full(len(xb), np.inf, np.float32)
    best = Ci.copy()
    for n in nb:
        Cj = palette[n[b]]
        v = Cj - Ci
        vv = (v * v).sum(1)
        t = np.clip(((xb - Ci) * v).sum(1) / np.maximum(vv, 1e-6), 0, 1)
        mix = Ci + t[:, None] * v
        r = np.linalg.norm(xb - mix, axis=1)
        r[n[b] == idx[b]] = np.inf
        better = r < best_r
        best_r[better], best[better] = r[better], mix[better]
    use = best_r < 0.1               # the pixel really lies between the two colours (not some other shade)
    ob = out[b]
    ob[use] = best[use]
    out[b] = ob
    return out


def snap(straight, palette, chunk=262144, clean=None, alpha=None):
    """Every pixel -> nearest palette colour (Lab), then thin fringes are cleaned: a majority filter removes
    1-2 px lines of another colour (anti-aliasing / halo leftovers of downloaded art) that no layer could reproduce.
    clean: filter size in px (odd), default ~0.25 % of the picture, at least 3. alpha given: halo colours on
    semi-transparent edges are replaced by the figure's own first. Returns a new [H,W,3] array."""
    h, w = straight.shape[:2]
    if alpha is not None:
        straight = fill_edges(straight, alpha)
    flat = straight.reshape(-1, 3).astype(np.float32)
    P = to_lab(palette.astype(np.float32))
    idx = np.empty(len(flat), np.uint8)
    dist = np.empty((len(flat), len(palette)), np.float32)
    for i in range(0, len(flat), chunk):
        L = to_lab(flat[i:i + chunk])
        dist[i:i + chunk] = ((L[:, None, :] - P[None]) ** 2).sum(-1)
        idx[i:i + chunk] = dist[i:i + chunk].argmin(1)
    # next to the transparent background a colour survives at a pixel only if, around it, it forms a band at least ~2 px thick: thin halo / ringing
    # lines from upscalers (1-2 px) dissolve into the nearest colour that does, real outlines (>= 3 px) stay
    r = max(3, int(max(h, w) * 0.0025))
    need = 1.8 * (2 * r + 1)
    idx2 = idx.reshape(h, w)
    ok = np.zeros((h * w, len(palette)), bool)
    for k in range(len(palette)):
        m = (idx2 == k).astype(np.int32)
        if alpha is not None:
            m &= (alpha >= 0.5)
        c = np.pad(m, ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)
        ok[:, k] = ((c[2 * r + 1:, 2 * r + 1:] - c[:h, 2 * r + 1:] - c[2 * r + 1:, :w] + c[:h, :w]) >= need).reshape(-1)
    idx0 = idx.copy()
    if alpha is None:      # opaque picture: nothing to clean (thin lines inside the picture are wanted detail)
        return _antialias(flat, idx, palette, h, w, idx != idx0).reshape(h, w, 3)
    # only on the edge of the transparent background
    t = (alpha < 0.5).astype(np.int32)
    c = np.pad(t, ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)
    edge = ((c[2 * r + 1:, 2 * r + 1:] - c[:h, 2 * r + 1:] - c[2 * r + 1:, :w] + c[:h, :w]) > 0).reshape(-1)
    thin = ~ok[np.arange(h * w), idx] & ok.any(1) & edge
    idx[thin] = np.where(ok[thin], dist[thin], np.inf).argmin(1)
    if clean is None:
        clean = max(3, int(max(h, w) * 0.0025) | 1)
    if clean >= 3 and len(palette) > 1:
        from PIL import ImageFilter
        filt = np.asarray(Image.fromarray(idx.reshape(h, w), "L").filter(ImageFilter.ModeFilter(clean))).reshape(-1)
        idx = np.where(edge, filt, idx)
    return _antialias(flat, idx, palette, h, w, idx != idx0).reshape(h, w, 3)


# ------------------------------------------------------------------ background removal by a click

def bg_tol(strength):
    """Slider 1..100 % -> how far (per channel, 0..255) a pixel may be from the clicked colour."""
    return 1.27 * float(np.clip(strength, 1, 100))


def connected(allowed, y, x):
    """Pixels of `allowed` [h,w] connected to (y, x) - like a magic wand. Works on horizontal runs, not on pixels."""
    h, w = allowed.shape
    if not allowed[y, x]:
        return np.zeros_like(allowed)
    first = allowed.copy()
    first[:, 1:] &= ~allowed[:, :-1]
    runs = np.cumsum(first.ravel(), dtype=np.int32).reshape(h, w)       # number of the run a pixel belongs to
    both = allowed[:-1] & allowed[1:]
    new = both.copy()                                                  # one link per pair of touching runs
    new[:, 1:] &= ~(both[:, :-1] & ~first[:-1, 1:] & ~first[1:, 1:])
    a, b = runs[:-1][new], runs[1:][new]
    hit = np.zeros(int(runs[-1, -1]) + 1, bool)
    hit[runs[y, x]] = True
    n = 1
    while True:
        hit[b[hit[a]]] = True
        hit[a[hit[b]]] = True
        m = int(np.count_nonzero(hit))
        if m == n:
            return hit[runs] & allowed
        n = m


def _spread(m, r):
    """Mask [h,w] grown by r pixels (square)."""
    m = m.copy()
    for _ in range(r):
        g = m.copy()
        g[1:] |= m[:-1]; g[:-1] |= m[1:]
        m = g.copy()
        m[:, 1:] |= g[:, :-1]; m[:, :-1] |= g[:, 1:]
    return m


def background_regions(rgba, seeds):
    """Masks of the areas connected to the clicked points. rgba uint8 [h,w,4], seeds [(x, y, strength)] with x, y 0..1."""
    h, w = rgba.shape[:2]
    rgb = rgba[..., :3].astype(np.int16)
    out = []
    for sx, sy, strength in seeds:
        x, y = min(w - 1, max(0, int(sx * w))), min(h - 1, max(0, int(sy * h)))
        col = np.median(rgb[max(0, y - 1):y + 2, max(0, x - 1):x + 2].reshape(-1, 3), 0).astype(np.int16)
        near = (np.abs(rgb - col).max(-1) <= bg_tol(strength)) & (rgba[..., 3] > 8)
        near[y, x] = True
        out.append(connected(near, y, x))
    return out


def erase(rgba, mask):
    """Make `mask` transparent. The figure's anti-aliased edge still has the background mixed in: its share is taken
    out of the pixels next to the mask (otherwise a light halo is left around the figure)."""
    if not mask.any():
        return rgba
    h, w = mask.shape
    r = max(1, round(max(h, w) / 700))
    band = _spread(mask, r) & ~mask
    ys, xs = np.nonzero(band)
    out = rgba.copy()
    out[..., 3][mask] = 0
    if len(ys) == 0:
        return out
    k = 2 * r + 1
    pad = lambda a, v=0: np.pad(a, ((k, k), (k, k)) + ((0, 0),) * (a.ndim - 2), constant_values=v)
    rgb, m = pad(rgba[..., :3]), pad(mask)
    n, bg = np.zeros(len(ys), np.float32), np.zeros((len(ys), 3), np.float32)
    off = [(dy, dx) for dy in range(-k, k + 1) for dx in range(-k, k + 1)]
    for dy, dx in off:                             # background colour right here (it may be a gradient)
        mm = m[ys + k + dy, xs + k + dx]
        bg += rgb[ys + k + dy, xs + k + dx] * mm[:, None]
        n += mm
    bg /= np.maximum(n, 1)[:, None]
    far = np.zeros(len(ys), np.float32)            # the figure's own colour: the least background-like one nearby
    inside = pad(rgba[..., 3] > 8)
    for dy, dx in off:
        if max(abs(dy), abs(dx)) <= r:
            q = np.abs(rgb[ys + k + dy, xs + k + dx] - bg).max(-1) * (inside & ~m)[ys + k + dy, xs + k + dx]
            far = np.maximum(far, q)
    c = rgba[ys, xs, :3].astype(np.float32)
    a = np.clip(np.abs(c - bg).max(-1) / np.maximum(far, 1), 0, 1)
    a = np.where(n > 0, a, 1.0)
    col = bg + (c - bg) / np.maximum(a, 0.05)[:, None]
    out[ys, xs, :3] = np.clip(col + 0.5, 0, 255).astype(np.uint8)
    out[ys, xs, 3] = (rgba[ys, xs, 3] * a + 0.5).astype(np.uint8)
    return out
