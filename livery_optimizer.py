"""
Layer pruning for livery_gen.py: re-renders the layers with alpha compositing, removes the layers that
contribute least to the final picture and re-fits the colours of the remaining layers to compensate.

Layer format (as in the generator JSON, bottom -> top):
  {"type": 16, "data": [x, y, rx, ry, rot], "color": [r,g,b,a]}   # rotated ellipse; other types via rasterize()
"""
from __future__ import annotations

import math

import numpy as np

TYPE_RECT = 1
TYPE_ELLIPSE = 16


# ---------------------------------------------------------------------- raster

class Layer:
    __slots__ = ("idx", "shape", "bb", "alpha", "col", "L", "T")

    def __init__(self, idx, shape, bb, alpha, col):
        self.idx = idx          # index in original shapes list
        self.shape = shape      # original dict
        self.bb = bb            # (y0, y1, x0, x1) in work space
        self.alpha = alpha      # a * coverage, float32 crop
        self.col = col          # rgb float 0..1
        self.L = None           # composite below this layer (crop)
        self.T = None           # transmittance of layers above (crop)


def rasterize(shape, s, W, H):
    """Return (bbox, coverage crop) of a shape in work space (scale s), or None."""
    t = int(shape["type"])
    d = shape["data"]
    if t == TYPE_ELLIPSE:
        cx, cy, rx, ry, rot = (float(v) for v in d[:5])
    elif t == TYPE_RECT:
        cx, cy, rx, ry = (float(v) for v in d[:4])
        rx, ry, rot = rx / 2, ry / 2, 0.0
    else:
        return None
    cx, cy, rx, ry = cx * s, cy * s, max(rx * s, 0.35), max(ry * s, 0.35)
    th = math.radians(rot)
    c, sn = math.cos(th), math.sin(th)
    ex = math.sqrt((rx * c) ** 2 + (ry * sn) ** 2) + 1
    ey = math.sqrt((rx * sn) ** 2 + (ry * c) ** 2) + 1
    x0, x1 = max(0, int(math.floor(cx - ex))), min(W, int(math.ceil(cx + ex)) + 1)
    y0, y1 = max(0, int(math.floor(cy - ey))), min(H, int(math.ceil(cy + ey)) + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    ys = np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5 - cy
    xs = np.arange(x0, x1, dtype=np.float32)[None, :] + 0.5 - cx
    if t == TYPE_RECT:
        cov = np.clip(rx + 0.5 - np.abs(xs), 0, 1) * np.clip(ry + 0.5 - np.abs(ys), 0, 1)
    else:
        xr = xs * c + ys * sn
        yr = -xs * sn + ys * c
        u, v = xr / rx, yr / ry
        q = u * u + v * v
        grad = 2.0 * np.sqrt((u / rx) ** 2 + (v / ry) ** 2) + 1e-6
        cov = np.clip(0.5 + (1.0 - q) / grad, 0.0, 1.0)  # ~1px antialiased edge
    cov = cov.astype(np.float32)
    if cov.max() <= 0:
        return None
    return (y0, y1, x0, x1), cov


def forward(layers, bg):
    canvas = bg.copy()
    for ly in layers:
        y0, y1, x0, x1 = ly.bb
        L = canvas[y0:y1, x0:x1].copy()
        ly.L = L
        canvas[y0:y1, x0:x1] = L + ly.alpha[..., None] * (ly.col - L)
    return canvas


def backward(layers, H, W):
    T = np.ones((H, W), np.float32)
    for ly in reversed(layers):
        y0, y1, x0, x1 = ly.bb
        ly.T = T[y0:y1, x0:x1].copy()
        T[y0:y1, x0:x1] *= 1.0 - ly.alpha


def render(layers, bg):
    canvas = bg.copy()
    for ly in layers:
        y0, y1, x0, x1 = ly.bb
        L = canvas[y0:y1, x0:x1]
        canvas[y0:y1, x0:x1] = L + ly.alpha[..., None] * (ly.col - L)
    return canvas


def mse(a, b, wmap=None):
    d = (a - b) ** 2
    if wmap is not None:
        return float((d * wmap[..., None]).sum() / (wmap.sum() * 3))
    return float(d.mean())


def psnr(m):
    return 99.0 if m <= 1e-12 else 10 * math.log10(1.0 / m)


# ------------------------------------------------------------------ optimizer

def refit_colors(layers, R, wmap, sweeps=2):
    """Exact Gauss-Seidel least squares on layer colors (alpha/geometry fixed).
    The final image is linear in each layer's color with slope alpha*T."""
    for _ in range(sweeps):
        for ly in layers:
            y0, y1, x0, x1 = ly.bb
            w = ly.alpha * ly.T
            ww = w * wmap[y0:y1, x0:x1]
            den = float((ww * w).sum())
            if den < 1e-6:
                continue
            r = R[y0:y1, x0:x1]
            delta = (ww[..., None] * r).sum(axis=(0, 1)) / den
            new = np.clip(ly.col + delta, 0.0, 1.0)
            delta = new - ly.col
            if np.abs(delta).max() < 1e-5:
                continue
            ly.col = new.astype(np.float32)
            r -= w[..., None] * delta


def removal_costs(layers, R, wmap):
    """Exact increase of weighted squared error if each layer alone is removed."""
    costs = np.empty(len(layers))
    for i, ly in enumerate(layers):
        y0, y1, x0, x1 = ly.bb
        d = (ly.alpha * ly.T)[..., None] * (ly.col - ly.L)
        r = R[y0:y1, x0:x1]
        costs[i] = float(((2.0 * r + d) * d * wmap[y0:y1, x0:x1, None]).sum())
    return costs


def optimize(layers, bg, ref, wmap, target_count, max_mse, batch_frac, refit, log):
    H, W = bg.shape[:2]
    norm = wmap.sum() * 3
    it = 0
    while True:
        backward(layers, H, W)
        final = render(layers, bg)
        R = ref - final
        if refit:
            refit_colors(layers, R, wmap, sweeps=1)
        forward(layers, bg)
        cur = float((R ** 2 * wmap[..., None]).sum() / norm)
        n = len(layers)
        if it % 5 == 0:
            log(f"  layers={n:4d}  PSNR={psnr(cur):6.2f} dB")
        it += 1
        if n <= target_count:
            break
        costs = removal_costs(layers, R, wmap) / norm
        order = np.argsort(costs)
        k = max(1, min(n - target_count, int(n * batch_frac)))
        occupied = np.zeros((H, W), bool)
        chosen, budget = [], cur
        for j in order[:2 * k]:  # never dig deep into expensive layers just because they don't overlap
            if len(chosen) >= k:
                break
            ly = layers[j]
            if budget + max(costs[j], 0) > max_mse:
                break
            y0, y1, x0, x1 = ly.bb
            if occupied[y0:y1, x0:x1].any():
                continue  # overlapping removals interact; take them next round
            occupied[y0:y1, x0:x1] = True
            chosen.append(j)
            budget += max(costs[j], 0)
        if not chosen:
            break
        drop = set(chosen)
        layers[:] = [ly for i, ly in enumerate(layers) if i not in drop]
    # final polish
    if refit:
        backward(layers, H, W)
        R = ref - render(layers, bg)
        refit_colors(layers, R, wmap, sweeps=4)
    return layers
