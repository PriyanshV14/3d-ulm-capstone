"""Core of the synthetic ultrasound renderer (step 2).  Works for 2D frames and 3D volumes.

Model (per frame):
  C(x,y,z) = sum_b A_b e^{i phi_b} * G(x-xb; sx) G(y-yb; sy) G(z-zb; sz)  +  N(x,y,z)
  N       = unit-power complex Gaussian noise, smoothed in x/z (and optionally y) so its
            texture matches the real data
  pixel   = clip(a * ln|C| + b, 0, 255)          (log compression, 8-bit like the video)
All lengths in metres.
"""
import numpy as np
from scipy.ndimage import convolve1d

def _kernel(sigma_px, trunc=4.0):
    if sigma_px <= 1e-6:
        return np.array([1.0])
    r = int(np.ceil(trunc * sigma_px))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_px) ** 2)
    return k / np.sqrt((k ** 2).sum())          # unit L2 norm -> keeps white-noise power

def noise_field(shape, sig_px, rng):
    """unit-power complex noise on a grid `shape`, smoothed with gaussian sigmas `sig_px` (per axis, px)"""
    n = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
    for ax, s in enumerate(sig_px):
        k = _kernel(s)
        if len(k) > 1:
            n = convolve1d(n.real, k, axis=ax, mode="reflect") + 1j * convolve1d(n.imag, k, axis=ax, mode="reflect")
    return n

def render_complex(pos, amp, phase, axes, sig, shape_axes):
    """sum of separable gaussian PSFs.  pos (N,3) in the order of `axes` (list of arrays of grid coords, one per
    rendered dimension), sig = PSF sigma (m) per rendered dimension.  Returns complex array."""
    shape = tuple(len(a) for a in axes)
    out = np.zeros(shape, np.complex64)
    steps = [a[1] - a[0] if len(a) > 1 else 1.0 for a in axes]
    for p, A, ph in zip(pos, amp, phase):
        sl, ks = [], []
        ok = True
        for d, (a, st, s) in enumerate(zip(axes, steps, sig)):
            c = (p[d] - a[0]) / st                      # centre in index units
            half = int(np.ceil(4.0 * s / st)) + 1
            i0 = int(np.floor(c)) - half; i1 = int(np.floor(c)) + half + 1
            if i1 <= 0 or i0 >= len(a):
                ok = False; break
            i0c, i1c = max(i0, 0), min(i1, len(a))
            idx = np.arange(i0c, i1c)
            ks.append(np.exp(-0.5 * ((idx - c) * st / s) ** 2))
            sl.append(slice(i0c, i1c))
        if not ok:
            continue
        stamp = ks[0]
        for k in ks[1:]:
            stamp = np.multiply.outer(stamp, k)
        out[tuple(sl)] += (A * np.exp(1j * ph)) * stamp
    return out

def to_pixels(mag, a, b):
    return np.clip(a * np.log(np.maximum(mag, 1e-12)) + b, 0, 255)
