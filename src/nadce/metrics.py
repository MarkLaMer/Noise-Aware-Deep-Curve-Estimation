"""Noise-amplification metric shared by evaluate.py and noise_study.py.

Each image is cut into P x P patches. Only the 30% flattest patches (lowest
Sobel gradient on the normal-light reference) are kept, so pixel variation in
them is noise rather than texture. Noise in a patch is the std of the residual
after removing a Gaussian-blurred (sigma=2) copy. Patches are grouped into 5
equal-count bins by input brightness; "excess noise" is output noise divided by
reference noise (1 = as clean as the reference).
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.filters import sobel
from skimage.util import view_as_blocks

P = 20          # patch size: 400x600 splits exactly into 20x30 patches
FLAT_PCT = 30   # keep the flattest 30% of patches
N_BINS = 5
MIN_REF_STD = 0.5 / 255  # reference patches flatter than half an 8-bit level (e.g. clipped) would divide by ~0


def lum(img_u8):
    """uint8 (H,W,3) -> luminance (H,W) in [0,1] (mean of R,G,B)."""
    return (img_u8.astype(float) / 255).mean(axis=2)


def residual(img):
    return img - gaussian_filter(img, sigma=2)


def _crop(img):
    H, W = img.shape
    return img[:H - H % P, :W - W % P]


def patch_std(img2d):
    return view_as_blocks(_crop(img2d), (P, P)).std(axis=(2, 3)).ravel()


def patch_mean(img2d):
    return view_as_blocks(_crop(img2d), (P, P)).mean(axis=(2, 3)).ravel()


def flat_patch_rows(low_u8, ref_u8, *outs_u8):
    """One row per flat patch: [input brightness, input noise, ref noise, noise of each output...]."""
    low, ref = lum(low_u8), lum(ref_u8)
    grad = patch_mean(sobel(gaussian_filter(ref, 1)))
    flat = grad <= np.percentile(grad, FLAT_PCT)
    cols = [patch_mean(low), patch_std(residual(low)), patch_std(residual(ref))]
    cols += [patch_std(residual(lum(o))) for o in outs_u8]
    return np.column_stack([c[flat] for c in cols])


def excess_by_bin(rows):
    """rows from flat_patch_rows (one output). Returns (bin edges, excess noise per bin, overall mean)."""
    R = np.vstack(rows)
    R = R[(R[:, 1] > 0) & (R[:, 2] > MIN_REF_STD)]
    m_in, s_ref, s_out = R[:, 0], R[:, 2], R[:, 3]
    edges = np.quantile(m_in, np.linspace(0, 1, N_BINS + 1))
    b = np.digitize(m_in, edges[1:-1])
    ratio = s_out / s_ref
    per_bin = [float(ratio[b == k].mean()) for k in range(N_BINS)]
    return edges.tolist(), per_bin, float(ratio.mean())
