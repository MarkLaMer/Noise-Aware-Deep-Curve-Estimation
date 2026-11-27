"""Extra figures used only in the slides (motivation, data, noise measure, hero, failures).

    python scripts/make_slide_figures.py [--proposed full]
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.filters import sobel

from nadce.metrics import FLAT_PCT, P, lum, patch_mean

BLUE, GOLD, RED, GREY = "#002452", "#FABD0F", "#B90E31", "#6b7480"
OUT = "outputs/figures/final"
EVAL, TRAIN = "data/LOL/eval15", "data/LOL/our485"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})


def load(p):
    return np.array(Image.open(p).convert("RGB"))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def motivation(name="1.png"):
    low = load(os.path.join(EVAL, "low", name)).astype(float)
    gain = 0.45 * 255 / max(low.mean(), 1)
    bright = np.clip(low * gain, 0, 255).astype(np.uint8)
    H, W = low.shape[:2]
    y0, x0, s = H // 2 - 60, W // 2 - 90, 120
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1.5, 1.5, 1]})
    axes[0].imshow(low.astype(np.uint8)); axes[0].set_title("Captured in low light", color=BLUE)
    axes[1].imshow(bright); axes[1].set_title(f"Simply brightened ×{gain:.0f}", color=BLUE)
    axes[1].add_patch(plt.Rectangle((x0, y0), s, s, fill=False, ec=GOLD, lw=2))
    axes[2].imshow(bright[y0:y0 + s, x0:x0 + s], interpolation="nearest"); axes[2].set_title("Zoom: noise", color=RED)
    for a in axes:
        clean(a)
    save(fig, "motivation")


def data_examples(names=("2.png", "100.png", "250.png", "400.png")):
    files = sorted(os.listdir(os.path.join(TRAIN, "low")))
    picks = [files[i] for i in (3, 120, 260, 410)]
    fig, axes = plt.subplots(2, 4, figsize=(12, 3.6))
    for j, n in enumerate(picks):
        axes[0, j].imshow(load(os.path.join(TRAIN, "low", n)))
        axes[1, j].imshow(load(os.path.join(TRAIN, "high", n)))
        clean(axes[0, j]); clean(axes[1, j])
    axes[0, 0].set_ylabel("low (used)", color=BLUE)
    axes[1, 0].set_ylabel("normal (not used\nfor training)", color=GREY)
    plt.subplots_adjust(wspace=0.03, hspace=0.05)
    save(fig, "data_examples")


def noise_method(name="665.png"):
    low, ref = load(os.path.join(EVAL, "low", name)), load(os.path.join(EVAL, "high", name))
    L, R = lum(low), lum(ref)
    grad = patch_mean(sobel(gaussian_filter(R, 1)))
    flat = (grad <= np.percentile(grad, FLAT_PCT)).reshape(L.shape[0] // P, L.shape[1] // P)
    bright_in = patch_mean(L).reshape(flat.shape)
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 8.4))
    axes[0].imshow(ref)
    for i in range(flat.shape[0]):
        for j in range(flat.shape[1]):
            if flat[i, j]:
                axes[0].add_patch(plt.Rectangle((j * P, i * P), P, P, fc=GOLD, alpha=0.35, ec="none"))
    axes[0].set_title("Flattest 30% of 20×20 patches (gold)", color=BLUE, fontsize=12)
    show = np.where(np.kron(flat, np.ones((P, P))) > 0, np.kron(bright_in, np.ones((P, P))), np.nan)
    im = axes[1].imshow(show, cmap="magma")
    axes[1].set_title("Their input brightness → 5 equal-size bins", color=BLUE, fontsize=12)
    plt.colorbar(im, ax=axes[1], fraction=0.03, pad=0.02)
    for a in axes:
        clean(a)
    save(fig, "noise_method")


def hero(proposed, name="1.png"):
    low = load(os.path.join(EVAL, "low", name))
    p = os.path.join("outputs/final", f"{proposed}_s1", "eval", name)
    if not os.path.exists(p):
        return
    out = load(p)
    W = low.shape[1]
    comp = out.copy()
    comp[:, : W // 2] = low[:, : W // 2]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.imshow(comp); ax.axvline(W // 2, color=GOLD, lw=3); clean(ax)
    ax.text(10, 25, "BEFORE", color="white", fontsize=12, fontweight="bold")
    ax.text(W - 10, 25, "AFTER", color="white", fontsize=12, fontweight="bold", ha="right")
    save(fig, "hero")


def failures(proposed, cases):
    """cases: list of (image name, caption). Shows input | proposed | ground truth per case, side by side."""
    fig, axes = plt.subplots(1, 3 * len(cases), figsize=(4.0 * len(cases) * 1.5, 1.9))
    for c, (name, cap) in enumerate(cases):
        trio = [load(os.path.join(EVAL, "low", name)),
                load(os.path.join("outputs/final", f"{proposed}_s1", "eval", name)),
                load(os.path.join(EVAL, "high", name))]
        for k, (im, lab) in enumerate(zip(trio, ["input", "NA-DCE", "reference"])):
            ax = axes[3 * c + k]
            ax.imshow(im); clean(ax)
            ax.set_title(f"{lab}" if k else f"{cap}: {lab}", fontsize=9, color=BLUE)
    plt.subplots_adjust(wspace=0.04)
    save(fig, "failure_examples")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposed", default="full")
    ap.add_argument("--failures", nargs="*", default=[], help="name.png=caption")
    a = ap.parse_args()
    motivation(); data_examples(); noise_method(); hero(a.proposed)
    if a.failures:
        failures(a.proposed, [f.split("=", 1) for f in a.failures])
