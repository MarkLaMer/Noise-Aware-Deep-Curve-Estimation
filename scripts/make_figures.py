"""Before/after and result figures from the final runs.

    python scripts/make_figures.py --methods official=Official_Zero-DCE base=Zero-DCE_(ours) full=NA-DCE_(ours)

Each method key is a folder prefix in outputs/final (official, or <name>_s1 for seed 1) with enhanced
eval15 images in eval/. Writes to outputs/figures/final/.
"""
import argparse
import glob
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from nadce.metrics import P, lum, patch_mean, patch_std, residual

BLUE, GOLD, RED, GREY = "#002452", "#FABD0F", "#B90E31", "#6b7480"
PALETTE = ["#8a94a6", "#2a6db0", GOLD, RED, "#1b7f5a", "#7b4fa0"]
FINAL, OUT, DATA = "outputs/final", "outputs/figures/final", "data/LOL/eval15"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


def run_dir(key):
    return os.path.join(FINAL, key if key == "official" else f"{key}_s1")


def img(key, name):
    if key == "input":
        return np.array(Image.open(os.path.join(DATA, "low", name)).convert("RGB"))
    if key == "gt":
        return np.array(Image.open(os.path.join(DATA, "high", name)).convert("RGB"))
    return np.array(Image.open(os.path.join(run_dir(key), "eval", name)).convert("RGB"))


def psnr_of(key, name):
    if key in ("input", "gt"):
        return None
    return json.load(open(os.path.join(run_dir(key), "metrics.json")))["per_image"][name]["psnr"]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def grid(methods, names):
    cols = [("input", "Input")] + methods + [("gt", "Ground truth")]
    fig, axes = plt.subplots(len(names), len(cols), figsize=(2.6 * len(cols), 1.8 * len(names) + 0.3))
    for r, name in enumerate(names):
        for c, (key, label) in enumerate(cols):
            ax = axes[r, c]
            ax.imshow(img(key, name)); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(label, fontsize=11, color=BLUE)
            p = psnr_of(key, name)
            if p is not None:
                ax.text(0.98, 0.03, f"{p:.1f} dB", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
                        color="white", bbox=dict(fc="black", alpha=0.55, lw=0, pad=1.5))
        axes[r, 0].set_ylabel(os.path.splitext(name)[0], fontsize=10)
    plt.subplots_adjust(wspace=0.03, hspace=0.05)
    save(fig, "qualitative_grid")


def dark_flat_crop(name, size=120):
    """Top-left corner of the size x size window that is darkest in the input and flattest in the reference."""
    low, ref = lum(img("input", name)), lum(img("gt", name))
    H, W = low.shape
    best, pos = None, (0, 0)
    for y in range(0, H - size + 1, 20):
        for x in range(0, W - size + 1, 20):
            win_ref = ref[y:y + size, x:x + size]
            score = low[y:y + size, x:x + size].mean() + 3 * np.abs(np.diff(win_ref, axis=1)).mean()
            if best is None or score < best:
                best, pos = score, (y, x)
    return pos


def zoom(methods, name, size=120):
    y, x = dark_flat_crop(name, size)
    cols = [("input", "Input (×8 for display)")] + methods + [("gt", "Ground truth")]
    fig, axes = plt.subplots(2, len(cols), figsize=(2.7 * len(cols), 5.2),
                             gridspec_kw={"height_ratios": [1.0, 1.25]})
    for c, (key, label) in enumerate(cols):
        full = img(key, name)
        crop = full[y:y + size, x:x + size].astype(float)
        if key == "input":
            full = np.clip(full.astype(float) * 8, 0, 255).astype(np.uint8)
            crop = crop * 8
        axes[0, c].imshow(full)
        axes[0, c].add_patch(plt.Rectangle((x, y), size, size, fill=False, ec=GOLD, lw=2))
        axes[0, c].set_title(label, fontsize=10.5, color=BLUE)
        axes[1, c].imshow(np.clip(crop, 0, 255).astype(np.uint8), interpolation="nearest")
        if key != "input":
            s = patch_std(residual(lum(np.clip(crop, 0, 255).astype(np.uint8))))
            axes[1, c].set_xlabel(f"noise σ = {s.mean() * 255:.1f} / 255", fontsize=9.5, color=GREY)
        for a in axes[:, c]:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"Image {os.path.splitext(name)[0]}: darkest flat region, zoomed", color=BLUE, fontsize=12)
    save(fig, f"zoom_{os.path.splitext(name)[0]}")


def noise_bars(methods):
    from aggregate import collect, summarise
    groups = collect(FINAL)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    width = 0.8 / len(methods)
    for i, (key, label) in enumerate(methods):
        s = summarise(groups[key])
        xs = np.arange(5) + (i - (len(methods) - 1) / 2) * width
        ax.bar(xs, s["bins"], width, label=label, color=PALETTE[i % len(PALETTE)],
               yerr=s["bins_std"], capsize=3, error_kw=dict(lw=1, ecolor="#333"))
    ax.axhline(1.0, ls="--", color=GREY, lw=1, label="reference noise level")
    ax.set_xticks(range(5), ["1 (darkest)", "2", "3", "4", "5 (brightest)"])
    ax.set_xlabel("input brightness bin (equal-count quintiles of flat patches)")
    ax.set_ylabel("excess noise\n(output σ / reference σ)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9.5)
    save(fig, "noise_by_darkness")


TUNE_LABELS = {"base": "baseline", "exp0.5": "E=0.5", "adaE": "adaptive E", "gtv1": "gtv 1", "gtv3": "gtv 3",
               "gtv10": "gtv 10", "gtv30": "gtv 30", "n2n20": "n2n 20", "n2n100": "n2n 100", "n2n300": "n2n 300",
               "gain1e-3": "gain .001", "gain1e-2": "gain .01", "gain3e-2": "gain .03", "gain1e-1": "gain .1",
               "n2n_gain": "n2n+gain", "combo": "NA-DCE", "full_half": "all ×½", "full_sel": "NA-DCE-S"}
LABEL_OFFSETS = {"base": (8, -4), "gtv1": (-34, 9), "n2n20": (8, -6), "gtv3": (-42, -4), "exp0.5": (-42, 7),
                 "adaE": (6, 5), "n2n100": (-48, -15), "gain1e-3": (6, 5), "n2n_gain": (-62, -4), "gain1e-1": (8, -6),
                 "full_sel": (-30, -17), "full_half": (-44, 7)}
EXPOSURE_ONLY = {"base", "exp0.5", "adaE", "full_adaE_noterms"}  # runs that differ only in how bright they aim to be


TEST_OFFSETS = {"base": (-100, 6), "exp0.5": (-150, 6), "official": (8, 4), "full": (8, -12), "full_strong": (8, -12),
                "gain": (8, -12), "n2n": (8, 4), "gtv": (8, 4)}


def tradeoff(root, name, labels=None, offsets=None):
    """Excess noise (darkest bin) against output brightness for every configuration under root.

    Runs that change only the exposure target show what being darker buys by itself; a noise
    term is genuinely removing noise only if it lands below the line through those runs.
    """
    from aggregate import collect, summarise
    labels = labels or {}
    summ = {k: summarise(v) for k, v in collect(root).items()}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ref = sorted((s["brightness"][0], s["excess_noise_darkest"][0]) for k, s in summ.items() if k in EXPOSURE_ONLY)
    if len(ref) >= 2:
        xs, ys = zip(*ref)
        fit = np.polyfit(xs, ys, 1)
        xx = np.linspace(min(s["brightness"][0] for s in summ.values()) - 0.01,
                         max(s["brightness"][0] for s in summ.values()) + 0.01, 10)
        ax.plot(xx, np.polyval(fit, xx), ls="--", color=GREY, lw=1.2)
        xt = xx[0] + 0.12 * (xx[-1] - xx[0])  # label above the lower part of the line, where no points sit
        ax.text(xt, np.polyval(fit, xt) + 0.9, "exposure target only\n(just darker)", color=GREY,
                fontsize=8.5, ha="left", va="bottom")
    for k, s in summ.items():
        (bx, bs), (nx, ns) = s["brightness"], s["excess_noise_darkest"]
        c = GREY if k in EXPOSURE_ONLY else (RED if k.startswith(("full", "combo")) else BLUE)
        ax.errorbar(bx, nx, xerr=bs, yerr=ns, fmt="o", color=c, ms=7, capsize=3)
        ax.annotate(labels.get(k, k), (bx, nx), xytext=(offsets or LABEL_OFFSETS).get(k, (6, 4)), textcoords="offset points", fontsize=8.5, color=c)
    ax.set_xlabel("mean output brightness"); ax.set_ylabel("excess noise, darkest bin")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, name)


def loss_curves(keys):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, (key, label) in enumerate(keys):
        p = os.path.join(run_dir(key), "log.csv")
        d = np.genfromtxt(p, delimiter=",", names=True)
        ax.plot(d["epoch"], d["total"], label=label, color=PALETTE[i % len(PALETTE)], lw=1.8)
    ax.set_xlabel("epoch"); ax.set_ylabel("total training loss"); ax.set_yscale("log")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=9)
    save(fig, "loss_curves")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=[], help="key=Label_with_underscores, in column order")
    ap.add_argument("--images", nargs="+", default=["665.png", "23.png", "179.png", "780.png"])
    ap.add_argument("--zoom", nargs="+", default=["665.png", "1.png"])
    ap.add_argument("--tune-only", action="store_true", help="only the validation-sweep trade-off plot")
    args = ap.parse_args()
    tradeoff("outputs/tune", "tradeoff_validation", TUNE_LABELS)
    if args.tune_only:
        return
    methods = [(m.split("=", 1)[0], m.split("=", 1)[1].replace("_", " ")) for m in args.methods]
    grid(methods, args.images)
    for name in args.zoom:
        zoom(methods, name)
    noise_bars(methods)
    loss_curves([m for m in methods if m[0] != "official"])
    tradeoff(FINAL, "tradeoff_test", {"gtv": "gated TV", "n2n": "neighbour", "gain": "gain cap",
                                       "full_strong": "NA-DCE-S", **dict(methods)}, TEST_OFFSETS)


if __name__ == "__main__":
    main()
