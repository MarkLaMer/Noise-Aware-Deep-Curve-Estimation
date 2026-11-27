"""Concept diagrams for the report and slides (no trained model needed).

    python scripts/make_diagrams.py   -> outputs/figures/diagrams/*.png and *.pdf
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

BLUE, GOLD, RED, GREY, LIGHT = "#002452", "#FABD0F", "#B90E31", "#6b7480", "#E8EEF7"
GREEN = "#1b7f5a"
OUT = "outputs/figures/diagrams"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=220, bbox_inches="tight", transparent=False,
                    facecolor="white")
    plt.close(fig)
    print("saved", name)


def box(ax, x, y, w, h, text, fc=LIGHT, ec=BLUE, tc=BLUE, fs=10, bold=False, lw=1.5, r=0.04):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, p, q, color=BLUE, lw=1.6, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=0, shrinkB=0))


def architecture():
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 13); ax.set_ylim(0, 4.6); ax.axis("off")
    w, h, y = 0.95, 1.6, 0.9
    xs = [1.55 + i * 1.32 for i in range(7)]
    # input
    box(ax, 0.1, y, 1.05, h, "Input\nI\n3×H×W", fc="#2b2f36", ec="#2b2f36", tc="white", fs=10)
    labels = ["conv1\n3→32", "conv2\n32→32", "conv3\n32→32", "conv4\n32→32",
              "conv5\n64→32", "conv6\n64→32", "conv7\n64→24"]
    for i, (x, lab) in enumerate(zip(xs, labels)):
        last = i == 6
        box(ax, x, y, w, h, lab + ("\ntanh" if last else "\nReLU"), fc=GOLD if last else LIGHT,
            ec=BLUE, tc=BLUE, fs=9.5, bold=last)
    arrow(ax, (1.15, y + h / 2), (xs[0], y + h / 2))
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + w, y + h / 2), (b, y + h / 2))
    # skip connections (channel concatenation): 3->5, 2->6, 1->7
    for src, dst, hgt in ((2, 4, 0.45), (1, 5, 0.85), (0, 6, 1.25)):
        x0, x1 = xs[src] + w / 2, xs[dst] + w / 2
        top = y + h
        ax.plot([x0, x0, x1], [top, top + hgt, top + hgt], color=RED, lw=1.6)
        arrow(ax, (x1, top + hgt), (x1, top + 0.02), color=RED)
        ax.text((x0 + x1) / 2, top + hgt + 0.08, f"concat conv{src + 1} ‖ conv{dst}", color=RED,
                ha="center", fontsize=8.5)
    # output A and curves
    xa = xs[-1] + w + 0.35
    box(ax, xa, y + 0.15, 1.2, h - 0.3, "Curve maps A\n24×H×W\n= 8 steps × RGB", fc="white", ec=GOLD,
        tc=BLUE, fs=9, lw=2)
    arrow(ax, (xs[-1] + w, y + h / 2), (xa, y + h / 2))
    ax.text(6.5, 0.25, "All layers: 3×3 kernels, stride 1, padding 1 (no downsampling, so every pixel gets its own curve).  "
            "79,416 parameters.", ha="center", color=GREY, fontsize=9.5)
    ax.text(0.1, 4.35, "DCE-Net: a 7-layer fully convolutional curve estimator", color=BLUE, fontsize=13,
            fontweight="bold")
    save(fig, "architecture")


def pipeline():
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5.2); ax.axis("off")
    yc = 3.3
    box(ax, 0.1, yc - 0.6, 1.6, 1.2, "Low-light\ninput x", fc="#2b2f36", ec="#2b2f36", tc="white")
    box(ax, 2.3, yc - 0.6, 1.8, 1.2, "DCE-Net\n(79k params)", fc=LIGHT, bold=True)
    box(ax, 4.7, yc - 0.6, 1.8, 1.2, "Curve maps\nA ∈ [−1, 1]", fc="white", ec=GOLD, lw=2)
    box(ax, 7.1, yc - 0.6, 2.6, 1.2, "Apply curve 8×\nI ← I + A·I·(1 − I)", fc=GOLD, bold=True)
    box(ax, 10.3, yc - 0.6, 1.7, 1.2, "Enhanced\nimage y", fc="#f4f1e6", ec=BLUE)
    arrow(ax, (1.7, yc), (2.3, yc)); arrow(ax, (4.1, yc), (4.7, yc))
    arrow(ax, (6.5, yc), (7.1, yc)); arrow(ax, (9.7, yc), (10.3, yc))
    ax.plot([0.9, 0.9, 8.4], [yc + 0.6, yc + 1.05, yc + 1.05], color=BLUE, lw=1.4)
    arrow(ax, (8.4, yc + 1.05), (8.4, yc + 0.6))
    ax.text(4.6, yc + 1.13, "x is also the starting point I₀ of the curve iteration", color=GREY, fontsize=9,
            ha="center")
    # losses
    ax.text(0.1, 1.8, "Baseline Zero-DCE losses (no reference image)", color=BLUE, fontweight="bold")
    base = [("Spatial\nconsistency", "keeps local\ncontrast of x"), ("Exposure", "patch brightness\n→ target E"),
            ("Colour\nconstancy", "balanced\nR, G, B means"), ("Illumination\nsmoothness", "TV on the\ncurve maps A")]
    for i, (a, b) in enumerate(base):
        box(ax, 0.1 + i * 1.55, 0.35, 1.45, 1.25, f"{a}\n\n{b}", fc=LIGHT, fs=8.2)
    ax.text(6.55, 1.8, "Our noise-aware terms (still zero-reference)", color=RED, fontweight="bold")
    ours = [("Gated TV  L_gtv", "smooth output y\nwhere x is dark"),
            ("Neighbour  L_n2n", "sub-images with\nindependent noise\nmust agree"),
            ("Gain cap  L_gain", "limit slope dy/dx\nin dark regions"),
            ("Adaptive E", "darker scenes\nget lower target")]
    for i, (a, b) in enumerate(ours):
        box(ax, 6.55 + i * 1.6, 0.35, 1.5, 1.25, f"{a}\n\n{b}", fc="#fbeaec", ec=RED, tc=RED, fs=8.2)
    arrow(ax, (11.15, yc - 0.6), (11.15, 2.15), color=RED, ls="--")
    ax.text(11.25, 2.4, "most terms act on y", color=GREY, fontsize=8.5)
    arrow(ax, (5.6, yc - 0.6), (5.375, 1.62), color=BLUE, ls="--")
    ax.text(5.7, 2.25, "TV acts on A", color=GREY, fontsize=8.5)
    save(fig, "pipeline")


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    I = np.linspace(0, 1, 400)
    ax = axes[0]
    for a, c in zip([-1, -0.5, 0, 0.5, 1], ["#7a8699", "#9fb0c8", GREY, "#e3a20a", GOLD]):
        ax.plot(I, I + a * I * (1 - I), color=c if a else "black", lw=2.2 if a == 1 else 1.8,
                ls="--" if a == 0 else "-", label=f"A = {a:g}")
    ax.set_title("One curve step  LE(I) = I + A·I·(1 − I)", color=BLUE, fontsize=11)
    ax.legend(frameon=False, fontsize=9); ax.set_xlabel("input intensity I"); ax.set_ylabel("output")
    ax = axes[1]
    x = I.copy()
    for n in range(8):
        x = x + 1 * x * (1 - x)
        ax.plot(I, x, color=plt.cm.YlOrBr(0.3 + 0.08 * n), lw=1.8, label=f"after {n + 1}" if n in (0, 1, 3, 7) else None)
    ax.plot(I, I, "k--", lw=1)
    ax.set_title("8 steps with A = 1: strong brightening of darks", color=BLUE, fontsize=11)
    ax.legend(frameon=False, fontsize=9); ax.set_xlabel("input intensity I")
    ax.annotate("slope at I≈0 is 2⁸ = 256:\ndark-pixel noise ×256", xy=(0.02, 0.6), xytext=(0.25, 0.35),
                color=RED, fontsize=9.5, arrowprops=dict(arrowstyle="->", color=RED))
    for a in axes:
        a.spines[["top", "right"]].set_visible(False); a.set_xlim(0, 1); a.set_ylim(0, 1.02)
    save(fig, "curves")


def noise_gain():
    rng = np.random.default_rng(3)
    n = 200
    signal = np.linspace(0.02, 0.06, n)
    noisy = signal + rng.normal(0, 0.006, n)
    gain = 10
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
    axes[0].plot(noisy, color=GREY, lw=1); axes[0].plot(signal, color=BLUE, lw=2)
    axes[0].set_title("Dark input: signal + small noise", color=BLUE, fontsize=11); axes[0].set_ylim(0, 0.1)
    axes[1].plot(np.clip(noisy * gain, 0, 1), color=RED, lw=1); axes[1].plot(signal * gain, color=BLUE, lw=2)
    axes[1].set_title(f"After brightening ×{gain}: the noise is ×{gain} too", color=RED, fontsize=11)
    axes[1].set_ylim(0, 1.0)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False); a.set_xticks([]); a.set_xlabel("pixels along a flat wall")
    axes[0].set_ylabel("intensity")
    save(fig, "noise_gain")


def neighbor_sampler():
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    N = 6
    pick1 = rng.integers(0, 4, (N // 2, N // 2))
    ax = axes[0]
    for i in range(N):
        for j in range(N):
            ax.add_patch(Rectangle((j, N - 1 - i), 1, 1, fc="#f1f3f6", ec="#c7cdd6", lw=0.8))
    for ci in range(N // 2):
        for cj in range(N // 2):
            p = pick1[ci, cj]
            q = [1, 3, 0, 2][p] if (ci + cj) % 2 else [2, 0, 3, 1][p]
            for k, col in ((p, GOLD), (q, RED)):
                r, c = divmod(k, 2)
                ax.add_patch(Rectangle((2 * cj + c, N - 1 - (2 * ci + r)), 1, 1, fc=col, ec="white", lw=1.5))
    for ci in range(N // 2):
        for cj in range(N // 2):
            ax.add_patch(Rectangle((2 * cj, N - 2 - 2 * ci), 2, 2, fill=False, ec=BLUE, lw=2.2, zorder=5))
    ax.set_xlim(0, N); ax.set_ylim(0, N); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Each 2×2 cell: pick two\nadjacent pixels", color=BLUE, fontsize=11)
    for ax, col, name in ((axes[1], GOLD, "g₁(x)"), (axes[2], RED, "g₂(x)")):
        for i in range(N // 2):
            for j in range(N // 2):
                ax.add_patch(Rectangle((j, N // 2 - 1 - i), 1, 1, fc=col, ec="white", lw=2))
        ax.set_xlim(-0.5, N // 2 + 0.5); ax.set_ylim(-0.5, N // 2 + 0.5); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{name}: half-size image", color=BLUE, fontsize=11)
    fig.text(0.5, -0.04, "Same scene content, independent noise.  Enhance g₁(x) and match it to the enhanced image "
             "sampled at g₂:  only possible on average by removing noise.", ha="center", color=GREY, fontsize=10)
    save(fig, "neighbor_sampler")


if __name__ == "__main__":
    architecture()
    pipeline()
    curves()
    noise_gain()
    neighbor_sampler()
