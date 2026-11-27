"""Noise amplification by input darkness (midterm study), for any set of saved eval15 outputs.

    python scripts/noise_study.py --runs ours=outputs/eval_seed1 official=outputs/eval_official

Each run is a folder of enhanced eval15 images (from evaluate.py --save-dir). Prints, per
brightness bin, the excess noise (output noise / reference noise) and the noise gain
(output noise / input noise) of every run, and saves a bar chart. The metric itself lives
in src/nadce/metrics.py and is the one evaluate.py reports.
"""
import argparse
import os
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from nadce.metrics import MIN_REF_STD, N_BINS, flat_patch_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/LOL/eval15")
    ap.add_argument("--runs", nargs="+", required=True, help="label=folder of enhanced images")
    ap.add_argument("--out", default="outputs/figures/noise_by_darkness.png")
    args = ap.parse_args()
    runs = [r.split("=", 1) for r in args.runs]

    load = lambda p: np.array(Image.open(p).convert("RGB"))
    rows = []
    for path in sorted(glob(os.path.join(args.data, "low", "*.png"))):
        name = os.path.basename(path)
        outs = [load(os.path.join(folder, name)) for _, folder in runs]
        rows.append(flat_patch_rows(load(path), load(os.path.join(args.data, "high", name)), *outs))

    R = np.vstack(rows)
    R = R[(R[:, 1] > 0) & (R[:, 2] > MIN_REF_STD)]
    m_in, s_in, s_ref = R[:, 0], R[:, 1], R[:, 2]
    edges = np.quantile(m_in, np.linspace(0, 1, N_BINS + 1))
    b = np.digitize(m_in, edges[1:-1])

    excess = {label: [] for label, _ in runs}
    print("bin  brightness range  patches  " + "  ".join(f"gain/excess {l}" for l, _ in runs))
    for k in range(N_BINS):
        sel = b == k
        cells = []
        for i, (label, _) in enumerate(runs):
            s_out = R[:, 3 + i]
            excess[label].append((s_out[sel] / s_ref[sel]).mean())
            cells.append(f"{(s_out[sel] / s_in[sel]).mean():6.2f} / {excess[label][-1]:5.2f}")
        print(f"{k + 1}    {edges[k]:.3f}-{edges[k + 1]:.3f}      {sel.sum():5d}    " + "   ".join(cells))

    x = np.arange(N_BINS)
    w = 0.8 / len(runs)
    for i, (label, _) in enumerate(runs):
        plt.bar(x + (i - (len(runs) - 1) / 2) * w, excess[label], width=w, label=label)
    plt.axhline(1.0, ls="--", color="gray")
    plt.xticks(x, ["1 (darkest)", "2", "3", "4", "5 (brightest)"])
    plt.xlabel("Input brightness bin")
    plt.ylabel("Noise std / ground-truth noise std")
    plt.legend()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.savefig(args.out, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
