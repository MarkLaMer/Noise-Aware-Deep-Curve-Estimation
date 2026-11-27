"""Controlled noise-amplification diagnostic with known ground truth.

Clean, well-lit images are darkened by a known factor and given Poisson-Gaussian sensor noise.
Each model enhances both the noisy dark image and the same dark image without noise; the
difference between the two outputs is exactly the noise the model let through (or created).
Clean images are used only here, for evaluation, never for training.

    python scripts/synthetic_diag.py --runs official=official base=outputs/final/base_s1 full=outputs/final/full_s1

Writes outputs/synthetic/results.json and outputs/figures/final/synthetic_amplification.{png,pdf}.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio

from nadce.curves import apply_curves
from nadce.model import arch_of, build_model

OFFICIAL_CKPT = "../Zero-DCE-official/Epoch99.pth"
DARKEN = [0.05, 0.1, 0.2, 0.35]   # fraction of the clean brightness kept
PEAK = 400.0                      # photons at full scale of the clean image (shot noise)
READ = 2.0 / 255                  # read-noise std in [0,1] units
SEED = 0


def load(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def degrade(clean, k, rng):
    dark = clean * k
    shot = rng.poisson(dark * PEAK) / PEAK
    noisy = np.clip(shot + rng.normal(0, READ, dark.shape), 0, 1)
    return dark.astype(np.float32), noisy.astype(np.float32)


def model_for(spec, device):
    if spec == "official":
        net, sign = build_model("dce"), -1.0
        net.load_state_dict(torch.load(OFFICIAL_CKPT, map_location=device))
    else:
        ckpt = spec if spec.endswith(".pth") else os.path.join(spec, "last.pth")
        net, sign = build_model(arch_of(ckpt)), 1.0
        net.load_state_dict(torch.load(ckpt, map_location=device))
    net.to(device).eval()

    def enhance(img):
        x = torch.from_numpy(img).permute(2, 0, 1)[None].to(device)
        with torch.no_grad():
            y = apply_curves(x, sign * net(x)).clamp(0, 1)
        return y[0].permute(1, 2, 0).cpu().numpy()
    return enhance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="label=run_dir | label=ckpt.pth | label=official")
    ap.add_argument("--clean", default="data/LOL/eval15/high")
    ap.add_argument("--out", default="outputs/synthetic/results.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(glob.glob(os.path.join(args.clean, "*.png")))

    # same degraded inputs for every model
    rng = np.random.default_rng(SEED)
    cases = [(os.path.basename(p), k, *degrade(load(p), k, rng), load(p)) for p in paths for k in DARKEN]

    res = {}
    for spec in args.runs:
        label, src = spec.split("=", 1)
        enh = model_for(src, device)
        rows = {k: {"amp": [], "psnr": [], "bright": []} for k in DARKEN}
        for name, k, dark, noisy, clean in cases:
            y_noisy, y_clean = enh(noisy), enh(dark)
            in_noise = (noisy - dark).std()
            out_noise = (y_noisy - y_clean).std()
            rows[k]["amp"].append(float(out_noise / in_noise))          # noise gain: output noise / input noise
            rows[k]["psnr"].append(float(peak_signal_noise_ratio(clean, y_noisy, data_range=1.0)))
            rows[k]["bright"].append(float(y_noisy.mean()))
        res[label] = {str(k): {m: [float(np.mean(v)), float(np.std(v))] for m, v in r.items()} for k, r in rows.items()}
        print(label, " ".join(f"k={k}: amp {res[label][str(k)]['amp'][0]:.2f} psnr {res[label][str(k)]['psnr'][0]:.2f}"
                              for k in DARKEN))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"darken": DARKEN, "peak": PEAK, "read": READ, "n_images": len(paths), "results": res},
              open(args.out, "w"), indent=2)
    plot(res)


def plot(res):
    import matplotlib.pyplot as plt
    colors = ["#8a94a6", "#2a6db0", "#FABD0F", "#B90E31", "#1b7f5a", "#7b4fa0"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, (label, r) in enumerate(res.items()):
        for ax, m in zip(axes, ("amp", "psnr")):
            mu = [r[str(k)][m][0] for k in DARKEN]
            sd = [r[str(k)][m][1] for k in DARKEN]
            ax.errorbar(DARKEN, mu, yerr=sd, marker="o", capsize=3, color=colors[i % len(colors)],
                        label=label.replace("_", " "))
    axes[0].set_ylabel("noise gain (output σ / input σ)")
    axes[1].set_ylabel("PSNR vs clean image (dB)")
    for ax in axes:
        ax.set_xlabel("brightness kept (darkening factor)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    os.makedirs("outputs/figures/final", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"outputs/figures/final/synthetic_amplification.{ext}", dpi=200, bbox_inches="tight")
    print("saved outputs/figures/final/synthetic_amplification")


if __name__ == "__main__":
    main()
