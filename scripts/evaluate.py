"""Evaluate a checkpoint at full resolution: PSNR, SSIM, LPIPS and excess noise.

    python scripts/evaluate.py --ckpt outputs/gpu_seed1/last.pth --save-dir outputs/eval_seed1
    python scripts/evaluate.py --ckpt outputs/tune_x/last.pth --data data/LOL/our485 --split val --json val.json
"""
import argparse
import json
import os
import warnings

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from nadce.curves import apply_curves
from nadce.data import split_paths
from nadce.metrics import excess_by_bin, flat_patch_rows
from nadce.model import arch_of, build_model


def load_u8(path):
    return np.array(Image.open(path).convert("RGB"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data", type=str, default="data/LOL/eval15")  # folder with low/ and high/
    parser.add_argument("--split", type=str, default="all", choices=["all", "val"])  # "val" = held-out our485 images
    # The official Zero-DCE code writes the curve as x + r·(x² − x), i.e. r = −A in our convention
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--save-dir", type=str, default=None)  # save enhanced images (figures, noise study)
    parser.add_argument("--json", type=str, default=None)      # write per-image and mean metrics
    parser.add_argument("--no-lpips", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model("dce" if args.official else arch_of(args.ckpt)).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    lpips_fn = None
    if not args.no_lpips:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import lpips
            lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device)

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    per_image, noise_rows = {}, []
    for path in split_paths(os.path.join(args.data, "low"), args.split):
        name = os.path.basename(path)
        low = load_u8(path)
        ref = load_u8(os.path.join(args.data, "high", name))  # reference: used only for metrics, never for training

        x = torch.from_numpy(low).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0  # full resolution, no resize
        with torch.no_grad():
            A = model(x)
            if args.official:
                A = -A
            y = apply_curves(x, A).clamp(0, 1)
        out = (y[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)  # metrics on 8-bit images, as saved

        m = {
            "psnr": float(peak_signal_noise_ratio(ref, out, data_range=255)),
            "ssim": float(structural_similarity(ref, out, channel_axis=2, data_range=255)),
            "brightness": float(out.mean() / 255),
        }
        if lpips_fn is not None:
            to_t = lambda a: torch.from_numpy(a).permute(2, 0, 1).float().unsqueeze(0).to(device) / 127.5 - 1
            with torch.no_grad():
                m["lpips"] = float(lpips_fn(to_t(out), to_t(ref)))
        per_image[name] = m
        noise_rows.append(flat_patch_rows(low, ref, out))

        if args.save_dir:
            Image.fromarray(out).save(os.path.join(args.save_dir, name))

    edges, excess_bins, excess_all = excess_by_bin(noise_rows)
    mean = {k: float(np.mean([m[k] for m in per_image.values()])) for k in next(iter(per_image.values()))}
    mean["excess_noise_darkest"] = excess_bins[0]
    mean["excess_noise_all"] = excess_all

    print(f"{args.ckpt}  n={len(per_image)}  " + "  ".join(f"{k}={v:.4f}" for k, v in mean.items()))
    print("excess noise by brightness bin (darkest first):", [round(v, 2) for v in excess_bins])

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({"ckpt": args.ckpt, "data": args.data, "split": args.split, "official": args.official,
                       "mean": mean, "excess_bins": excess_bins, "bin_edges": edges,
                       "per_image": per_image}, f, indent=2)


if __name__ == "__main__":
    main()
