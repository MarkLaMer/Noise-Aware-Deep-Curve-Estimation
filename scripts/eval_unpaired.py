"""No-reference evaluation (NIQE, lower is better) on unpaired real low-light sets.

    python scripts/eval_unpaired.py --ckpt outputs/final/full_s1/last.pth --json outputs/final/full_s1/niqe.json
    python scripts/eval_unpaired.py --input-only --json outputs/final/input/niqe.json   # NIQE of the dark inputs

Each subfolder of --data (DICM, LIME, MEF, NPE, NPE-ex1..3, VV) is one dataset. Images whose
longer side exceeds --max-side are downscaled first (as the desktop app does), which keeps
the large DICM/NPE photos tractable and the comparison identical across methods.
"""
import argparse
import glob
import json
import os
import warnings

import numpy as np
import torch
from PIL import Image

from nadce.curves import apply_curves
from nadce.model import arch_of, build_model

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def load(path, max_side):
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return np.array(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--input-only", action="store_true", help="score the unenhanced inputs")
    ap.add_argument("--data", default="data/unpaired")
    ap.add_argument("--max-side", type=int, default=1200)
    ap.add_argument("--json", required=True)
    ap.add_argument("--save-dir", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    if not args.input_only:
        model = build_model("dce" if args.official else arch_of(args.ckpt)).to(device)
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
        model.eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pyiqa
        niqe = pyiqa.create_metric("niqe", device=device)

    per_image, per_set = {}, {}
    for d in sorted(p for p in glob.glob(os.path.join(args.data, "*")) if os.path.isdir(p)):
        ds = os.path.basename(d)
        scores = []
        for path in sorted(p for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith(EXTS)):
            x = torch.from_numpy(load(path, args.max_side)).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            with torch.no_grad():
                if model is not None:
                    A = model(x)
                    x = apply_curves(x, -A if args.official else A).clamp(0, 1)
                x = (x * 255).round() / 255  # score the 8-bit image, as it would be saved
                s = float(niqe(x))
            scores.append(s)
            per_image[f"{ds}/{os.path.basename(path)}"] = s
            if args.save_dir:
                os.makedirs(os.path.join(args.save_dir, ds), exist_ok=True)
                out = (x[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                Image.fromarray(out).save(os.path.join(args.save_dir, ds, os.path.splitext(os.path.basename(path))[0] + ".png"))
        per_set[ds] = float(np.mean(scores))
    mean = {f"niqe_{k}": v for k, v in per_set.items()}
    mean["niqe"] = float(np.mean(list(per_image.values())))  # over all images
    print(args.ckpt or "input", "  ".join(f"{k}={v:.2f}" for k, v in mean.items()))
    os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
    json.dump({"ckpt": args.ckpt, "max_side": args.max_side, "mean": mean, "per_image": per_image},
              open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
