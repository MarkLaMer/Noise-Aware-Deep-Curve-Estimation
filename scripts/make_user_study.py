"""Build the perceptual user-study images: for each scene, the methods' outputs side by side
in a random order labelled A, B, C, ... The order key is written separately so the form stays blind.

    python scripts/make_user_study.py --methods official base pp full --night data/night

Methods are run folders in outputs/final (official, or <name>_s1). LOL scenes use the saved eval15
outputs; night photos (no ground truth) are enhanced here from each run's checkpoint.
Writes outputs/user_study/Q##.jpg, key.csv and form_questions.md.
Score the responses with:  python scripts/make_user_study.py --score responses.csv
"""
import argparse
import csv
import glob
import os
import random

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from nadce.curves import apply_curves
from nadce.model import arch_of, build_model

FINAL, OUT = "outputs/final", "outputs/user_study"
LOL_SCENES = ["665.png", "23.png", "179.png", "780.png", "1.png", "111.png", "493.png", "547.png"]
NAMES = {"official": "Zero-DCE (official)", "base": "Zero-DCE (ours)", "pp": "Zero-DCE++",
         "full": "NA-DCE", "full_strong": "NA-DCE-S"}


def run_dir(key):
    return os.path.join(FINAL, key if key == "official" else f"{key}_s1")


def enhancer(key):
    if key == "official":
        net, sign = build_model("dce"), -1.0
        net.load_state_dict(torch.load("../Zero-DCE-official/Epoch99.pth", map_location="cpu"))
    else:
        ckpt = os.path.join(run_dir(key), "last.pth")
        net, sign = build_model(arch_of(ckpt)), 1.0
        net.load_state_dict(torch.load(ckpt, map_location="cpu"))
    net.eval()

    def f(img):
        x = torch.from_numpy(np.asarray(img, np.float32) / 255).permute(2, 0, 1)[None]
        with torch.no_grad():
            y = apply_curves(x, sign * net(x)).clamp(0, 1)
        return Image.fromarray((y[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    return f


def panel(images, width=520):
    font = ImageFont.load_default(size=28) if hasattr(ImageFont, "load_default") else None
    ims = [im.resize((width, round(im.height * width / im.width))) for im in images]
    h = ims[0].height
    canvas = Image.new("RGB", (width * len(ims) + 12 * (len(ims) - 1), h + 44), "white")
    d = ImageDraw.Draw(canvas)
    for i, im in enumerate(ims):
        x = i * (width + 12)
        canvas.paste(im, (x, 44))
        d.text((x + width // 2, 22), chr(65 + i), fill="black", anchor="mm", font=font)
    return canvas


def build(methods, night_dir, seed):
    rng = random.Random(seed)
    os.makedirs(OUT, exist_ok=True)
    scenes = [("lol", s) for s in LOL_SCENES]
    if night_dir and os.path.isdir(night_dir):
        scenes += [("night", p) for p in sorted(glob.glob(os.path.join(night_dir, "*")))
                   if p.lower().endswith((".jpg", ".jpeg", ".png"))]
    enh = {}
    rows, md = [], ["# User study: form questions", "",
                    "Form setup (Google Forms): one question per image below, type *Multiple choice*,",
                    "options A, B, C... Required. Shuffle question order: on. Collect no names or emails.", "",
                    "Intro text: *Each image shows the same dark photo brightened by different methods. "
                    "Pick the one that looks best overall: well exposed, natural colours, least grainy noise.*", ""]
    for qi, (kind, s) in enumerate(scenes, 1):
        if kind == "lol":
            outs = [Image.open(os.path.join(run_dir(m), "eval", s)).convert("RGB") for m in methods]
        else:
            src = Image.open(s).convert("RGB")
            src.thumbnail((1200, 1200))
            outs = []
            for m in methods:
                enh.setdefault(m, enhancer(m))
                outs.append(enh[m](src))
        order = list(range(len(methods)))
        rng.shuffle(order)
        panel([outs[i] for i in order]).save(os.path.join(OUT, f"Q{qi:02d}.jpg"), quality=92)
        rows.append([f"Q{qi:02d}", os.path.basename(s), kind] + [methods[i] for i in order])
        md += [f"**Q{qi:02d}.** Which version looks best? (image Q{qi:02d}.jpg)  Options: "
               + ", ".join(chr(65 + i) for i in range(len(methods))), ""]
    with open(os.path.join(OUT, "key.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["question", "scene", "kind"] + [chr(65 + i) for i in range(len(methods))]] + rows)
    open(os.path.join(OUT, "form_questions.md"), "w", encoding="utf-8").write("\n".join(md))
    print(f"wrote {len(rows)} questions to {OUT}")


def score(responses):
    """responses: the Google Forms CSV export (one column per question whose header starts with Q##)."""
    key = {r["question"]: r for r in csv.DictReader(open(os.path.join(OUT, "key.csv")))}
    votes, n = {}, 0
    for r in csv.DictReader(open(responses, encoding="utf-8")):
        n += 1
        for col, ans in r.items():
            q = col.strip()[:3]
            if q in key and ans and ans.strip()[:1] in key[q]:
                m = key[q][ans.strip()[:1]]
                votes[m] = votes.get(m, 0) + 1
    total = sum(votes.values())
    print(f"{n} participants, {total} votes")
    for m, v in sorted(votes.items(), key=lambda kv: -kv[1]):
        print(f"  {NAMES.get(m, m):22s} {v:4d}  {100 * v / total:5.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["official", "base", "pp", "full"])
    ap.add_argument("--night", default="data/night")
    ap.add_argument("--seed", type=int, default=473)
    ap.add_argument("--score", default=None, help="Google Forms response CSV to tally")
    a = ap.parse_args()
    score(a.score) if a.score else build(a.methods, a.night, a.seed)


if __name__ == "__main__":
    main()
