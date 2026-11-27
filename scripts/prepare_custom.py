"""Organise Mark's custom indoor low-light photos (data/Mark_photos_custom.zip) into a small dataset.

The 24 JPEGs are 12 dark / well-lit pairs of the same scenes, shot handheld (so not pixel-aligned:
the bright shots are qualitative references only, never used for PSNR). EXIF rotation is applied,
the long side is resized to 1200 px, and images are saved as PNG:

    data/custom/train/low/   8 dark shots, added to the zero-reference training set
    data/custom/test/low/    4 dark shots held out for figures, the user study and the app demo
    data/custom/test/high/   their well-lit shots (visual reference only)

    python scripts/prepare_custom.py
"""
import os
import zipfile

from PIL import Image, ImageOps

ZIP, ROOT, LONG = "data/Mark_photos_custom.zip", "data/custom", 1200
PAIRS = [  # (dark, bright), matched by scene
    ("APC_0004", "APC_0005"), ("APC_0006", "APC_0009"), ("APC_0010", "APC_0011"), ("APC_0013", "APC_0012"),
    ("APC_0014", "APC_0015"), ("APC_0017", "APC_0016"), ("APC_0018", "APC_0020"), ("APC_0022", "APC_0021"),
    ("APC_0023", "APC_0024"), ("APC_0028", "APC_0027"), ("APC_0029", "APC_0030"), ("APC_0032", "APC_0033"),
]
TEST = {"APC_0014", "APC_0022", "APC_0023", "APC_0029"}  # varied: object, very dark poster, light source, dim lantern


def load(z, stem):
    with z.open(f"{stem}.JPG") as f:
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    im.thumbnail((LONG, LONG), Image.LANCZOS)
    return im


def main():
    z = zipfile.ZipFile(ZIP)
    for i, (dark, bright) in enumerate(PAIRS, 1):
        split = "test" if dark in TEST else "train"
        name = f"scene{i:02d}.png"
        os.makedirs(os.path.join(ROOT, split, "low"), exist_ok=True)
        load(z, dark).save(os.path.join(ROOT, split, "low", name))
        if split == "test":
            os.makedirs(os.path.join(ROOT, split, "high"), exist_ok=True)
            load(z, bright).save(os.path.join(ROOT, split, "high", name))
        print(split, name, dark, bright)


if __name__ == "__main__":
    main()
