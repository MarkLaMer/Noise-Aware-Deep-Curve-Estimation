"""Collect metrics.json files into mean ± std tables (Markdown to stdout, LaTeX rows to a file).

    python scripts/aggregate.py outputs/tune            # validation sweep (1 seed: no std)
    python scripts/aggregate.py outputs/final --tex docs/final/results_rows.tex
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

KEYS = [("psnr", "PSNR", "{:.2f}"), ("ssim", "SSIM", "{:.3f}"), ("lpips", "LPIPS", "{:.3f}"),
        ("excess_noise_darkest", "Excess noise (darkest)", "{:.2f}"), ("excess_noise_all", "Excess noise (all)", "{:.2f}"),
        ("brightness", "Brightness", "{:.3f}"), ("niqe", "NIQE", "{:.2f}")]


def collect(root, fname="metrics.json"):
    groups = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(root, "*", fname))):
        name = re.sub(r"_s\d+$", "", os.path.basename(os.path.dirname(p)))
        groups[name].append(json.load(open(p)))
    return groups


def summarise(runs):
    out = {}
    for k, _, _ in KEYS:
        v = [r["mean"][k] for r in runs if k in r["mean"]]
        if v:
            out[k] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None)
    for k in runs[0]["mean"]:  # extra keys (e.g. per-dataset NIQE) not in the table columns
        if k not in out:
            v = [r["mean"][k] for r in runs if k in r["mean"]]
            out[k] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None)
    if "excess_bins" in runs[0]:
        out["bins"] = np.mean([r["excess_bins"] for r in runs], axis=0).tolist()
        out["bins_std"] = (np.std([r["excess_bins"] for r in runs], axis=0, ddof=1).tolist() if len(runs) > 1 else None)
    out["n"] = len(runs)
    return out


def fmt(mean_std, f):
    m, s = mean_std
    return f.format(m) + ("" if s is None else " ± " + f.format(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--tex", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--file", default="metrics.json", help="per-run file to collect, e.g. lolv2.json or niqe.json")
    args = ap.parse_args()

    summ = {name: summarise(runs) for name, runs in collect(args.root, args.file).items()}
    print("| config | n | " + " | ".join(lbl for _, lbl, _ in KEYS) + " |")
    print("|---" * (len(KEYS) + 2) + "|")
    for name, s in summ.items():
        print(f"| {name} | {s['n']} | " + " | ".join(fmt(s[k], f) if k in s else "-" for k, _, f in KEYS) + " |")
    print("\nexcess noise per brightness bin (darkest first):")
    for name, s in summ.items():
        if "bins" in s:
            print(f"  {name:16s}", [round(b, 2) for b in s["bins"]])

    if args.tex:
        with open(args.tex, "w") as f:
            for name, s in summ.items():
                cells = [fmt(s[k], f_).replace("±", "$\\pm$") if k in s else "--" for k, _, f_ in KEYS[:4]]
                f.write(f"% {name}\n{name} & " + " & ".join(cells) + " \\\\\n")
    if args.json:
        json.dump(summ, open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
