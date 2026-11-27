"""LaTeX tables and number macros for the final report, generated from the run folders.

    python scripts/make_tables.py        -> docs/final/tables/{main,ablation,extra,numbers}.tex

Rerun after new results arrive; missing values print as "--" (tables) or a red marker (macros).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from aggregate import collect, summarise  # noqa: E402

FINAL, OUT = "outputs/final", "docs/final/tables"
MACRO = {"base": "Base", "exp0.5": "Exp", "gtv": "Gtv", "n2n": "Nn", "gain": "Gain", "full": "Full",
         "full_strong": "Strong", "official": "Off", "input": "In"}
NAMES = {"official": "Zero-DCE, official checkpoint", "base": "Zero-DCE, ours", "exp0.5": "Exposure-only ($E{=}0.5$)",
         "gtv": "+ gated TV ($\\lambda{=}10$)", "n2n": "+ neighbour ($\\lambda{=}300$)", "gain": "+ gain cap ($\\lambda{=}0.03$)",
         "full": "\\textbf{NA-DCE} (3, 100, 0.01)", "full_strong": "\\textbf{NA-DCE-S} (10, 300, 0.03)"}
# Published LOL v1 numbers (DiffLL, Table 1): PSNR, SSIM, LPIPS
PUBLISHED = [("RetinexNet~\\cite{wei2018deep}", "paired", 16.774, 0.462, 0.417),
             ("EnlightenGAN~\\cite{jiang2021enlightengan}", "unpaired", 17.606, 0.653, 0.372),
             ("RUAS~\\cite{liu2021ruas}", "zero-ref.", 16.405, 0.503, 0.364),
             ("SCI~\\cite{ma2022sci}", "zero-ref.", 14.784, 0.525, 0.366),
             ("Zero-DCE~\\cite{guo2020zero}", "zero-ref.", 14.861, 0.562, 0.372)]


def load(fname):
    return {k: summarise(v) for k, v in collect(FINAL, fname).items()}


def cell(s, key, fmt, std=True):
    if s is None or key not in s:
        return "--"
    m, sd = s[key]
    return fmt.format(m) + (f" {{\\scriptsize$\\pm${fmt.format(sd)}}}" if std and sd is not None else "")


def exposure_line(ev):
    """Darkest-bin excess noise predicted from brightness alone, fitted through the exposure-only runs."""
    pts = [(ev[k]["brightness"][0], ev[k]["excess_noise_darkest"][0]) for k in ("base", "exp0.5") if k in ev]
    return np.polyfit(*zip(*pts), 1) if len(pts) == 2 else None


def main():
    os.makedirs(OUT, exist_ok=True)
    ev, v2, nq = load("metrics.json"), load("lolv2.json"), load("niqe.json")
    fit = exposure_line(ev)
    resid = {k: s["excess_noise_darkest"][0] - np.polyval(fit, s["brightness"][0]) for k, s in ev.items()} if fit is not None else {}

    # main table: eval15
    rows = []
    for name, kind, p, s, l in PUBLISHED:
        rows.append(f"{name} & {kind} & {p:.2f} & {s:.3f} & {l:.3f} & -- & -- \\\\")
    rows.append("\\midrule")
    for k in ("official", "base", "exp0.5", "full", "full_strong"):
        s = ev.get(k)
        rows.append(f"{NAMES[k]} & zero-ref. & {cell(s, 'psnr', '{:.2f}')} & {cell(s, 'ssim', '{:.3f}')} & "
                    f"{cell(s, 'lpips', '{:.3f}')} & {cell(s, 'excess_noise_darkest', '{:.2f}')} & {cell(s, 'brightness', '{:.2f}', False)} \\\\")
    open(os.path.join(OUT, "main.tex"), "w").write(
        "\\begin{tabular}{llccccc}\n\\toprule\n\\textbf{Method} & \\textbf{Training} & \\textbf{PSNR}$\\uparrow$ & "
        "\\textbf{SSIM}$\\uparrow$ & \\textbf{LPIPS}$\\downarrow$ & \\textbf{Excess noise}$\\downarrow$ & \\textbf{Bright.} \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # ablation: eval15, each term alone at its selected weight, with noise below the exposure-only line
    rows = []
    for k in ("base", "exp0.5", "gtv", "n2n", "gain", "full", "full_strong"):
        s = ev.get(k)
        bins = " & ".join(f"{b:.2f}" for b in s["bins"][:3]) if s else "-- & -- & --"
        r = f"{resid[k]:+.2f}" if k in resid else "--"
        rows.append(f"{NAMES[k]} & {cell(s, 'psnr', '{:.2f}')} & {cell(s, 'ssim', '{:.3f}', False)} & "
                    f"{cell(s, 'lpips', '{:.3f}', False)} & {bins} & {cell(s, 'brightness', '{:.2f}', False)} & {r} \\\\")
        if k == "exp0.5":
            rows.append("\\midrule")
    open(os.path.join(OUT, "ablation.tex"), "w").write(
        "\\begin{tabular}{lcccccccc}\n\\toprule\n & & & & \\multicolumn{3}{c}{\\textbf{Excess noise by bin}} & & "
        "\\textbf{vs.\\ exposure} \\\\\n\\cmidrule(lr){5-7}\n\\textbf{Configuration} & \\textbf{PSNR} & \\textbf{SSIM} & "
        "\\textbf{LPIPS} & 1 (dark) & 2 & 3 & \\textbf{Bright.} & \\textbf{line} \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular}\n")

    # extra: LOL-v2 unseen pairs and NIQE
    rows = []
    for k in ("input", "official", "base", "exp0.5", "full", "full_strong"):
        s, n = v2.get(k), nq.get(k)
        name = "Dark input" if k == "input" else NAMES[k]
        rows.append(f"{name} & {cell(s, 'psnr', '{:.2f}')} & {cell(s, 'ssim', '{:.3f}', False)} & {cell(s, 'lpips', '{:.3f}', False)} & "
                    f"{cell(s, 'excess_noise_darkest', '{:.2f}', False)} & {cell(n, 'niqe', '{:.2f}')} \\\\")
    open(os.path.join(OUT, "extra.tex"), "w").write(
        "\\begin{tabular}{lccccc}\n\\toprule\n & \\multicolumn{4}{c}{\\textbf{LOL-v2-Real, 247 unseen pairs}} & "
        "\\textbf{Unpaired (205)} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-6}\n\\textbf{Method} & \\textbf{PSNR}$\\uparrow$ & "
        "\\textbf{SSIM}$\\uparrow$ & \\textbf{LPIPS}$\\downarrow$ & \\textbf{Excess}$\\downarrow$ & \\textbf{NIQE}$\\downarrow$ \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # number macros for the text, e.g. \FullPsnr, \StrongNoise, \GainResid, \FullVPsnr, \FullNiqe
    keys = [("Psnr", ev, "psnr", "{:.2f}"), ("Ssim", ev, "ssim", "{:.3f}"), ("Lpips", ev, "lpips", "{:.3f}"),
            ("Noise", ev, "excess_noise_darkest", "{:.2f}"), ("Bright", ev, "brightness", "{:.2f}"),
            ("VPsnr", v2, "psnr", "{:.2f}"), ("VSsim", v2, "ssim", "{:.3f}"), ("VLpips", v2, "lpips", "{:.3f}"),
            ("VNoise", v2, "excess_noise_darkest", "{:.2f}"), ("Niqe", nq, "niqe", "{:.2f}")]
    lines = []
    for cfg, m in MACRO.items():
        for suffix, src, key, fmt in keys:
            s = src.get(cfg)
            val = fmt.format(s[key][0]) if s and key in s else "\\TBD{?}"
            lines.append(f"\\newcommand{{\\{m}{suffix}}}{{{val}}}")
        lines.append(f"\\newcommand{{\\{m}Resid}}{{{f'{-resid[cfg]:.2f}' if cfg in resid else chr(92) + 'TBD{?}'}}}")
    open(os.path.join(OUT, "numbers.tex"), "w").write("\n".join(lines) + "\n")
    print("wrote", OUT, "| eval15:", sorted(ev), "| lolv2:", sorted(v2), "| niqe:", sorted(nq))


if __name__ == "__main__":
    main()
