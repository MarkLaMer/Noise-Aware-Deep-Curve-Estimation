"""Rebuild the final report PDF from the current results in one command.

    python scripts/build_report.py              # summaries -> tables -> figures copied -> pdflatex x2
    python scripts/build_report.py --figures    # also regenerate the result figures and diagrams first
    python scripts/build_report.py --no-tables  # keep hand-edited docs/final/tables/*.tex

Steps:
  1. aggregate outputs/final/*/{metrics,lolv2,niqe}.json into outputs/final/summary{,_lolv2,_niqe}.json
     (the slide builder reads these too)
  2. scripts/make_tables.py -> docs/final/tables/{main,ablation,extra,numbers}.tex
  3. copy every PDF figure the .tex includes from outputs/figures/{final,diagrams} into docs/final/figures
  4. pdflatex twice (cross references), then copy the PDF to docs/CISC473_Group8_Final.pdf
  5. print the page count, remaining \\TBD markers and LaTeX warnings worth fixing

Edit the prose directly in docs/final/CISC473_Group8_Final.tex; numbers in the text come from the
macros in tables/numbers.tex (e.g. \\FullPsnr), so rerunning this script keeps them in sync.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DOC_DIR = os.path.join(ROOT, "docs", "final")
TEX = "CISC473_Group8_Final.tex"
FIG_SOURCES = [os.path.join(ROOT, "outputs", "figures", "final"), os.path.join(ROOT, "outputs", "figures", "diagrams")]
FIGURE_ARGS = ["--methods", "official=Official_Zero-DCE", "base=Zero-DCE_(ours)", "exp0.5=Exposure-only_(E=0.5)",
               "full=NA-DCE_(ours)"]


def run(cmd, cwd=ROOT, env=None, quiet=False):
    print(">", " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=quiet, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        if quiet:
            print(r.stdout[-3000:])
        sys.exit(f"failed: {' '.join(cmd)}")
    return r


def py_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")])
    env["CUDA_VISIBLE_DEVICES"] = "-1"  # figures and tables never need the GPU
    return env


def summaries(env):
    for fname, out in [("metrics.json", "summary.json"), ("lolv2.json", "summary_lolv2.json"),
                       ("niqe.json", "summary_niqe.json")]:
        run([sys.executable, "scripts/aggregate.py", "outputs/final", "--file", fname,
             "--json", f"outputs/final/{out}"], env=env, quiet=True)


def figures(env):
    run([sys.executable, "scripts/make_diagrams.py"], env=env)
    run([sys.executable, "scripts/make_figures.py", *FIGURE_ARGS], env=env)


def copy_figures(tex_src):
    os.makedirs(os.path.join(DOC_DIR, "figures"), exist_ok=True)
    missing = []
    for name in sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_src))):
        src = next((os.path.join(d, name) for d in FIG_SOURCES if os.path.exists(os.path.join(d, name))), None)
        if src:
            shutil.copy2(src, os.path.join(DOC_DIR, "figures", name))
        elif not os.path.exists(os.path.join(DOC_DIR, "figures", name)):
            missing.append(name)
    if missing:
        print("WARNING missing figures:", ", ".join(missing))


def compile_pdf():
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", TEX], cwd=DOC_DIR,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print("\n".join(l for l in r.stdout.splitlines() if l.startswith("!") or l.startswith("l."))[-2000:])
            sys.exit(f"pdflatex failed, see {os.path.join(DOC_DIR, TEX.replace('.tex', '.log'))}")
    log = open(os.path.join(DOC_DIR, TEX.replace(".tex", ".log")), encoding="latin-1").read()
    pages = re.search(r"Output written on .*?\((\d+) pages", log)
    warnings = [l for l in log.splitlines() if re.search(r"undefined|Overfull \\hbox \((\d{2,}|[5-9])", l)]
    return int(pages.group(1)) if pages else None, warnings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures", action="store_true", help="regenerate figures and diagrams first")
    ap.add_argument("--no-tables", action="store_true", help="do not regenerate tables/numbers")
    args = ap.parse_args()
    env = py_env()

    if not args.no_tables:
        summaries(env)
        run([sys.executable, "scripts/make_tables.py"], env=env)
    if args.figures:
        figures(env)
    tex_src = open(os.path.join(DOC_DIR, TEX), encoding="utf-8").read()
    copy_figures(tex_src)
    pages, warnings = compile_pdf()
    shutil.copy2(os.path.join(DOC_DIR, TEX.replace(".tex", ".pdf")), os.path.join(ROOT, "docs", TEX.replace(".tex", ".pdf")))

    body = tex_src.split("\\begin{document}", 1)[-1]
    tbd = [m.group(1) for m in re.finditer(r"\\TBD\{([^}]*)\}", body)]
    numbers = open(os.path.join(DOC_DIR, "tables", "numbers.tex"), encoding="utf-8").read()
    unfilled = re.findall(r"\\newcommand\{\\(\w+)\}\{\\TBD", numbers)
    used_unfilled = [m for m in unfilled if re.search(r"\\" + m + r"(?![A-Za-z])", body)]

    print(f"\nPDF: docs/{TEX.replace('.tex', '.pdf')}  ({pages} pages incl. appendix)")
    print(f"TBD markers in text: {len(tbd)}" + "".join(f"\n  - {t}" for t in tbd))
    print(f"number macros still missing data: {len(used_unfilled)}" + (f" ({', '.join(used_unfilled)})" if used_unfilled else ""))
    if warnings:
        print("LaTeX warnings:\n  " + "\n  ".join(warnings[:15]))


if __name__ == "__main__":
    main()
