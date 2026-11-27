"""Extra test-time evaluations for every final run (no retraining).

    python scripts/run_extra.py                 # all runs in outputs/final, skips finished files
    python scripts/aggregate.py outputs/final --file lolv2.json --json outputs/final/summary_lolv2.json

Per run folder it writes:
    metrics.json          LOL eval15 (only if missing, e.g. for copied baselines and the official checkpoint)
    lolv2.json            247 LOL-v2-Real pairs that do not appear in LOL v1 (data/LOLv2_unseen)
    niqe.json             NIQE on DICM, LIME, MEF, NPE(-ex1..3), VV
Enhanced images are saved only for seed 1 and the official checkpoint (figures, disk space).
"""
import argparse
import glob
import os
import subprocess
import sys
import time

PY = sys.executable
FINAL = "outputs/final"
OFFICIAL_CKPT = os.path.join("..", "Zero-DCE-official", "Epoch99.pth")
VENV_PY = os.path.join(".venv", "Scripts", "python.exe")
PY = VENV_PY if os.path.exists(VENV_PY) else PY


def log(msg):
    print(msg, flush=True)
    with open(os.path.join(FINAL, "run_extra.log"), "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def jobs_for(run):
    d = os.path.join(FINAL, run)
    official = run == "official"
    ckpt = OFFICIAL_CKPT if official else os.path.join(d, "last.pth")
    base = ["--ckpt", ckpt] + (["--official"] if official else [])
    keep = official or run.endswith("_s1")
    save = lambda sub: ["--save-dir", os.path.join(d, sub)] if keep else []
    jobs = [(os.path.join(d, "metrics.json"), ["scripts/evaluate.py", *base, "--save-dir", os.path.join(d, "eval")]),
            (os.path.join(d, "lolv2.json"), ["scripts/evaluate.py", *base, "--data", "data/LOLv2_unseen", *save("eval_lolv2")])]
    jobs.append((os.path.join(d, "niqe.json"), ["scripts/eval_unpaired.py", *base, *save("eval_unpaired")]))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None, help="run folders (default: all with last.pth, plus official)")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    runs = args.runs or (["official"] + sorted(os.path.basename(os.path.dirname(p))
                                               for p in glob.glob(os.path.join(FINAL, "*", "last.pth"))))
    queue = [(out, cmd) for r in runs for out, cmd in jobs_for(r) if not os.path.exists(out)]
    queue.insert(0, (os.path.join(FINAL, "input", "niqe.json"), ["scripts/eval_unpaired.py", "--input-only"]))
    if os.path.exists(queue[0][0]):
        queue.pop(0)
    env = dict(os.environ, PYTHONPATH="src")
    log(f"{len(queue)} evaluations over {len(runs)} runs  ({PY})")
    t0, running = time.time(), []
    while queue or running:
        while queue and len(running) < args.jobs:
            out, cmd = queue.pop(0)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            running.append((subprocess.Popen([PY, *cmd, "--json", out], env=env, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT, text=True), out))
        time.sleep(1)
        for p, out in list(running):
            if p.poll() is None:
                continue
            running.remove((p, out))
            text = p.stdout.read().strip().splitlines()
            ok = p.returncode == 0 and os.path.exists(out)
            msg = next((l for l in text if l.startswith(("outputs", "..", "input"))), text[-1] if text else "")
            log(f"[{(time.time() - t0) / 60:5.1f} min] {'done ' if ok else 'FAILED'} {out}  {msg[:160]}")
    log(f"all done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
