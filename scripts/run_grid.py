"""Train and evaluate a grid of configurations, several runs in parallel on one GPU.

    python scripts/run_grid.py configs/tune.json            # validation sweep
    python scripts/run_grid.py configs/final.json --jobs 3  # final 3-seed runs, evaluated on eval15

Grid file: {"stage": "tune"|"final", "seeds": [..], "runs": {"name": ["--train", "--flags"], ...}}
Each run goes to outputs/<stage>/<name>_s<seed>/ with train.log, last.pth and metrics JSON.
A run whose metrics JSON already exists is skipped, so the script can be re-run after a crash.
"""
import argparse
import json
import os
import subprocess
import sys
import time

PY = sys.executable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()

    grid = json.load(open(args.grid))
    stage = grid["stage"]
    if stage == "tune":   # train without the validation images, score on them
        split_args, eval_args = ["--split", "train"], ["--data", "data/LOL/our485", "--split", "val"]
    else:                 # train on all 485, score once on the test set
        split_args, eval_args = ["--split", "all"], ["--data", "data/LOL/eval15"]

    queue = []
    for name, flags in grid["runs"].items():
        for seed in grid["seeds"]:
            out = os.path.join("outputs", stage, f"{name}_s{seed}")
            if os.path.exists(os.path.join(out, "metrics.json")):
                print(f"skip {out} (done)")
                continue
            queue.append((out, seed, flags))

    print(f"{len(queue)} runs, {args.jobs} in parallel")
    running, t0 = [], time.time()
    while queue or running:
        while queue and len(running) < args.jobs:
            out, seed, flags = queue.pop(0)
            os.makedirs(out, exist_ok=True)
            cmd = [PY, "scripts/train.py", "--seed", str(seed), "--epochs", str(args.epochs),
                   "--out", out, *split_args, *flags]
            log = open(os.path.join(out, "train.log"), "w")
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), out, log))
            print(f"[{(time.time() - t0) / 60:5.1f} min] start {out}: {' '.join(flags) or '(baseline)'}")
        time.sleep(5)
        for p, out, log in list(running):
            if p.poll() is None:
                continue
            log.close()
            running.remove((p, out, log))
            if p.returncode != 0:
                print(f"[{(time.time() - t0) / 60:5.1f} min] FAILED {out} (see train.log)")
                continue
            save = ["--save-dir", os.path.join(out, "eval")] if stage == "final" else []
            r = subprocess.run([PY, "scripts/evaluate.py", "--ckpt", os.path.join(out, "last.pth"),
                                "--json", os.path.join(out, "metrics.json"), *eval_args, *save],
                               capture_output=True, text=True)
            line = r.stdout.strip().splitlines()[0] if r.returncode == 0 else "EVAL FAILED " + r.stderr[-300:]
            print(f"[{(time.time() - t0) / 60:5.1f} min] done  {line}")

    print(f"all done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
