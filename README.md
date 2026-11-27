# NA-DCE: Noise-Aware Deep Curve Estimation

Noise-aware zero-reference low-light image enhancement, implemented from scratch in PyTorch. Extends Zero-DCE (Guo et al., CVPR 2020) with lightweight noise-aware loss terms: no paired training data, no added networks, no architectural changes, identical inference cost.

**CISC 473 Deep Learning, Capstone Project P02, Queen's University, Fall 2026**

Bella Xu · Mark Nistor

📄 [Final report (PDF)](docs/CISC473_Group8_Final.pdf) · [Midterm report](docs/CISC473_Group8_Midterm.pdf) · [Proposal](docs/CISC473_Group8_Proposal.pdf)
🖥️ **Windows app:** download `NA-DCE.exe` from the [Releases page](https://github.com/MarkLaMer/Noise-Aware-Deep-Curve-Estimation/releases)

## The idea

Zero-DCE brightens dark images by predicting a per-pixel tone curve, trained with zero reference images. None of its losses models noise, so brightening dark regions multiplies sensor noise: in the darkest regions of LOL, our Zero-DCE reproduction's output is 8.7x noisier than the real well-lit photo. NA-DCE adds three zero-reference loss terms, each weighted by input darkness:

1. **Darkness-gated smoothness** (`--lambda-gtv`): edge-preserving L1 total variation on the *output*, weighted by how dark the input was.
2. **Neighbour consistency** (`--lambda-n2n`): Neighbor2Neighbor-style self-supervision. Two sub-images built from neighbouring pixels share content but have independent noise; enhancing one must predict the other.
3. **Curve-gain cap** (`--lambda-gain`, `--gmax`): the exact slope dy/dx of the 8-step curve (the noise gain) is penalised above `gmax` in dark regions.

Plus an optional **adaptive exposure target** (`--adaptive-exp`) that lowers the exposure goal for darker scenes.

## Results

All our models are trained for 100 epochs on the 485 LOL training images (low-light images only) and reported as mean +/- standard deviation over 3 seeds. The official Zero-DCE checkpoint is a single model, so it has no standard deviation.

Excess noise is the output noise divided by the noise of the normal-light reference, measured in flat patches of the darkest fifth of each image. A value of 1.0 means as clean as the reference; lower is better. See `src/nadce/metrics.py`.

### LOL eval15 (15 paired test images)

| Method | PSNR (dB, higher better) | SSIM (higher better) | LPIPS (lower better) | Excess noise (lower better) | Brightness |
|---|---|---|---|---|---|
| Zero-DCE, official weights | 14.86 | 0.562 | 0.335 | 3.25 | 0.28 |
| Zero-DCE, our reproduction | 14.96 +/- 0.41 | 0.516 +/- 0.003 | 0.417 +/- 0.006 | 8.75 +/- 0.22 | 0.56 |
| Zero-DCE++, our reproduction | 14.19 +/- 0.05 | 0.528 +/- 0.000 | 0.409 +/- 0.002 | 7.32 +/- 0.01 | 0.58 |
| Exposure-only control (target 0.5) | 17.68 +/- 0.09 | 0.545 +/- 0.003 | 0.376 +/- 0.003 | 6.28 +/- 0.17 | 0.44 |
| + darkness-gated smoothness only | 17.15 +/- 0.54 | 0.544 +/- 0.004 | 0.378 +/- 0.006 | 6.35 +/- 0.27 | 0.49 |
| + neighbour consistency only | 18.25 +/- 0.16 | 0.562 +/- 0.003 | 0.361 +/- 0.004 | 5.19 +/- 0.18 | 0.45 |
| + gain cap only | 18.09 +/- 0.02 | 0.560 +/- 0.003 | 0.350 +/- 0.003 | 4.43 +/- 0.29 | 0.43 |
| **NA-DCE (all three terms)** | 18.24 +/- 0.13 | 0.562 +/- 0.001 | 0.352 +/- 0.003 | 4.81 +/- 0.13 | 0.44 |
| **NA-DCE-S (stronger weights)** | 18.14 +/- 0.10 | 0.571 +/- 0.002 | 0.343 +/- 0.003 | 3.77 +/- 0.20 | 0.40 |

The reference images have a mean brightness of about 0.45. The single-term rows use the default exposure target, like NA-DCE.

### Generalisation (no retraining)

LOL-v2: 247 harder real low-light pairs that do not appear in LOL v1. NIQE: no-reference quality score on 205 unpaired images from DICM, LIME, MEF, NPE and VV (lower is better; the unenhanced inputs score 3.86).

| Method | LOL-v2 PSNR (dB) | LOL-v2 excess noise | NIQE |
|---|---|---|---|
| Zero-DCE, official weights | 12.37 | 3.42 | 3.41 |
| Zero-DCE, our reproduction | 10.35 +/- 0.15 | 11.57 +/- 0.36 | 4.06 +/- 0.07 |
| Zero-DCE++, our reproduction | 9.86 +/- 0.02 | 8.81 +/- 0.05 | 4.55 +/- 0.02 |
| Exposure-only control (target 0.5) | 11.59 +/- 0.12 | 7.61 +/- 0.21 | 3.60 +/- 0.01 |
| NA-DCE | 11.28 +/- 0.15 | 4.80 +/- 0.12 | 3.70 +/- 0.06 |
| NA-DCE-S | 11.63 +/- 0.11 | 3.59 +/- 0.20 | 3.63 +/- 0.02 |

### What the numbers say

- On LOL eval15, NA-DCE beats both our Zero-DCE reproduction and the brightness-matched exposure-only control on PSNR, SSIM, LPIPS and noise. Lowering the exposure target alone explains part of the PSNR gain over the baseline, but not the noise reduction.
- On the harder LOL-v2 pairs, the noise reduction carries over (4.80 vs 7.61 for the control, 3.59 for NA-DCE-S), but the PSNR lead over the control does not.
- The official checkpoint has low noise and the best LOL-v2 PSNR and NIQE, largely because its output is much darker (brightness 0.28 vs 0.45 for the references). We do not claim an advantage over it.
- Zero-DCE++ (our retrain: depthwise-separable network with 10k parameters, TV weight 1600) behaves like our Zero-DCE baseline: bright and noisy.
- Speed: NA-DCE has exactly the inference cost of Zero-DCE (79k parameters, about 16 ms for a 400x600 image on an RTX 4070 Laptop GPU).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (source .venv/bin/activate on Linux/Mac)
pip install -r requirements.txt
pip install -e .
```

For GPU training, replace the CPU-only PyTorch build with the CUDA one (we used CUDA 13.0):

```bash
pip uninstall -y torch torchvision
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
```

## Data

Datasets are not committed. Download LOL (Wei et al., BMVC 2018) from https://daooshee.github.io/BMVC2018website/ and extract it to:

    data/LOL/our485/low/    485 training images (only the low-light images are used for training)
    data/LOL/our485/high/   used only to score the 49 held-out validation images (every 10th)
    data/LOL/eval15/low/    15 test inputs
    data/LOL/eval15/high/   15 test references (used only for metrics)

## Reproduce

Everything below runs from the repository root.

```bash
# 1. Tune loss weights on the validation split (seed 1, trains on 436 images, scores on 49)
python scripts/run_grid.py configs/tune.json
python scripts/aggregate.py outputs/tune

# 2. Final models: every configuration x 3 seeds on all 485 images, evaluated once on eval15
python scripts/run_grid.py configs/final.json
python scripts/evaluate.py --ckpt path/to/Epoch99.pth --official --json outputs/final/official/metrics.json --save-dir outputs/final/official/eval
python scripts/aggregate.py outputs/final --json outputs/final/summary.json

# 3. Figures
python scripts/make_diagrams.py
python scripts/make_figures.py --methods official=Official_Zero-DCE base=Zero-DCE_(ours) full=NA-DCE_(ours)
```

`run_grid.py` runs 3 trainings in parallel on one GPU (about 10 min per run on an RTX 4070 Laptop GPU) and skips runs that already have results. A single run:

```bash
python scripts/train.py --seed 1 --out outputs/my_run --lambda-gtv 1 --lambda-n2n 20 --lambda-gain 0.001
python scripts/evaluate.py --ckpt outputs/my_run/last.pth --save-dir outputs/my_run/eval
```

`Epoch99.pth` is the official Zero-DCE checkpoint from the official repository; `--official` accounts for its opposite curve sign.

Sanity checks:

```bash
python tests/check_model.py
python tests/check_curves.py
python tests/check_losses.py
python tests/check_noise_losses.py
```

## Desktop app

The easiest way to try NA-DCE is the Windows app: download `NA-DCE.exe` from the [Releases page](https://github.com/MarkLaMer/Noise-Aware-Deep-Curve-Estimation/releases) and double-click it. Nothing else needs to be installed.

What it does:

- Open a photo (or drag the path onto the exe), pick a model, and drag the before/after divider to compare.
- Strength slider (0 to 100 percent): blends between the input and the full enhancement in log space, so 50 percent looks half as bright, not half as strong.
- Colour slider (0 to 150 percent): scales saturation of the result.
- Clean dark areas (on by default): smooths near-black pixels before enhancement, so JPEG colour noise in deep shadows is not amplified into green and magenta blotches. Pixels that are already lit are not changed.
- Save writes the enhanced image as PNG or JPEG. Photos larger than 1200 px on the long side are resized to 1200 px first to keep CPU time short.

Models in the menu: NA-DCE (ours), our Zero-DCE reproduction, and the official Zero-DCE weights. All run as ONNX files on the CPU with onnxruntime, so the app does not need PyTorch or a GPU.

### Running the app from source

The ONNX models are already in `app/models`, so no training is needed. From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install numpy pillow onnxruntime
python app/nadce_app.py
python app/nadce_app.py path/to/photo.jpg      # open a photo directly
```

On Linux or Mac, use `source .venv/bin/activate` and make sure Python has Tkinter (for example `sudo apt install python3-tk`).

To replace the bundled models with your own checkpoints (needs the full `requirements.txt`):

```bash
python scripts/export_onnx.py --ckpt outputs/final/full_s1/last.pth --out app/models/nadce.onnx
python scripts/export_onnx.py --ckpt outputs/final/base_s1/last.pth --out app/models/zero_dce_baseline.onnx
```

Any `.onnx` file placed in `app/models` shows up in the model menu.

### Building the exe

```bash
pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File build_exe.ps1
```

This writes `dist/NA-DCE.exe` (about 46 MB, single file, no console window) with the models and icon bundled inside.

## Repository structure

    src/nadce/     model, curves (with gain), losses (baseline + noise-aware), dataset/splits, noise metric
    scripts/       train, evaluate, run_grid, aggregate, noise_study, export_onnx, figure scripts
    configs/       tuning and final experiment grids
    app/           desktop app, ONNX models, icon
    tests/         sanity checks
    docs/          proposal, midterm and final reports, presentation

## References

Zero-DCE (arXiv:2001.06826) · Zero-DCE++ (arXiv:2103.00860) · Neighbor2Neighbor (arXiv:2101.02824) · LOL / RetinexNet (arXiv:1808.04560) · LPIPS (arXiv:1801.03924). Full list in the final report.
