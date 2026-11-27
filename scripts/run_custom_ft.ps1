# Zero-DCE++ (one run at a time: parallel runs overflowed the 8 GB GPU and ran ~100x slower),
# then NA-DCE fine-tuned on LOL + Mark's custom photos, each evaluated on eval15.
$env:PYTHONPATH = "src"
python scripts/run_grid.py configs/final_pp.json --jobs 1
python scripts/speed.py
foreach ($s in 1, 2, 3) {
    $out = "outputs/final/full_custom_s$s"
    if (Test-Path "$out/metrics.json") { continue }
    python scripts/train.py --seed $s --epochs 30 --lr 5e-5 --out $out --init "outputs/final/full_s$s/last.pth" `
        --extra-data data/custom/train/low --extra-repeat 10 --lambda-gtv 3 --lambda-n2n 100 --lambda-gain 0.01
    python scripts/evaluate.py --ckpt "$out/last.pth" --json "$out/metrics.json" --save-dir "$out/eval"
}
Write-Host "all done"
