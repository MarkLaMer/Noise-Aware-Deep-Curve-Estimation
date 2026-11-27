import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torchvision.utils as vutils
from torch.utils.data import ConcatDataset, DataLoader

from nadce.curves import apply_curves, apply_curves_with_gain
from nadce.data import LOLLowDataset
from nadce.losses import (adaptive_exposure_target, gain_loss, gated_tv_loss,
                          neighbor_consistency_loss, zero_dce_loss)
from nadce.model import build_model

from tqdm import tqdm  # progress bar

def main():
    # 2. Flags
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/LOL/our485/low")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--arch", type=str, default="dce", choices=["dce", "dcepp"])  # dcepp = Zero-DCE++
    parser.add_argument("--w-tv", type=float, default=None)  # smoothness weight; default 200 (Zero-DCE), 1600 for Zero-DCE++
    parser.add_argument("--extra-data", type=str, default=None)  # more low-light images (e.g. data/custom/train/low)
    parser.add_argument("--extra-repeat", type=int, default=1)    # how many times each extra image appears per epoch
    parser.add_argument("--init", type=str, default=None)          # start from a checkpoint (fine-tuning)
    parser.add_argument("--split", type=str, default="all", choices=["all", "train"])  # "train" holds out the validation images
    # noise-aware terms (0 disables a term; all zero = plain Zero-DCE)
    parser.add_argument("--lambda-gtv", type=float, default=0.0)
    parser.add_argument("--lambda-n2n", type=float, default=0.0)
    parser.add_argument("--lambda-gain", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=8.0)   # darkness-weight exponent
    parser.add_argument("--gmax", type=float, default=8.0)    # allowed effective gain before L_gain applies
    parser.add_argument("--exp-target", type=float, default=0.6)
    parser.add_argument("--adaptive-exp", action="store_true")  # per-image exposure target instead of a fixed one
    if torch.cuda.is_available(): #gpu-accelerated training
        parser.add_argument("--device", type=str, default="cuda")
    else:
        parser.add_argument("--device", type=str, default="cpu")

    # 3. Seeds, threads, output folder    
    args = parser.parse_args()
        # seeds: same seed = same random numbers = reproducible run
    random.seed(args.seed) 
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)  # Python, NumPy and PyTorch each have their own random-number generator

    # CPU threads: only change it if --threads was given
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    # output folder: default outputs/seed1, outputs/seed2, ...
    if args.out is None:
        args.out = f"outputs/seed{args.seed}"
    os.makedirs(args.out, exist_ok=True)

    # 4. Save the config:
    
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    
    torch.backends.cudnn.benchmark = True  # fixed 256x256 inputs: let cuDNN pick the fastest kernels
    ds = LOLLowDataset(args.data, limit=args.limit, split=args.split)
    if args.extra_data:
        extra = LOLLowDataset(args.extra_data)
        ds = ConcatDataset([ds] + [extra] * args.extra_repeat)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    model = build_model(args.arch).to(args.device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=args.device))
    print("device:", args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    terms = ["total", "spa", "exp", "col", "tv", "gtv", "n2n", "gain"]
    with open(os.path.join(args.out, "log.csv"), "w") as f:  # header row; wipes a log left by a previous run
        f.write(",".join(["epoch"] + terms) + "\n")

    # best epoch tracker setup
    best = float("inf") # The best total loss seen so far, which is inf cause we have nothing this far
    best_epoch = 0

    # Previews for image enhancement 
    x_fixed = torch.stack([ds[i] for i in range(4)]).to(args.device)

    # training loop: loop for every epoch (full pass over training images)
    for epoch in tqdm(range(args.epochs), desc="total", position=0):
        model.train() # switch model to "training mode" (standard practice)
        
        # logging dict: running totals for each loss term for this epoch, reset to 0 at start of each epoch
        sums = {k: 0.0 for k in terms}
        n = 0 # batches count
        
        bar = tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}", position=1, leave=False)
        for x in bar:                            # x is a batch of 8 low-light images (8, 3, 256, 256) 
            x = x.to(args.device)                # copy of this tensor to GPU (run in cuda) and save as x for future pointer
            A = model(x)                        # DCE-Net predicts 24 curve maps per image (8 * RGB), each in [-1, 1]
            y, gain = apply_curves_with_gain(x, A)  # LE(x) = x + A·x·(1 − x) applied 8 times, plus its slope dy/dx
            E = adaptive_exposure_target(x) if args.adaptive_exp else args.exp_target
            # total = weighted sum of the losses (no ground truth used),
            # parts = the weighted terms as plain floats, for logging only
            total, parts = zero_dce_loss(x, y, A, E, args.w_tv)
            extra = {}
            if args.lambda_gtv > 0:
                extra["gtv"] = args.lambda_gtv * gated_tv_loss(x, y, args.gamma)
            if args.lambda_n2n > 0:
                extra["n2n"] = args.lambda_n2n * neighbor_consistency_loss(model, x, y, apply_curves, args.gamma)
            if args.lambda_gain > 0:
                extra["gain"] = args.lambda_gain * gain_loss(x, gain, args.gmax, args.gamma)
            for k, v in extra.items():
                total = total + v
                parts[k] = v.item()

            # update total
            sums["total"] += total.item() #.item() turns the 1-number tensor into a plain float
            for k, v in parts.items():
                sums[k] += v # add each loss term to running total
            n += 1 # once per batch

            optimizer.zero_grad() # clears the previous batch’s gradients
            total.backward() # computes d(loss)/d(weight) for every weight
            # Gradient clipping rescales the gradients if their combined size (norm) is over 0.1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()  # Adam update

        # Make a dict of average_sum from the sums
        avg_sum = {}
        for k, v in sums.items(): # k = total, v = running sum, then "spa", then "exp", ...
            avg_sum[k] = v / n

        # Check and save the best epoch
        is_best = avg_sum["total"] < best
        best_epoch_tag = ""
        if is_best:
            best = avg_sum["total"]
            best_epoch = epoch + 1
            torch.save(model.state_dict(), os.path.join(args.out, "best.pth"))
            best_epoch_tag = "  *** new best"
        else:
            best_epoch_tag = ""

        # tqdm.write prints the epoch-average losses, not last batch’s losses anymore to avoid havign noisy output
        tqdm.write(f"epoch {epoch + 1}/{args.epochs}  {' '.join(f'{k}={v:.4f}' for k, v in avg_sum.items())} best {best:.4f} @ {best_epoch} {best_epoch_tag}")
        # torch.save overwrites last.pth with the current weights every epoch (so crash at most deletes one epoch)
        torch.save(model.state_dict(), os.path.join(args.out, "last.pth"))
        
        # Add to log.csv
        with open(os.path.join(args.out, "log.csv"), "a") as f: # "a" to append to the list another row
            f.write(",".join([str(epoch + 1)] + [f"{avg_sum[k]:.6f}" for k in terms]) + "\n")


        # 
        if (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            model.eval()
            with torch.no_grad():
                A_fixed = model(x_fixed)
                y_fixed = apply_curves(x_fixed, A_fixed)
                vutils.save_image(torch.cat([x_fixed, y_fixed]), os.path.join(args.out, f"preview_epoch{epoch + 1}.png"), nrow=4)

if __name__ == "__main__":
    main()