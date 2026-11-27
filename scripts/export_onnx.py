"""Export a trained DCE-Net plus the curve application to a single ONNX graph for the desktop app.

    python scripts/export_onnx.py --ckpt outputs/final/full_s1/last.pth --out app/models/nadce.onnx

Graph inputs:  image (1,3,H,W) float in [0,1], any H and W; strength (1,) float, 1 = as trained.
Graph output:  enhanced (1,3,H,W) in [0,1].
Scaling the curve maps A by strength in [0,1] keeps every curve monotone, so it is a
safe "less enhancement" control.
"""
import argparse
import os
import warnings

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from nadce.curves import apply_curves
from nadce.model import arch_of, build_model


class Enhancer(nn.Module):
    def __init__(self, net, official=False):
        super().__init__()
        self.net = net
        self.sign = -1.0 if official else 1.0

    def forward(self, image, strength):
        A = self.net(image) * self.sign * strength.view(1, 1, 1, 1)
        return apply_curves(image, A).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--official", action="store_true")
    args = ap.parse_args()

    net = build_model("dce" if args.official else arch_of(args.ckpt))
    net.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model = Enhancer(net, args.official).eval()

    x = torch.rand(1, 3, 256, 384) * 0.2
    s = torch.ones(1)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    warnings.filterwarnings("ignore", category=DeprecationWarning)  # legacy exporter handles this graph cleanly
    torch.onnx.export(model, (x, s), args.out, input_names=["image", "strength"], output_names=["enhanced"],
                      dynamic_axes={"image": {2: "H", 3: "W"}, "enhanced": {2: "H", 3: "W"}},
                      opset_version=17, dynamo=False)

    # Check: same result as PyTorch at a different size than the export example
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    x2 = torch.rand(1, 3, 400, 600) * 0.2
    for st in (1.0, 0.5):
        ref = model(x2, torch.tensor([st])).detach().numpy()
        got = sess.run(None, {"image": x2.numpy(), "strength": np.array([st], np.float32)})[0]
        err = float(np.abs(ref - got).max())
        assert err < 1e-4, err
    print(f"exported {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB), max |onnx - torch| = {err:.2e}")


if __name__ == "__main__":
    main()
