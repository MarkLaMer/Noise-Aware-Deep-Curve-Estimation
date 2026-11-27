"""Parameters, FLOPs-free size and inference time of each architecture (Zero-DCE vs Zero-DCE++).

    python scripts/speed.py            # writes outputs/final/speed.json
"""
import json
import time

import torch

from nadce.curves import apply_curves
from nadce.model import ARCHS

SIZES = [(400, 600), (900, 1200)]


def bench(net, h, w, device, reps):
    x = torch.rand(1, 3, h, w, device=device) * 0.2
    with torch.no_grad():
        for _ in range(3):
            apply_curves(x, net(x))
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            apply_curves(x, net(x))
        if device == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000


def main():
    torch.set_num_threads(4)
    res = {}
    for name, cls in ARCHS.items():
        net = cls().eval()
        r = {"params": sum(p.numel() for p in net.parameters())}
        for h, w in SIZES:
            r[f"cpu_ms_{h}x{w}"] = bench(net, h, w, "cpu", 10)
            if torch.cuda.is_available():
                r[f"gpu_ms_{h}x{w}"] = bench(net.cuda(), h, w, "cuda", 50)
                net.cpu()
        res[name] = r
        print(name, {k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()})
    json.dump(res, open("outputs/final/speed.json", "w"), indent=2)


if __name__ == "__main__":
    main()
