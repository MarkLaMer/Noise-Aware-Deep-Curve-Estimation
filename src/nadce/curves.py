import torch

def apply_curves(x, A):
    """x: (B,3,H,W) in [0,1]. A: (B,24,H,W) in [-1,1].
    Returns the enhanced image (B,3,H,W) after 8 iterations."""

    maps = torch.split(A, 3, dim=1) # split A into 8 chunks of 3 channels

    for i in range(8):
        x = x + maps[i] * x * (1-x)

    return x

def apply_curves_with_gain(x, A):
    """Like apply_curves, but also returns the effective per-pixel gain dy/dx.

    One step is I' = I + a*I*(1-I), whose slope is 1 + a*(1-2I). The slope of the
    8-step composition is the product of the per-step slopes (chain rule), which
    is the factor by which small input noise is multiplied at that pixel.
    """
    maps = torch.split(A, 3, dim=1)
    gain = torch.ones_like(x)
    for i in range(8):
        gain = gain * (1 + maps[i] * (1 - 2 * x))
        x = x + maps[i] * x * (1 - x)
    return x, gain
