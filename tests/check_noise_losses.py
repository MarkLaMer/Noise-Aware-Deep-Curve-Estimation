import torch

from nadce.curves import apply_curves, apply_curves_with_gain
from nadce.losses import (adaptive_exposure_target, darkness_weight, gain_loss,
                          gated_tv_loss, gather_cells, neighbor_consistency_loss,
                          neighbor_subsample)
from nadce.model import DCENet

torch.manual_seed(0)

# Gain: matches apply_curves output, and equals a finite-difference slope
x = torch.rand(2, 3, 16, 16) * 0.3
A = torch.rand(2, 24, 16, 16) * 2 - 1
y, g = apply_curves_with_gain(x, A)
assert torch.allclose(y, apply_curves(x, A))
eps = 1e-3
fd = (apply_curves(x + eps, A) - apply_curves(x - eps, A)) / (2 * eps)
assert torch.allclose(g, fd, atol=1e-2), (g - fd).abs().max()
# A = 1 everywhere at x ~ 0: each step doubles the slope, so gain -> 2^8
_, g0 = apply_curves_with_gain(torch.zeros(1, 3, 4, 4), torch.ones(1, 24, 4, 4))
assert torch.allclose(g0, torch.full_like(g0, 256.0))
# Monotone curves: gain is never negative for |A| <= 1
assert (g >= 0).all()

# Darkness weight: 1 on black, 0 on white, in [0,1]
assert torch.allclose(darkness_weight(torch.zeros(1, 3, 8, 8)), torch.ones(1, 1, 8, 8))
assert torch.allclose(darkness_weight(torch.ones(1, 3, 8, 8)), torch.zeros(1, 1, 8, 8))

# Gated TV: zero on a constant output; larger when the same noise sits in a dark region
flat = torch.full((1, 3, 32, 32), 0.5)
assert gated_tv_loss(torch.zeros_like(flat), flat).item() == 0.0
noise = torch.randn(1, 3, 32, 32) * 0.05
dark_in, bright_in = torch.full_like(flat, 0.02), torch.full_like(flat, 0.5)
assert gated_tv_loss(dark_in, flat + noise) > 5 * gated_tv_loss(bright_in, flat + noise)

# Neighbour sampler: two half-size images, from different pixels of the same 2x2 cell
img = torch.arange(16.).view(1, 1, 4, 4)
idx, H2, W2 = neighbor_subsample(img)
g1, g2 = gather_cells(img, idx, H2, W2)
assert g1.shape == (1, 1, 2, 2) and (g1 != g2).all()
cell_of = lambda v: (v // 4 // 2) * 2 + (v % 4) // 2   # which 2x2 cell a pixel value belongs to
assert (cell_of(g1) == cell_of(g2)).all()

# Neighbour consistency: scalar, gradients reach the network
model = DCENet()
x = torch.rand(2, 3, 32, 32) * 0.2
y = apply_curves(x, model(x))
l = neighbor_consistency_loss(model, x, y, apply_curves)
assert l.dim() == 0 and l.item() >= 0
l.backward()
assert model.e_conv1.weight.grad is not None

# Gain loss: zero when gain is under the cap, positive above it
assert gain_loss(x, torch.full_like(x, 4.0), g_max=8).item() == 0.0
assert gain_loss(x, torch.full_like(x, 20.0), g_max=8).item() > 0

# Adaptive exposure: within bounds, darker input -> lower (or equal) target
E = adaptive_exposure_target(torch.stack([torch.full((3, 8, 8), 0.01), torch.full((3, 8, 8), 0.3)]))
assert E.shape == (2,) and (E >= 0.45).all() and (E <= 0.6).all() and E[0] <= E[1]

print("noise-aware losses OK")
