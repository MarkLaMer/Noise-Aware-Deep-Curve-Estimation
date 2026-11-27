import torch
import torch.nn.functional as F

W_SPA = 1
W_EXP = 10
W_COL = 5
W_TV = 200

def exposure_loss(y, E=0.6, patch=16):
    """y: enhanced image (B,3,H,W). E: scalar or per-image tensor (B,). Returns a scalar."""
    if torch.is_tensor(E):
        E = E.view(-1, 1, 1, 1)
    # brightness per pixel        -> (B,1,H,W)
    b = y.mean(dim=1, keepdim=True)  # b is (B, 1, 256, 256): one brightness value per pixel

    # average each patch x patch tile
    p = F.avg_pool2d(b, patch)  # 256 / 16 = 16 tiles across and 16 tiles down
    
    # squared distance from E, averaged into one number
    return ((p-E)**2).mean()


def color_loss(y):
    """y: enhanced image (B,3,H,W). Returns a scalar."""
    # 1. per-image channel means            -> (B,3)
    # 2. split into mR, mG, mB              -> (B,) each
    # 3. d_rg, d_rb, d_gb = squared differences between each pair
    # 4. k = sqrt(d_rg^2 + d_rb^2 + d_gb^2)  -> (B,)
    # 5. return the mean of k over the batch

    # mean over H and W
    m = y.mean(dim=(2,3)) #average over (height and width dimentions) the pixels
    # print("m:", m.shape)
    mR = m[:, 0] # index into m and pick dim 0 (: = first slot = images) and take only column 0
    mG = m[:, 1]
    mB = m[:, 2]
    # print("mR:", mR.shape, "mG:", mG.shape, "mB:", mB.shape)

    d_rg = (mR - mG) ** 2
    d_rb = (mR - mB) ** 2
    d_gb = (mG - mB) ** 2

    k = torch.sqrt(d_rg ** 2 + d_rb ** 2 + d_gb ** 2)
    # print("k:", k.shape)

    return k.mean()
    # print("loss:", loss)

def tv_loss(A):
    """
    Function measures how much the curve maps change from one pixel to its neighbour. 
    Smooth maps score low.
    """
    # get the sizes 
    B, _, H, W = A.shape
    # vertical differences 
    dh = A[:, :, 1:, :] - A[:, :, :-1, :] # 1: on the rows slot drops the first row; :-1 drops the last. Subtracting the two gives “each row minus the row above it” = offset 1 subtract
    h_tv = ((dh)**2).sum() #square it and add everything up into one number
    count_h = (H - 1) * W

    # horizontal differences
    dw = A[:, :, :, 1:] - A[:, :, :, :-1] 
    w_tv = ((dw)**2).sum()
    count_w = H * (W - 1)

    return 2 * (h_tv / count_h + w_tv / count_w) / B

def spatial_loss(x, y):
    """
    whether each region's brightness relative to its neighbours is 
    the same before (x) and after (y) enhancement.
    """
    # brightness per pixel        -> (B,1,H,W)
    a = x.mean(dim=1, keepdim=True)
    b = y.mean(dim=1, keepdim=True)

    # Shrink to 4×4 regions
    X = F.avg_pool2d(a, 4)
    Y = F.avg_pool2d(b, 4)

    #Pad both with ring of zeros
    Xp = F.pad(X, (1, 1, 1, 1)) # shape is (B, 1, 66, 66)
    Yp = F.pad(Y, (1, 1, 1, 1))

    # the centre windows
    cX = Xp[:, :, 1:-1, 1:-1] # 1:-1 drops the first and last row and column, which removes the zero ring, so cX equals X again
    cY = Yp[:, :, 1:-1, 1:-1]

    # left
    lX = Xp[:, :, 1:-1, 0:-2]
    lY = Yp[:, :, 1:-1, 0:-2]
    D_left = ((cX - lX) - (cY - lY)) ** 2
    
    # right
    rX = Xp[:, :, 1:-1, 2:]
    rY = Yp[:, :, 1:-1, 2:]
    D_right = ((cX - rX) - (cY - rY)) ** 2

    # up
    uX = Xp[:, :, 0:-2, 1:-1]
    uY = Yp[:, :, 0:-2, 1:-1]
    D_up = ((cX - uX) - (cY - uY)) ** 2

    # down
    dX = Xp[:, :, 2:, 1:-1]   
    dY = Yp[:, :, 2:, 1:-1]
    D_down = ((cX - dX) - (cY - dY)) ** 2

    return (D_left + D_right + D_up + D_down).mean()

def zero_dce_loss(x, y, A, E=0.6, w_tv=None):
    """combines the four losses (w_tv overrides the smoothness weight; Zero-DCE++ uses 1600)"""
    parts = {
        "spa": W_SPA * spatial_loss(x, y),
        "exp": W_EXP * exposure_loss(y, E), 
        "col": W_COL * color_loss(y),
        "tv":  (W_TV if w_tv is None else w_tv) * tv_loss(A)
    }

    total = sum(parts.values())

    return total, {k: v.item() for k, v in parts.items()}
    # That last part is a dict comprehension: 
    # “for every name k and value v in parts, store v.item() under k”. 
    # It’s a one-line loop that builds a new dict.



# ---------------------------------------------------------------------------
# Noise-aware terms (NA-DCE). All use only the low-light input x, so training
# stays zero-reference, and none adds network parameters.
# ---------------------------------------------------------------------------

def darkness_weight(x, gamma=8.0, k=5):
    """Per-pixel weight in [0,1] that is close to 1 in dark regions.

    Brightness is box-blurred over k x k first so the weight follows the scene's
    illumination rather than the noise itself. Detached: it is a fixed mask.
    """
    lum = x.mean(dim=1, keepdim=True)
    lum = F.avg_pool2d(lum, k, stride=1, padding=k // 2, count_include_pad=False)
    return ((1 - lum).clamp(0, 1) ** gamma).detach()


def gated_tv_loss(x, y, gamma=8.0):
    """Darkness-gated total variation of the enhanced image y (L1, edge-preserving).

    Unlike the baseline TV term, which smooths the curve maps A everywhere, this
    penalises pixel-to-pixel variation of the output, weighted by how dark the
    input was there, so noise in brightened shadows costs more than texture in
    already-lit regions.
    """
    w = darkness_weight(x, gamma)
    dh = (y[:, :, 1:, :] - y[:, :, :-1, :]).abs()
    dw = (y[:, :, :, 1:] - y[:, :, :, :-1]).abs()
    wh = 0.5 * (w[:, :, 1:, :] + w[:, :, :-1, :])
    ww = 0.5 * (w[:, :, :, 1:] + w[:, :, :, :-1])
    return (wh * dh).mean() + (ww * dw).mean()


def neighbor_subsample(img, generator=None):
    """Neighbor2Neighbor sampler: from every 2x2 cell pick two different, adjacent
    pixels, giving two half-resolution images with (nearly) the same content but
    independent noise. Returns the chosen pixel pairs; gather_cells applies them,
    so several tensors can be sampled at exactly the same pixels."""
    B, _, H, W = img.shape
    H2, W2 = H // 2, W // 2
    # cell positions 0..3 = top-left, top-right, bottom-left, bottom-right; the 8 ordered adjacent pairs
    pairs = torch.tensor([[0, 1], [0, 2], [1, 3], [2, 3], [1, 0], [2, 0], [3, 1], [3, 2]], device=img.device)
    choice = torch.randint(0, 8, (B, H2 * W2), device=img.device, generator=generator)
    idx = pairs[choice]  # (B, H2*W2, 2)
    return idx, H2, W2


def gather_cells(img, idx, H2, W2):
    B, C = img.shape[:2]
    img = img[:, :, :H2 * 2, :W2 * 2]
    cells = F.unfold(img, kernel_size=2, stride=2).view(B, C, 4, H2 * W2)
    i1 = idx[..., 0].unsqueeze(1).unsqueeze(2).expand(B, C, 1, H2 * W2)
    i2 = idx[..., 1].unsqueeze(1).unsqueeze(2).expand(B, C, 1, H2 * W2)
    g1 = cells.gather(2, i1).view(B, C, H2, W2)
    g2 = cells.gather(2, i2).view(B, C, H2, W2)
    return g1, g2


def neighbor_consistency_loss(model, x, y, curves_fn, gamma=8.0, mu=1.0):
    """Self-supervised denoising regulariser in the style of Neighbor2Neighbor.

    g1(x), g2(x) share content but carry independent noise. Enhancing g1(x) and
    asking it to match the enhanced full image sampled at the *other* pixel,
    g2(y), can only be done in expectation by removing noise (the noise in the
    target is independent of the input). The second term (mu) keeps enhancing a
    sub-image consistent with sub-sampling the enhanced image, as in N2N.
    Targets come from the full-resolution pass and are detached.
    """
    idx, H2, W2 = neighbor_subsample(x)
    gx1, _ = gather_cells(x, idx, H2, W2)
    gy1, gy2 = gather_cells(y.detach(), idx, H2, W2)
    w1, _ = gather_cells(darkness_weight(x, gamma), idx, H2, W2)
    y1 = curves_fn(gx1, model(gx1))
    rec = (w1 * (y1 - gy2) ** 2).mean()
    reg = (w1 * (y1 - gy1) ** 2).mean()
    return rec + mu * reg


def gain_loss(x, gain, g_max=8.0, gamma=8.0):
    """Curve-gain cap: penalise effective gain dy/dx above g_max, weighted by darkness.

    Noise in the output is roughly gain times noise in the input, so bounding
    the gain where the input is dark (low SNR) bounds noise amplification.
    """
    w = darkness_weight(x, gamma)
    return (w * F.relu(gain - g_max) ** 2).mean()


def adaptive_exposure_target(x, base=0.45, k=1.0, lo=0.45, hi=0.6):
    """Per-image exposure target E = clip(base + k * mean(x), lo, hi).

    The fixed E = 0.6 pushes genuinely dim scenes to the same brightness as
    everything else; this lets darker inputs settle at a lower target.
    """
    return (base + k * x.mean(dim=(1, 2, 3))).clamp(lo, hi).detach()
