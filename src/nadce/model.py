import torch
import torch.nn as nn
import torch.nn.functional as F


def init_weights(m):

    if isinstance(m, nn.Conv2d): #is this layer a conv?
        m.weight.data.normal_(0.0, 0.02) #overwrites the weights in place with random numbers of mean 0 and std 0.02


class DCENet(nn.Module):
    def __init__(self):
        super().__init__()
        # create e_conv1 ... e_conv7 here (see the layer table)
        # out = (H+2*padding-kernel)/stride+1 = (256+2*1-3) / 1+1 = 256
        self.e_conv1 = nn.Conv2d(3, 32, 3, 1, 1) ## in, out, kernel, stride, padding
        self.e_conv2 = nn.Conv2d(32, 32, 3, 1, 1)
        self.e_conv3 = nn.Conv2d(32, 32, 3, 1, 1)
        self.e_conv4 = nn.Conv2d(32, 32, 3, 1, 1)
        self.e_conv5 = nn.Conv2d(64, 32, 3, 1, 1)
        self.e_conv6 = nn.Conv2d(64, 32, 3, 1, 1)
        self.e_conv7 = nn.Conv2d(64, 24, 3, 1, 1)
        # 79,416 parameters in total

        # then apply the weight init
        self.apply(init_weights)

    def forward(self, x):
        x1 = F.relu(self.e_conv1(x))
        x2 = F.relu(self.e_conv2(x1))
        x3 = F.relu(self.e_conv3(x2))
        x4 = F.relu(self.e_conv4(x3))
        x5 = F.relu(self.e_conv5(torch.cat([x3,x4], 1)))
        x6 = F.relu(self.e_conv6(torch.cat([x2,x5], 1)))
        x7 = torch.tanh(self.e_conv7(torch.cat([x1,x6], 1)))

        return x7




class DSConv(nn.Module):
    """Depthwise-separable 3x3 conv: per-channel 3x3 followed by a 1x1 mix (Zero-DCE++)."""
    def __init__(self, cin, cout):
        super().__init__()
        self.depth = nn.Conv2d(cin, cin, 3, 1, 1, groups=cin)
        self.point = nn.Conv2d(cin, cout, 1)

    def forward(self, x):
        return self.point(self.depth(x))


class DCENetPP(nn.Module):
    """Zero-DCE++ (Li et al., TPAMI 2021): depthwise-separable DCE-Net predicting 3 curve maps
    that are shared by all 8 iterations, optionally estimated on a downsampled input."""
    def __init__(self, scale=1):
        super().__init__()
        self.scale = scale
        self.e_conv1 = DSConv(3, 32)
        self.e_conv2 = DSConv(32, 32)
        self.e_conv3 = DSConv(32, 32)
        self.e_conv4 = DSConv(32, 32)
        self.e_conv5 = DSConv(64, 32)
        self.e_conv6 = DSConv(64, 32)
        self.e_conv7 = DSConv(64, 3)
        self.apply(init_weights)

    def forward(self, x):
        xs = x if self.scale == 1 else F.interpolate(x, scale_factor=1 / self.scale, mode="bilinear")
        x1 = F.relu(self.e_conv1(xs))
        x2 = F.relu(self.e_conv2(x1))
        x3 = F.relu(self.e_conv3(x2))
        x4 = F.relu(self.e_conv4(x3))
        x5 = F.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = F.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        a = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        if self.scale != 1:
            a = F.interpolate(a, size=x.shape[2:], mode="bilinear")
        return a.repeat(1, 8, 1, 1)  # same 3 maps for each of the 8 steps, so the curve code is shared


ARCHS = {"dce": DCENet, "dcepp": DCENetPP}


def build_model(arch="dce"):
    return ARCHS[arch]()


def arch_of(ckpt_path):
    """Architecture recorded in the config.json next to a checkpoint (old runs have none: plain DCE-Net)."""
    import json
    import os
    cfg = os.path.join(os.path.dirname(ckpt_path), "config.json")
    if os.path.exists(cfg):
        return json.load(open(cfg)).get("arch", "dce")
    return "dce"
