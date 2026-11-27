import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# every swappable part is a name here, so a run can choose it with --model key=value
ACTIVATIONS = {
    "relu": lambda: nn.ReLU(inplace=True),
    "leakyrelu": lambda: nn.LeakyReLU(0.1, inplace=True),
    "relu6": lambda: nn.ReLU6(inplace=True),  # behaves better when squeezed to 8-bit on edge chips
    "silu": lambda: nn.SiLU(inplace=True),  # also called swish
    "hardswish": lambda: nn.Hardswish(inplace=True),  # cheap straight-line copy of silu
    "gelu": lambda: nn.GELU(),
}


def norm_layer(kind, channels):
    if kind == "group":
        # groups of channels normalised together; doesn't depend on the batch size
        return nn.GroupNorm(math.gcd(8, channels), channels)
    return nn.BatchNorm2d(channels)


def conv_bn(c_in, c_out, stride=1, act="relu", norm="batch"):
    # conv, norm, activation; the activation has no weights, so old checkpoints still load
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False),
        norm_layer(norm, c_out),
        ACTIVATIONS[act](),
    )


class SqueezeExcite(nn.Module):
    # looks at the whole map once and turns each channel up or down
    def __init__(self, channels, squeeze=4):
        super().__init__()
        self.down = nn.Conv2d(channels, channels // squeeze, 1)
        self.up = nn.Conv2d(channels // squeeze, channels, 1)

    def forward(self, x):
        weights = F.adaptive_avg_pool2d(x, 1)  # (B, C, 1, 1)
        return x * torch.sigmoid(self.up(F.relu(self.down(weights), inplace=True)))


class CoordAttention(nn.Module):
    # like squeeze-excite, but keeps which row and which column a channel fired in
    def __init__(self, channels, squeeze=8):
        super().__init__()
        mid = max(8, channels // squeeze)
        self.mix = nn.Sequential(nn.Conv2d(channels, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.rows = nn.Conv2d(mid, channels, 1)
        self.cols = nn.Conv2d(mid, channels, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        along_rows = x.mean(dim=3, keepdim=True)  # (B, C, H, 1)
        along_cols = x.mean(dim=2, keepdim=True).transpose(2, 3)  # (B, C, W, 1)
        both = self.mix(torch.cat([along_rows, along_cols], dim=2))
        rows, cols = torch.split(both, [h, w], dim=2)
        return x * torch.sigmoid(self.rows(rows)) * torch.sigmoid(self.cols(cols.transpose(2, 3)))


def attention_layer(kind, channels):
    if kind == "se":
        return SqueezeExcite(channels)
    if kind == "coord":
        return CoordAttention(channels)
    return None


class Block(nn.Module):
    # resnet basic block: two 3x3 convs and a skip connection
    def __init__(self, channels, act="relu", norm="batch", attention="none"):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn1 = norm_layer(norm, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = norm_layer(norm, channels)
        self.act1, self.act2 = ACTIVATIONS[act](), ACTIVATIONS[act]()
        # only created when asked for, so older checkpoints still load
        if attention != "none":
            self.att = attention_layer(attention, channels)

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if hasattr(self, "att"):
            out = self.att(out)
        # skip connection: the block only has to learn a correction
        return self.act2(out + x)


class RepUnit(nn.Module):
    # repvgg: trains as 3x3 + 1x1 + identity branches, then merges into one 3x3 conv for deployment
    def __init__(self, channels, act="relu"):
        super().__init__()
        self.k3 = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1, bias=False), nn.BatchNorm2d(channels))
        self.k1 = nn.Sequential(nn.Conv2d(channels, channels, 1, 1, 0, bias=False), nn.BatchNorm2d(channels))
        self.skip = nn.BatchNorm2d(channels)
        self.act = ACTIVATIONS[act]()
        self.merged = None

    def forward(self, x):
        if self.merged is not None:
            return self.act(self.merged(x))
        return self.act(self.k3(x) + self.k1(x) + self.skip(x))

    @staticmethod
    def fold(kernel, bn):
        # a conv followed by batchnorm is the same as one conv with a scaled kernel and a bias
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        return kernel * scale.reshape(-1, 1, 1, 1), bn.bias - bn.running_mean * scale

    @torch.no_grad()
    def merge(self):
        if self.merged is not None:
            return
        channels = self.k3[0].out_channels
        k3, b3 = self.fold(self.k3[0].weight, self.k3[1])
        k1, b1 = self.fold(F.pad(self.k1[0].weight, [1, 1, 1, 1]), self.k1[1])  # 1x1 sits in the middle of a 3x3
        eye = torch.zeros_like(self.k3[0].weight)
        eye[torch.arange(channels), torch.arange(channels), 1, 1] = 1.0  # identity as a 3x3 kernel
        ks, bs = self.fold(eye, self.skip)
        self.merged = nn.Conv2d(channels, channels, 3, 1, 1, bias=True).to(eye.device)
        self.merged.weight.copy_(k3 + k1 + ks)
        self.merged.bias.copy_(b3 + b1 + bs)
        del self.k3, self.k1, self.skip  # not used any more; keeps the parameter count honest


class RepBlock(nn.Module):
    # two repvgg units, so depth and cost match the basic block
    def __init__(self, channels, act="relu", norm="batch", attention="none"):
        super().__init__()
        if norm != "batch":
            raise ValueError("repvgg merges batchnorm into the conv, so it needs norm=batch")
        self.unit1, self.unit2 = RepUnit(channels, act), RepUnit(channels, act)
        if attention != "none":
            self.att = attention_layer(attention, channels)

    def forward(self, x):
        out = self.unit2(self.unit1(x))
        return self.att(out) if hasattr(self, "att") else out


class InvertedBlock(nn.Module):
    # mobilenetv2: widen 4x with a 1x1, filter each channel on its own, narrow back; the conv cousin of a transformer ffn
    def __init__(self, channels, act="relu", norm="batch", attention="none", expand=4):
        super().__init__()
        wide = channels * expand
        self.widen = nn.Sequential(nn.Conv2d(channels, wide, 1, bias=False), norm_layer(norm, wide), ACTIVATIONS[act]())
        self.filter = nn.Sequential(nn.Conv2d(wide, wide, 3, 1, 1, groups=wide, bias=False), norm_layer(norm, wide),
                                    ACTIVATIONS[act]())
        self.narrow = nn.Sequential(nn.Conv2d(wide, channels, 1, bias=False), norm_layer(norm, channels))
        if attention != "none":
            self.att = attention_layer(attention, wide)

    def forward(self, x):
        out = self.filter(self.widen(x))
        if hasattr(self, "att"):
            out = self.att(out)
        # no activation after the add: squeezing back to few channels already loses enough
        return x + self.narrow(out)


class ConvNextBlock(nn.Module):
    # convnext: one wide 7x7 per-channel filter to see more, then the ffn-style widen and narrow
    def __init__(self, channels, act="gelu", norm="batch", attention="none", expand=4):
        super().__init__()
        self.filter = nn.Sequential(nn.Conv2d(channels, channels, 7, 1, 3, groups=channels, bias=False),
                                    norm_layer(norm, channels))
        self.widen = nn.Conv2d(channels, channels * expand, 1)
        self.act = ACTIVATIONS[act]()
        self.narrow = nn.Conv2d(channels * expand, channels, 1)
        # starts each block almost switched off, so a deep stack trains steadily
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 1e-2))
        if attention != "none":
            self.att = attention_layer(attention, channels)

    def forward(self, x):
        out = self.narrow(self.act(self.widen(self.filter(x)))) * self.scale
        if hasattr(self, "att"):
            out = self.att(out)
        return x + out


BLOCKS = {"basic": Block, "repvgg": RepBlock, "inverted": InvertedBlock, "convnext": ConvNextBlock}


def stage(c_in, c_out, n_blocks, block="basic", act="relu", norm="batch", attention="none"):
    blocks = [BLOCKS[block](c_out, act=act, norm=norm, attention=attention) for _ in range(n_blocks)]
    return nn.Sequential(conv_bn(c_in, c_out, 2, act, norm), *blocks)


def tower(channels, depth, act="relu", norm="batch"):
    # depth 1 is a bare conv_bn so the default network keeps its old layer names
    if depth == 1:
        return conv_bn(channels, channels, 1, act, norm)
    return nn.Sequential(*[conv_bn(channels, channels, 1, act, norm) for _ in range(depth)])


class MarkerNet(nn.Module):
    def __init__(self, widths=(24, 48, 96, 160), depths=(1, 2, 3, 2), neck=48, fpn=True, head_depth=1,
                 act="relu", norm="batch", block="basic", attention="none", se=False):
        super().__init__()
        if se:
            attention = "se"  # the older way of asking for squeeze-excite
        for name, value, options in (("act", act, ACTIVATIONS), ("block", block, BLOCKS),
                                     ("attention", attention, ("none", "se", "coord")), ("norm", norm, ("batch", "group"))):
            if value not in options:
                # a typo would otherwise train the wrong network without a word
                raise ValueError(f"{name}={value!r}, choose from {sorted(options)}")
        # kept so a checkpoint can rebuild exactly this network
        self.args = {"widths": list(widths), "depths": list(depths), "neck": neck, "fpn": fpn, "head_depth": head_depth,
                     "act": act, "norm": norm, "block": block, "attention": attention}
        self.fpn = fpn
        parts = {"block": block, "act": act, "norm": norm, "attention": attention}
        self.stem = conv_bn(1, 16, 2, act, norm)  # 1/2
        self.stage1 = stage(16, widths[0], depths[0], **parts)  # 1/4
        self.stage2 = stage(widths[0], widths[1], depths[1], **parts)  # 1/8
        self.stage3 = stage(widths[1], widths[2], depths[2], **parts)  # 1/16
        self.stage4 = stage(widths[2], widths[3], depths[3], **parts)  # 1/32, sees whole large markers
        self.lateral = nn.ModuleList(nn.Conv2d(c, neck, 1) for c in widths)
        self.smooth = nn.ModuleList(conv_bn(neck, neck, 1, act, norm) for _ in range(3))
        self.heat_tower = tower(neck, head_depth, act, norm)
        self.step_tower = tower(neck, head_depth, act, norm)
        self.heat = nn.Conv2d(neck, 2, 1)  # centre, corner
        self.steps = nn.Conv2d(neck, 10, 1)  # 8 quad + 2 sub
        # start out predicting "nothing here" so the first loss isn't swamped by background
        nn.init.constant_(self.heat.bias, -2.19)

    def deploy(self):
        # merge repvgg branches into single convs; only valid for inference, call after eval()
        for module in self.modules():
            if isinstance(module, RepUnit):
                module.merge()
        return self

    def forward(self, x):
        c1 = self.stage1(self.stem(x))
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        if self.fpn:
            # top-down path: coarse maps know what, fine maps know where
            p = self.lateral[3](c4)
            for level, feature in ((2, c3), (1, c2), (0, c1)):
                p = F.interpolate(p, size=feature.shape[-2:], mode="nearest") + self.lateral[level](feature)
                p = self.smooth[level](p)
        else:
            # no neck: the heads only get the fine 1/4 map, stages 2 to 4 are left unused
            p = self.smooth[0](self.lateral[0](c1))
        heat = self.heat(self.heat_tower(p))
        steps = self.steps(self.step_tower(p))
        return {
            "centre": heat[:, 0:1],  # logits
            "corner": heat[:, 1:2],  # logits
            "quad": steps[:, 0:8],
            "sub": steps[:, 8:10],
        }


if __name__ == "__main__":
    model = MarkerNet()
    n_params = sum(p.numel() for p in model.parameters())
    out = model(torch.zeros(1, 1, 480, 640))
    print(f"{n_params / 1e6:.2f} M parameters")
    for name, value in out.items():
        print(name, tuple(value.shape))
