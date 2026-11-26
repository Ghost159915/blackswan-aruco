import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(c_in, c_out, stride=1):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class Block(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        # skip connection: the block only has to learn a correction
        return F.relu(out + x, inplace=True)


def stage(c_in, c_out, n_blocks):
    return nn.Sequential(conv_bn(c_in, c_out, stride=2), *[Block(c_out) for _ in range(n_blocks)])


class MarkerNet(nn.Module):
    def __init__(self, widths=(24, 48, 96, 160), depths=(1, 2, 3, 2), neck=48):
        super().__init__()
        self.stem = conv_bn(1, 16, stride=2)  # 1/2
        self.stage1 = stage(16, widths[0], depths[0])  # 1/4
        self.stage2 = stage(widths[0], widths[1], depths[1])  # 1/8
        self.stage3 = stage(widths[1], widths[2], depths[2])  # 1/16
        self.stage4 = stage(widths[2], widths[3], depths[3])  # 1/32, sees whole large markers
        self.lateral = nn.ModuleList(nn.Conv2d(c, neck, 1) for c in widths)
        self.smooth = nn.ModuleList(conv_bn(neck, neck) for _ in range(3))
        self.heat_tower = conv_bn(neck, neck)
        self.step_tower = conv_bn(neck, neck)
        self.heat = nn.Conv2d(neck, 2, 1)  # centre, corner
        self.steps = nn.Conv2d(neck, 10, 1)  # 8 quad + 2 sub
        # start out predicting "nothing here" so the first loss isn't swamped by background
        nn.init.constant_(self.heat.bias, -2.19)

    def forward(self, x):
        c1 = self.stage1(self.stem(x))
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        # top-down path: coarse maps know what, fine maps know where
        p = self.lateral[3](c4)
        for level, feature in ((2, c3), (1, c2), (0, c1)):
            p = F.interpolate(p, size=feature.shape[-2:], mode="nearest") + self.lateral[level](feature)
            p = self.smooth[level](p)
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
