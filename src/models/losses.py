import torch
import torch.nn.functional as F

from src.data.targets import QUAD_UNIT


def focal_loss(logits, target, ignore, alpha=2.0, beta=4.0):
    # cornernet's focal loss: only the exact cell is positive, its neighbours are punished less
    log_p = F.logsigmoid(logits)
    log_not_p = F.logsigmoid(-logits)
    p = torch.sigmoid(logits)
    positive = (target >= 0.999).float()
    keep = 1.0 - ignore
    pos_loss = -((1.0 - p) ** alpha) * log_p * positive
    neg_loss = -((1.0 - target) ** beta) * (p ** alpha) * log_not_p * (1.0 - positive)
    n_pos = positive.sum().clamp(min=1.0)
    return ((pos_loss + neg_loss) * keep).sum() / n_pos


def quad_loss(pred, target, weight):
    # pred, target: (B, 8, H, W), weight: (B, 1, H, W) = 1 / side at centre cells, else 0
    b, _, h, w = pred.shape
    pred = pred.view(b, 4, 2, h, w)
    target = target.view(b, 4, 2, h, w)
    # the border looks the same from all 4 sides, so any starting corner is a right answer
    errors = [(pred - torch.roll(target, shifts=r, dims=1)).abs().mean(dim=(1, 2)) for r in range(4)]
    best = torch.stack(errors, dim=1).min(dim=1).values.unsqueeze(1)  # (B, 1, H, W)
    n = (weight > 0).float().sum().clamp(min=1.0)
    # times the unit and over the side = error as a share of the marker side, the same for any size
    return (best * weight).sum() / n * QUAD_UNIT


def sub_loss(pred, target, mask):
    n = mask.sum().clamp(min=1.0)
    return ((pred - target).abs() * mask).sum() / (2.0 * n)


def total_loss(output, target, quad_gain=5.0):
    parts = {
        "centre": focal_loss(output["centre"], target["centre"], target["ignore"]),
        "corner": focal_loss(output["corner"], target["corner"], target["ignore"]),
        "quad": quad_loss(output["quad"], target["quad"], target["quad_weight"]) * quad_gain,
        "sub": sub_loss(output["sub"], target["sub"], target["sub_mask"]),
    }
    return sum(parts.values()), parts
