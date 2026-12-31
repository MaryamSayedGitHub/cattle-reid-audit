"""The network, the loss and the random image changes used in training."""
import math

import timm
import torch
import torch.nn.functional as F
from torch import nn

from dataset import HEIGHT, WIDTH

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Embedder(nn.Module):
    """image -> pretrained backbone (without its classification layer) -> `dim` numbers of length 1."""

    def __init__(self, backbone, dim, pretrained=True):
        super().__init__()
        size = dict(img_size=(HEIGHT, WIDTH)) if backbone.startswith("vit") else {}
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, **size)
        self.head = nn.Linear(self.backbone.num_features, dim, bias=False)

    def forward(self, x):
        return F.normalize(self.head(self.backbone(x)).float(), dim=1)


def contrastive_loss(z, cow, temperature):
    """Supervised contrastive loss: every image should be closer to the other images of its cow than to all other images."""
    self_pair = torch.eye(len(z), dtype=torch.bool, device=z.device)
    similarity = (z @ z.T / temperature).masked_fill(self_pair, -1e9)
    log_share = similarity - similarity.logsumexp(1, keepdim=True)
    same_cow = (cow[:, None] == cow[None]) & ~self_pair
    return -(log_share.masked_fill(~same_cow, 0).sum(1) / same_cow.sum(1)).mean()


def to_input(images, device):
    """uint8 (n, H, W, 3) -> normalised float (n, 3, H, W)."""
    x = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float() / 255
    return (x - torch.tensor(MEAN, device=device)[:, None, None]) / torch.tensor(STD, device=device)[:, None, None]


def augment(x, mirror, rng):
    """Random changes that keep the coat: turn a little (or by half a circle), zoom, shift, light, contrast, colour, a covered box.
    mirror: per image, True = flip left/right. All images of a mirrored cow are flipped and carry a new label (see train.py)."""
    n, device = len(x), x.device

    def between(lo, hi):
        return torch.rand(n, device=device) * (hi - lo) + lo
    angle = between(-10, 10) * math.pi / 180 + (torch.rand(n, device=device) < 0.5) * math.pi
    zoom, shape = between(0.85, 1.2), WIDTH / HEIGHT
    cos, sin, flip = torch.cos(angle) * zoom, torch.sin(angle) * zoom, torch.where(mirror, -1.0, 1.0)
    theta = torch.stack([torch.stack([cos * flip, -sin / shape, between(-0.12, 0.12)], 1),
                         torch.stack([sin * shape * flip, cos, between(-0.12, 0.12)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)

    def factor(lo, hi):
        return between(lo, hi)[:, None, None, None]
    x = x * factor(0.6, 1.4) + factor(-0.3, 0.3)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * factor(0.7, 1.3) + mean
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * factor(0.5, 1.5)
    for i in torch.nonzero(torch.rand(n) < 0.4).flatten().tolist():
        h, w = int(rng.integers(22, 82)), int(rng.integers(30, 120))
        top, left = int(rng.integers(0, HEIGHT - h)), int(rng.integers(0, WIDTH - w))
        x[i, :, top:top + h, left:left + w] = 0
    return x


@torch.no_grad()
def embed(net, images, batch=64):
    """Embeddings of uint8 images: the average for the image and the image turned by half a circle."""
    net.eval()
    device, out = next(net.parameters()).device, []
    for i in range(0, len(images), batch):
        x = to_input(images[i:i + batch], device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            z = net(x) + net(torch.rot90(x, 2, (2, 3)))
        out.append(F.normalize(z, dim=1).cpu())
    return torch.cat(out).numpy()
