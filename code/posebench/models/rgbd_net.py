"""Two-stream RGB-D pose regressor.

RGB stream: ImageNet-pretrained ResNet-18. Depth stream: ResNet-18 whose first conv takes 2 channels (normalised
depth + validity), initialised from the ImageNet weights (mean over RGB filters). Global-pooled features are
concatenated and passed to an MLP with class-specific heads per object:
  rot6d (6), translation offsets (3), log-scale of the expected pose error (1) -> 10 outputs per object.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from ..geometry import rot6d_to_matrix

# per-object outputs: 6 (rotation) + 3 (translation offsets) + 1 (log error scale = -confidence)
HEAD_DIM = 10


def _backbone(in_ch: int, pretrained: bool) -> nn.Module:
    """ResNet-18 without its classifier (outputs a 512-d pooled feature).

    For in_ch != 3 the first conv is replaced; its filters are the mean of the pretrained RGB filters,
    copied to every input channel, so the depth stream starts from ImageNet edge/blob detectors.
    """
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    if in_ch != 3:
        w = net.conv1.weight.data
        net.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        net.conv1.weight.data = w.mean(dim=1, keepdim=True).repeat(1, in_ch, 1, 1)
    net.fc = nn.Identity()
    return net


class RGBDPoseNet(nn.Module):
    """RGB and depth ResNet-18 streams -> concatenated 1024-d feature -> MLP -> per-object linear heads."""

    STAGES = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")

    def __init__(self, n_objects: int, pretrained: bool = True, hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.n_objects = n_objects
        self.rgb = _backbone(3, pretrained)
        self.depth = _backbone(2, pretrained)
        self.fuse = nn.Sequential(nn.Linear(1024, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                  nn.Linear(hidden, hidden), nn.ReLU(inplace=True))
        self.head = nn.Linear(hidden, n_objects * HEAD_DIM)
        # start near identity rotation, zero offsets, unit error scale
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            b = torch.zeros(n_objects, HEAD_DIM)
            b[:, 0], b[:, 4] = 1.0, 1.0  # rot6d = first two columns of the identity: (1,0,0), (0,1,0)
            self.head.bias.copy_(b.flatten())

    def features(self, rgb: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        """(B, 1024): [RGB feature (512) | depth feature (512)]; also used by the domain-shift analysis."""
        return torch.cat([self.rgb(rgb), self.depth(depth)], dim=1)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, obj_idx: torch.Tensor,
                return_features: bool = False) -> dict:
        f = self.features(rgb, depth)
        h = self.head(self.fuse(f)).view(-1, self.n_objects, HEAD_DIM)
        # every head is computed, then each sample keeps only the head of its own object
        out = h[torch.arange(h.shape[0], device=h.device), obj_idx].float()
        res = {"R_allo": rot6d_to_matrix(out[:, :6]), "trans": out[:, 6:9], "log_scale": out[:, 9]}
        if return_features:
            res["features"] = f
        return res
