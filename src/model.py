"""PointNet++ classifier that knows which retinal layer every point belongs to."""
import torch
from torch import nn


def gather(x, index):
    """Rows of x (B, N, C) selected by index (B, ...)."""
    batch = torch.arange(len(x), device=x.device).view(-1, *[1] * (index.dim() - 1))
    return x[batch, index]


def farthest_points(xyz, n):
    """Indices of n points that are spread evenly over the cloud."""
    batch = torch.arange(len(xyz), device=xyz.device)
    distance = torch.full(xyz.shape[:2], float("inf"), device=xyz.device)
    current, chosen = torch.zeros(len(xyz), dtype=torch.long, device=xyz.device), []
    for _ in range(n):
        chosen.append(current)
        distance = torch.minimum(distance, ((xyz - xyz[batch, current][:, None]) ** 2).sum(-1))
        current = distance.argmax(-1)
    return torch.stack(chosen, dim=1)


class SetAbstraction(nn.Module):
    """Group the neighbours of selected centres and summarise every group with a shared MLP and max pooling."""

    def __init__(self, in_channels, mlp, centres=None, radius=None, neighbours=None):
        super().__init__()
        self.centres, self.radius, self.neighbours = centres, radius, neighbours
        sizes = [in_channels + 3, *mlp]
        self.mlp = nn.Sequential(*[
            nn.Sequential(nn.Conv2d(a, b, 1), nn.BatchNorm2d(b), nn.ReLU()) for a, b in zip(sizes, sizes[1:])])

    def forward(self, xyz, features):
        if self.centres is None:                            # last stage: one group with all points
            new_xyz, groups = None, torch.cat([xyz, features], dim=-1)[:, None]
        else:
            new_xyz = gather(xyz, farthest_points(xyz, self.centres))
            distance, index = torch.cdist(new_xyz, xyz).topk(self.neighbours, largest=False)
            index = torch.where(distance <= self.radius, index, index[..., :1])      # outside: repeat the centre
            relative = gather(xyz, index) - new_xyz[:, :, None]
            groups = torch.cat([relative, gather(features, index)], dim=-1)
        out = self.mlp(groups.permute(0, 3, 1, 2)).amax(dim=-1).transpose(1, 2)
        return new_xyz, out


class LayerPointNet2(nn.Module):
    """Input feature of point i: f_i = [p_i || Embedding(layer_i)], with a learned embedding of size d = 3."""

    def __init__(self, classes=3, layers=6, d=3, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(layers, d)
        self.sa1 = SetAbstraction(3 + d, [64, 64, 128], centres=512, radius=0.2, neighbours=32)
        self.sa2 = SetAbstraction(128, [128, 128, 256], centres=128, radius=0.4, neighbours=64)
        self.sa3 = SetAbstraction(256, [256, 512, 1024])
        self.head = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, classes))

    def forward(self, xyz, layer_ids):
        """xyz: (B, N, 3) normalised coordinates; layer_ids: (B, N) integers. Returns class logits."""
        features = torch.cat([xyz, self.embedding(layer_ids)], dim=-1)
        xyz1, f1 = self.sa1(xyz, features)
        xyz2, f2 = self.sa2(xyz1, f1)
        _, f3 = self.sa3(xyz2, f2)
        return self.head(f3[:, 0])
