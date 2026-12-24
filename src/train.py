"""Training and evaluation of one cross-validation fold."""
import numpy as np
import torch
import torch.nn.functional as F
from adabelief_pytorch import AdaBelief
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from model import LayerPointNet2
from pointcloud import drop_chunk, jitter, normalise


class OCTPointClouds(Dataset):
    """Items are (points, layer ids, label). Only training clouds are perturbed."""

    def __init__(self, clouds, train):
        self.clouds, self.train, self.rng = clouds, train, np.random.default_rng()

    def __len__(self):
        return len(self.clouds)

    def __getitem__(self, i):
        points, layer_ids, label = self.clouds[i]
        points = normalise(points)
        if self.train:
            points, layer_ids = drop_chunk(jitter(points, self.rng), layer_ids, self.rng)
        return torch.as_tensor(points, dtype=torch.float32), torch.as_tensor(layer_ids).long(), label


def focal_loss(logits, target, gamma=2.0, smoothing=0.15):
    """Cross-entropy with label smoothing that gives less weight to easy samples."""
    ce = F.cross_entropy(logits, target, reduction="none", label_smoothing=smoothing)
    return ((1 - torch.exp(-ce)) ** gamma * ce).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    """Accuracy and macro one-vs-rest AUC."""
    model.eval()
    probability = torch.cat([model(x.to(device), l.to(device)).softmax(-1).cpu() for x, l, _ in loader]).numpy()
    label = np.concatenate([y.numpy() for _, _, y in loader])
    return accuracy_score(label, probability.argmax(1)), roc_auc_score(label, probability, multi_class="ovr")


def train_fold(train_clouds, test_clouds, pretrained=None, epochs=125, lr=1.5e-4, batch_size=8):
    """Train with a constant learning rate and report the test scores of the last epoch."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader = DataLoader(OCTPointClouds(train_clouds, True), batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(OCTPointClouds(test_clouds, False), batch_size)
    model = LayerPointNet2().to(device)
    if pretrained is not None:                              # shape weights; the layer embedding is always new
        model.load_state_dict(pretrained, strict=False)
    optimiser = AdaBelief(model.parameters(), lr=lr, rectify=False, print_change_log=False)
    for _ in range(epochs):
        model.train()
        for points, layer_ids, label in train_loader:
            optimiser.zero_grad()
            focal_loss(model(points.to(device), layer_ids.to(device)), label.to(device)).backward()
            optimiser.step()
    return model, evaluate(model, test_loader, device)
