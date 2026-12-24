"""Which points and which retinal layers does a prediction depend on?"""
import torch


def point_saliency(model, xyz, layer_ids, target):
    """Gradient of the target class score with respect to every point, scaled to 0..1 per cloud. Shape (B, N)."""
    model.eval()
    xyz = xyz.clone().requires_grad_(True)
    score = model(xyz, layer_ids).gather(1, target[:, None]).sum()
    size = torch.autograd.grad(score, xyz)[0].norm(dim=-1)
    low, high = size.amin(1, keepdim=True), size.amax(1, keepdim=True)
    return (size - low) / (high - low + 1e-12)


def layer_importance(saliency, layer_ids, layers=6):
    """Mean saliency of the points in every retinal layer."""
    return torch.stack([saliency[layer_ids == k].mean() for k in range(layers)])


def density_map(xyz, saliency, bins=64):
    """Saliency seen from above, summed over depth: position on the retina (slice by width)."""
    x, z = ((xyz[..., i].flatten() + 1) / 2 * bins for i in (0, 2))
    index = z.long().clamp(0, bins - 1) * bins + x.long().clamp(0, bins - 1)
    grid = torch.zeros(bins * bins).index_add_(0, index.cpu(), saliency.flatten().cpu())
    return (grid / grid.max()).view(bins, bins)
