"""From segmented retinal layers to a labelled 3D point cloud: conversion, sampling and augmentation."""
import numpy as np

LAYERS = ("ILM", "IPL", "OPL", "ISOS", "RPE", "BM")        # top to bottom, layer ids 0 to 5


def layers_to_points(surfaces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turn layer surfaces into points.

    surfaces: depth of every layer, shape (6, slices, width).
    Returns the coordinates (N, 3) as x, depth, slice and the layer id of every point (N,).
    """
    layer, z, x = np.indices(surfaces.shape)
    points = np.stack([x, surfaces.max() - surfaces, z], axis=-1).reshape(-1, 3)
    return points.astype(np.float32), layer.reshape(-1)


def sample(points, layer_ids, n=1024, method="uniform", rng=None, cells=8):
    """Reduce the cloud to n points: uniform (best), grid-based, or Gaussian around the centre."""
    rng = rng or np.random.default_rng()
    if method == "uniform":
        weight = np.ones(len(points))
    elif method == "gaussian":
        offset = (points - points.mean(axis=0)) / points.std(axis=0)
        weight = np.exp(-0.5 * (offset ** 2).sum(axis=1))
    elif method == "grid":                                  # every occupied cell has the same total weight
        low, high = points.min(axis=0), points.max(axis=0)
        cell = np.minimum((points - low) / (high - low + 1e-6) * cells, cells - 1).astype(int)
        _, index, count = np.unique(cell @ [1, cells, cells ** 2], return_inverse=True, return_counts=True)
        weight = 1 / count[index.reshape(-1)]
    else:
        raise ValueError(f"unknown sampling method: {method}")
    keep = rng.choice(len(points), n, replace=False, p=weight / weight.sum())
    return points[keep], layer_ids[keep]


def normalise(points):
    """Centre the cloud and scale it into the unit sphere."""
    points = points - points.mean(axis=0)
    return points / np.linalg.norm(points, axis=1).max()


def rigid_transform(points, rng, max_degrees=3.0, max_shift=7.0):
    """Small random rotation about the centroid and translation: head position and scanner alignment."""
    a, b, c = np.radians(rng.uniform(-max_degrees, max_degrees, 3))
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    centre = points.mean(axis=0)
    return (points - centre) @ (rz @ ry @ rx).T + centre + rng.uniform(-max_shift, max_shift, 3)


def jitter(points, rng, sigma=0.01):
    """Gaussian noise on the coordinates of a normalised cloud."""
    return points + rng.normal(0, sigma, points.shape)


def drop_chunk(points, layer_ids, rng, ratio=0.15):
    """Remove the region around a random point, then repeat other points to keep the size fixed."""
    n = len(points)
    distance = np.linalg.norm(points - points[rng.integers(n)], axis=1)
    keep = np.argsort(distance)[int(ratio * n):]
    keep = np.concatenate([keep, rng.choice(keep, n - len(keep))])
    return points[keep], layer_ids[keep]
