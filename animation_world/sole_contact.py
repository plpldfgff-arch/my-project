"""Exact sole contact measured on a small set of skinned probe vertices.

The rolling-foot geometry is rigid, but a real skinned shoe deforms: sole vertices
blend between the foot, the toe and the shin. That residual is a couple of
millimetres up to a centimetre depending on the pose, which is exactly the range
that makes a foot either sink into the path or float above it.

Instead of hiding that in a fudge constant, this module samples ~40 real sole
vertices (chosen once from the mesh) and skins *only those* every frame. The rig
then closes the contact gap by translating the ankle target vertically, which is
a pure rigid motion of the foot, so a single correction pass is exact.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gltf_asset import GLB


@dataclass(frozen=True)
class SoleProbes:
    side: str
    indices: np.ndarray       # mesh vertex indices
    points: np.ndarray        # (n, 3) rest positions (glTF space)
    joints: np.ndarray        # (n, 4) joint slots
    weights: np.ndarray       # (n, 4)

    def __len__(self) -> int:
        return len(self.indices)


def build_probes(asset: GLB, side: str, slices: int = 24,
                 per_slice: int = 4, extra_lowest: int = 32,
                 band_percentile: float = 25.0, max_probes: int = 3500) -> SoleProbes:
    """Vertices that can reach the floor: the low band plus spread sole samples.

    A couple of hundred probes are enough to describe a sole, but skin blending
    can push a vertex outside the spread selection below the floor, so the band of
    low vertices is kept as well (capped, because it is skinned every frame).
    """
    name = side.capitalize()
    slots = [asset.joints.index(asset.by_name[name + 'Foot']),
             asset.joints.index(asset.by_name[name + 'ToeBase'])]
    dominant = np.argmax(asset.weights, axis=1)
    rows = np.arange(len(dominant))
    any_foot = np.zeros(len(rows), dtype=bool)
    for slot in range(4):
        any_foot |= np.isin(asset.vertex_joints[:, slot], slots) & (asset.weights[:, slot] >= 0.2)
    candidates = np.flatnonzero(any_foot)
    if len(candidates) < 64:
        raise ValueError(f'not enough sole vertices for {side}')
    points = asset.positions[candidates].astype(float)
    # glTF is Y-up: the sole is the low-Y band. Order along Z (glTF forward).
    low = points[:, 1] <= np.percentile(points[:, 1], 30.0)
    band = candidates[low]
    band_points = asset.positions[band].astype(float)
    order = np.argsort(band_points[:, 2])
    band, band_points = band[order], band_points[order]
    picked: list[int] = []
    edges = np.linspace(0, len(band), slices + 1).astype(int)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        chunk = band[lo:hi]
        chunk_points = band_points[lo:hi]
        take = chunk[np.argsort(chunk_points[:, 1])[:per_slice]]
        picked.extend(int(index) for index in take)
    # Deformation can make an "unremarkable" vertex the lowest one, so also keep
    # the outright lowest rest vertices of the whole sole band.
    rest_lowness = asset.positions[band].astype(float)[:, 1]
    extra = band[np.argsort(rest_lowness)[:extra_lowest]]
    picked.extend(int(index) for index in extra)
    # Whole low band of the shoe (any foot influence), capped by height.
    low_band = candidates[points[:, 1] <= np.percentile(points[:, 1], band_percentile)]
    low_band = low_band[np.argsort(asset.positions[low_band].astype(float)[:, 1])][:max_probes]
    picked.extend(int(index) for index in low_band)
    chosen = np.asarray(sorted(set(picked)), dtype=int)
    return SoleProbes(side=side, indices=chosen,
                      points=asset.positions[chosen].astype(float),
                      joints=asset.vertex_joints[chosen].astype(np.int32),
                      weights=asset.weights[chosen].astype(float))


def build_all_probes(asset: GLB) -> dict[str, SoleProbes]:
    return {side: build_probes(asset, side) for side in ('left', 'right')}


def subsample(probes: SoleProbes, count: int = 96) -> SoleProbes:
    """A cheap probe set for iterative work, keeping the lowest rest vertices.

    The full set is still used for the final measurement; the subset only drives the
    correction loop, where a millimetre of probe noise is irrelevant.
    """
    if count >= len(probes):
        return probes
    order = np.argsort(probes.points[:, 1])          # glTF Y-up: lowest first
    keep = list(order[: max(8, count // 3)])
    stride = max(1, len(order) // max(1, count - len(keep)))
    keep.extend(int(index) for index in order[::stride])
    chosen = np.asarray(sorted(set(keep))[:count], dtype=int)
    return SoleProbes(probes.side, probes.indices[chosen], probes.points[chosen],
                      probes.joints[chosen], probes.weights[chosen])


def probe_world(frame, probes: SoleProbes) -> np.ndarray:
    """World-space positions of the probe vertices for a rig frame."""
    skin = frame.skin
    homogeneous = np.column_stack([probes.points, np.ones(len(probes.points))])
    out = np.zeros((len(probes.points), 4))
    for slot in range(4):
        blocks = np.einsum('nij,nj->ni', skin[probes.joints[:, slot]], homogeneous,
                           optimize=True)
        out += blocks * probes.weights[:, slot, None]
    return (out @ frame.model.T)[:, :3]


def probe_min_z(frame, probes: SoleProbes) -> float:
    return float(probe_world(frame, probes)[:, 2].min())
