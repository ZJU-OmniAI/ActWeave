# Copyright 2026 ActWeave Contributors.
# Portions adapted from PyRUA-Lean / PyRUA-RSI (Apache-2.0); see THIRD_PARTY_NOTICE.
"""Shared pinhole camera projection and planar ray-casting utilities."""

import numpy as np


def camera_matrices(robo, camera):
    """Return (K, E) intrinsic and camera-to-world extrinsic matrices."""
    meta = robo.camera_meta(camera)
    return np.array(meta["intrinsic_matrix"], dtype=float), np.array(meta["extrinsic_matrix"], dtype=float)


def project_world_to_pixel(xyz, K, E):
    """Project 3D world point(s) into image (row, col) pixels (camera forward is -z)."""
    pts = np.asarray(xyz, dtype=float)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]
    local = (pts - E[:3, 3][None, :]) @ E[:3, :3]
    depth = -local[:, 2]
    col = K[0, 2] + K[0, 0] * (local[:, 0] / depth)
    row = K[1, 2] - K[1, 1] * (local[:, 1] / depth)
    out = np.stack([row, col], axis=1)
    return (float(out[0, 0]), float(out[0, 1])) if single else out


def ray_plane_z(rows, cols, K, E, z_plane):
    """Intersect camera pixel ray(s) (row, col) with horizontal plane z = z_plane."""
    scalar = np.ndim(rows) == 0 and np.ndim(cols) == 0
    r = np.atleast_1d(np.asarray(rows, dtype=float))
    c = np.atleast_1d(np.asarray(cols, dtype=float))
    dirs = np.stack([(c - K[0, 2]) / K[0, 0], -(r - K[1, 2]) / K[1, 1], -np.ones(len(r))], axis=1) @ E[:3, :3].T
    origin = E[:3, 3]
    t = (float(z_plane) - origin[2]) / dirs[:, 2]
    world = origin[None, :] + dirs * t[:, None]
    return world[0] if scalar else world
