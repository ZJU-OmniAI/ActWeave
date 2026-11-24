# Copyright 2026 ActWeave Contributors.
# Portions adapted from PyRUA-Lean / PyRUA-RSI (Apache-2.0); see THIRD_PARTY_NOTICE.
"""Shared geometric transforms and angle utilities."""

import math
import numpy as np


def wrap180(deg):
    """Wrap an angle in degrees to (-180, 180]."""
    return (float(deg) + 180.0) % 360.0 - 180.0


def wrap90(deg):
    """Wrap an undirected axis angle in degrees to (-90, 90]."""
    a = (float(deg) + 90.0) % 180.0 - 90.0
    return 90.0 if a <= -90.0 else a


def unit_dir_deg(deg):
    """Return the 2D unit direction vector for an angle in degrees."""
    r = math.radians(float(deg))
    return np.array([math.cos(r), math.sin(r)], dtype=float)


def heading_of_yaw(yaw_deg):
    """Map gripper yaw in degrees to its horizontal pointing unit vector."""
    r = math.radians(float(yaw_deg))
    return np.array([-math.sin(r), math.cos(r)], dtype=float)


def yaw_of_heading(vec):
    """Map a horizontal pointing vector to gripper yaw in degrees."""
    return math.degrees(math.atan2(-float(vec[0]), float(vec[1])))


def rx(deg):
    """3x3 rotation matrix around the X axis (degrees)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def ry(deg):
    """3x3 rotation matrix around the Y axis (degrees)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def rz(deg):
    """3x3 rotation matrix around the Z axis (degrees)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def quat_angle_deg(q1, q2):
    """Shortest angular distance in degrees between two wxyz quaternions."""
    d = abs(float(np.dot(np.asarray(q1, float), np.asarray(q2, float))))
    return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, d))))


def fmt_xyz(v):
    """Compact 3-decimal coordinate formatting for logs."""
    return "(%.3f,%.3f,%.3f)" % tuple(float(x) for x in v[:3])
