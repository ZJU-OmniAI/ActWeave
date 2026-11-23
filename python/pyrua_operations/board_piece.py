# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0; see licenses/PyRUA-Lean.LICENSE.
# Modified by ActWeave: extracted composable functions; task orchestration excluded.
# Source: PyRUA_RSI/programs/play_tic_tac_toe.py at e754cf43c822b91f4728777a78071fa4e012c371.

import cv2


TABLE_Z = 0.765


BOARD_TOP = TABLE_Z + 0.016          # board plate 1.6 cm thick (asset)


CELL_D = 0.074                       # cell pitch on the board (asset)


BOARD_NOM = np.array([0.0, -0.075])  # board centre in the task config


RING_R = 0.025                       # ring outer radius


GRASP_Z = 0.781                      # grasp point when taking a ring off the table (lowest allowed)


HOVER_Z = 0.86


CARRY_Z = 0.85


RING_BELOW_TCP = 0.011               # held ring's centre below the grasp point (gripped at 0.781)


REL_OPEN = 0.62                      # release opening: 7.0 cm between the fingers


def P(*a):
    print(*a)


def r3(v):
    return [round(float(x), 4) for x in v]


def cam_of(name):
    m = robo.camera_meta(name)
    return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


def project(K, E, pts):
    """world points (N,3) -> (col, row) continuous image coordinates"""
    pts = np.atleast_2d(np.asarray(pts, float))
    loc = (pts - E[:3, 3]) @ E[:3, :3]
    d = -loc[:, 2]
    return np.stack([K[0, 0] * loc[:, 0] / d + K[0, 2], -K[1, 1] * loc[:, 1] / d + K[1, 2]], 1)


def on_plane(K, E, rows, cols, z):
    rows = np.asarray(rows, float) + 0.5
    cols = np.asarray(cols, float) + 0.5
    d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(len(rows))], 1) @ E[:3, :3].T
    s = (z - E[2, 3]) / d[:, 2]
    return E[:2, 3][None, :] + d[:, :2] * s[:, None]


def disk_mask(K, E, xy, rad, z, shape=(480, 640)):
    a = np.linspace(0, 2 * math.pi, 32, endpoint=False)
    pts = np.stack([xy[0] + rad * np.cos(a), xy[1] + rad * np.sin(a), np.full(32, z)], 1)
    q = project(K, E, pts)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(q * 16).astype(np.int32)], 1, shift=4)
    return m.astype(bool)


def mv(xyz, arm, **kw):
    m = robo.move_to([float(v) for v in xyz], arm=arm, **kw)
    if m.steps_used == 0 and m.ik_error and kw.get('path') == 'line':
        kw2 = dict(kw)
        kw2['path'] = 'auto'
        P('  line refused (%s), auto' % (m.ik_error[:60],))
        m = robo.move_to([float(v) for v in xyz], arm=arm, **kw2)
    if not m.reached:
        P('  move %s %s -> %s d=%.3f ori=%.1f blocked=%s ik=%s note=%s' % (
            arm, r3(xyz), r3(m.final_xyz), m.dist_to_target_m, m.orientation_error_deg, m.blocked,
            (m.ik_error or '')[:50], (m.note or '')[:50]))
    return m


def wrist(arm):
    return 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'


Kh, Eh = cam_of('cam_head')


H0 = robo.image('cam_head').astype(np.int16)


CELLS = [BOARD_NOM + np.array([((i % 3) - 1) * CELL_D, ((i // 3) - 1) * CELL_D]) for i in range(9)]


CELL_MASK = [disk_mask(Kh, Eh, CELLS[i], 0.022, BOARD_TOP + 0.005) for i in range(9)]


CELL_MASK_W = [disk_mask(Kh, Eh, CELLS[i], 0.036, BOARD_TOP + 0.005) for i in range(9)]


def cell_diffs(img):
    d = np.abs(img - H0).max(2)
    return [float(d[CELL_MASK[i]].mean()) for i in range(9)]


def piece_offset(img, cell):
    """centre of the pixels changed since the start around a cell, on the plane of a piece's middle"""
    d = np.abs(img - H0).max(2) > 40
    m = d & CELL_MASK_W[cell]
    rr, cc = np.nonzero(m)
    if len(rr) < 15:
        return None, len(rr)
    xy = on_plane(Kh, Eh, [rr.mean()], [cc.mean()], BOARD_TOP + 0.005)[0]
    return xy - CELLS[cell], len(rr)


def place_params(cell, arm):
    row, col = cell // 3, cell % 3
    yaw = -45.0 if arm == 'left' else 45.0
    pitch = 90.0
    if row == 2:
        pitch = 77.0 if col == 1 else 85.0
    return pitch, yaw


def release_z(pitch):
    return BOARD_TOP + 0.0165 + RING_R * math.sin(math.radians(90 - pitch)) + 0.002


def ring_estimate(arm, xy):
    """the ring's position from the wrist camera above it (accepted only near the expected place)"""
    try:
        s = robo.locate('gold ring', camera=wrist(arm))
    except Exception as e:
        P('  locate failed', repr(e)[:80])
        return xy
    if s.found and s.center_xyz is not None:
        c = np.array(s.center_xyz[:2])
        if np.linalg.norm(c - np.array(xy)) < 0.015:
            return c
        P('  locate far from expected: %s vs %s score %.2f' % (r3(c), r3(xy), s.score or 0))
    return np.array(xy)


def pick(arm, xy):
    pitch, yaw = 90.0, (-45.0 if arm == 'left' else 45.0)
    m = mv([xy[0], xy[1], HOVER_Z], arm, pitch=pitch, yaw=yaw)
    for attempt in range(2):
        e = ring_estimate(arm, xy)
        if np.linalg.norm(e - np.array(xy)) > 0.003:
            mv([e[0], e[1], HOVER_Z], arm, path='line')
        mv([e[0], e[1], GRASP_Z], arm, path='line')
        g = robo.set_gripper(arm, robo.CLOSE)
        P('  grasp %s at %s: holding=%s width=%s' % (arm, r3(e), g.holding, g.width_m))
        if g.holding and g.width_m is not None and 0.040 < g.width_m < 0.058:
            mv([e[0], e[1], HOVER_Z], arm, gripper=robo.CLOSE, path='line')
            return True
        robo.set_gripper(arm, robo.OPEN)
        mv([e[0], e[1], HOVER_Z], arm, path='line')
    return False


def place(arm, cell):
    pitch, yaw = place_params(cell, arm)
    c = CELLS[cell]
    h = np.array([-math.sin(math.radians(yaw)), math.cos(math.radians(yaw))])   # heading on the table
    t = c - RING_BELOW_TCP * math.cos(math.radians(pitch)) * h
    m = mv([t[0], t[1], CARRY_Z], arm, gripper=robo.CLOSE, pitch=pitch, yaw=yaw, path='line')
    zr = release_z(pitch)
    m2 = mv([t[0], t[1], zr], arm, gripper=robo.CLOSE, path='line')
    robo.set_gripper(arm, robo.OPEN, opening=REL_OPEN)
    mv([t[0], t[1], CARRY_Z], arm, path='line')
    robo.set_gripper(arm, robo.OPEN)
    P('  placed %s cell %d at %s z=%.3f pitch %.0f (final %s)' % (arm, cell, r3(t), zr, pitch, r3(m2.final_xyz)))


