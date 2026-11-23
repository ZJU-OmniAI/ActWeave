# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0; see licenses/PyRUA-Lean.LICENSE.
# Modified by ActWeave: extracted composable functions; task orchestration excluded.
# Source: PyRUA_RSI/programs/swap_blocks.py at e754cf43c822b91f4728777a78071fa4e012c371.

import scipy.ndimage as ndi


import cv2


def P(*a):
    print(*a, flush=True)


MAT_Z = 0.770


TABLE_Z = 0.765


BLOCK = 0.035


BTN = (0.0, -0.30)


ABOVE_Z = 0.870


CAP_GRIP_Z = 0.794


CAP_UP = 0.010


CAP_DOWN = 0.010


CLAMP_TCP = (0.1278, -0.2320, 0.7991)


CLAMP_ORI = dict(pitch=10.1, yaw=10.3, roll=7.0)


CLAMP_PRE_OPENING = 0.25


WEDGE_XY = (0.063, -0.30)   # block centre on the table: its left face ~1.5 cm from the cap skirt (r 3.03 cm); the finger pushes it there


def cam(camera='cam_head'):
    m = robo.camera_meta(camera)
    return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


def ray_plane(K, T, r, c, z0):
    d = np.array([(c - K[0, 2]) / K[0, 0], -(r - K[1, 2]) / K[1, 1], -1.0])
    d = T[:3, :3] @ d
    o = T[:3, 3]
    s = (z0 - o[2]) / d[2]
    return o + s * d


def blobs(mask, min_area):
    lab, n = ndi.label(mask)
    out = []
    for i in range(1, n + 1):
        rr, cc = np.nonzero(lab == i)
        if len(rr) >= min_area:
            out.append((len(rr), float(rr.mean()), float(cc.mean())))
    out.sort(reverse=True)
    return out


def red_mask(img):
    a = img.astype(int)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    return (R > 190) & (G < 120) & (B < 120) & (np.abs(G - B) < 22) & (R - G > 110)


def head_blocks():
    img = robo.image('cam_head')
    K, T = cam('cam_head')
    found = []
    for area, r, c in blobs(red_mask(img), 120)[:4]:
        p = ray_plane(K, T, r, c, MAT_Z + 0.025)
        if -0.35 < p[0] < 0.35 and -0.35 < p[1] < 0.0:
            found.append((area, p[:2]))
    return [f[1] for f in found[:2]], found


def norm_yaw(y):
    while y > 45:
        y -= 90
    while y < -45:
        y += 90
    return y


def mv(arm, xyz, grip=robo.KEEP, path='line', **ori):
    m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=grip, path=path, **ori)
    if not m.reached or m.note or m.blocked or m.ik_error:
        P(f'  move {arm} -> {np.round(xyz, 4).tolist()} {ori} reached={m.reached} final={m.final_xyz} '
          f'dist={m.dist_to_target_m} ori={m.orientation_error_deg} blocked={m.blocked} note={m.note} ik={m.ik_error} steps={m.steps_used}')
    return m


def wrist_fit(arm, guess, top_z):
    """Red pixels of the wrist image (looking down) projected onto the block-top plane; the blob nearest
    guess, fitted with a rectangle: (centre xy, yaw of a side in degrees) or None."""
    camn = f'cam_{arm}_wrist'
    img = robo.image(camn)
    K, T = cam(camn)
    lab, n = ndi.label(red_mask(img))
    best = None
    for i in range(1, n + 1):
        rr, cc = np.nonzero(lab == i)
        if len(rr) < 150:
            continue
        d = np.stack([(cc - K[0, 2]) / K[0, 0], -(rr - K[1, 2]) / K[1, 1], -np.ones_like(rr, dtype=float)])
        d = T[:3, :3] @ d
        sc = (top_z - T[2, 3]) / d[2]
        pts = (T[:3, 3][:, None] + sc * d)[:2].T
        c = pts.mean(axis=0)
        dist = float(np.hypot(c[0] - guess[0], c[1] - guess[1]))
        if dist < 0.04 and (best is None or dist < best[0]):
            best = (dist, pts)
    if best is None:
        return None
    (cx, cy), (w, h), ang = cv2.minAreaRect((best[1] * 1000.0).astype(np.float32))
    P(f'  wrist fit {arm}: ({cx / 1000:.4f}, {cy / 1000:.4f}) side {w:.0f}x{h:.0f} mm angle {ang:.1f}')
    if not (25 < w < 45 and 25 < h < 45):
        return None
    return np.array([cx / 1000.0, cy / 1000.0]), float(ang)


def refine_block(arm, guess, top_z=MAT_Z + BLOCK):
    best = None
    for prompt in ('the red block', 'the red cube', 'red block'):
        s = robo.locate(prompt, camera=f'cam_{arm}_wrist')
        if s.found and s.center_xyz is not None:
            d = float(np.hypot(s.center_xyz[0] - guess[0], s.center_xyz[1] - guess[1]))
            if d < 0.035 and (best is None or d < best[0]):
                best = (d, np.array(s.center_xyz[:2]), s.grasp_yaw, s)
            if best is not None and best[0] < 0.015:
                break
    if best is None:
        f = wrist_fit(arm, guess, top_z)
        if f is not None:
            P(f'  refine {arm}: locate found nothing near {np.round(guess, 3).tolist()}; colour fit {np.round(f[0], 4).tolist()} yaw {f[1]:.1f}')
            return f
        P(f'  refine {arm}: nothing near {np.round(guess, 3).tolist()}')
        return np.array(guess, float), None
    P(f'  refine {arm}: {np.round(best[1], 4).tolist()} yaw {best[2]} (moved {best[0]:.3f}) views {best[3].views}')
    return best[1], best[2]


def pick(arm, guess, surface_z, yaw_offset=0.0):
    """Grasp the block near guess across two faces.  A closed width near the block's diagonal (fingers
    on the corners) gets a re-grasp turned 45 deg, then one from a colour fit of the wrist image."""
    grasp_z = surface_z + BLOCK - 0.013
    top_z = surface_z + BLOCK
    mv(arm, [guess[0], guess[1], 0.88], robo.OPEN, path='auto', pitch=90, yaw=yaw_offset, roll=0)
    xy, gyaw = refine_block(arm, guess, top_z)
    yaw = (norm_yaw(gyaw) if gyaw is not None else 0.0) + yaw_offset
    for attempt in range(3):
        mv(arm, [xy[0], xy[1], grasp_z + 0.03], robo.OPEN, pitch=90, yaw=yaw, roll=0)
        mv(arm, [xy[0], xy[1], grasp_z], robo.OPEN, pitch=90, yaw=yaw, roll=0)
        g = robo.set_gripper(arm, robo.CLOSE)
        w = g.width_m or 0.0
        P(f'  grasp {arm} at {np.round(xy, 4).tolist()} yaw {yaw:.1f}: holding={g.holding} width={w}')
        if g.holding and 0.028 < w < 0.0465:
            mv(arm, [xy[0], xy[1], 0.86], robo.CLOSE)
            return xy
        if g.holding and 0.028 < w < 0.055 and attempt == 2:
            mv(arm, [xy[0], xy[1], 0.86], robo.CLOSE)
            return xy
        robo.set_gripper(arm, robo.OPEN)
        if g.holding and 0.0465 <= w < 0.055 and attempt == 0:
            yaw = norm_yaw(yaw + 45.0 - yaw_offset) + yaw_offset
            mv(arm, [xy[0], xy[1], grasp_z + 0.03], robo.OPEN)
            continue
        mv(arm, [xy[0], xy[1], 0.88], robo.OPEN)
        f = wrist_fit(arm, xy, top_z)
        if f is not None:
            xy, yaw = f[0], norm_yaw(f[1]) + yaw_offset
        else:
            xy, gyaw = refine_block(arm, xy, top_z)
            yaw = (norm_yaw(gyaw) if gyaw is not None else yaw - yaw_offset) + yaw_offset
    raise RuntimeError(f'could not grasp the block near {guess}')


def place(arm, xy, surface_z, yaw=None):
    rel = surface_z + BLOCK - 0.013 + 0.004
    ori = dict(pitch=90) if yaw is None else dict(pitch=90, yaw=yaw, roll=0)
    mv(arm, [xy[0], xy[1], 0.86], robo.CLOSE, path='auto', **ori)
    mv(arm, [xy[0], xy[1], rel + 0.03], robo.CLOSE)
    m = mv(arm, [xy[0], xy[1], rel], robo.CLOSE)
    P(f'  placed {arm} at {np.round(xy, 4).tolist()} final {m.final_xyz}')
    robo.set_gripper(arm, robo.OPEN)
    mv(arm, [xy[0], xy[1], 0.86], robo.OPEN)


def fine(arm, xyz):
    m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=robo.CLOSE, path='line')
    if m.dist_to_target_m > 0.0015 and not m.truncated:
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=robo.CLOSE, path='line')
    return m


def grip_cap(arm, yaw=90):
    x, y = BTN
    ori = dict(pitch=90, yaw=yaw, roll=0)
    for attempt in range(2):
        if robo.state().arm(arm).gripper < 0.95:
            robo.set_gripper(arm, robo.OPEN)
        a = mv(arm, [x, y, ABOVE_Z], robo.OPEN, path='auto', **ori)
        d = mv(arm, [x, y, CAP_GRIP_Z], robo.OPEN, **ori)
        if abs(d.final_xyz[2] - CAP_GRIP_Z) > 0.0015:
            d = mv(arm, [x, y, CAP_GRIP_Z], robo.OPEN, **ori)
        g = robo.set_gripper(arm, robo.CLOSE)
        sa = robo.state().arm(arm)
        P(f'  grip cap {arm}: tcp {np.round(sa.tcp_pos, 4).tolist()} holding {g.holding} width {g.width_m}')
        if g.holding and g.width_m and 0.045 < g.width_m < 0.075:
            return sa.tcp_pos[2]
        robo.set_gripper(arm, robo.OPEN)
        mv(arm, [x, y, ABOVE_Z], robo.OPEN, **ori)
    return None


def cap_up(arm, zg):
    fine(arm, [BTN[0], BTN[1], zg + 0.5 * CAP_UP])
    return fine(arm, [BTN[0], BTN[1], zg + CAP_UP])


def cap_down(arm, zg):
    return fine(arm, [BTN[0], BTN[1], zg - CAP_DOWN])


def release_cap(arm):
    robo.set_gripper(arm, robo.OPEN)
    mv(arm, [BTN[0], BTN[1], ABOVE_Z], robo.OPEN)


def quat_angle_deg(q1, q2):
    a = abs(sum(float(u) * float(v) for u, v in zip(q1, q2)))
    return math.degrees(2 * math.acos(min(1.0, a)))


def home_margin(arm, s0):
    st = robo.state().arm(arm)
    a0 = s0.arm(arm)
    dp = [st.eef_pos[i] - a0.eef_pos[i] for i in range(3)]
    return dp, quat_angle_deg(st.eef_quat, a0.eef_quat)


def head_mat_near(xy, radius=0.05):
    img = robo.image('cam_head').astype(int)
    K, T = cam('cam_head')
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    beige = (R > 190) & (G > 170) & (B > 130) & (R - B > 25) & (R - B < 90)
    rows, cols = np.nonzero(beige)
    if len(rows) == 0:
        return None
    rows, cols = rows[::2].astype(float), cols[::2].astype(float)
    d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones_like(rows)])
    d = T[:3, :3] @ d
    s = (MAT_Z - T[2, 3]) / d[2]
    pts = (T[:3, 3][:, None] + s * d)[:2].T
    near = pts[np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1]) < radius]
    if len(near) < 30:
        return None
    return np.median(near, axis=0)


def place_wedge():
    """After the swap: the rightmost block goes onto the table against the cap's right side."""
    pos, raw = head_blocks()
    P('blobs before the wedge', [(a, np.round(p, 3).tolist()) for a, p in raw])
    if not pos:
        P('no block seen for the wedge')
        return False
    wedge = max(pos, key=lambda p: p[0])
    pick('right', wedge, MAT_Z, yaw_offset=90.0)
    place('right', WEDGE_XY, TABLE_Z, yaw=90)
    mv('right', [WEDGE_XY[0], WEDGE_XY[1], 0.92], robo.OPEN)
    # check it from straight above: where it lies and whether its faces are square to x
    for attempt in range(2):
        xy, gyaw = refine_block('right', WEDGE_XY, TABLE_Z + BLOCK)
        turn = abs(norm_yaw(gyaw)) if gyaw is not None else 0.0
        off = float(np.hypot(xy[0] - WEDGE_XY[0], xy[1] - WEDGE_XY[1]))
        P(f'  wedge at {np.round(xy, 4).tolist()} (off {off:.4f}) turned {turn:.1f}')
        if off < 0.007 and turn < 12:
            break
        pick('right', xy, TABLE_Z, yaw_offset=90.0)
        place('right', WEDGE_XY, TABLE_Z, yaw=90)
        mv('right', [WEDGE_XY[0], WEDGE_XY[1], 0.92], robo.OPEN)
    return True


def clamp_ready(s0):
    """Right arm to the clamp pose with the gripper part-open (the -x finger right of the block)."""
    robo.set_gripper('right', robo.CLOSE)
    robo.set_gripper('right', robo.OPEN, opening=CLAMP_PRE_OPENING)
    cx, cy, cz = CLAMP_TCP
    mv('right', [cx, cy, cz + 0.04], robo.KEEP, path='auto', **CLAMP_ORI)
    m = mv('right', [cx, cy, cz], robo.KEEP, **CLAMP_ORI)
    dp, ang = home_margin('right', s0)
    st = robo.state().arm('right')
    P(f'  clamp pose: final {m.final_xyz} reached {m.reached}; link6 offset {np.round(dp, 4).tolist()} '
      f'angle {ang:.1f}; opening {st.gripper:.3f}')
    return m


def clamp(s0):
    g = robo.set_gripper('right', robo.OPEN)
    dp, ang = home_margin('right', s0)
    P(f'  clamp: opening {robo.state().arm("right").gripper:.3f} (1.0 = missed the block); '
      f'link6 offset {np.round(dp, 4).tolist()} angle {ang:.1f}')


