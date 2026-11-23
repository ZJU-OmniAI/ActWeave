# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0; see licenses/PyRUA-Lean.LICENSE.
# Modified by ActWeave: extracted composable functions; task orchestration excluded.
# Source: PyRUA_RSI/programs/cover_blocks.py at e754cf43c822b91f4728777a78071fa4e012c371.

import cv2


T0 = time.time()


TABLE = 0.765


GRASP_Z = TABLE + 0.038     # grasp point on a cup standing rim-down on the table (cup ~6.8 cm tall)


CARRY_Z = 0.875             # grasp point while carrying: cup rim ~3 cm above the 2.5 cm blocks


HOVER_Z = 0.902


PLACE_Z = TABLE + 0.040


USED = [0]


COLOURS = ('red', 'green', 'blue')


def P(*a):
    print('[%4.0fs %3d]' % (time.time() - T0, USED[0]), *a)


def r3(v):
    return [round(float(x), 4) for x in v]


def mv(xyz, arm, **kw):
    m = robo.move_to([float(v) for v in xyz], arm=arm, **kw)
    USED[0] += m.steps_used
    if m.steps_used == 0 and m.ik_error and kw.get('path') == 'line':
        kw2 = dict(kw)
        kw2['path'] = 'auto'
        P('line refused (%s); auto' % m.ik_error[:80])
        m = robo.move_to([float(v) for v in xyz], arm=arm, **kw2)
        USED[0] += m.steps_used
    if not m.reached:
        P('MOVE', arm, r3(xyz), '->', r3(m.final_xyz), 'blocked', m.blocked, 'ik', (m.ik_error or '')[:80],
          'note', (m.note or '')[:60])
    return m


def grip(arm, cmd, **kw):
    g = robo.set_gripper(arm, cmd, **kw)
    USED[0] += g.steps_used
    return g


HOME0 = {}


s0 = robo.state(0)


for a in ('left', 'right'):
    HOME0[a] = np.array(s0.arm(a).tcp_pos)


def at_home(arm):
    s = robo.state()
    return float(np.linalg.norm(np.array(s.arm(arm).tcp_pos) - HOME0[arm])) < 0.03


def go_home(arm):
    for _ in range(3):
        h = robo.home(arm)
        USED[0] += h.steps_used
        if h.reached:
            return True
    P('home', arm, 'not reached', round(h.max_joint_error_rad, 3))
    return False


def view(camera='cam_head'):
    m = robo.camera_meta(camera)
    k = np.array(m['intrinsic_matrix'], dtype=float)
    e = np.array(m['extrinsic_matrix'], dtype=float)
    return k, e


def ray_plane(row, col, z, camera='cam_head'):
    k, e = view(camera)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    d = np.array([(col - cx) / fx, -(row - cy) / fy, -1.0]) @ e[:3, :3].T
    o = e[:3, 3]
    if d[2] > -1e-6:
        return None
    t = (z - o[2]) / d[2]
    return o + d * t


def hsv_masks(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h = hsv[..., 0].astype(int)
    s = hsv[..., 1].astype(int)
    v = hsv[..., 2].astype(int)
    sat = (s > 80) & (v > 40)
    return {
        'red': sat & ((h <= 8) | (h >= 170)),
        'yellow': sat & (h >= 18) & (h <= 36),
        'green': sat & (h >= 42) & (h <= 90),
        'blue': sat & (h >= 98) & (h <= 135),
    }


def patch_colour(img, rc, r=4):
    row, col = int(rc[0]), int(rc[1])
    p = img[max(0, row - r):row + r + 1, max(0, col - r):col + r + 1]
    ms = hsv_masks(p)
    counts = {c: int(ms[c].sum()) for c in ms}
    best = max(counts, key=counts.get)
    if counts[best] < 5:
        best = None
    counts['rgb'] = [int(v) for v in np.median(p.reshape(-1, 3), axis=0)]
    return best, counts


def blobs(mask, amin=40, amax=4000):
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if amin <= a <= amax:
            out.append((a, float(cents[i, 1]), float(cents[i, 0])))  # area, row, col
    out.sort(reverse=True)
    return out


def loc(prompt, camera='cam_head'):
    try:
        s = robo.locate(prompt, camera)
    except Exception as exc:  # ToolError
        P('locate error', prompt, str(exc)[:80])
        return None
    if not s.found:
        return None
    return s


IMG0 = robo.image('cam_head')


M0 = hsv_masks(IMG0)


def find_blocks():
    """colour -> dict(xyz, rc) for the three blocks, measured in the head image."""
    sam = {}
    for c in COLOURS:
        best = None
        for p in (c + ' block', c + ' cube'):
            s = loc(p)
            if s is None or s.centroid is None:
                continue
            pc, counts = patch_colour(IMG0, s.centroid)
            P('sam', p, 'xyz', r3(s.center_xyz) if s.center_xyz else None, 'rc', s.centroid, 'score', round(s.score, 2),
              'views', s.views, 'pix', pc, counts)
            if pc == c and s.center_xyz is not None:
                best = s
                break
            if best is None:
                best = s
        if best is not None:
            sam[c] = best
    # colour blobs in the head image (block-sized, saturated)
    blob = {}
    for c in COLOURS:
        bl = [b for b in blobs(M0[c], 60, 900)]
        if bl:
            a, row, col = bl[0]
            blob[c] = (row, col, a)
    P('blobs', {c: (round(v[0]), round(v[1]), v[2]) for c, v in blob.items()})
    out = {}
    for c in COLOURS:
        s = sam.get(c)
        ok = False
        if s is not None and s.center_xyz is not None:
            pc, _ = patch_colour(IMG0, s.centroid)
            ok = (pc == c) or (pc is None)
            if not ok and c in blob:
                # the mask is far from this colour's blob: not this block
                ok = math.hypot(s.centroid[0] - blob[c][0], s.centroid[1] - blob[c][1]) < 12
        if ok:
            xyz = np.array(s.center_xyz, dtype=float)
            out[c] = dict(xyz=xyz, rc=(float(s.centroid[0]), float(s.centroid[1])), src='sam')
        elif c in blob:
            row, col, a = blob[c]
            xyz = ray_plane(row, col, TABLE + 0.0125)
            out[c] = dict(xyz=np.array(xyz), rc=(row, col), src='blob')
    for c, d in out.items():
        # the block's xy from the ray through its image centre at half the block height (2.5 cm cubes)
        q = ray_plane(d['rc'][0], d['rc'][1], TABLE + 0.0125)
        P('block', c, d['src'], 'xyz', r3(d['xyz']), 'ray', r3(q) if q is not None else None)
    return out


def find_cups(blocks):
    """list of cup centres (xy) seen in the head image."""
    found = []
    for p in ('left yellow cup', 'middle yellow cup', 'right yellow cup', 'yellow cup', 'upside-down yellow cup'):
        s = loc(p)
        if s is None or s.center_xyz is None:
            continue
        xy = np.array(s.center_xyz[:2], dtype=float)
        P('cup sam', p, r3(xy), 'top', s.top_z, 'views', s.views, 'score', round(s.score, 2))
        if any(np.linalg.norm(xy - f['xy']) < 0.04 for f in found):
            continue
        found.append(dict(xy=xy, prompt=p))
    return found


def refine_cup(est, prompts, radius=0.03):
    """re-locate a cup near est (xy) from the head camera; the closest reading within radius."""
    best = None
    for p in prompts:
        s = loc(p)
        if s is None or s.center_xyz is None:
            continue
        xy = np.array(s.center_xyz[:2], dtype=float)
        d = float(np.linalg.norm(xy - est))
        if d < radius and (best is None or d < best[0]):
            best = (d, xy, s.views, p)
    if best is None:
        P('refine: none near', r3(est))
        return np.array(est, dtype=float)
    P('refine', best[3], r3(best[1]), 'd', round(best[0], 4), 'views', best[2])
    return best[1]


def pick_and_place(arm, src, dst, prompts, label):
    """take the cup at src (xy) and put it down at dst (xy). Returns True on a release at dst."""
    other = 'right' if arm == 'left' else 'left'
    if not at_home(other):
        go_home(other)
    grip(arm, robo.OPEN)
    m = mv([src[0], src[1], HOVER_Z], arm, pitch=90, yaw=0, gripper=robo.OPEN)
    xy = refine_cup(np.array(src, dtype=float), prompts)
    for attempt in range(3):
        z = GRASP_Z + 0.006 * attempt
        mv([xy[0], xy[1], z + 0.03], arm, pitch=90, yaw=0, gripper=robo.OPEN, path='line')
        mv([xy[0], xy[1], z], arm, pitch=90, yaw=0, gripper=robo.OPEN, path='line')
        g = grip(arm, robo.CLOSE)
        P(label, 'grasp', attempt, 'holding', g.holding, 'width', g.width_m)
        if g.holding and g.width_m is not None and 0.045 < g.width_m < 0.085:
            break
        grip(arm, robo.OPEN)
        mv([xy[0], xy[1], HOVER_Z], arm, path='line')
        xy = refine_cup(xy, prompts, radius=0.05)
    else:
        P(label, 'GRASP FAILED')
        return False
    mv([xy[0], xy[1], CARRY_Z], arm, gripper=robo.CLOSE, path='line')
    mv([dst[0], dst[1], CARRY_Z], arm, gripper=robo.CLOSE, path='line')
    m = mv([dst[0], dst[1], PLACE_Z], arm, gripper=robo.CLOSE, path='line')
    P(label, 'lowered to', r3(m.final_xyz))
    grip(arm, robo.OPEN)
    mv([dst[0], dst[1], HOVER_Z], arm, gripper=robo.OPEN, path='line')
    return True


