# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0; see licenses/PyRUA-Lean.LICENSE.
# Modified by ActWeave: extracted composable functions; task orchestration excluded.
# Source: PyRUA_RSI/programs/build_tower.py at e754cf43c822b91f4728777a78071fa4e012c371.

import cv2


T0 = time.time()


TZ = 0.765            # table top


HP = 0.038            # pillar height


SPLIT_AREA = 1250     # a head-image pillar blob is 680-920 px; two merged ~1550-1650, with a gripper ~2200


L, R = 'left', 'right'


OPEN, CLOSE, KEEP = robo.OPEN, robo.CLOSE, robo.KEEP


STEP = [0]


def f3(v):
    return '(' + ','.join('%.3f' % float(a) for a in v) + ')'


def say(*a):
    print('[%3.0fs s%d] ' % (time.time() - T0, STEP[0]) + ' '.join(str(v) for v in a))


_ZX = [-0.45, -0.40, -0.35, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05]


_ZY = [-0.20, -0.15, -0.10, -0.05, 0.0]


_ZT = [[.98, .98, .98, .98, .98, .98, .98, .97, .96, .94, .91],
       [.97, .98, .98, .98, .98, .98, .97, .96, .94, .92, .88],
       [.95, .96, .96, .96, .96, .96, .95, .94, .91, .88, .83],
       [.92, .93, .94, .94, .94, .93, .92, .90, .86, .82, .78],
       [.86, .88, .89, .89, .89, .88, .86, .83, .79, .77, .76]]


def zmax(arm, x, y):
    """Highest grasp point the arm reaches pointing straight down at (x, y) (left-arm table, mirrored)."""
    if arm == R:
        x = -x
    x = min(max(x, _ZX[0]), _ZX[-1])
    y = min(max(y, _ZY[0]), _ZY[-1])
    i = max(0, min(len(_ZX) - 2, int(np.searchsorted(_ZX, x) - 1)))
    j = max(0, min(len(_ZY) - 2, int(np.searchsorted(_ZY, y) - 1)))
    tx = (x - _ZX[i]) / (_ZX[i + 1] - _ZX[i])
    ty = (y - _ZY[j]) / (_ZY[j + 1] - _ZY[j])
    a = _ZT[j][i] * (1 - tx) + _ZT[j][i + 1] * tx
    b = _ZT[j + 1][i] * (1 - tx) + _ZT[j + 1][i + 1] * tx
    return a * (1 - ty) + b * ty


def arm_state(arm):
    st = robo.state()
    return st.left if arm == L else st.right


def near_yaw(target, arm):
    """The yaw equivalent to `target` for pointing-down fingers (mod 180) closest to the current one."""
    cur = arm_state(arm).yaw
    best = None
    for k in range(-3, 4):
        c = target + 180.0 * k
        if -179.0 <= c <= 179.0 and (best is None or abs(c - cur) < abs(best - cur)):
            best = c
    return best


def mv(xyz, arm, gripper=KEEP, pitch=None, yaw=None, path='auto', tag=''):
    r = robo.move_to([float(v) for v in xyz], arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, path=path)
    STEP[0] += r.steps_used
    if not r.reached:
        say('MISS', tag, arm, f3(xyz), '->', f3(r.final_xyz), 'd=%.3f' % r.dist_to_target_m,
            'ik=%s' % (r.ik_error[:70] if r.ik_error else None), 'blk' if r.blocked else '')
    return r


def grip(arm, cmd, opening=None):
    if opening is None:
        g = robo.set_gripper(arm, cmd)
    else:
        g = robo.set_gripper(arm, cmd, opening=opening)
    STEP[0] += g.steps_used
    if g.step is not None:
        STEP[0] = g.step
    return g


def mv_down(xyz, arm, gripper=KEEP, yaw=None, path='auto', tag='', floor=0.80):
    """Pointing straight down to about xyz; if out of reach, try lower (not below floor)."""
    x, y, z = xyz
    z = min(z, zmax(arm, x, y) - 0.005)
    tries = [z] + [z - dz for dz in (0.015, 0.03, 0.045) if z - dz >= floor]
    r = None
    for zz in tries:
        r = mv([x, y, zz], arm, gripper=gripper, pitch=90, yaw=yaw, path=path, tag=tag)
        if r.reached or r.steps_used > 0:
            return r
    return r


def mv_exact(xyz, arm, gripper=KEEP, yaw=None, path='line', tag=''):
    """Pointing down to exactly xyz; if out of reach, tilt (pitch 82, 75)."""
    r = None
    for p in (90, 82, 75):
        r = mv(xyz, arm, gripper=gripper, pitch=p, yaw=yaw, path=path, tag=tag)
        if r.reached or r.steps_used > 0:
            return r
    return r


def home_arm(arm):
    h = None
    for _ in range(3):
        h = robo.home(arm)
        STEP[0] += h.steps_used
        if h.reached:
            return h
    say('HOME not reached', arm, '%.3f' % h.max_joint_error_rad)
    return h


def cam_KE(cam):
    m = robo.camera_meta(cam)
    return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


def pix_to_z(KE, row, col, z):
    K, E = KE
    d = np.array([(col - K[0, 2]) / K[0, 0], -(row - K[1, 2]) / K[1, 1], -1.0])
    d = E[:3, :3] @ d
    o = E[:3, 3]
    s = (z - o[2]) / d[2]
    return o + s * d


def white_blobs(exclude=()):
    """White pillars in the head image: neutral bright blobs, centroid on the plane 2 cm above the table."""
    img = robo.image('cam_head').astype(int)
    mn = img.min(axis=2)
    mx = img.max(axis=2)
    m = ((mn > 135) & (mx - mn < 24)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    KE = cam_KE('cam_head')
    out = []
    for i in range(1, n):
        a = int(stats[i, 4])
        if a < 120 or a > 2600:
            continue
        parts = [(float(cents[i, 1]), float(cents[i, 0]), a, False)]
        if a > SPLIT_AREA:
            # two pillars side by side, or a pillar merged with the gripper at home: split in two
            ys, xs = np.nonzero(lab == i)
            pts = np.stack([ys, xs], axis=1).astype(np.float32)
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
            _, lb, cc = cv2.kmeans(pts, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
            lb = lb.ravel()
            parts = []
            for k in range(2):
                sel = pts[lb == k]
                if len(sel) < 100:
                    continue
                parts.append((float(sel[:, 0].mean()), float(sel[:, 1].mean()), int(len(sel)), True))
        for r, c, aa, sp in parts:
            p = pix_to_z(KE, r, c, TZ + 0.02)
            x, y = float(p[0]), float(p[1])
            if not (0.12 <= abs(x) <= 0.49 and -0.26 <= y <= 0.06):
                continue
            if any(math.hypot(x - ex, y - ey) < 0.05 for ex, ey in exclude):
                continue
            out.append({'x': x, 'y': y, 'area': aa, 'rc': (int(r), int(c)), 'split': sp, 'big': a})
    out.sort(key=lambda b: -b['area'])
    merged = []
    for b in out:
        if all(math.hypot(b['x'] - o['x'], b['y'] - o['y']) > 0.035 for o in merged):
            merged.append(b)
    return merged


def loc(prompt, cam='cam_head'):
    try:
        s = robo.locate(prompt, camera=cam)
    except Exception as e:
        say('locate error', prompt, cam, str(e)[:80])
        return None
    if not s.found or s.center_xyz is None:
        return None
    return s


def ang_diff(a, b, period=180.0):
    d = (a - b + period / 2.0) % period - period / 2.0
    return abs(d)


def side_ok(s, zhi):
    """Plate / roof start on either side: |x| 0.30-0.45, y -0.20-0.0 (task config), on the table."""
    if s is None:
        return False
    x, y, z = s.center_xyz
    return 0.25 <= abs(x) <= 0.51 and -0.25 <= y <= 0.05 and z < zhi


def find_side_obj(prompt, zhi, kind):
    """Head-camera reading; if it is not a plausible start position (hidden under a gripper at home),
    look with each wrist camera from above that side, then home the arm."""
    s = loc(prompt)
    if side_ok(s, zhi):
        return s
    say(kind, 'head reading implausible', None if s is None else f3(s.center_xyz),
        None if s is None else s.note)
    for arm in (L, R):
        sgn = -1.0 if arm == L else 1.0
        mv([sgn * 0.37, -0.12, 0.88], arm, pitch=60, tag=kind + '-look')
        best = None
        for cam in ('cam_%s_wrist' % arm, 'cam_head'):
            t = loc(prompt, cam)
            if side_ok(t, zhi) and (t.center_xyz[0] < 0) == (arm == L):
                best = t
                break
        home_arm(arm)
        if best is not None:
            # measured again from the head with the arm home: keep the wrist reading's place
            say(kind, 'found by the', arm, 'look', f3(best.center_xyz), best.camera)
            return best
    return None


def grasp(arm, x, y, top, yaw, prompt, gz, kind, lift_to, opening=None, width_ok=(0.02, 0.105),
          yaw_prior=None, yaw_tol=35.0, refine=True, max_shift=0.04, need_wrist=False, accept=None):
    """Top grasp: open, above at top+7.5cm, re-locate from the wrist camera, descend, close, lift.
    Returns the grasp (x, y, yaw, width, gz) or None."""
    grip(arm, OPEN, opening)
    yaw = near_yaw(yaw, arm)
    r = mv_down([x, y, top + 0.075], arm, yaw=yaw, tag=kind + '-above')
    if r is None or (not r.reached and r.steps_used == 0):
        return None
    if refine:
        s = loc(prompt, 'cam_%s_wrist' % arm)
        if s is not None:
            cx, cy = s.center_xyz[0], s.center_xyz[1]
            d = math.hypot(cx - x, cy - y)
            okpos = d < max_shift and (accept is None or accept(cx, cy))
            if okpos:
                x, y = cx, cy
                gy = s.grasp_yaw
                if gy is not None and (yaw_prior is None or ang_diff(gy, yaw_prior) <= yaw_tol):
                    yaw = gy
                say(kind, 'wrist', f3((cx, cy)), 'gy=%s' % (None if gy is None else round(gy, 1)),
                    'd=%.3f v=%d' % (d, s.views))
            else:
                say(kind, 'wrist reading rejected', f3((cx, cy)), 'd=%.3f' % d,
                    's=%s' % (None if s.score is None else round(s.score, 2)), s.note or '')
                if need_wrist:
                    return None
        else:
            say(kind, 'wrist: not found')
            if need_wrist:
                return None
    yaw = near_yaw(yaw, arm)
    r = mv([x, y, gz], arm, pitch=90, yaw=yaw, path='line', tag=kind + '-descend')
    if not r.reached and r.steps_used == 0:
        return None
    g = grip(arm, CLOSE)
    w = g.width_m if g.width_m is not None else 0.0
    if not g.holding or not (width_ok[0] <= w <= width_ok[1]):
        say(kind, 'grasp failed holding=%s w=%.3f' % (g.holding, w))
        grip(arm, OPEN)
        mv([x, y, top + 0.06], arm, gripper=OPEN, path='line', tag=kind + '-retreat')
        return None
    lift = min(lift_to, zmax(arm, x, y) - 0.005)
    mv([x, y, lift], arm, gripper=CLOSE, path='line', tag=kind + '-lift')
    st = arm_state(arm)
    say(kind, 'grasped', f3((x, y, gz)), 'yaw=%.1f w=%.3f open=%.2f' % (yaw, w, st.gripper))
    return {'x': x, 'y': y, 'yaw': yaw, 'w': w, 'gz': gz}


def place(arm, x, y, gz, yaw, carry, kind, side_wp=None):
    """Carry (closed) at height `carry` to above (x, y), go down to gz, open fully, lift."""
    yaw = near_yaw(yaw, arm)
    if side_wp is not None:
        wx, wy = side_wp
        mv_down([wx, wy, carry], arm, gripper=CLOSE, yaw=yaw, tag=kind + '-wp')
    mv_exact([x, y, carry], arm, gripper=CLOSE, yaw=yaw, path='auto', tag=kind + '-carry')
    r = mv_exact([x, y, gz], arm, gripper=CLOSE, yaw=yaw, path='line', tag=kind + '-lower')
    fin = r.final_xyz
    grip(arm, OPEN)
    up = max(gz + 0.012, min(gz + 0.05, zmax(arm, x, y) - 0.003))
    mv_exact([x, y, up], arm, gripper=OPEN, path='line', tag=kind + '-up')
    say(kind, 'placed', f3(fin), 'target', f3((x, y, gz)), 'blocked' if r.blocked else '')
    return fin


def lift_clear(arm, z):
    st = arm_state(arm)
    x, y, zc = st.tcp_pos
    if zc < z:
        mv([x, y, min(z, zmax(arm, x, y) - 0.005)], arm, gripper=OPEN, path='line', tag='clear')


def step_aside(arm, dx):
    st = arm_state(arm)
    x, y, z = st.tcp_pos
    mv([x + dx, y, z], arm, gripper=OPEN, path='line', tag='aside')


placed = []          # xy of pillars in the tower


used = []            # xy of candidates consumed


taken = []           # xy where pillars were really grasped


PILLARS = {L: [], R: []}


def verify_blob(b):
    """SAM3 from the blob's pixel: a pillar answers with a point on an object 0.77-0.81 m high."""
    try:
        sp = robo.back_project(b['rc'][0], b['rc'][1], 'cam_head')
    except Exception as e:
        return None
    if sp.surface != 'object':
        return False
    z = sp.xyz[2]
    if not (0.770 <= z <= 0.812):
        return False
    if math.hypot(sp.xyz[0] - b['x'], sp.xyz[1] - b['y']) > 0.05:
        return False
    return True


def survey_pillars():
    """Pillars seen in the head image (arms at home), verified one by one."""
    blobs = white_blobs()
    out = []
    for b in blobs:
        v = verify_blob(b) if b['area'] >= 150 else False
        b['ok'] = v
        out.append(b)
    for arm in (L, R):
        side = [b for b in out if (b['x'] < 0) == (arm == L)]
        side.sort(key=lambda b: (0 if b['ok'] is True else (1 if b['ok'] is None else 2), -b['area']))
        PILLARS[arm] = side
    say('pillars', [(round(b['x'], 3), round(b['y'], 3), b['area'], b['ok'], 'S' if b['split'] else '')
                    for b in out])


def next_pillars(side, target):
    cands = [c for c in PILLARS[side]
             if all(math.hypot(c['x'] - u[0], c['y'] - u[1]) > 0.03 for u in used)]
    cands.sort(key=lambda c: (0 if c['ok'] is True else (1 if c['ok'] is None else 2),
                              math.hypot(c['x'] - target[0], c['y'] - target[1]) if c['ok'] is True
                              else -c['area']))
    if len(cands) == 0:
        # look again (the scene may have changed); keep only verified blobs away from the tower
        for b in white_blobs(exclude=placed + taken):
            if (b['x'] < 0) == (side == L) and verify_blob(b):
                b['ok'] = True
                cands.append(b)
        say('re-survey', side, [(round(c['x'], 3), round(c['y'], 3)) for c in cands])
    return cands


def move_pillar(arm, tx, ty, support_top, carry, tag):
    prior = -12.5 if arm == L else 12.5
    for attempt in range(3):
        cands = next_pillars(arm, (tx, ty))
        if not cands:
            say(tag, 'no pillar seen on the', arm)
            return False
        c = cands[0]
        used.append((c['x'], c['y']))
        # verified half of a split pair: the k-means centre is right to ~1 mm, and the wrist camera
        # often reads the sibling or both; unverified: only the wrist camera can say where it is
        if c['ok'] is True:
            shift = 0.02 if c.get('split') else 0.04
        else:
            shift = 0.075

        def acc(px, py, _arm=arm):
            # a pillar still on the table on this side, not one already taken
            if abs(px) < 0.15 or (px < 0) != (_arm == L) or not (-0.25 <= py <= 0.05):
                return False
            return all(math.hypot(px - u[0], py - u[1]) > 0.025 for u in taken)
        g = grasp(arm, c['x'], c['y'], TZ + HP, prior, 'white block', TZ + HP - 0.016, tag, carry,
                  opening=0.8, width_ok=(0.03, 0.072), yaw_prior=prior, yaw_tol=40.0,
                  need_wrist=(c['ok'] is not True), max_shift=shift, accept=acc)
        if g is None:
            continue
        taken.append((g['x'], g['y']))
        # if the grasp landed on another candidate (a split blob's sibling), that one is the used one
        others = [o for o in PILLARS[arm] if o is not c
                  and all(math.hypot(o['x'] - u[0], o['y'] - u[1]) > 0.03 for u in used)]
        if others:
            o = min(others, key=lambda o: math.hypot(o['x'] - g['x'], o['y'] - g['y']))
            if math.hypot(o['x'] - g['x'], o['y'] - g['y']) < 0.6 * math.hypot(c['x'] - g['x'], c['y'] - g['y']):
                used.remove((c['x'], c['y']))
                used.append((o['x'], o['y']))
                say(tag, 'grasp was the sibling candidate', f3((o['x'], o['y'])))
        # held across the narrow side: fingers along x put the long side along y
        pyaw = 0.0 if g['w'] < 0.05 else 90.0
        off = g['gz'] - TZ
        place(arm, tx, ty, support_top + off + 0.003, pyaw, carry, tag)
        placed.append((tx, ty))
        return True
    return False


