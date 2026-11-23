# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0; see licenses/PyRUA-Lean.LICENSE.
# Modified by ActWeave: extracted composable functions; task orchestration excluded.
# Source: PyRUA_RSI/programs/stack_blocks_by_language.py at e754cf43c822b91f4728777a78071fa4e012c371.

import scipy.ndimage as ndi


TABLE = 0.765


EDGE = 0.035


TOP1 = TABLE + EDGE


NAMES = ['red', 'orange', 'yellow', 'green', 'cyan', 'blue']


HUES = np.array([0.0, 43.0, 60.0, 120.0, 180.0, 240.0])


STEP = [0]


def P(*a):
    print(*a, flush=True)


def r3(v):
    return [round(float(x), 3) for x in v]


def cam(camera):
    m = robo.camera_meta(camera)
    return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


def to_plane(K, T, rows, cols, z0):
    rows = np.asarray(rows, float)
    cols = np.asarray(cols, float)
    d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones_like(rows)])
    d = T[:3, :3] @ d.reshape(3, -1)
    o = T[:3, 3][:, None]
    s = (z0 - o[2]) / d[2]
    return (o + s * d).T


def project(K, T, xyz):
    pc = T[:3, :3].T @ (np.asarray(xyz, float) - T[:3, 3])
    if pc[2] >= -1e-6:
        return None
    return K[1, 2] - K[1, 1] * (pc[1] / -pc[2]), K[0, 2] + K[0, 0] * (pc[0] / -pc[2])


def classify(img):
    a = img.astype(np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(-1)
    d = mx - a.min(-1)
    dd = np.maximum(d, 1e-3)
    h = np.where(mx == R, (60.0 * (G - B) / dd) % 360.0,
                 np.where(mx == G, 60.0 * (B - R) / dd + 120.0, 60.0 * (R - G) / dd + 240.0))
    diff = np.abs((h[..., None] - HUES + 180.0) % 360.0 - 180.0)
    idx = diff.argmin(-1)
    ok = (mx >= 185) & (diff.min(-1) < 22) & ((d >= 95) | ((idx == 4) & (d >= 45)))
    lab = np.full(mx.shape, -1, np.int16)
    lab[ok] = idx[ok]
    return lab


def colour_blobs(img, name, min_px=12, lab=None):
    if lab is None:
        lab = classify(img)
    m = lab == NAMES.index(name)
    out = []
    if m.sum() < min_px:
        return out
    L, n = ndi.label(m, structure=np.ones((3, 3)))
    for j in range(1, n + 1):
        rr, cc = np.nonzero(L == j)
        if len(rr) >= min_px:
            out.append((len(rr), rr, cc))
    out.sort(key=lambda b: -b[0])
    return out


def colour_at(img, rc, rad=3):
    r, c = int(rc[0]), int(rc[1])
    lab = classify(img[max(0, r - rad):r + rad + 1, max(0, c - rad):c + rad + 1])
    v = lab[lab >= 0]
    if len(v) == 0:
        return None
    return NAMES[int(np.bincount(v).argmax())]


HEAD_Z = TOP1 - 0.004      # height at which a head blob's centroid ray is cut (top face, roughly)


def head_find(names, level_z=None):
    """Largest blob of each colour in the head image -> (area, xy at the top-face height, rc)."""
    img = robo.image('cam_head')
    lab = classify(img)
    K, T = cam('cam_head')
    found = {}
    for n in names:
        best = None
        z0 = HEAD_Z if level_z is None else level_z.get(n, HEAD_Z)
        for area, rr, cc in colour_blobs(img, n, lab=lab):
            p = to_plane(K, T, [rr.mean()], [cc.mean()], z0)[0]
            if not (-0.6 < p[0] < 0.6 and -0.35 < p[1] < 0.15):
                continue
            if best is None or area > best[0]:
                best = (area, p[:2].copy(), (float(rr.mean()), float(cc.mean())))
        if best is not None:
            found[n] = best
    return found


def mv(arm, xyz, grip=robo.KEEP, pitch=None, yaw=None, path='line', quiet=False):
    # roll 0 whenever the pitch is given: near pitch 90 the library splits a heading into yaw + roll, and a
    # tilted pose that keeps such a roll closes the fingers across the cube's diagonal (v3: width 5.3 cm)
    roll = 0.0 if pitch is not None else None
    m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=grip, pitch=pitch, yaw=yaw, roll=roll, path=path)
    STEP[0] += int(m.steps_used or 0)
    if not quiet and ((not m.reached) or m.blocked or m.ik_error):
        P(f'  mv {arm} {r3(xyz)} p{pitch} y{yaw if yaw is None else round(yaw, 1)} {path}: ok={m.reached} '
          f'fin={r3(m.final_xyz)} blk={m.blocked} st={m.steps_used} ik={(m.ik_error or "")[:60]}')
    if m.truncated:
        raise RuntimeError('budget spent')
    return m


def grip(arm, cmd, opening=None):
    g = robo.set_gripper(arm, cmd) if opening is None else robo.set_gripper(arm, cmd, opening=opening)
    if g.step is not None:
        STEP[0] = int(g.step)
    else:
        STEP[0] += int(g.steps_used or 0)
    return g


def st(arm):
    s = robo.state()
    return s.left if arm == 'left' else s.right


def wrap180(a):
    return (float(a) + 180.0) % 360.0 - 180.0


def norm45(y):
    y = float(y)
    while y > 45:
        y -= 90
    while y <= -45:
        y += 90
    return y


HOVER_TOL = 0.02      # a hover only has to give the wrist camera its view


DESC_TOL = 0.006      # a descent must end within 6 mm of the grasp point, else no close


def off(m):
    return 9.9 if m is None or m.dist_to_target_m is None else float(m.dist_to_target_m)


def hover(arm, xy, zs, gcmd, yaw, pitches=(90,)):
    """Go above xy (pointing down, or tilted); accept a pose only within HOVER_TOL of the command
    (the library otherwise takes the closest pose within 2 cm).  Returns (Move, z, pitch)."""
    best = None
    for p in pitches:
        for z in zs:
            m = mv(arm, [xy[0], xy[1], z], gcmd, p, yaw, path='auto', quiet=True)
            if m.steps_used and m.steps_used > 0:
                if off(m) <= HOVER_TOL:
                    return m, z, p
                P(f'  hover {arm} {r3(xy)} z{z} p{p}: off {off(m):.3f}, fin={r3(m.final_xyz)} blk={m.blocked}')
                if best is None or off(m) < off(best[0]):
                    best = (m, z, p)
    if best is not None:
        m, z, p = best
        m = mv(arm, [xy[0], xy[1], z], gcmd, p, yaw, path='auto', quiet=True)
        P(f'  hover {arm}: fall back to z{z} p{p} off {off(m):.3f}')
        return m, z, p
    P(f'  hover {arm} {r3(xy)}: out of reach')
    return None, None, None


def carry(arm, xyz, pitch=None):
    """Move a held block to xyz on a line, trying the equivalent yaws (cube: every 90 deg)."""
    y0 = st(arm).yaw
    opts = [y0, y0 - 90, y0 + 90, y0 + 180]
    for path in ('line', 'auto'):
        for yv in opts:
            m = mv(arm, xyz, robo.CLOSE, pitch, wrap180(yv), path=path, quiet=True)
            if m.steps_used and m.steps_used > 0:
                if not m.reached:
                    m2 = mv(arm, xyz, robo.CLOSE, pitch, wrap180(yv), path='line', quiet=True)
                    if not m2.reached:
                        P(f'  carry {arm} {r3(xyz)} y{wrap180(yv):.0f} {path}: not reached fin={r3(m2.final_xyz)}')
                        return m2
                    return m2
                return m
    P(f'  carry {arm} {r3(xyz)}: out of reach')
    return None


def refine(arm, name, guess):
    """Measure the block of colour `name` near `guess` from the arm's wrist camera."""
    wc = f'cam_{arm}_wrist'
    img = robo.image(wc)
    K, T = cam(wc)
    pr = project(K, T, [guess[0], guess[1], TOP1])
    myb = None
    blobs = colour_blobs(img, name, min_px=40)
    if blobs:
        def dist(b):
            if pr is None:
                return 0.0
            return float(np.hypot(b[1].mean() - pr[0], b[2].mean() - pr[1]))
        cand = [b for b in blobs if dist(b) < 160]
        if cand:
            myb = max(cand, key=lambda b: b[0] - 3 * dist(b))
    for prompt in (f'the {name} block', f'the {name} cube', f'{name} cube'):
        s = robo.locate(prompt, camera=wc)
        if not (s.found and s.center_xyz is not None):
            continue
        cxy = np.array(s.center_xyz[:2])
        dg = float(np.hypot(*(cxy - guess)))
        col = colour_at(img, s.centroid) if s.centroid is not None else None
        dpx = None
        if myb is not None and s.centroid is not None:
            dpx = float(np.hypot(s.centroid[0] - myb[1].mean(), s.centroid[1] - myb[2].mean()))
        good = dg < 0.04 and col == name and (dpx is None or dpx < 45)
        P(f'  locate {arm} "{prompt}": c={r3(cxy)} gy={s.grasp_yaw} v={s.views} sc={s.score:.2f} '
          f'col={col} dg={dg:.3f} dpx={dpx if dpx is None else round(dpx)} -> {"ok" if good else "no"}')
        if good:
            return cxy, norm45(s.grasp_yaw), 'locate'
    if myb is not None:
        pts = to_plane(K, T, myb[1], myb[2], TOP1)[:, :2]
        ctr = pts.mean(axis=0)
        if float(np.hypot(*(ctr - guess))) < 0.05:
            P(f'  own wrist blob {name}: c={r3(ctr)} px={myb[0]}')
            return ctr, None, 'own'
    P(f'  refine {name}: nothing, keep guess {r3(guess)}')
    return np.array(guess, float), None, 'guess'


HALF_DIAG = 0.0175 * 1.4143


def finger_clearance(p, yaw, opening, others):
    """Smallest gap between the open fingers (pointing down at p, closing along yaw) and the
    footprints of the other blocks (discs of the cube's half-diagonal)."""
    u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
    v = np.array([-u[1], u[0]])
    inner = 0.001 + 0.0545 * opening
    best = 9.9
    for q in others:
        dq = np.asarray(q, float) - p
        a, b = float(dq @ u), float(dq @ v)
        for s in (1.0, -1.0):
            ac = s * (inner + 0.006)
            da = max(0.0, abs(a - ac) - 0.006)
            db = max(0.0, abs(b) - 0.02)
            best = min(best, math.hypot(da, db) - HALF_DIAG)
    return best


def grasp_choice(p, gy, others):
    """(yaw, opening): the face pair and the widest opening with the open fingers clear of others."""
    cands = []
    for k, yaw in enumerate((gy, gy + 90 if gy <= 0 else gy - 90)):
        for o in (1.0, 0.75, 0.6, 0.5):
            c = finger_clearance(p, yaw, o, others)
            cands.append((c >= 0.010, o, c, -k, yaw))
    ok = [c for c in cands if c[0]]
    if ok:
        best = max(ok, key=lambda c: (c[1], c[3], c[2]))
    else:
        best = max(cands, key=lambda c: c[2])
    return best[4], best[1], best[2]


GRASP_Z = TOP1 - 0.017


HOVER_ZS = (0.88, 0.86, 0.84)


def pick(arm, name, guess, others):
    """Top grasp of the block near guess. Returns (xy, pitch, grasp height above its bottom)."""
    m, hz, hp = hover(arm, guess, HOVER_ZS, robo.OPEN, 0.0, pitches=(90, 75, 60))
    if m is None:
        raise RuntimeError(f'cannot reach above {name}')
    xy, gy, how = refine(arm, name, guess)
    lower = [p for p in (75, 60) if p < hp]
    tries = 0
    while tries < 3:
        g0 = gy if gy is not None else 0.0
        yaw, opening, clr = grasp_choice(xy, g0, others)
        if opening < 0.99 or clr < 0.01:
            P(f'  grasp choice {name}: yaw {yaw:.1f} opening {opening} clearance {clr:.3f}')
        if opening < 0.99:
            grip(arm, robo.OPEN, opening=opening)
        m1 = mv(arm, [xy[0], xy[1], hz], robo.KEEP, hp, yaw, path='line')
        if m1.steps_used == 0 and m1.ik_error:
            for alt in (yaw + 90, yaw - 90, yaw + 180):
                m1b = mv(arm, [xy[0], xy[1], hz], robo.KEEP, hp, wrap180(alt), path='line')
                if m1b.steps_used:
                    m1, yaw = m1b, wrap180(alt)
                    break
        gz = max(GRASP_Z, TABLE + 0.016) if hp >= 89 else max(GRASP_Z, TABLE + 0.021)
        m2 = mv(arm, [xy[0], xy[1], gz], robo.KEEP, hp, yaw, path='line')
        if off(m2) > DESC_TOL and lower:
            P(f'  {name}: descent off {off(m2):.3f} fin={r3(m2.final_xyz)}, back up, try pitch {lower[0]}')
            mv(arm, [xy[0], xy[1], hz], robo.KEEP, path='line')
            hp = lower.pop(0)
            continue
        g = grip(arm, robo.CLOSE)
        tries += 1
        P(f' pick {name} {arm} at {r3(xy)} p{hp} yaw {yaw:.1f} op {opening} ({how}): z={m2.final_xyz[2]:.4f} '
          f'off={off(m2):.3f} hold={g.holding} w={g.width_m} step={STEP[0]}')
        if g.holding and g.width_m is not None and 0.026 < g.width_m < 0.044:
            zg = float(m2.final_xyz[2])
            mv(arm, [xy[0], xy[1], hz], robo.CLOSE, path='line')
            if st(arm).gripper > 0.12:
                return xy, hp, zg - TABLE
            P(f'  {name} slipped out on the lift')
        grip(arm, robo.OPEN)
        mv(arm, [xy[0], xy[1], hz], robo.OPEN, path='line')
        xy, gy2, how = refine(arm, name, xy)
        gy = gy2 if gy2 is not None else norm45(g0 + 45)
    raise RuntimeError(f'could not grasp {name}')


def place(arm, xy, support_top, goff, pitch):
    """Lower the held block onto a support whose top is at support_top, at xy; release; lift."""
    cz = max(support_top + goff + 0.045, 0.86)
    m = carry(arm, [xy[0], xy[1], cz], pitch)
    if m is None or m.dist_to_target_m > 0.01:
        raise RuntimeError('could not carry the block over the stack')
    tz = support_top + goff + 0.004
    m = mv(arm, [xy[0], xy[1], tz], robo.CLOSE, path='line')
    P(f' place {arm} at {r3(xy)} tz={tz:.4f} fin={r3(m.final_xyz)} blk={m.blocked} step={STEP[0]}')
    grip(arm, robo.OPEN)
    mv(arm, [xy[0], xy[1], tz + 0.05], robo.OPEN, path='line')
    return np.array(m.final_xyz[:2], float)


at_home = {'left': True, 'right': True}


def detect_all():
    seen = head_find(ORDER)
    missing = [n for n in ORDER if n not in seen or seen[n][0] < 60]
    if missing:
        P('hidden/small:', missing, {n: seen[n][0] for n in seen})
        for a, x in (('left', -0.30), ('right', 0.30)):
            mv(a, [x, -0.33, 0.95], robo.OPEN, 90, 0, path='auto')
            at_home[a] = False
        seen2 = head_find(ORDER)
        for n in ORDER:
            if n in seen2 and (n not in seen or seen2[n][0] > seen[n][0]):
                seen[n] = seen2[n]
    return seen


