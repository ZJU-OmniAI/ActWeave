# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0; see licenses/PyRUA-Lean.LICENSE.
# Modified by ActWeave: extracted composable functions; task orchestration excluded.
# Source: PyRUA_RSI/programs/play_stacking_toy.py at e754cf43c822b91f4728777a78071fa4e012c371.

import cv2


T0 = time.time()


L, R = 'left', 'right'


OPEN, CLOSE, KEEP = robo.OPEN, robo.CLOSE, robo.KEEP


TZ = 0.765                 # table top


PH = 0.013                 # piece thickness


PTOP = TZ + PH             # top face of a piece lying on the table


PLATE = TZ + 0.0103        # top of the base plate


GRASP_Z = 0.782            # grasp point when taking a piece from the table


Z_TRAVEL = 0.865           # hover height of the grasp point (piece bottom 4.8 cm above the table)


Z_CARRY = 0.90             # carry / leave height where the arm reaches it with margin (v7: 3.5 cm more over the stacks)


def carry_z(zm):
    return max(min(Z_TRAVEL, zm - 0.004), min(Z_CARRY, zm - 0.02))


REL_GAP = 0.004            # release: grasp point this much above (resting grasp height)


POLE_SX = [-0.0972, -0.0324, 0.0324, 0.0972]     # peg axes along the base's long side, from its middle


POLE_TOP = [0.0653, 0.0551, 0.0449, 0.0295]      # peg tops above the table


STEP = [0]


BUDGET = 1200


def say(*a):
    print('[%3.0fs s%d] ' % (time.time() - T0, STEP[0]) + ' '.join(str(v) for v in a))


def f3(v):
    return '(' + ','.join('%.4f' % float(a) for a in v) + ')'


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def angd(a, b, period):
    d = (a - b + period / 2.0) % period - period / 2.0
    return abs(d)


def circle_poly(r, n=36):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([r * np.cos(t), r * np.sin(t)], 1)


def star_poly(ro=0.0309, ri=0.0167):
    pts = []
    for k in range(10):
        a = math.radians(18 + 36 * k)
        r = ro if k % 2 == 0 else ri
        pts.append((r * math.cos(a), r * math.sin(a)))
    return np.array(pts)


SHAPES = {
    'square': np.array([(-0.0288, -0.0288), (0.0288, -0.0288), (0.0288, 0.0288), (-0.0288, 0.0288)]),
    'rect': np.array([(-0.01445, -0.0289), (0.01445, -0.0289), (0.01445, 0.0289), (-0.01445, 0.0289)]),
    'circle': circle_poly(0.0278),
    'star': star_poly(),
}


SYM = {'square': 90.0, 'rect': 180.0, 'circle': 360.0, 'star': 72.0}     # rotational symmetry


WIDTH = {'square': (0.050, 0.066), 'rect': (0.022, 0.036), 'circle': (0.048, 0.062), 'star': (0.044, 0.058)}


TYPES = ['star', 'square', 'rect', 'circle']


def colour_mask(im, t):
    """piece colour masks (RGB uint8 image); the table is brown wood, the base and the arms white / black."""
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(np.int16)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if t == 'star':        # purple
        m = (h >= 128) & (h <= 162) & (s > 90) & (v > 90)
    elif t == 'square':    # yellow
        m = (h >= 19) & (h <= 38) & (s > 90) & (v > 140)
    elif t == 'rect':      # blue
        m = (h >= 103) & (h <= 128) & (s > 90) & (v > 80)
    else:                  # orange; the wood has the same hue but is darker (V < ~190) and less saturated;
        # a disc at the far left front is washed out by the light (S 145-160 at V ~245)
        o = (h <= 16) | (h >= 176)
        m = o & (((s > 160) & (v > 185)) | ((s > 120) & (v > 200)))
    return m


def white_mask(im):
    im = im.astype(np.int16)
    return (im.min(2) > 175) & (im.max(2) - im.min(2) < 40)


def cam_of(name):
    m = robo.camera_meta(name)
    return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


def project(K, E, P):
    loc = (np.asarray(P, float) - E[:3, 3]) @ E[:3, :3]
    d = -loc[:, 2]
    return np.stack([K[0, 0] * loc[:, 0] / d + K[0, 2], -K[1, 1] * loc[:, 1] / d + K[1, 2]], 1)


def circle_face_area(K, E, x, y):
    xy = SHAPES['circle'] + [x, y]
    contour = project(K, E, np.c_[xy, np.full(len(xy), PTOP)])
    return cv2.contourArea(contour.astype(np.float32))


def on_plane(K, E, rows, cols, z):
    rows = np.asarray(rows, float) + 0.5
    cols = np.asarray(cols, float) + 0.5
    d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(len(rows))], 1) @ E[:3, :3].T
    s = (z - E[2, 3]) / d[:, 2]
    return E[:2, 3][None, :] + d[:, :2] * s[:, None]


def place_poly(poly, x, y, phi):
    c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    return np.stack([x + c * poly[:, 0] - s * poly[:, 1], y + s * poly[:, 0] + c * poly[:, 1]], 1)


def render(K, E, parts, pose, box, ss):
    """coverage (0..1 per pixel of box) of the union of prisms parts = [(poly, z_lo, z_hi)] at pose."""
    r0, r1, c0, c1 = box
    can = np.zeros(((r1 - r0) * ss, (c1 - c0) * ss), np.uint8)
    for poly, zlo, zhi in parts:
        xy = place_poly(poly, *pose)
        rings = []
        for z in (zlo, zhi):
            p = project(K, E, np.c_[xy, np.full(len(xy), z)])
            q = (p - [c0, r0]) * ss - 0.5
            rings.append(q)
            cv2.fillPoly(can, [np.round(q * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        a, b = rings
        n = len(xy)
        quads = [np.round(np.array([a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]]) * 16).astype(np.int32) for i in range(n)]
        cv2.fillPoly(can, quads, 1, lineType=cv2.LINE_8, shift=4)
    return can.reshape(r1 - r0, ss, c1 - c0, ss).mean(axis=(1, 3))


def search(K, E, parts, obs, known, box, ss, starts, stages):
    def iou(pose):
        cov = render(K, E, parts, pose, box, ss)
        return float((cov * obs).sum()) / max(float((np.maximum(cov, obs) * known).sum()), 1e-6)
    best = None
    for st in starts:
        x0, y0, p0 = st
        cur = (iou((x0, y0, p0)), x0, y0, p0)
        for (dxy, dph, nxy, nph) in stages:
            cand = [cur]
            for ph in p0 + dph * np.arange(-nph, nph + 1):
                for dx in dxy * np.arange(-nxy, nxy + 1):
                    for dy in dxy * np.arange(-nxy, nxy + 1):
                        cand.append((iou((x0 + dx, y0 + dy, ph)), x0 + dx, y0 + dy, ph))
            cur = max(cand)
            x0, y0, p0 = cur[1:]
        if best is None or cur[0] > best[0]:
            best = cur
    return best


def fill_holes(m):
    m8 = m.astype(np.uint8)
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m8)
    cv2.drawContours(out, cnts, -1, 1, thickness=-1)
    return out.astype(bool)


def components(mask, min_px):
    n, lab, st, ce = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [(lab == i, int(st[i, cv2.CC_STAT_AREA])) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_px]


def fit_piece(K, E, m, other, t, down=1, fine=True):
    """Fit piece type t to one component mask m (bool, full image); other = pixels of other pieces (unknown).
    Returns (iou, x, y, phi, ratio) or None."""
    if down > 1:
        H, W = m.shape
        h, w = H // down, W // down
        m = m[:h * down, :w * down].reshape(h, down, w, down).mean(axis=(1, 3)) > 0.5
        other = other[:h * down, :w * down].reshape(h, down, w, down).mean(axis=(1, 3)) > 0.5
        K = K.copy()
        K[0, 0] /= down; K[1, 1] /= down; K[0, 2] /= down; K[1, 2] /= down
    rr, cc = np.nonzero(m)
    if len(rr) < 15:
        return None
    xy = on_plane(K, E, rr, cc, TZ + PH * 0.5)
    c = xy.mean(0)
    H, W = m.shape
    span = max(rr.max() - rr.min(), cc.max() - cc.min())
    pad = max(5, int(0.25 * span))
    box = (max(rr.min() - pad, 0), min(rr.max() + pad + 1, H), max(cc.min() - pad, 0), min(cc.max() + pad + 1, W))
    r0, r1, c0, c1 = box
    obs = m[r0:r1, c0:c1].astype(float)
    known = (~other[r0:r1, c0:c1]).astype(float)
    area = (r1 - r0) * (c1 - c0)
    ss = 4 if area < 4000 else (2 if area < 20000 else 1)
    parts = [(SHAPES[t], TZ, PTOP)]
    sym = SYM[t]
    if t == 'circle':
        starts = [(c[0], c[1], 0.0)]
        stages = [(0.003, 0.0, 2, 0), (0.0015, 0.0, 1, 0), (0.0007, 0.0, 1, 0), (0.0003, 0.0, 1, 0)]
    else:
        nst = int(round(sym / 15.0))
        starts = [(c[0], c[1], 15.0 * k) for k in range(nst)]
        stages = [(0.003, 5.0, 1, 1)]
    coarse = [search(K, E, parts, obs, known, box, ss, [s], stages if t != 'circle' else stages[:1]) for s in starts]
    coarse.sort(reverse=True)
    if t == 'circle':
        best = search(K, E, parts, obs, known, box, ss, [coarse[0][1:]], stages[1:] if fine else stages[1:2])
    else:
        st2 = [(0.0015, 2.5, 1, 2), (0.0007, 1.0, 1, 2), (0.0003, 0.4, 1, 1)] if fine else [(0.0015, 2.5, 1, 2)]
        best = search(K, E, parts, obs, known, box, ss, [cc_[1:] for cc_ in coarse[:2]], st2)
    model_px = float(render(K, E, parts, best[1:], box, ss).sum())
    ratio = float(obs.sum()) / max(model_px, 1.0)
    return (best[0], best[1], best[2], wrap180(best[3]) % sym, ratio)


def base_parts():
    plate = np.array([(-0.1296, -0.0324), (0.1296, -0.0324), (0.1296, 0.0324), (-0.1296, 0.0324)])
    parts = [(plate, TZ, PLATE)]
    for sx, top in zip(POLE_SX, POLE_TOP):
        parts.append((circle_poly(0.0049, 12) + [sx, 0.0], PLATE, TZ + top))
    return parts


def fit_base(img, K, E):
    wm = white_mask(img)
    best = None
    for m, area in components(wm, 300):
        rr, cc = np.nonzero(m)
        xy = on_plane(K, E, rr, cc, TZ + 0.005)
        c = xy.mean(0)
        if not (-0.08 < c[0] < 0.08 and -0.27 < c[1] < -0.13):
            continue
        if best is None or area > best[1]:
            best = (m, area, c)
    if best is None:
        return None
    m, area, c = best
    rr, cc = np.nonzero(m)
    H, W = m.shape
    pad = 12
    box = (max(rr.min() - pad, 0), min(rr.max() + pad + 1, H), max(cc.min() - pad, 0), min(cc.max() + pad + 1, W))
    r0, r1, c0, c1 = box
    obs = m[r0:r1, c0:c1].astype(float)
    known = np.ones_like(obs)
    parts = base_parts()
    res = []
    for flip in (0.0,):
        starts = [(c[0], c[1], flip + a) for a in (-10.0, 0.0, 10.0)]
        b = search(K, E, parts, obs, known, box, 2, starts,
                   [(0.004, 2.5, 1, 1), (0.002, 1.0, 2, 2), (0.001, 0.4, 1, 2), (0.0005, 0.2, 1, 1)])
        res.append(b)
    # the tallest peg stands at the robot's left (the base turns by at most 15 deg); the pegs are too thin
    # in the head image to tell the two ends apart
    b = res[0]
    return {'iou': b[0], 'x': b[1], 'y': b[2], 'phi': wrap180(b[3]), 'px': area}


def refit_base(img, K, E, prev):
    """the base fitted again with pieces on it: white pixels near the previous fit, piece pixels unknown."""
    wm = white_mask(img)
    anyp = np.zeros(img.shape[:2], bool)
    for t in TYPES:
        anyp |= colour_mask(img, t)
    anyp = cv2.dilate(anyp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    sel = np.zeros_like(wm)
    for m, area in components(wm, 20):
        rr, cc = np.nonzero(m)
        c = on_plane(K, E, rr, cc, TZ + 0.005).mean(0)
        if math.hypot(c[0] - prev['x'], c[1] - prev['y']) < 0.15:
            sel |= m
    if sel.sum() < 100:
        return None
    H, W = sel.shape
    P = project(K, E, np.c_[place_poly(np.array([(-0.16, -0.06), (0.16, -0.06), (0.16, 0.06), (-0.16, 0.06)]),
                                       prev['x'], prev['y'], prev['phi']), np.full(4, TZ)])
    r0, r1 = int(max(P[:, 1].min() - 12, 0)), int(min(P[:, 1].max() + 12, H))
    c0, c1 = int(max(P[:, 0].min() - 12, 0)), int(min(P[:, 0].max() + 12, W))
    box = (r0, r1, c0, c1)
    obs = sel[r0:r1, c0:c1].astype(float)
    known = (~anyp[r0:r1, c0:c1]).astype(float)
    b = search(K, E, base_parts()[:1], obs, known, box, 2, [(prev['x'], prev['y'], prev['phi'])],
               [(0.002, 1.0, 2, 2), (0.001, 0.4, 1, 2), (0.0005, 0.2, 1, 1)])
    return {'iou': b[0], 'x': b[1], 'y': b[2], 'phi': wrap180(b[3])}


def poles_from(base):
    c, s = math.cos(math.radians(base['phi'])), math.sin(math.radians(base['phi']))
    return [(base['x'] + c * sx, base['y'] + s * sx) for sx in POLE_SX]


def survey(img, K, E):
    """all pieces in one head image: list of dicts (type, x, y, phi, iou)."""
    masks = {t: colour_mask(img, t) for t in TYPES}
    anyp = np.zeros(img.shape[:2], bool)
    for t in TYPES:
        anyp |= masks[t]
    out = []
    for t in TYPES:
        m0 = cv2.morphologyEx(masks[t].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        for m, area in components(m0, 25):
            m = fill_holes(m)
            rr, cc = np.nonzero(m)
            xy = on_plane(K, E, rr, cc, TZ + 0.006).mean(0)
            if not (-0.55 < xy[0] < 0.55 and -0.32 < xy[1] < 0.02):
                continue
            other = anyp & ~m
            f = fit_piece(K, E, m, other, t)
            if f is None:
                continue
            iou, x, y, phi, ratio = f
            n = 1
            if ratio > 1.6:          # two pieces touching in the image: count them, fit later from the wrist
                n = int(round(ratio))
            out.append({'type': t, 'x': x, 'y': y, 'phi': phi, 'iou': iou, 'ratio': ratio, 'n': n, 'px': area})
    return out


_ZX = [-0.50, -0.45, -0.40, -0.35, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15]


_ZY = [-0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0]


_ZT = [[0.988, 0.986, 0.979, 0.972, 0.969, 0.972, 0.979, 0.986, 0.988, 0.985, 0.974, 0.954, 0.921, 0.866],
       [0.986, 0.988, 0.987, 0.985, 0.983, 0.985, 0.987, 0.988, 0.986, 0.979, 0.964, 0.94, 0.901, 0.838],
       [0.979, 0.985, 0.988, 0.988, 0.988, 0.988, 0.988, 0.985, 0.979, 0.968, 0.948, 0.919, 0.87, 0.78],
       [0.964, 0.974, 0.98, 0.982, 0.983, 0.982, 0.98, 0.974, 0.964, 0.948, 0.924, 0.885, 0.823, 0.78],
       [0.94, 0.954, 0.963, 0.968, 0.969, 0.967, 0.962, 0.954, 0.94, 0.919, 0.885, 0.836, 0.78, 0.78],
       [0.901, 0.921, 0.933, 0.94, 0.942, 0.94, 0.933, 0.921, 0.901, 0.87, 0.823, 0.78, 0.78, 0.78],
       [0.838, 0.866, 0.885, 0.895, 0.898, 0.895, 0.885, 0.866, 0.838, 0.78, 0.78, 0.78, 0.78, 0.78]]


def zmax(arm, x, y):
    if arm == R:
        x = -x
    if x > _ZX[-1] + 0.002:          # beyond the table's last column: across the table from this arm, unreachable
        return 0.0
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


def near_yaw(target, cur, period=180.0, lim=150.0):
    """the yaw equivalent to target (mod period) closest to cur, preferring |yaw| <= lim (wrist range)."""
    cands = [target + period * k for k in range(-4, 5)]
    ok = [c for c in cands if -lim <= c <= lim]
    if not ok:
        ok = [c for c in cands if -178.0 <= c <= 178.0] or [wrap180(target)]
    return min(ok, key=lambda c: abs(c - cur))


def mv(xyz, arm, gripper=KEEP, pitch=None, yaw=None, path='auto', tag=''):
    r = robo.move_to([float(v) for v in xyz], arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, path=path)
    STEP[0] += r.steps_used
    if not r.reached:
        say('MISS', tag, arm, f3(xyz), '->', f3(r.final_xyz), 'd=%.3f' % r.dist_to_target_m,
            'ik=%s' % (r.ik_error[:60] if r.ik_error else None), 'blk' if r.blocked else '')
    return r


def mv_down(xyz, arm, gripper=KEEP, yaw=None, path='auto', tag='', floor=0.80):
    """pointing straight down to about xyz; lower if out of reach."""
    x, y, z = xyz
    z = min(z, zmax(arm, x, y) - 0.005)
    r = None
    for zz in [z] + [z - dz for dz in (0.015, 0.03, 0.045) if z - dz >= floor]:
        r = mv([x, y, zz], arm, gripper=gripper, pitch=90, yaw=yaw, path=path, tag=tag)
        if r.reached or r.steps_used > 0:
            return r
    return r


def grip(arm, cmd, opening=None):
    g = robo.set_gripper(arm, cmd) if opening is None else robo.set_gripper(arm, cmd, opening=opening)
    STEP[0] += g.steps_used
    if g.step is not None:
        STEP[0] = g.step
    return g


def home_arm(arm):
    h = None
    for _ in range(3):
        h = robo.home(arm)
        STEP[0] += h.steps_used
        if h.reached:
            return h
    return h


def rot(v, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


def wrist_fit(arm, p, max_d=0.04):
    """refit piece p (prior x, y) from the wrist camera of arm."""
    cam = 'cam_%s_wrist' % arm
    K, E = cam_of(cam)
    im = robo.image(cam)
    t = p['type']
    m0 = colour_mask(im, t)
    if t == 'circle':
        # the disc is often half in the gripper's shadow from above: accept darker orange, but only near the prior
        hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(np.int16)
        hh, ss_, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        relaxed = ((hh <= 16) | (hh >= 176)) & (ss_ > 150) & (vv > 120)
        H_, W_ = im.shape[:2]
        rr_, cc_ = np.mgrid[0:H_:4, 0:W_:4]
        xy_ = on_plane(K, E, rr_.ravel(), cc_.ravel(), PTOP)
        near = (np.hypot(xy_[:, 0] - p['x'], xy_[:, 1] - p['y']) < 0.045).reshape(rr_.shape)
        near = cv2.resize(near.astype(np.uint8), (W_, H_), interpolation=cv2.INTER_NEAREST) > 0
        m0 = m0 | (relaxed & near)
        m0 = cv2.morphologyEx(m0.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    anyp = np.zeros(im.shape[:2], bool)
    for tt in TYPES:
        anyp |= colour_mask(im, tt)
    anyp |= im.max(2) < 60          # the fingers (black) hide what is behind them
    if G.get('end'):
        # v16 (end repairs only): the stacks on the base are not this piece: a fallen piece next to a stack merged with
        # the stack's pieces into one blob (fit rejected, ratio 2-3.4, layouts 18 / 19 / 38 of v15)
        for kk in range(4):
            n_ = G['layers'][kk]
            tt = G['inv'].get(kk)
            if n_ <= 0 or tt is None:
                continue
            px_, py_ = G['poles'][kk]
            try:
                reg = stack_region(K, E, im.shape[:2], px_, py_, R_OUT[tt] + 0.003, PLATE + PH * n_ + 0.004)
            except Exception:
                continue
            m0 &= ~reg
            anyp |= reg
    m0 = cv2.morphologyEx(m0.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    best = None
    for m, area in components(m0, 400):
        rr, cc = np.nonzero(m)
        xy = on_plane(K, E, rr, cc, PTOP).mean(0)
        d = math.hypot(xy[0] - p['x'], xy[1] - p['y'])
        if d < max_d and (best is None or d < best[2]):
            best = (m, area, d)
    if best is None:
        return None
    m = fill_holes(best[0])
    f = fit_piece(K, E, m, anyp & ~m, t, down=2)
    if f is None:
        return None
    return {'iou': f[0], 'x': f[1], 'y': f[2], 'phi': f[3], 'ratio': f[4]}


STAR_OFF = 0.0058   # a star gripped tip-against-notch sits this far from the grasp point, away from the tip


def grasp_plan(t, phi, pyaw):
    """closing direction g (deg, mod 180) for piece type t at heading phi, near the place yaw pyaw, and the
    expected offset of the piece centre from the grasp point, in the world (for the star: tip against notch)."""
    if t == 'circle':
        return pyaw, (0.0, 0.0)
    if t == 'star':
        best = None
        for k in range(5):
            tip = phi + 18.0 + 72.0 * k
            if best is None or angd(tip, pyaw, 180.0) < angd(best, pyaw, 180.0):
                best = tip
        u = (math.cos(math.radians(best)), math.sin(math.radians(best)))
        return best, (-STAR_OFF * u[0], -STAR_OFF * u[1])
    step = {'square': 90.0, 'rect': 180.0}[t]
    best = None
    for k in range(-6, 7):
        g = phi + step * k
        if best is None or angd(g, pyaw, 180.0) < angd(best, pyaw, 180.0):
            best = g
    return best, (0.0, 0.0)


BIAS = 0.0015       # aim the hole this far from the peg axis towards the middle of the base: every piece then rests


CENTRE = ('circle', 'square', 'rect')   # centred in the fingers by a first close at 90 deg to the final one


WIDTH_A = {'circle': (0.048, 0.062), 'square': (0.050, 0.066), 'rect': (0.050, 0.066)}   # first close


HELD = {}           # arm -> hold of a piece that could not be carried (put back down by put_on_peg)


OTHERS = []         # the other pieces still on the table (set before every pick)


BASEPOLY = []       # the base plate (with the stacks on it) as an obstacle for the fingers, mm


def finger_clear(x, y, ang, margin=0.004):
    """the open fingers, closing along ang (deg) at (x, y), stay margin away from every other piece's outline."""
    a = math.radians(ang)
    u, n = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    pts = []
    for side in (1.0, -1.0):
        for d in (0.0445, 0.050, 0.056):
            for e in (-0.011, 0.0, 0.011):
                pts.append((1000.0 * (x + side * d * u[0] + e * n[0]), 1000.0 * (y + side * d * u[1] + e * n[1])))
    for poly in BASEPOLY:
        for pt in pts:
            if cv2.pointPolygonTest(poly, pt, True) > -1000.0 * margin:
                return False
    for q in OTHERS:
        if math.hypot(q['x'] - x, q['y'] - y) > 0.11:
            continue
        poly = (1000.0 * place_poly(SHAPES[q['type']], q['x'], q['y'], q['phi'])).astype(np.float32).reshape(-1, 1, 2)
        for pt in pts:
            if cv2.pointPolygonTest(poly, pt, True) > -1000.0 * margin:
                return False
    return True


def finger_margin(x, y, ang):
    """v17: the smallest distance (mm, negative inside) from the open fingers' footprint to the plate and the other
    pieces (finger_clear's test as a number)."""
    a = math.radians(ang)
    u, n = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    pts = []
    for side in (1.0, -1.0):
        for d in (0.0445, 0.050, 0.056):
            for e in (-0.011, 0.0, 0.011):
                pts.append((1000.0 * (x + side * d * u[0] + e * n[0]), 1000.0 * (y + side * d * u[1] + e * n[1])))
    polys = list(BASEPOLY)
    for q in OTHERS:
        if math.hypot(q['x'] - x, q['y'] - y) <= 0.11:
            polys.append((1000.0 * place_poly(SHAPES[q['type']], q['x'], q['y'], q['phi'])).astype(np.float32).reshape(-1, 1, 2))
    worst = 1e9
    for poly in polys:
        for pt in pts:
            worst = min(worst, -cv2.pointPolygonTest(poly, pt, True))
    return worst


def grasp_options(t, phi, pyaw):
    """equivalent closing directions (and piece offsets) for piece t, best first (as grasp_plan)."""
    if t == 'circle':
        return [(pyaw + d, (0.0, 0.0)) for d in (0, 20, -20, 40, -40, 60, -60, 90)]
    if t == 'square':
        g, s = grasp_plan(t, phi, pyaw)
        return [(g, s), (g + 90.0, s)]
    if t == 'star':
        tips = sorted([phi + 18.0 + 72.0 * k for k in range(5)], key=lambda tp: angd(tp, pyaw, 180.0))
        out = []
        for tp in tips:
            uu = (math.cos(math.radians(tp)), math.sin(math.radians(tp)))
            out.append((tp, (-STAR_OFF * uu[0], -STAR_OFF * uu[1])))
        return out
    g, s = grasp_plan(t, phi, pyaw)
    return [(g, s), (g + 90.0, s)]     # rect: across its narrow side, else across its length


def pick(arm, p, base_phi):
    """hover, refit from the wrist camera, grasp (centring discs, squares and rectangles with a first close at
    90 deg), lift.  Returns the hold (dict) or None."""
    t = p['type']
    if arm_state(arm).gripper < 0.9:
        grip(arm, OPEN)
    pyaw0 = base_phi + 90.0
    g0, s0 = grasp_plan(t, p['phi'], pyaw0)
    turn = 90.0 if t in CENTRE else 0.0
    yaw = near_yaw(g0 + turn, arm_state(arm).yaw)
    r = mv_down([p['x'] - s0[0], p['y'] - s0[1], Z_TRAVEL], arm, yaw=yaw, tag='hover')
    if r is None or (not r.reached and r.steps_used == 0):
        return None
    w = wrist_fit(arm, p)
    x, y, phi = p['x'], p['y'], p['phi']
    d = None if w is None else math.hypot(w['x'] - x, w['y'] - y)
    if t == 'circle':
        # a wrong wrist fit (wood in the mask) is worse than the head fit: the two closes centre the disc anyway
        good = w is not None and 0.8 < w['ratio'] < 1.25 and w['iou'] > 0.8 and d < 0.012
    else:
        good = w is not None and 0.6 < w['ratio'] < 1.5 and ((w['iou'] > 0.75) or (w['iou'] > 0.6 and d < 0.02))
    if good:
        say(t, 'wrist', f3((w['x'], w['y'])), 'phi=%.1f iou=%.2f r=%.2f' % (w['phi'], w['iou'], w['ratio']),
            'shift=%.1fmm' % (1000 * d))
        x, y, phi = w['x'], w['y'], w['phi']
    else:
        say(t, 'wrist fit rejected', None if w is None else (f3((w['x'], w['y'])), round(w['iou'], 2), round(w['ratio'], 2)))
        confirmed = False
        if t != 'circle':
            try:
                s = robo.locate(PROMPT[t], camera='cam_%s_wrist' % arm)
                if s.found and s.center_xyz is not None and math.hypot(s.center_xyz[0] - x, s.center_xyz[1] - y) < 0.02:
                    x, y = s.center_xyz[0], s.center_xyz[1]
                    confirmed = True
                    say(t, 'locate', f3((x, y)), 'views', s.views)
            except Exception as e:
                say('locate error', str(e)[:60])
        if p.get('unconfirmed') and not confirmed:
            return None
    opts = grasp_options(t, phi, pyaw0)
    g, s = opts[0]
    both = [o for o in opts if t in CENTRE and finger_clear(x - o[1][0], y - o[1][1], o[0])
            and finger_clear(x - o[1][0], y - o[1][1], o[0] + 90.0)]
    if both:
        g, s = both[0]
    else:
        for gg, sg in opts:
            if finger_clear(x - sg[0], y - sg[1], gg):
                g, s = gg, sg
                break
        else:
            if G.get('end'):
                # v17 (end repairs): the direction whose fingers come least close to the plate and the other pieces
                # (v14-v16 took the first one: next to the plate its fingers landed on the plate or a stack)
                g, s = max(opts, key=lambda o: finger_margin(x - o[1][0], y - o[1][1], o[0]))
                say(t, 'no clear closing direction: best margin %.1f mm' % finger_margin(x - s[0], y - s[1], g))
            else:
                say(t, 'no clear closing direction: the first')
    gx, gy = x - s[0], y - s[1]
    wfin, wcen = WIDTH[t], WIDTH_A.get(t)
    if t == 'rect' and angd(g, phi, 180.0) > 45.0:      # across its length: the two ranges swap
        wfin, wcen = WIDTH_A['rect'], WIDTH['rect']
        say('rect gripped across its length')
    centre = t in CENTRE and finger_clear(gx, gy, g + 90.0)
    if t in CENTRE and not centre:
        say(t, 'centring close skipped (a neighbour)')
    if centre:
        ya = near_yaw(g + 90.0, arm_state(arm).yaw)
        mv([gx, gy, GRASP_Z + 0.02], arm, pitch=90, yaw=ya, path='line', tag='pre')
        mv([gx, gy, GRASP_Z], arm, pitch=90, yaw=ya, path='line', tag='down')
        g1 = grip(arm, CLOSE)
        w1 = g1.width_m if g1.width_m is not None else 0.0
        lo, hi = wcen
        if not g1.holding or not (lo <= w1 <= hi):
            say(t, 'centring close failed holding=%s w=%.3f' % (g1.holding, w1))
            grip(arm, OPEN)
            mv([gx, gy, Z_TRAVEL], arm, gripper=OPEN, path='line', tag='retreat')
            return None
        grip(arm, OPEN)
        mv([gx, gy, GRASP_Z + 0.016], arm, gripper=OPEN, path='line', tag='c-up')
        yb = near_yaw(g, arm_state(arm).yaw)
        rt = mv([gx, gy, GRASP_Z + 0.016], arm, gripper=OPEN, pitch=90, yaw=yb, path='line', tag='c-turn')
        turned = rt.reached or angd(arm_state(arm).yaw, yb, 180.0) < 5.0
        if not turned:
            say(t, 'centring turn failed: grasp at the first direction')
        mv([gx, gy, GRASP_Z], arm, gripper=OPEN, pitch=90, path='line', tag='c-down')
        lo, hi = wfin if turned else wcen
    else:
        yaw = near_yaw(g, arm_state(arm).yaw)
        mv([gx, gy, GRASP_Z + 0.02], arm, pitch=90, yaw=yaw, path='line', tag='pre')
        mv([gx, gy, GRASP_Z], arm, pitch=90, yaw=yaw, path='line', tag='down')
        lo, hi = wfin
    gr = grip(arm, CLOSE)
    wd = gr.width_m if gr.width_m is not None else 0.0
    if not gr.holding or not (lo <= wd <= hi):
        say(t, 'grasp failed holding=%s w=%.3f' % (gr.holding, wd))
        grip(arm, OPEN)
        mv([gx, gy, Z_TRAVEL], arm, gripper=OPEN, path='line', tag='retreat')
        return None
    st = arm_state(arm)
    hold = {'type': t, 'yaw': st.yaw, 's': s, 'w': wd, 'phi': phi}
    mv([gx, gy, carry_z(zmax(arm, gx, gy) - 0.001)], arm, gripper=CLOSE, path='line', tag='lift')
    say(t, 'grasped w=%.4f yaw=%.1f s=(%.1f,%.1f)mm' % (wd, st.yaw, 1000 * s[0], 1000 * s[1]))
    # v12: where the hole really is in the fingers, from the wrist camera looking down past the held piece at the
    # table: a wrong offset (a star gripped at a notch instead of a tip: 11.6 mm) put the piece on the stack's
    # tips instead of the peg (layout 18), where it slid off on release
    try:
        hm = held_offset(arm, t)
    except Exception as e:
        hm = None
        say('held error', str(e)[:60])
    if hm is not None:
        sm, ha, sh = hm
        yw0 = arm_state(arm).yaw
        g_ = rot(sm, -yw0)
        sm = rot((g_[0] - HELD_BIAS[0], g_[1] - HELD_BIAS[1]), yw0)     # the measurement's own bias removed
        d = math.hypot(sm[0] - s[0], sm[1] - s[1])
        use = d > HELD_TRUST or t == 'star'
        if t != 'star' and math.hypot(*sm) > 0.012:
            say(t, 'held reading %.1f mm from the grasp point: implausible, the plan kept' % (1000 * math.hypot(*sm)))
            use = False
        if t == 'star' and not (0.0025 <= math.hypot(*sm) <= 0.0095):
            # v17: a star gripped tip-against-notch sits 4-7 mm from the grasp point (either way along the closing
            # line); a reading of 18 mm (hole 117 px, layout 5 of v16) put the first star of peg 0 next to the peg
            say(t, 'held reading %.1f mm from the grasp point: implausible, the plan kept' % (1000 * math.hypot(*sm)))
            use = False
        yw = arm_state(arm).yaw
        gs, gm = rot(s, -yw), rot(sm, -yw)
        say(t, 'held s=(%.1f,%.1f) meas (%.1f,%.1f) d=%.1fmm grip-frame s (%.1f,%.1f) meas (%.1f,%.1f) hole %dpx%s' % (
            1000 * s[0], 1000 * s[1], 1000 * sm[0], 1000 * sm[1], 1000 * d, 1000 * gs[0], 1000 * gs[1],
            1000 * gm[0], 1000 * gm[1], ha, ' USED' if use else ''))
        if use:
            hold['s'] = sm
            hold['yaw'] = arm_state(arm).yaw
    return hold


HELD_TRUST = 0.005      # the measured offset replaces the planned one when they differ by more than this (and


HELD_BIAS = (0.0002, 0.0046)    # the measurement's bias in the gripper frame (x along the closing line, y along the


HOLE_R = {'star': 0.00523, 'circle': 0.00544, 'square': 0.00555, 'rect': 0.00555}


def held_offset(arm, t):
    """offset (world xy) of the held piece's hole centre from the grasp point, measured in the wrist image: the hole
    of the piece's colour region that matches the hole's size at the piece's top face; None if not clear."""
    cam = 'cam_%s_wrist' % arm
    K, E = cam_of(cam)
    im = robo.image(cam)
    st = arm_state(arm)
    tcp = st.tcp_pos
    ztop = tcp[2] - 0.004
    m = colour_mask(im, t)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    # expected hole size in pixels at the top face
    dist = max(float(E[2, 3] - ztop), 0.02)
    rpx = K[0, 0] * HOLE_R[t] / dist
    best = None
    for c, area in components(m, 1500):
        holes = fill_holes(c) & ~c
        for h, ha in components(holes, 80):
            if ha > 5000:
                continue
            rr, cc = np.nonzero(h)
            xy = on_plane(K, E, rr, cc, ztop).mean(0)
            off = (float(xy[0] - tcp[0]), float(xy[1] - tcp[1]))
            if math.hypot(*off) > 0.025:
                continue
            if best is None or area > best[3]:
                best = (off, ha, '', area)
    if best is None:
        return None
    # v17: a hole far bigger than a piece's hole ever reads is not the hole (3074 px in layout 5 of v16: the star was
    # then 'corrected' by 13 mm and dropped off the stack); 95th percentiles over 1525 grasps: star 1083, square 1423,
    # rect 2002, circle 1792 px
    if best[1] > HOLE_PX_MAX[t] or best[1] < HOLE_PX_MIN[t]:
        say(t, 'held hole %d px implausible: ignored' % best[1])
        return None
    return best[0], best[1], ' rpx %.0f' % rpx


HOLE_PX_MAX = {'star': 1700, 'square': 2300, 'rect': 3000, 'circle': 2600}


HOLE_PX_MIN = {'star': 200, 'square': 280, 'rect': 600, 'circle': 550}   # v19: per type (5th percentiles 258 / 372 / 839 / 751;


def place_yaws(t, hyaw, base_phi, w=0.0):
    """closing directions to carry and lower with, best first: across the base, at its equivalent yaws within the
    wrist's range, the least turn from the held yaw first.  v13: a rectangle closes along the base only as a last
    resort (kept probe of layout 8: lowering a rectangle onto peg 1 closing along the base tipped the square of peg 0
    off its peg; the finger wedges widen upwards along the closing line, towards the neighbouring stacks)."""
    out, alt = [], []
    for k in range(-3, 4):
        y = base_phi + 90.0 + 180.0 * k
        if -172.0 <= y <= 172.0:
            out.append(y)
        y2 = base_phi + 180.0 * k
        if t == 'rect' and w < 0.04 and -172.0 <= y2 <= 172.0:
            alt.append(y2)
    out.sort(key=lambda y: abs(y - hyaw))
    alt.sort(key=lambda y: abs(y - hyaw))
    return out[:2] + alt[:1]


def put_on_peg(arm, hold, k, layer, poles, base, slack=0.0):
    """carry the held piece above peg k and lower it onto the stack there; release; lift.
    Returns whether the TCP reached the release height, or None if the carry failed and the piece was set down.
    Verify peg occupancy after release."""
    t = hold['type']
    base_phi = base['phi']
    pxy = poles[k]
    c = (base['x'] - pxy[0], base['y'] - pxy[1])
    n = math.hypot(*c)
    c = (c[0] / n, c[1] / n)
    need = TZ + POLE_TOP[k] + 0.017 + 0.008
    carried = None
    for py in place_yaws(t, hold['yaw'], base_phi, hold.get('w', 0.0)):
        s = rot(hold['s'], py - hold['yaw'])
        tx, ty = pxy[0] + BIAS * c[0] - s[0], pxy[1] + BIAS * c[1] - s[1]
        ztr = carry_z(zmax(arm, tx, ty))
        # coming from the arm's own side, pass above the neighbouring peg first
        nb = k - 1 if arm == L else k + 1
        if 0 <= nb <= 3 and ztr < Z_TRAVEL - 0.002:
            nx, ny = poles[nb]
            mv([nx - s[0], ny - s[1], carry_z(zmax(arm, nx, ny))], arm, gripper=CLOSE,
               pitch=90, yaw=py, path='auto', tag='carry-nb')
            r = mv([tx, ty, ztr], arm, gripper=CLOSE, pitch=90, yaw=py, path='line', tag='carry')
        else:
            r = mv([tx, ty, ztr], arm, gripper=CLOSE, pitch=90, yaw=py, path='auto', tag='carry')
        if not r.reached and r.steps_used == 0:
            r = mv([tx, ty, ztr - 0.01], arm, gripper=CLOSE, pitch=90, yaw=py, path='auto', tag='carry2')
        fx, fy = r.final_xyz[0], r.final_xyz[1]
        if math.hypot(fx - tx, fy - ty) < 0.006:
            carried = (py, s, tx, ty, ztr)
            break
    if carried is None:
        st = arm_state(arm)
        x, y = st.tcp_pos[0], st.tcp_pos[1]
        mv([x, y, GRASP_Z + 0.004], arm, gripper=CLOSE, path='line', tag='put-back')
        grip(arm, OPEN)
        mv([x, y, Z_TRAVEL], arm, gripper=OPEN, path='line', tag='up')
        hs = rot(hold['s'], arm_state(arm).yaw - hold['yaw'])
        HELD[arm] = (x + hs[0], y + hs[1])
        say(t, 'cannot carry to peg %d: put back at %s' % (k, f3(HELD[arm])))
        return None
    py, s, tx, ty, ztr = carried
    rest = PLATE + PH * layer + 0.017       # grasp point with the piece resting on the stack
    zr = rest + REL_GAP                     # release 4 mm above it (v5's press to the stack hurt)
    # v19: where the peg stands less than 8 mm above the seated piece (peg 0's 4th layer: 3 mm, peg 1's 3rd: 5.8 mm,
    # peg 3: 6.2 mm), a release 4-7 mm high leaves only 9-13 mm of the 13 mm hole on the peg, and the opening fingers
    # tipped the piece off it (kept probe of layout 4: the 4th square stood up as the fingers opened and fell in front
    # of the base; v18 layouts 4 and 8, v15 4, v14b 8): lower such a piece onto the stack (1 mm below its rest) first
    if POLE_TOP[k] - (PLATE - TZ + PH * (layer + 1)) < 0.008:
        zr = rest - 0.001
    zchk = max(zr, rest + REL_GAP)          # v19: the 'stopped high' test as before for a seated release
    r = mv([tx, ty, zr], arm, gripper=CLOSE, pitch=90, yaw=py, path='line', tag='lower')
    fz = r.final_xyz[2]
    ok = fz < zchk + 0.004 + slack
    tries = 0
    offs = [(0.003, 0.0), (-0.003, 0.0), (0.0, 0.003), (0.0, -0.003),
            (0.005, 0.0), (-0.005, 0.0), (0.0, 0.005), (0.0, -0.005)]
    while not ok and tries < len(offs) and STEP[0] < BUDGET - 150:
        dx, dy = offs[tries]
        tries += 1
        mv([tx + dx, ty + dy, fz + 0.006], arm, gripper=CLOSE, path='line', tag='retry-up')
        r = mv([tx + dx, ty + dy, zr], arm, gripper=CLOSE, path='line', tag='retry-down')
        fz = r.final_xyz[2]
        ok = fz < zchk + 0.004 + slack
    # (v14: v12-v13's partial opening is gone: a kept probe showed the disc lifted off its peg between the partly
    # opened fingers and dropped beside the base; open fully at the stack, as v10)
    grip(arm, OPEN)
    mv([tx, ty, ztr], arm, gripper=OPEN, path='line', tag='up')
    say(t, 'released near peg %d layer %d at %s' % (k, layer, f3((tx, ty))), 'end z=%.4f rest %.4f' % (fz, rest),
        'HEIGHT MET' if ok else 'HIGH', 'tries=%d' % tries, 'ztr %.3f yaw %.0f' % (ztr, py))
    return ok


def put_down(arm, hold, hxy):
    """put the held piece down on the table at hxy (a handover); returns the piece's expected pose.
    v11: the set-down is tried at the held yaw and at the yaw turned 90 / 180 deg (the arm may not get down to the
    spot at one wrist angle; v10 then let the piece drop from 8 cm, layout 2), with path 'auto' as a fallback."""
    t = hold['type']
    hy0 = hold['yaw']
    for dyaw in (0.0, 90.0, -90.0, 180.0):
        yaw = hy0 + dyaw
        if yaw > 172.0:
            yaw -= 360.0
        if yaw < -172.0:
            yaw += 360.0
        s = rot(hold['s'], yaw - hy0)
        tx, ty = hxy[0] - s[0], hxy[1] - s[1]
        r1 = mv([tx, ty, Z_TRAVEL], arm, gripper=CLOSE, pitch=90, yaw=yaw, path='auto', tag='to-handover')
        if math.hypot(r1.final_xyz[0] - tx, r1.final_xyz[1] - ty) > 0.01:
            continue
        r = mv([tx, ty, GRASP_Z + 0.003], arm, gripper=CLOSE, pitch=90, yaw=yaw, path='line', tag='set-down')
        if r.final_xyz[2] > GRASP_Z + 0.012 and not r.blocked:
            r = mv([tx, ty, GRASP_Z + 0.003], arm, gripper=CLOSE, pitch=90, yaw=yaw, path='auto', tag='set-down2')
        if r.final_xyz[2] < GRASP_Z + 0.012 or r.blocked:
            grip(arm, OPEN)
            mv([tx, ty, Z_TRAVEL], arm, gripper=OPEN, path='line', tag='up')
            say(t, 'handed over at', f3(hxy), 'yaw %+.0f' % dyaw)
            return {'type': t, 'x': hxy[0], 'y': hxy[1], 'phi': hold['phi'] + dyaw, 'iou': 1.0, 'ratio': 1.0, 'n': 1, 'px': 0}
        mv([r.final_xyz[0], r.final_xyz[1], Z_TRAVEL], arm, gripper=CLOSE, path='line', tag='set-down-up')
    # nowhere to set it down at this spot: lower it as far as it goes where the arm is, then let go
    st = arm_state(arm)
    x, y = st.tcp_pos[0], st.tcp_pos[1]
    r = mv([x, y, GRASP_Z + 0.003], arm, gripper=CLOSE, path='auto', tag='set-down3')
    grip(arm, OPEN)
    mv([r.final_xyz[0], r.final_xyz[1], Z_TRAVEL], arm, gripper=OPEN, path='line', tag='up')
    hs = rot(hold['s'], arm_state(arm).yaw - hy0)
    say(t, 'handover spot unreachable: set down at', f3((r.final_xyz[0] + hs[0], r.final_xyz[1] + hs[1])))
    return {'type': t, 'x': r.final_xyz[0] + hs[0], 'y': r.final_xyz[1] + hs[1], 'phi': hold['phi'], 'iou': 1.0,
            'ratio': 1.0, 'n': 1, 'px': 0}


PROMPT = {'star': 'purple star stacking piece', 'square': 'yellow square stacking piece',
          'rect': 'blue rectangular stacking piece', 'circle': 'orange circular stacking piece'}


def candidates(cnt):
    """pole assignments (type -> pole) consistent with the counts: no type has more pieces than its peg takes."""
    import itertools
    out = []
    for perm in itertools.permutations(range(4)):
        m = {t: perm[i] for i, t in enumerate(TYPES)}
        if all(cnt[t] <= 4 - m[t] for t in TYPES):
            out.append(m)
    return out


G = {}


def clear_other(arm):
    """v16: the other arm back home first when it is out (v14: the right arm's squeeze of peg 2 was stopped by the
    left arm still hovering over peg 1 after its own squeeze, layouts 0, 30, 45, 49 of three runs)."""
    other = R if arm == L else L
    st = arm_state(other)
    h0 = G.get('home_tcp', {}).get(other)
    if h0 is not None and math.dist(st.tcp_pos, h0) < 0.03:
        return
    if st.gripper < 0.9:
        grip(other, OPEN)
    x, y, z = st.tcp_pos
    if z < 0.90:
        mv([x, y, min(0.93, max(z, zmax(other, x, y) - 0.01))], other, gripper=OPEN, path='line', tag='clear2')
    home_arm(other)


def squeeze(k, n, shift=0.0018):
    """close the gripper across the base around the stack on peg k (n pieces) at every layer (v15), and (v16) while
    closed move it 1.2 mm towards the middle of the base, so that every piece of the stack ends against the same
    side of its peg (the side of the check's support point): the close only centres the pieces ACROSS the base, a
    piece resting on the outer side of its peg along the base stays there (peg 2's support point is 0.48 mm from the
    axis on the inner side: an outer square is 1.08 mm from it; two squares on opposite sides are 1.2 mm apart).
    The other arm goes home first; the other equivalent yaw and the other arm are tried when the hover is refused.
    Returns the closing widths (one per layer) or None."""
    poles, base = G['poles'], G['base']
    px, py = poles[k]
    c = (base['x'] - px, base['y'] - py)
    nn = math.hypot(*c)
    u = (c[0] / nn, c[1] / nn)
    tx, ty = px + BIAS * u[0], py + BIAS * u[1]
    pref = L if px < 0 else R
    for arm in (pref, R if pref == L else L):
        if zmax(arm, tx, ty) < TZ + POLE_TOP[k] + 0.03:
            continue
        zt = carry_z(zmax(arm, tx, ty))
        if zt < TZ + POLE_TOP[k] + 0.025:
            continue
        clear_other(arm)
        y0 = near_yaw(base['phi'] + 90.0, arm_state(arm).yaw)
        yaws = [y0] + [y for y in (y0 + 180.0, y0 - 180.0) if -172.0 <= y <= 172.0]
        over = None
        for yaw in yaws:
            r = mv([tx, ty, zt], arm, gripper=OPEN, pitch=90, yaw=yaw, path='auto', tag='sq-over')
            if math.hypot(r.final_xyz[0] - tx, r.final_xyz[1] - ty) <= 0.006 and abs(r.final_xyz[2] - zt) < 0.01:
                over = yaw
                break
            fx, fy, fz = r.final_xyz
            mv([fx, fy, max(fz, min(0.93, zmax(arm, fx, fy) - 0.01))], arm, gripper=OPEN, path='line', tag='sq-abort')
        if over is None:
            say('squeeze peg %d: %s not above it' % (k, arm))
            continue
        zs = [PLATE + 0.017 + 0.002] + [PLATE + PH * i + 0.017 for i in range(1, n)]   # v15: every layer
        ws = []
        for z in zs:
            mv([tx, ty, z], arm, gripper=OPEN, pitch=90, yaw=over, path='line', tag='sq-down')
            g = grip(arm, CLOSE)
            w = g.width_m if g.width_m is not None else 0.0
            ws.append(round(w, 4))
            if shift and g.holding and w > 0.02:
                mv([tx + shift * u[0], ty + shift * u[1], z], arm, gripper=CLOSE, path='line', tag='sq-shift')
            grip(arm, OPEN)
        mv([tx, ty, zt], arm, gripper=OPEN, path='line', tag='sq-up')
        say('squeezed peg %d (%d pieces) %s widths %s' % (k, n, arm, ws))
        return ws
    say('squeeze peg %d: no arm' % k)
    return None


R_OUT = {'square': 0.0407, 'rect': 0.0323, 'circle': 0.0278, 'star': 0.0309}   # outer radius of each outline


def stack_region(K, E, shape_hw, px, py, r, ztop):
    """head-image pixels of a vertical cylinder of radius r around (px, py) from the table to ztop."""
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    ring = np.stack([px + r * np.cos(a), py + r * np.sin(a)], 1)
    pts = np.concatenate([project(K, E, np.c_[ring, np.full(24, z)]) for z in (TZ, ztop)])
    m = np.zeros(shape_hw, np.uint8)
    cv2.fillConvexPoly(m, np.round(cv2.convexHull(pts.astype(np.float32))).astype(np.int32).reshape(-1, 2), 1)
    return m > 0


def configure_stack(base, layers, assignment):
    """Set the observed base, current layer counts, and caller-selected shape-to-peg mapping."""
    st0 = robo.state(0)
    G['home_tcp'] = {L: tuple(st0.left.tcp_pos), R: tuple(st0.right.tcp_pos)}
    poles = poles_from(base)
    G.update(layers=list(layers), poles=poles, base=base, fixed=dict(assignment), end=True,
             inv={v: t for t, v in assignment.items()})
    return G


