# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0; see licenses/PyRUA-Lean.LICENSE.
# Modified by ActWeave: extracted composable functions; task orchestration excluded.
# Source: PyRUA_RSI/programs/sweep_blocks.py at e754cf43c822b91f4728777a78071fa4e012c371.

import cv2


TABLE = 0.765


BUDGET = 1000


USED = [0]


class Done(Exception):
    pass


def P(*a):
    print(*a)


def fmt(v):
    return '(' + ','.join('%.3f' % float(x) for x in v) + ')'


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def ang(v):
    return math.degrees(math.atan2(v[1], v[0]))


def unit(deg):
    r = math.radians(deg)
    return np.array([math.cos(r), math.sin(r)])


def cam(c='cam_head'):
    m = robo.camera_meta(c)
    return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


def pix_ray(K, E, r, c):
    d = np.array([(c - K[0, 2]) / K[0, 0], -(r - K[1, 2]) / K[1, 1], -1.0])
    return E[:3, 3].copy(), E[:3, :3] @ d


def pix2plane(K, E, r, c, z):
    o, d = pix_ray(K, E, r, c)
    return o + d * ((z - o[2]) / d[2])


def proj(K, E, p):
    q = E[:3, :3].T @ (np.asarray(p, float) - E[:3, 3])
    return K[1, 2] - K[1, 1] * q[1] / (-q[2]), K[0, 2] + K[0, 0] * q[0] / (-q[2])


def plane_maps(K, E, z):
    cols, rows = np.meshgrid(np.arange(640), np.arange(480))
    dc = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(cols.shape)], -1)
    d = dc @ E[:3, :3].T
    t = (z - E[2, 3]) / d[..., 2]
    return E[0, 3] + t * d[..., 0], E[1, 3] + t * d[..., 1]


def rect_mask(XY, cx, cy, L, W, a_deg, m):
    X, Y = XY
    u = unit(a_deg)
    dx, dy = X - cx, Y - cy
    al = dx * u[0] + dy * u[1]
    la = -dx * u[1] + dy * u[0]
    return (np.abs(al) < L / 2 + m) & (np.abs(la) < W / 2 + m)


def mv(arm, xyz, g=0, pitch=None, yaw=None, roll=None, path='auto', tag=''):
    m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=g, pitch=pitch, yaw=yaw, roll=roll, path=path)
    USED[0] += m.steps_used
    if m.reached and not m.blocked and m.ik_error is None and m.path is not None:
        if m.truncated:
            raise Done('truncated during ' + tag)
        return m
    P('  mv %-12s %s %s r=%d d=%.3f %s blk=%d st=%d pyr=%.0f/%.0f/%.0f%s%s' % (
        tag, arm[0], fmt(xyz), m.reached, m.dist_to_target_m, m.path, m.blocked, m.steps_used, m.pitch, m.yaw,
        m.roll, (' IK:' + m.ik_error[:100]) if m.ik_error else '', (' N:' + m.note[:50]) if m.note else ''))
    if m.truncated:
        raise Done('truncated during ' + tag)
    return m


def grip(arm, cmd, opening=None, tag=''):
    g = robo.set_gripper(arm, cmd, opening=opening) if opening is not None else robo.set_gripper(arm, cmd)
    USED[0] += g.steps_used
    if g.step is not None:
        USED[0] = max(USED[0], int(g.step))
    if cmd == robo.CLOSE:
        P('  grip %-10s %s %s op=%.3f hold=%s w=%s step=%s' % (tag, arm[0], g.commanded, g.opening, g.holding,
                                                             g.width_m, g.step))
    if g.truncated:
        raise Done('truncated during ' + tag)
    return g


def bud_point(arm, s, tag):
    """v28 (random half): the white earbud is a 2.2 cm bud plus a 0.9 cm stem, and locate's centre (middle of the
    footprint rectangle) is their junction, where a pinch squeezes it out along its axis.  From the hovering wrist
    camera: the footprint's width profile along its long axis (a world grid inside locate's rectangle classified
    against the table colour just outside it); returns the middle of the widest section when one half of the
    rectangle is clearly wider than the other, else None (keep the centre)."""
    try:
        if s is None or s.center_xyz is None or not s.length_m or not s.width_m or s.long_axis_deg is None:
            return None
        L, W = float(s.length_m), float(s.width_m)
        if not (0.025 < L < 0.065) or W > 0.028 or L < 1.45 * W:
            return None
        camn = 'cam_%s_wrist' % arm
        K, E = cam(camn)
        img = robo.image(camn)
        lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
        c = np.array(s.center_xyz[:2], float)
        u = unit(float(s.long_axis_deg))
        v = np.array([-u[1], u[0]])
        zs = TABLE + min(0.012, 0.5 * float(s.height_m or 0.02))
        st = 0.002
        ts = np.arange(-L / 2 - 0.03, L / 2 + 0.03 + 1e-9, st)
        ss = np.arange(-W / 2 - 0.03, W / 2 + 0.03 + 1e-9, st)
        T, S = np.meshgrid(ts, ss, indexing='ij')
        Pw = np.stack([c[0] + T * u[0] + S * v[0], c[1] + T * u[1] + S * v[1], np.full(T.shape, zs)], -1).reshape(-1, 3)
        Q = (Pw - E[:3, 3]) @ E[:3, :3]
        dz = -Q[:, 2]
        ok = dz > 0.02
        dzs = np.maximum(dz, 1e-6)
        rr = K[1, 2] - K[1, 1] * Q[:, 1] / dzs
        cc = K[0, 2] + K[0, 0] * Q[:, 0] / dzs
        Hh, Ww = img.shape[0], img.shape[1]
        ok &= (rr >= 0) & (rr <= Hh - 1) & (cc >= 0) & (cc <= Ww - 1)
        ri = np.clip(np.round(rr), 0, Hh - 1).astype(int)
        ci = np.clip(np.round(cc), 0, Ww - 1).astype(int)
        col = lab[ri, ci]
        Tf, Sf = T.reshape(-1), S.reshape(-1)
        inbox = (np.abs(Tf) <= L / 2 + 0.003) & (np.abs(Sf) <= W / 2 + 0.003)
        ring = ok & ((np.abs(Tf) > L / 2 + 0.012) | (np.abs(Sf) > W / 2 + 0.012))
        inner = ok & inbox
        if ring.sum() < 40 or inner.sum() < 0.9 * inbox.sum():
            P('  %s profile: not in view' % tag)
            return None
        ref = np.median(col[ring], 0)
        d = col - ref
        dist = np.sqrt((0.5 * d[:, 0]) ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)
        thr = max(9.0, float(np.percentile(dist[ring], 90)) + 3.0)
        obj = (inner & (dist > thr)).reshape(len(ts), len(ss))
        width = obj.sum(1) * st
        w3 = np.convolve(width, np.ones(3) / 3.0, 'same')
        tin = np.abs(ts) <= L / 2 + 0.003
        ia = np.where((ts < -0.003) & tin)[0]
        ib = np.where((ts > 0.003) & tin)[0]
        if len(ia) < 3 or len(ib) < 3:
            return None
        wa, wb = float(w3[ia].mean()), float(w3[ib].mean())
        P('  %s profile L %.3f W %.3f halves %.3f / %.3f thr %.0f px %d' % (tag, L, W, wa, wb, thr, int(obj.sum())))
        if max(wa, wb) < 1.35 * max(min(wa, wb), 1e-4) or max(wa, wb) < 0.008:
            return None
        idx = ib if wb > wa else ia
        top = idx[w3[idx] >= 0.85 * float(w3[idx].max())]
        t = float(np.clip(float(np.mean(ts[top])), -(L / 2 - 0.008), L / 2 - 0.008))
        q = c + t * u
        P('  %s bud at %+.3f along: %s' % (tag, t, fmt(q)))
        return q
    except Exception as e:
        P('  bud_point error', repr(e)[:80])
        return None


def split_blob(sel, X, Y):
    """v27: a blob too long for one object: cut away a parked gripper's own pixels (fixed home positions), else split
    two touching objects with 2-means on the table-plane coordinates of its pixels"""
    xs, ys = X[sel], Y[sel]
    cx, cy = float(np.median(xs)), float(np.median(ys))
    for gx, gy, gr in GBLOBS:
        if math.hypot(cx - gx, cy - gy) < 0.08:
            keep = sel.copy()
            for gx2, gy2, gr2 in GBLOBS:
                keep &= ((X - gx2) ** 2 + (Y - gy2) ** 2) > (gr2 + 0.012) ** 2
            n2, lab2 = cv2.connectedComponents(keep.astype(np.uint8), 8)
            return [lab2 == j for j in range(1, n2) if int((lab2 == j).sum()) >= 40]
    pts = np.stack([xs, ys], 1).astype(np.float32)
    if len(pts) < 50:
        return [sel]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    _, lab, cen = cv2.kmeans(pts, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    if np.linalg.norm(cen[0] - cen[1]) < 0.025:
        return [sel]
    rr, cc = np.nonzero(sel)
    out = []
    for j in range(2):
        m = np.zeros(sel.shape, bool)
        m[rr[lab[:, 0] == j], cc[lab[:, 0] == j]] = True
        out.append(m)
    return out


def detect_objects(img, XY, excl, extra_mask=None, tag='', box=(-0.02, 0.44, -0.22, 0.12)):
    X, Y = XY
    roi = (X > box[0]) & (X < box[1]) & (Y > box[2]) & (Y < box[3])
    for (cx, cy, L, W, a_deg, m) in excl:
        u = unit(a_deg)
        dx, dy = X - cx, Y - cy
        al = dx * u[0] + dy * u[1]
        la = -dx * u[1] + dy * u[0]
        roi &= ~((np.abs(al) < L / 2 + m) & (np.abs(la) < W / 2 + m))
    if extra_mask is not None:
        roi &= ~extra_mask
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg = cv2.cvtColor(cv2.medianBlur(img, 45), cv2.COLOR_RGB2LAB).astype(np.float32)
    dL = (lab[..., 0] - bg[..., 0]) * 0.5
    da = lab[..., 1] - bg[..., 1]
    db = lab[..., 2] - bg[..., 2]
    diff = np.sqrt(dL * dL + da * da + db * db)
    mask = (roi & (diff > 20)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    objs = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 25:
            continue
        sel = labels == i
        xs, ys = X[sel], Y[sel]
        ext = max(float(np.percentile(xs, 95) - np.percentile(xs, 5)), float(np.percentile(ys, 95) - np.percentile(ys, 5)))
        if ext > 0.16:
            continue
        parts = [sel] if ext <= 0.08 else split_blob(sel, X, Y)
        for sp in parts:
            pa = int(sp.sum())
            if pa < 25:
                continue
            xs, ys = X[sp], Y[sp]
            ext2 = max(float(np.percentile(xs, 95) - np.percentile(xs, 5)), float(np.percentile(ys, 95) - np.percentile(ys, 5)))
            if ext2 > 0.14:
                continue
            rr_, cc_ = np.nonzero(sp)
            r, c = float(rr_.mean()), float(cc_.mean())
            p = pix2plane(KH, EH, r, c, TABLE + 0.012)
            objs.append({'xy': np.array([p[0], p[1]]), 'area': pa, 'ext': ext2, 'px': (int(r), int(c)),
                         'diff': float(np.median(diff[sp]))})
    # merge fragments closer than 2.5 cm
    merged = []
    for o in sorted(objs, key=lambda o: -o['area']):
        for m in merged:
            if np.linalg.norm(m['xy'] - o['xy']) < 0.025:
                m['area'] += o['area']
                break
        else:
            merged.append(o)
    P('  detect %s: %d objects: %s' % (tag, len(merged), ' '.join('%s/a%d/e%.2f/d%.0f' % (fmt(o['xy']), o['area'], o['ext'], o['diff']) for o in merged)))
    return merged


def detect_arrivals(before, image, brush_rect, excluded=(), tag=''):
    """Find small objects newly visible on the tabletop outside the dustpan, including the front edge."""
    def lab(image, smooth):
        filtered = cv2.GaussianBlur(image, (5, 5), 0) if smooth else cv2.medianBlur(image, 45)
        return cv2.cvtColor(filtered, cv2.COLOR_RGB2LAB).astype(np.float32)

    def distance(a, b):
        d = a - b
        return np.sqrt((0.5 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)

    first, current = lab(before, True), lab(image, True)
    change = distance(current, first)
    initial_contrast = distance(first, lab(before, False))
    current_contrast = distance(current, lab(image, False))
    X, Y = plane_maps(KH, EH, TABLE + 0.012)
    roi = (X > -0.42) & (X < 0.43) & (Y > -0.41) & (Y < 0.30)
    mask = (roi & (change > 16)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    pan_center = pan_pt(pc, alpha, 0.0, -0.053)[:2]
    brush_axis = unit(brush_rect[4])
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 20:
            continue
        sel = labels == i
        if float(np.median(current_contrast[sel])) < float(np.median(initial_contrast[sel])) + 3.0:
            continue
        xs, ys = X[sel], Y[sel]
        extent = max(float(np.percentile(xs, 95) - np.percentile(xs, 5)),
                     float(np.percentile(ys, 95) - np.percentile(ys, 5)))
        if extent > 0.085:
            continue
        c, r = cents[i]
        q = pix2plane(KH, EH, r, c, TABLE + 0.012)[:2]
        if np.linalg.norm(q - pan_center) < 0.072:
            continue
        if any(math.hypot(q[0] - gx, q[1] - gy) < 0.04 for gx, gy, _ in GBLOBS):
            continue
        if any(np.linalg.norm(q - point) < 0.02 for point in excluded):
            continue
        offset = q - np.array(brush_rect[:2])
        across = brush_axis[0] * offset[1] - brush_axis[1] * offset[0]
        if abs(np.dot(offset, brush_axis)) < 0.14 and abs(across) < 0.045:
            continue
        out.append({'xy': q, 'area': area, 'ext': extent, 'px': (int(r), int(c)),
                    'diff': float(np.median(change[sel])), 'arr': 1})
    P('  arrivals %s: %s' % (tag, ' '.join('%s/a%d/e%.2f' % (fmt(o['xy']), o['area'], o['ext']) for o in out)))
    return out


def top_grasp(arm, xy, zg, gline, tag=''):
    cands = [(90.0, wrap(gline))]
    for pitch in (78.0, 66.0, 56.0, 46.0):
        yws = sorted([wrap(gline), wrap(gline + 180.0)], key=lambda yw: -math.cos(math.radians(yw)))
        cands.append((pitch, yws[0]))
    grip(arm, robo.OPEN, tag=tag + ' open')
    for pitch, yw in cands:
        m = mvq(arm, (xy[0], xy[1], zg + 0.07), pitch=pitch, yaw=yw)
        if m.path is None:
            m = mv(arm, (xy[0], xy[1], zg + 0.035), pitch=pitch, yaw=yw, tag=tag + ' above')
        if m.path is None:
            continue
        m2 = mv(arm, (xy[0], xy[1], zg), pitch=pitch, yaw=yw, path='line', tag=tag + ' down')
        if m2.path is None or m2.dist_to_target_m > 0.015:
            mv(arm, (xy[0], xy[1], zg + 0.07), path='line', tag=tag + ' back up')
            continue
        g = grip(arm, robo.CLOSE, tag=tag + ' close')
        return g, pitch
    return None, None


PAN_HALF = [(0.085, -0.14, 0.006), (0.092, -0.10, 0.025), (0.092, -0.05, 0.037), (0.088, -0.03, 0.041),
            (0.075, -0.01, 0.044), (0.062, 0.005, 0.045), (0.05, 0.02, 0.047), (0.03, 0.03, 0.048)]


PAN_TOP = PAN_HALF + [(-x, y, z) for (x, y, z) in reversed(PAN_HALF)]


PAN_PTS = np.array(PAN_TOP + [(x, y, 0.0) for (x, y, z) in PAN_TOP], float)


HANDLE_TOP = [(0.02, 0.03, 0.048), (0.02, 0.14, 0.048), (-0.02, 0.14, 0.048), (-0.02, 0.03, 0.048)]


HANDLE_PTS = np.array(HANDLE_TOP + [(x, y, 0.036) for (x, y, z) in HANDLE_TOP], float)


def pan_axes(alpha):
    a = math.radians(alpha)
    m = np.array([math.cos(a), math.sin(a)])      # mouth direction = local -y
    ex = np.array([-math.sin(a), math.cos(a)])
    return ex, -m


def pan_pt(c, alpha, lx, ly, lz=0.0):
    ex, ey = pan_axes(alpha)
    p = np.asarray(c, float)[:2] + lx * ex + ly * ey
    return np.array([p[0], p[1], TABLE + lz])


def pan_local(c, alpha, xy):
    ex, ey = pan_axes(alpha)
    d = np.asarray(xy, float)[:2] - np.asarray(c, float)[:2]
    return float(np.dot(d, ex)), float(np.dot(d, ey))


def proj_many(Pw):
    q = (Pw - EH[:3, 3]) @ EH[:3, :3]
    rows = KH[1, 2] - KH[1, 1] * q[:, 1] / (-q[:, 2])
    cols = KH[0, 2] + KH[0, 0] * q[:, 0] / (-q[:, 2])
    return rows, cols


def model_world(pts, c, alpha):
    ex, ey = pan_axes(alpha)
    W = np.empty_like(pts)
    W[:, 0] = c[0] + pts[:, 0] * ex[0] + pts[:, 1] * ey[0]
    W[:, 1] = c[1] + pts[:, 0] * ex[1] + pts[:, 1] * ey[1]
    W[:, 2] = TABLE + pts[:, 2]
    return W


def silhouette(c, alpha, r0, c0, H, W):
    can = np.zeros((H, W), np.uint8)
    for pts in (PAN_PTS, HANDLE_PTS):
        rr, cc = proj_many(model_world(pts, c, alpha))
        hull = cv2.convexHull(np.stack([cc - c0, rr - r0], 1).astype(np.float32))
        cv2.fillConvexPoly(can, np.round(hull).astype(np.int32), 1)
    return can.astype(bool)


def yellow_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    return (hsv[..., 0] >= 18) & (hsv[..., 0] <= 40) & (hsv[..., 1] >= 35) & (hsv[..., 2] >= 120)


def colour_mask(img, ref, thr=24.0):
    """pixels whose colour is close to the reference Lab colour (lightness counted half)"""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    d = np.sqrt(((lab[..., 0] - ref[0]) * 0.5) ** 2 + (lab[..., 1] - ref[1]) ** 2 + (lab[..., 2] - ref[2]) ** 2)
    return d < thr


def fit_dustpan(img, c_guess, a_guess, ignore=None, a_span=55.0, p_span=0.04, tag='', ref=None, thr=24.0, p_step=0.01):
    """Fit the dustpan (centre, mouth direction) to its pixels in a head image (IoU of the outline)."""
    Y = yellow_mask(img) if ref is None else colour_mask(img, ref, thr)
    half = 0.20 + p_span
    cs = np.array([proj(KH, EH, (c_guess[0] + dx, c_guess[1] + dy, z))
                   for dx in (-half, half) for dy in (-half, half) for z in (TABLE, TABLE + 0.05)])
    r0, r1 = int(max(0, cs[:, 0].min())), int(min(480, cs[:, 0].max()))
    c0, c1 = int(max(0, cs[:, 1].min())), int(min(640, cs[:, 1].max()))
    H, W = r1 - r0, c1 - c0
    if H < 20 or W < 20:
        return None
    valid = np.ones((H, W), bool) if ignore is None else ~ignore[r0:r1, c0:c1]
    M = Y[r0:r1, c0:c1] & valid
    if M.sum() < 300:
        P('  fit %s: only %d yellow px' % (tag, int(M.sum())))
        return None

    def score(c, a):
        S = silhouette(c, a, r0, c0, H, W) & valid
        inter = float((S & M).sum())
        return inter / max(1.0, float((S | M).sum()))

    best = (-1.0, None, None)
    a_lo, a_hi = max(-60.0, a_guess - a_span), min(60.0, a_guess + a_span)
    for a in np.arange(a_lo, a_hi + 0.1, 5.0):
        for dx in np.arange(-p_span, p_span + 1e-6, p_step):
            for dy in np.arange(-p_span, p_span + 1e-6, p_step):
                c = (c_guess[0] + dx, c_guess[1] + dy)
                s = score(c, a)
                if s > best[0]:
                    best = (s, c, a)
    s0, c, a = best
    for step_p, step_a in ((max(0.005, p_step / 2), 2.5), (0.005, 2.0), (0.0025, 1.0)):
        improved = True
        while improved:
            improved = False
            for (dx, dy, da) in ((step_p, 0, 0), (-step_p, 0, 0), (0, step_p, 0), (0, -step_p, 0), (0, 0, step_a), (0, 0, -step_a)):
                c2 = (c[0] + dx, c[1] + dy)
                s = score(c2, a + da)
                if s > s0 + 1e-4:
                    s0, c, a = s, c2, a + da
                    improved = True
    P('  fit %s: centre %s mouth %.1f deg IoU %.3f (yellow px %d)' % (tag, fmt(c), a, s0, int(M.sum())))
    return np.array(c), float(a), s0


def mvq(arm, xyz, g=0, pitch=None, yaw=None, roll=None, path='auto'):
    m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=g, pitch=pitch, yaw=yaw, roll=roll, path=path)
    USED[0] += m.steps_used
    if m.truncated:
        raise Done('truncated')
    return m


DROP_L = (0.0, -0.03)           # drop point, dustpan local frame (support circle centre (0,-0.053), r 0.081)


RIM = 0.815                     # dustpan's highest rim / handle top (0.765 + 0.048) + 2 mm


GBLOBS = ((0.330, -0.168, 0.03), (-0.330, -0.168, 0.03), (0.318, -0.208, 0.045), (-0.318, -0.208, 0.045))


def not_gripper(objs):
    return [o for o in objs if all(np.hypot(o['xy'][0] - gx, o['xy'][1] - gy) > r for gx, gy, r in GBLOBS)]


def opening_for(w):
    return float(np.clip((w + 0.03 - 0.002) / 0.109, 0.35, 1.0))


def in_pan_fp(q, m):
    lx, ly = pan_local(pc, alpha, q)
    return (abs(lx) < 0.092 + m and -0.14 - m < ly < 0.03 + m) or (abs(lx) < 0.02 + m and 0.0 < ly < 0.14 + m)


def wrist_refine(arm, xy, prompts):
    camn = 'cam_%s_wrist' % arm
    best = None
    for p in prompts:
        try:
            s = robo.locate(p, camera=camn)
        except Exception as e:
            continue
        if not s.found or s.center_xyz is None:
            continue
        d = float(np.linalg.norm(np.array(s.center_xyz[:2]) - xy))
        if d < 0.04 and (best is None or d < best[0]):
            best = (d, s)
        if best is not None and best[0] < 0.015:
            break
    return None if best is None else best[1]


def pan_safe_yaw(q, gl, tag):
    """v29 (random half): the open fingers (inner faces 4.45 cm out, ~1 cm thick, 1.8 cm wide) must not come down on
    the dustpan (a pick at the lip pushed it away in a probe): turn the closing axis parallel to its edges if they would"""
    def hits(yw):
        u = unit(yw)
        v = np.array([-u[1], u[0]])
        for sg in (1.0, -1.0):
            for a_ in (0.046, 0.056):
                for b_ in (-0.009, 0.0, 0.009):
                    if in_pan_fp(q + sg * a_ * u + b_ * v, 0.004):
                        return True
        return False
    if not hits(gl):
        return gl
    ex, ey = pan_axes(alpha)
    cands = sorted([ang(ex), ang(ey)], key=lambda yw: abs((yw - gl + 90.0) % 180.0 - 90.0))
    for yw in cands + [gl + 45.0, gl - 45.0]:
        if not hits(yw):
            P('  %s yaw %.0f -> %.0f (fingers off the dustpan)' % (tag, gl, wrap(yw)))
            return wrap(yw)
    return gl


def pick(arm, xy, prompts, tag, open_w=None):
    """top grasp of a small object near xy; returns (gripper result, grasp z, width) or None"""
    xy = np.array(xy, float)
    h = 0.02
    gl = 0.0 if arm == 'right' else 0.0
    if open_w is not None:
        grip(arm, robo.OPEN, opening=opening_for(open_w), tag=tag + ' open')
    else:
        grip(arm, robo.OPEN, tag=tag + ' open')
    hov = None
    for (pz, pitch) in ((0.86, 90.0), (0.84, 90.0), (0.86, 70.0), (0.86, 55.0), (0.86, 45.0)):
        m = mvq(arm, (xy[0], xy[1] - (0.0 if pitch == 90 else 0.02), pz), pitch=pitch, yaw=0.0, roll=0.0)
        if m.path is not None and m.dist_to_target_m < 0.03:
            hov = pitch
            break
    if hov is None:
        P('  %s: no hover pose over %s' % (tag, fmt(xy)))
        return None
    s = wrist_refine(arm, xy, prompts)
    if s is not None:
        xy = np.array(s.center_xyz[:2])
        if s.height_m is not None and s.views >= 2:
            h = float(np.clip(s.height_m, 0.012, 0.08))
        gl = s.grasp_yaw if s.grasp_yaw is not None else 0.0
        P('  %s refined %s h %.3f gy %.0f v%d L %s W %s' % (tag, fmt(xy), h, gl, s.views, s.length_m, s.width_m))
        if RANDOM:
            bp = bud_point(arm, s, tag)            # v28: the white earbud's bud, not the bud/stem junction
            if bp is not None:
                xy = bp
    if RANDOM:
        gl = pan_safe_yaw(xy, gl, tag)
    zg = TABLE + max(0.016, min(h * 0.5, h - 0.009))
    if RANDOM and h <= 0.036:
        zg = TABLE + 0.015                         # v28: the lowest the fingertips may go (IK table check)
    for k, dxy in enumerate(((0.0, 0.0), (0.0, 0.0), (0.0, 0.01))):
        if k > 0:
            if USED[0] > BUDGET - 120:
                break
        tgt = xy + np.array(dxy)
        g, gp = top_grasp(arm, tgt, zg, gl, '%s%d' % (tag, k))
        if g is not None and g.holding and g.width_m is not None and g.width_m > 0.004:
            sa = robo.state().arm(arm)
            z0 = sa.tcp_pos[2]
            if RANDOM:                              # v28: the first 1.2 cm slowly (light, slippery objects)
                for dzl in (0.006, 0.012):
                    mvq(arm, (sa.tcp_pos[0], sa.tcp_pos[1], z0 + dzl), g=robo.CLOSE, path='line')
            m = mv(arm, (sa.tcp_pos[0], sa.tcp_pos[1], z0 + 0.06), g=robo.CLOSE, path='line', tag=tag + ' lift')
            g2 = grip(arm, robo.CLOSE, tag=tag + ' check')
            if g2.holding:
                return g2, zg, float(g.width_m)
            P('  %s: lost in the lift' % tag)
        empty = g is not None and not g.holding
        grip(arm, robo.OPEN, tag=tag + ' reopen')
        sa = robo.state().arm(arm)
        mvq(arm, (sa.tcp_pos[0], sa.tcp_pos[1], sa.tcp_pos[2] + 0.05), path='line')
        if k == 0:
            # look again from above
            s = wrist_refine(arm, xy, prompts)
            if s is not None:
                xy = np.array(s.center_xyz[:2])
                gl = s.grasp_yaw if s.grasp_yaw is not None else gl
                if RANDOM:
                    bp = bud_point(arm, s, tag + 'b')
                    if bp is not None:
                        xy = bp
            elif RANDOM and empty:
                P('  %s: closed on nothing and not seen again: given up' % tag)   # v28: no blind retries
                return None
    return None


def carry_poses(arm):
    if arm == 'right':
        return ((90.0, None), (75.0, 0.0), (60.0, 0.0), (60.0, 45.0), (45.0, 45.0), (30.0, 45.0), (30.0, 90.0), (0.0, 90.0))
    return ((90.0, None), (75.0, 0.0), (60.0, 0.0), (60.0, -45.0), (45.0, 0.0), (45.0, -45.0), (30.0, 0.0), (0.0, 0.0))


def arm_mask(arms):
    """Pixels of the head image covered by the given arms' grippers (they look like objects)."""
    m = np.zeros((480, 640), np.uint8)
    st = robo.state()
    for a in arms:
        s = st.arm(a)
        tcp, eef = np.array(s.tcp_pos), np.array(s.eef_pos)
        for f in np.linspace(-0.15, 1.3, 12):
            p = tcp + f * (eef - tcp)
            r, c = proj(KH, EH, p)
            depth = float(-(EH[:3, :3].T @ (p - EH[:3, 3]))[2])
            rad = int(0.05 * KH[0, 0] / max(depth, 0.2))
            if -100 < r < 580 and -100 < c < 740:
                cv2.circle(m, (int(c), int(r)), rad, 1, -1)
    return m.astype(bool)


def drop_into_pan(arm, zg, w, tag, try_only=False, brush_rect=None, ref=None):
    """Reobserve the dustpan before carrying and releasing. Return False if it cannot be localized or reached."""
    global pc, alpha
    def observe():
        mask = arm_mask(('left', 'right'))
        if brush_rect is not None:
            mask |= rect_mask(plane_maps(KH, EH, TABLE + 0.012), *brush_rect)
        pose = fit_dustpan(robo.image('cam_head'), pc, alpha, ignore=mask, a_span=30.0, p_span=0.10, p_step=0.02,
                           tag=tag, ref=ref, thr=20.0)
        if pose is not None and pose[2] >= (0.6 if ref is None else 0.4):
            return pose[:2]
        measured = robo.locate('yellow dustpan', camera='cam_head')
        if (not measured.found or measured.center_xyz is None or measured.long_axis_deg is None
                or not (0.22 <= (measured.length_m or 0) <= 0.34 and 0.13 <= (measured.width_m or 0) <= 0.23)
                or (measured.score or 0) < 0.65 or not -60.0 <= measured.long_axis_deg <= 60.0):
            return None
        center = np.array(measured.center_xyz[:2])
        if measured.width_m <= 0.22:
            return center, float(measured.long_axis_deg)
        if (pose is not None and pose[2] >= 0.20 and measured.views >= 2 and measured.score >= 0.85
                and np.linalg.norm(center - pose[0]) <= 0.05 and np.linalg.norm(pose[0] - pc) <= 0.04
                and abs(wrap(pose[1] - alpha)) <= 30.0):
            return pose[:2]

    dz = zg - TABLE                         # object bottom = tcp - dz
    z_carry = max(0.87, RIM + 0.01 + dz)
    pose = observe()
    if pose is None:
        sx, sy, sz = robo.state().arm(arm).tcp_pos
        side = -1 if arm == 'left' else 1
        if side * (sx - pc[0]) >= 0.16:
            return False
        x = pc[0] + side * 0.20
        y = min(sy, pc[1] - 0.18)
        m = mvq(arm, (x, y, max(sz, z_carry)), g=robo.CLOSE, path='line')
        if not m.reached or m.blocked or robo.state().arm(arm).gripper < 0.02:
            return False
        pose = observe()
        if pose is None:
            return False
    pc, alpha = pose
    D = pan_pt(pc, alpha, DROP_L[0], DROP_L[1])[:2]
    sa = robo.state().arm(arm)
    if sa.tcp_pos[2] < z_carry - 0.005:
        m = mvq(arm, (sa.tcp_pos[0], sa.tcp_pos[1], z_carry), g=robo.CLOSE, path='line')
    yaw_x = wrap(alpha + 90.0)               # fingers closing across the pan axis
    if abs(wrap(yaw_x - sa.yaw)) > 90.0:
        yaw_x = wrap(yaw_x + 180.0)
    got = None
    for (pitch, yw) in carry_poses(arm):
        yaw = yaw_x if pitch == 90.0 else yw
        for zc in (z_carry, z_carry - 0.015, z_carry + 0.02):
            m = mvq(arm, (D[0], D[1], zc), g=robo.CLOSE, pitch=pitch, yaw=yaw, roll=0.0)
            if m.path is not None and m.dist_to_target_m < 0.02:
                got = (pitch, yaw, zc)
                break
        if got:
            break
    if got is None:
        return False
    pitch = got[0]
    if pitch == 90.0:
        zr = TABLE + 0.016 + dz            # object bottom ~1.3 cm over the dustpan's floor
        m = mvq(arm, (D[0], D[1], zr), g=robo.CLOSE, path='line')
    else:
        zr = RIM + 0.008 + dz
        if got[2] > zr + 0.005:
            m = mvq(arm, (D[0], D[1], zr), g=robo.CLOSE, path='line')
    sa = robo.state().arm(arm)
    grip(arm, robo.OPEN, opening=opening_for(w), tag=tag + ' release')
    mvq(arm, (sa.tcp_pos[0], sa.tcp_pos[1], max(sa.tcp_pos[2] + 0.05, z_carry)), path='line')
    grip(arm, robo.OPEN, tag=tag + ' open')
    P('  %s dropped at %s pitch %.0f z %.3f' % (tag, fmt(D), pitch, sa.tcp_pos[2]))
    return True


KH, EH = cam('cam_head')


