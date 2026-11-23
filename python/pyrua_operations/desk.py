# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0; see licenses/PyRUA-Lean.LICENSE.
# Modified by ActWeave: extracted composable functions; task orchestration excluded.
# Source: PyRUA_RSI/programs/store_laptop_and_headphones.py at e754cf43c822b91f4728777a78071fa4e012c371.

import cv2


def r3(v):
    return None if v is None else tuple(round(float(a), 4) for a in v)


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def camK(cam):
    m = robo.camera_meta(cam)
    K = np.array(m['intrinsic_matrix'], float)
    T = np.array(m['extrinsic_matrix'], float)
    return K, T, np.linalg.inv(K)


KH, TH, KHi = camK('cam_head')


RISER_TOP = 0.8433      # top of the black laptop riser (constant: riser size is fixed)


HINGE_DY = 0.1235       # base front edge -> hinge axis, laptop frame


HINGE_DZ = 0.0037       # hinge axis above the base bottom


LID_R = 0.126           # hinge axis -> lid top edge


RACK_TOP = 0.8143       # top of the vertical rack


SLOT_BOTTOM = 0.7695    # bottom of the rack's slot


GRL = [0.075]


TABLE = 0.765


def at_z(rows, cols, z, T=TH, Ki=KHi):
    rows = np.atleast_1d(np.asarray(rows, float))
    cols = np.atleast_1d(np.asarray(cols, float))
    v = Ki @ np.vstack([cols, rows, np.ones_like(rows)])
    v = np.vstack([v[0], -v[1], -np.ones_like(rows)])
    d = T[:3, :3] @ v
    o = T[:3, 3]
    s = (z - o[2]) / d[2]
    return (o[:, None] + d * s).T


def mv(xyz, arm, g=0, pitch=None, yaw=None, roll=None, path='auto', tag=''):
    m = robo.move_to([float(xyz[0]), float(xyz[1]), float(xyz[2])], arm=arm, gripper=g,
                     pitch=pitch, yaw=yaw, roll=roll, path=path)
    if (not m.reached) or m.ik_error or m.blocked:
        print('  mv', tag, arm[0], 'R' if m.reached else 'r', 'B' if m.blocked else '', r3(m.final_xyz),
              'd%.3f' % m.dist_to_target_m, 'p%.0f y%.0f r%.0f' % (m.pitch, m.yaw, m.roll), m.steps_used,
              (m.ik_error or '')[:60])
    return m


def steps():
    try:
        return robo.state().step
    except Exception:
        return -1


def seg_first(prompts, cam='cam_head', min_score=0.3):
    for p in prompts:
        try:
            s = robo.segment(p, camera=cam)
        except Exception as e:
            print('seg err', p, e)
            continue
        if s.found and s.score is not None and s.score >= min_score:
            return p, s
    return None, None


def show_laptop(tag):
    try:
        s = robo.locate('laptop')
        sg = robo.segment('laptop')
        print('LP', tag, r3(s.center_xyz), s.top_z, s.height_m, s.long_axis_deg, s.views,
              'box', None if sg.box is None else [int(v) for v in sg.box],
              'gL %.3f' % robo.state().left.gripper)
    except Exception as e:
        print('locate err', e)


def rack_head(zp=0.79):
    """Coarse rack pose from the head image: grey pixels in the rack's region, back-projected to z 0.79."""
    img = robo.image('cam_head', step=0).astype(int)
    rr, cc = np.mgrid[0:480, 0:640]
    rr = rr.ravel(); cc = cc.ravel()
    W = at_z(rr, cc, zp)
    sel = (W[:, 0] > 0.24) & (W[:, 0] < 0.42) & (W[:, 1] > -0.22) & (W[:, 1] < 0.02)
    px = img[rr[sel], cc[sel]]
    mx = px.max(axis=1); mn = px.min(axis=1)
    grey = (mx - mn < 28) & (mn > 85) & (mx < 235)
    P = W[sel][grey][:, :2]
    if len(P) < 30:
        print('rack head: few pixels', len(P))
        return None
    c = np.median(P, axis=0)
    for _ in range(3):
        d = np.linalg.norm(P - c, axis=1)
        Q = P[d < 0.085]
        c = Q.mean(axis=0)
    C = np.cov((Q - c).T)
    ev, evec = np.linalg.eigh(C)
    ax = evec[:, 1]
    th = math.degrees(math.atan2(ax[1], ax[0])) % 180.0
    print('RH z%.3f n %d c %s th %.1f sd %.4f/%.4f' % (zp, len(Q), r3(c), th, math.sqrt(ev[1]), math.sqrt(ev[0])))
    return c, th


_S = []


BASE_EDGE = np.array(_S)


def stand_fit():
    img = robo.image('cam_head', step=0)
    p, s = seg_first(['curved wooden top of the headphone stand', 'wooden headphone holder top',
                      'curved wooden board'], min_score=0.25)
    x0, y0, rng = -0.30, 0.015, 0.064
    if s is not None:
        q = at_z([s.centroid[0]], [s.centroid[1]], 1.025)[0]
        if -0.42 < q[0] < -0.18 and -0.06 < q[1] < 0.12:
            x0, y0, rng = q[0], q[1] - 0.013, 0.02
        print('saddle seg', p[:12], s.centroid, 'score %.2f' % s.score, 'xy', r3(q[:2]))
    g = cv2.GaussianBlur(img.astype(np.float32).mean(axis=2), (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    G = np.sqrt(gx * gx + gy * gy)
    Ti = np.linalg.inv(TH)

    def score(x, y, th):
        t = math.radians(th); ca, sa = math.cos(t), math.sin(t)
        P = np.c_[x + BASE_EDGE[:, 0] * ca - BASE_EDGE[:, 1] * sa, y + BASE_EDGE[:, 0] * sa + BASE_EDGE[:, 1] * ca,
                  BASE_EDGE[:, 2]]
        Pc = (Ti[:3, :3] @ P.T).T + Ti[:3, 3]
        cc = KH[0, 0] * Pc[:, 0] / (-Pc[:, 2]) + KH[0, 2]
        rr = -KH[1, 1] * Pc[:, 1] / (-Pc[:, 2]) + KH[1, 2]
        cc = np.clip(np.round(cc).astype(int), 0, 639); rr = np.clip(np.round(rr).astype(int), 0, 479)
        return float(G[rr, cc].mean())

    best = None
    for stp, r_, ts, tr in ((0.004, rng, 2.0, None), (0.0015, 0.006, 0.5, 2.0)):
        if best is None:
            xs = np.arange(x0 - r_, x0 + r_ + 1e-9, stp); ys = np.arange(y0 - r_, y0 + r_ + 1e-9, stp)
            ths = np.arange(-2.0, 32.01, ts)
        else:
            xs = np.arange(best[1] - r_, best[1] + r_ + 1e-9, stp); ys = np.arange(best[2] - r_, best[2] + r_ + 1e-9, stp)
            ths = np.arange(best[3] - tr, best[3] + tr + 1e-9, ts)
        for th in ths:
            for x in xs:
                for y in ys:
                    sc = score(x, y, th)
                    if best is None or sc > best[0]:
                        best = (sc, x, y, th)
    sc, x, y, th = best
    print('STAND fit (%.4f, %.4f) yaw %.1f score %.1f init (%.3f, %.3f)' % (x, y, th, sc, x0, y0))
    return np.array([x, y]), th


def headset_info():
    loc = robo.locate('headphones')
    p, seg = seg_first(['headphones', 'black headphones'])
    if not loc.found or loc.center_xyz is None:
        print('headset not located', loc.note)
        return None
    c = np.array(loc.center_xyz[:2], float)
    psis = []
    pl, sl = seg_first(['left ear cup of the headphones'], min_score=0.3)
    pr, sr = seg_first(['right ear cup of the headphones'], min_score=0.3)
    if sl is not None and sr is not None:
        a = at_z([sl.centroid[0]], [sl.centroid[1]], 0.805)[0][:2]
        b = at_z([sr.centroid[0]], [sr.centroid[1]], 0.805)[0][:2]
        dd = b - a
        if dd[0] < 0:
            dd = -dd
        if 0.05 < np.linalg.norm(dd) < 0.14:
            pc = math.degrees(math.atan2(dd[1], dd[0]))
            if abs(pc) < 38:
                psis.append(pc)
    pb, band = seg_first(['headband of the headphones', 'headband'], min_score=0.25)
    if band is not None and seg is not None:
        b = at_z([band.centroid[0]], [band.centroid[1]], 0.80)[0][:2]
        h = at_z([seg.centroid[0]], [seg.centroid[1]], 0.80)[0][:2]
        d = b - h
        if 0.015 < np.linalg.norm(d) < 0.12 and d[1] > 0:
            psis.append(max(-35.0, min(35.0, math.degrees(math.atan2(-d[0], d[1])))))
    psi = float(np.mean(psis)) if psis else 0.0
    print('HS c', r3(c), 'psi %.1f from %s' % (psi, [round(v, 1) for v in psis]))
    return c, psi


BAND_C = 0.087      # band apex centre from the headset origin along its band axis (asset meshes: 0.083-0.091)


PIVOT_D = 0.095     # ear-cup bottom edge from the origin (0.091-0.099)


Z_PINCH = 0.782     # apex band lies 0-2.9 cm above the table: pads centred ~1.4 cm up


TCP_THREAD = 1.069  # headset origin ~0.98: saddle (1.010-1.040) inside the loop window of every model


TCP_LOWER = 1.045   # band sides come to rest on the saddle's lower corners at origin ~0.95-0.96


HS = {}


def pivot_hang(c, psi, sxy, sth):
    arm = 'left'
    d = np.array([-math.sin(math.radians(psi)), math.cos(math.radians(psi))])
    g = c + BAND_C * d
    yaw_g = wrap(psi - 90.0)
    robo.set_gripper(arm, robo.OPEN, opening=0.55)
    m = mv([g[0], g[1], 0.86], arm, robo.KEEP, pitch=90, yaw=yaw_g, tag='ap-above')
    if m.ik_error or m.dist_to_target_m > 0.02:
        print('apex out of reach')
        return 'reach'
    m = mv([g[0], g[1], Z_PINCH], arm, robo.KEEP, pitch=90, yaw=yaw_g, path='line', tag='ap-down')
    a = m.yaw
    gr = robo.set_gripper(arm, robo.CLOSE)
    print('apex grasp at %s yaw %.1f opening %.3f width %s' % (r3(m.final_xyz), a, gr.opening, gr.width_m))
    if gr.opening < 0.03:
        robo.set_gripper(arm, robo.OPEN, opening=0.55)
        mv([g[0], g[1], 0.86], arm, robo.KEEP, path='line', tag='ap-up')
        return 'miss'
    st = robo.state().left
    G0 = np.array(st.tcp_pos, float)
    jaw = np.array([-math.cos(math.radians(a)), -math.sin(math.radians(a))])
    roll = 90.0 if float(jaw @ d) > 0 else -90.0
    P = c - PIVOT_D * d
    h0 = float((G0[:2] - P) @ d)
    v0 = G0[2] - TABLE
    ops = []
    m = None
    for phi in (10, 20, 30, 40, 50, 60, 70, 78, 85):
        f = math.radians(phi)
        h = h0 * math.cos(f) - v0 * math.sin(f)
        v = h0 * math.sin(f) + v0 * math.cos(f)
        q = P + h * d
        m = mv([q[0], q[1], TABLE + v], arm, robo.CLOSE, pitch=90 - phi, yaw=psi, roll=roll,
               path='line' if phi < 85 else 'auto', tag='pv%d' % phi)
        if m.steps_used == 0 and phi < 85:
            m = mv([q[0], q[1], TABLE + v], arm, robo.CLOSE, pitch=90 - phi, yaw=psi, roll=roll, tag='pv%da' % phi)
        ops.append(round(robo.state().left.gripper, 3))
    print('pivot openings', ops, 'tcp', r3(robo.state().left.tcp_pos), 'p%.0f y%.0f r%.0f' % (m.pitch, m.yaw, m.roll),
          'step', steps())
    HS['pivot_ops'] = ops
    if ops[-1] < 0.03:
        return 'slip-pivot'
    p1 = np.array(robo.state().left.tcp_pos, float)
    m = mv([p1[0], p1[1], p1[2] + 0.05], arm, robo.CLOSE, path='line', tag='lift')
    if m.steps_used == 0:
        m = mv([p1[0], p1[1], p1[2] + 0.05], arm, robo.CLOSE, tag='lift-a')
    op = robo.state().left.gripper
    print('lifted opening %.3f tcp %s' % (op, r3(robo.state().left.tcp_pos)))
    if op < 0.03:
        return 'slip-lift'
    t = math.radians(sth)
    ys = np.array([-math.sin(t), math.cos(t)])
    cr = sxy + 0.013 * ys
    pre = cr - 0.10 * ys
    p1 = np.array(robo.state().left.tcp_pos, float)
    m = mv([p1[0], p1[1], TCP_THREAD], arm, robo.CLOSE, pitch=3, yaw=sth, roll=roll, tag='turn')
    m = mv([pre[0], pre[1], TCP_THREAD], arm, robo.CLOSE, pitch=3, yaw=sth, roll=roll, tag='carry')
    op = robo.state().left.gripper
    print('carried opening %.3f to %s p%.0f y%.1f r%.0f' % (op, r3(m.final_xyz), m.pitch, m.yaw, m.roll))
    if op < 0.03:
        return 'slip-carry'
    m = mv([cr[0], cr[1], TCP_THREAD], arm, robo.CLOSE, path='line', tag='thread')
    print('thread end', r3(m.final_xyz), 'blocked', m.blocked, 'op %.3f' % robo.state().left.gripper)
    m = mv([cr[0], cr[1], TCP_LOWER], arm, robo.CLOSE, path='line', tag='lower')
    print('lowered to', r3(m.final_xyz), 'blocked', m.blocked, 'op %.3f' % robo.state().left.gripper)
    robo.set_gripper(arm, robo.OPEN, opening=0.45)
    z = robo.state().left.tcp_pos[2]
    b = cr - 0.10 * ys
    mv([b[0], b[1], z], arm, robo.KEEP, path='line', tag='back')
    mv([b[0], b[1], z + 0.04], arm, robo.KEEP, path='line', tag='back-up')
    robo.set_gripper(arm, robo.OPEN)
    robo.home(arm)
    return 'hung'


def headset_check():
    try:
        p, s = seg_first(['headphones', 'black headphones'])
        loc = robo.locate('headphones')
        print('HS end: locate', r3(loc.center_xyz), 'top', loc.top_z, 'views', loc.views,
              'seg', None if s is None else (s.centroid, round(s.score, 2)))
        if s is not None:
            sxy, sth = HS.get('stand', (None, None))
            r, cc = s.centroid
            q = at_z([r], [cc], 1.0)[0]
            print('HS end mask centroid @z1.0', r3(q), 'stand', r3(sxy))
    except Exception as e:
        print('hs check err', repr(e)[:100])


def laptop_frame():
    p, s = seg_first(['laptop', 'open laptop', 'silver laptop'])
    if s is None or s.box is None:
        print('laptop not found')
        return None
    c0, r0, c1, r1 = [int(round(float(v))) for v in s.box]
    gray = robo.image('cam_head').mean(axis=2)
    scan = np.arange(max(3, r0 + 4, r1 - 30), min(gray.shape[0] - 3, r1 + 5))
    rows, cols = [], []
    for c in range(max(0, c0 + 4), min(gray.shape[1], c1 - 3)):
        line = gray[:, c]
        contrast = (line[scan - 3] + line[scan - 2] + line[scan - 1] -
                    line[scan] - line[scan + 1] - line[scan + 2]) / 3
        edges = np.flatnonzero(contrast > 18)
        if not len(edges):
            continue
        last = int(edges[-1])
        start = last
        while start > 0 and contrast[start - 1] > 18:
            start -= 1
        rows.append(scan[start + int(np.argmax(contrast[start:last + 1]))])
        cols.append(c)
    if len(rows) < 20:
        print('laptop edge: too few points', len(rows))
        return None
    W = at_z(rows, cols, RISER_TOP + 0.002)
    x, y = W[:, 0], W[:, 1]
    keep = np.ones(len(x), bool)
    for _ in range(4):
        if keep.sum() < 5:
            return None
        A = np.vstack([np.ones(keep.sum()), x[keep]]).T
        a, b = np.linalg.lstsq(A, y[keep], rcond=None)[0]
        res = np.abs(y - (a + b * x))
        keep = res < max(0.002, 2.5 * np.median(res[keep]))
    xs = np.sort(x[keep])
    if len(xs) < 5:
        return None
    xl, xr = xs[2], xs[-3]
    yaw = math.degrees(math.atan(b))
    width = (xr - xl) / math.cos(math.radians(yaw))
    if abs(width - 2 * HALF_W) > 0.025:
        return None
    xc = 0.5 * (xl + xr)
    front = np.array([xc, a + b * xc])
    print('laptop box', [c0, r0, c1, r1], 'edge pts', int(keep.sum()), '/', len(x), 'yaw %.1f' % yaw,
          'front %s width %.3f' % (r3(front), width))
    return front, yaw


def lid_point(front, yaw, th, r, o, z0=None):
    """Point at radius r along the lid at angle th (deg from the laptop's +y towards up; 70 open,
    90 upright, 180 closed), offset o along
    the lid's outer normal; laptop frame from the front-edge middle and yaw."""
    t = math.radians(yaw)
    ey = np.array([-math.sin(t), math.cos(t)])
    zh = (RISER_TOP + HINGE_DZ) if z0 is None else z0
    hinge = front + HINGE_DY * ey
    a = math.radians(th)  # lid direction angle from +ey: 70 as found (open), 180 closed
    # lid direction from the hinge: (cos a) ey + (sin a) z ; outer normal (sin a) ey - (cos a) z
    u_e, u_z = math.cos(a), math.sin(a)
    n_e, n_z = math.sin(a), -math.cos(a)
    xy = hinge + (r * u_e + o * n_e) * ey
    return np.array([xy[0], xy[1], zh + r * u_z + o * n_z])


RACK_L, RACK_WB, RACK_WT = 0.137, 0.053, 0.0234   # rack length, bottom and top widths


RACK_ZB = 0.765


def project(P, K=KH, T=TH):
    Ti = np.linalg.inv(T)
    Pc = (Ti[:3, :3] @ P.T).T + Ti[:3, 3]
    v0 = Pc[:, 0] / (-Pc[:, 2]); v1 = -Pc[:, 1] / (-Pc[:, 2])
    uv = (K @ np.vstack([v0, v1, np.ones_like(v0)])).T
    return uv[:, :2]  # (col, row)


def rack_poly(x, y, th):
    t = math.radians(th)
    a = np.array([math.cos(t), math.sin(t), 0.0]); n = np.array([-math.sin(t), math.cos(t), 0.0])
    c = np.array([x, y, 0.0])
    P = []
    for su in (-1, 1):
        for sv in (-1, 1):
            P.append(c + su * RACK_L / 2 * a + sv * RACK_WB / 2 * n + [0, 0, RACK_ZB])
            P.append(c + su * RACK_L / 2 * a + sv * RACK_WT / 2 * n + [0, 0, RACK_TOP])
    uv = project(np.array(P))
    return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)


def rack_fit(gray):
    # crop around the rack's region
    corners = np.array([[x, y, 0.79] for x in (0.20, 0.45) for y in (-0.26, 0.04)])
    uv = project(corners)
    c0, r0 = np.floor(uv.min(axis=0)).astype(int) - 5
    c1, r1 = np.ceil(uv.max(axis=0)).astype(int) + 5
    c0, r0 = max(c0, 0), max(r0, 0); c1, r1 = min(c1, 640), min(r1, 480)
    G = gray[r0:r1, c0:c1].astype(np.float32)
    ker = np.ones((7, 7), np.uint8)

    def score(x, y, th):
        poly = rack_poly(x, y, th) - [c0, r0]
        m = np.zeros(G.shape, np.uint8)
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
        if m.sum() < 30:
            return -1e9
        d = cv2.dilate(m, ker)
        ring = (d > 0) & (m == 0)
        return float(G[m > 0].mean() - G[ring].mean())

    best = (-1e9, None)
    for th in np.arange(70.0, 110.1, 4.0):
        for x in np.arange(0.29, 0.371, 0.006):
            for y in np.arange(-0.17, -0.029, 0.006):
                sc = score(x, y, th)
                if sc > best[0]:
                    best = (sc, (x, y, th))
    for stp in ((0.002, 1.0), (0.001, 0.5)):
        x0, y0, t0 = best[1]
        for th in np.arange(t0 - 3 * stp[1], t0 + 3.01 * stp[1], stp[1]):
            for x in np.arange(x0 - 3 * stp[0], x0 + 3.01 * stp[0], stp[0]):
                for y in np.arange(y0 - 3 * stp[0], y0 + 3.01 * stp[0], stp[0]):
                    sc = score(x, y, th)
                    if sc > best[0]:
                        best = (sc, (x, y, th))
    x, y, th = best[1]
    print('RF c (%.4f, %.4f) th %.1f score %.1f' % (x, y, th, best[0]))
    # the fit reads the rack 2.2 mm too far and 1 deg too low on probe layouts (camera-geometry bias)
    return np.array([x, y - 0.0022]), th + 1.0


HALF_W = 0.0797     # laptop half width (front edge 0.159-0.161 measured)


def twist_lid(front, yaw, th_end=140.0):
    """Pinch the lid's left corner at the open stop (70 deg) pointing +x along the hinge, roll = th - 90 keeps the
    finger line on the lid normal; move along the hinge arc to th_end, let go, slide out."""
    arm = 'left'
    t = math.radians(yaw)
    ex = np.array([math.cos(t), math.sin(t)])
    ey = np.array([-math.sin(t), math.cos(t)])
    hinge = front + HINGE_DY * ey
    zh = RISER_TOP + HINGE_DZ

    def P(th, r=0.10, dx=0.017):
        a = math.radians(th)
        xy = hinge + r * math.cos(a) * ey - (HALF_W - dx) * ex
        return np.array([xy[0], xy[1], zh + r * math.sin(a)])

    yw = wrap(yaw - 90.0)
    robo.set_gripper(arm, robo.CLOSE)
    robo.set_gripper(arm, robo.OPEN, opening=0.35)
    p = P(70.0)
    pre = p.copy(); pre[:2] -= 0.07 * ex
    m = mv(pre + np.array([0, 0, 0.03]), arm, robo.KEEP, pitch=0, yaw=yw, roll=-20, tag='tw-pre-hi')
    if m.ik_error and m.steps_used == 0:
        print('twist: pre out of reach')
        return False
    m = mv(pre, arm, robo.KEEP, pitch=0, yaw=yw, roll=-20, path='line', tag='tw-pre')
    m = mv(p, arm, robo.KEEP, pitch=0, yaw=yw, roll=-20, path='line', tag='tw-in')
    if m.blocked or m.dist_to_target_m > 0.015:
        print('twist: approach blocked at', r3(m.final_xyz), 'd %.3f' % m.dist_to_target_m)
        return False
    gr = robo.set_gripper(arm, robo.CLOSE)
    print('twist pinch at %s want %s opening %.3f width %s' % (r3(m.final_xyz), r3(p), gr.opening, gr.width_m))
    if gr.opening < 0.012:
        robo.set_gripper(arm, robo.OPEN, opening=0.35)
        mv(pre, arm, robo.KEEP, path='line', tag='tw-out0')
        return False
    ops = []
    for th in (82, 94, 106, 118, 130, th_end):
        m = mv(P(th), arm, robo.CLOSE, pitch=0, yaw=yw, roll=th - 90.0, path='line', tag='tw%d' % th)
        if m.steps_used == 0:
            m = mv(P(th), arm, robo.CLOSE, pitch=0, yaw=yw, roll=th - 90.0, tag='tw%da' % th)
        ops.append(round(robo.state().left.gripper, 3))
    print('twist openings', ops, 'end', r3(m.final_xyz), 'want', r3(P(th_end)), 'step', steps())
    robo.set_gripper(arm, robo.OPEN, opening=0.5)
    q = np.array(robo.state().left.tcp_pos, float)
    a = math.radians(th_end)
    u = np.array([math.cos(a) * ey[0], math.cos(a) * ey[1], math.sin(a)])
    q2 = q + 0.06 * u
    m = mv(q2, arm, robo.KEEP, path='line', tag='tw-out-u')
    if m.steps_used == 0:
        q2 = q.copy(); q2[:2] -= 0.07 * ex
        m = mv(q2, arm, robo.KEEP, path='line', tag='tw-out-x')
    q2 = np.array(robo.state().left.tcp_pos, float)
    mv([q2[0] - 0.05 * ex[0], q2[1] - 0.05 * ex[1], q2[2] + 0.05], arm, robo.KEEP, tag='tw-up')
    robo.set_gripper(arm, robo.OPEN)
    robo.home(arm)
    return ops[-1] > 0.012


RACK_IMG = []


PUSH = [(80, 30), (95, 35), (110, 42), (125, 47), (140, 52)]


def push_lid(front, yaw, xoff=0.03):
    arm = 'right'
    t = math.radians(yaw)
    ex = np.array([math.cos(t), math.sin(t)])
    f2 = front + xoff * ex
    robo.set_gripper(arm, robo.CLOSE)
    p = lid_point(f2, yaw, 70, LID_R - 0.001, 0.035)
    m = mv([p[0], p[1], p[2] + 0.04], arm, robo.CLOSE, pitch=30, yaw=yaw, roll=0, tag='push-above')
    if m.ik_error:
        return False
    p = lid_point(f2, yaw, 70, LID_R - 0.001, 0.018)
    m = mv(p, arm, robo.CLOSE, pitch=30, yaw=yaw, roll=0, path='line', tag='push-behind')
    print('behind lid at', r3(m.final_xyz), 'want', r3(p))
    for th, pit in PUSH:
        p = lid_point(f2, yaw, th, LID_R - 0.001, 0.015)
        m = mv(p, arm, robo.CLOSE, pitch=pit, yaw=yaw, roll=0, path='line', tag='push%d' % th)
        if th == 95:
            RACK_IMG.append(robo.image('cam_head').mean(axis=2))
    print('push end', r3(m.final_xyz), 'step', steps())
    # back off along the outer normal, then up
    p = lid_point(f2, yaw, 140, LID_R, 0.05)
    mv(p, arm, robo.CLOSE, path='line', tag='push-off')
    mv([p[0], p[1], 1.0], arm, robo.CLOSE, path='line', tag='push-up')
    return True


def held_laptop_edge(slot_c, slot_th, height):
    t = math.radians(slot_th)
    along = np.array([math.cos(t), math.sin(t), 0.0])
    across = np.array([along[1], -along[0], 0.0])
    z0 = max(RACK_TOP + 0.008, height - 0.022)
    a, b, z, yaw, tilt = [v.ravel() for v in np.meshgrid(
        np.arange(-0.044, 0.045, 0.004), (-0.02, 0.0, 0.02), np.arange(z0, height + 0.026, 0.004),
        np.arange(slot_th - 24.0, slot_th + 24.1, 4.0), np.arange(-24.0, 24.1, 6.0), indexing='ij')]
    if not len(z):
        return None
    centers = np.array([*slot_c, 0.0]) + a[:, None] * across + b[:, None] * along
    centers[:, 2] = z
    y, p = np.deg2rad(yaw), np.deg2rad(tilt)
    axes = np.column_stack((np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)))
    points = centers[:, None, :] + np.linspace(-0.075, 0.075, 15)[None, :, None] * axes[:, None, :]
    samples = points[..., None, :] + np.array([[0.0, 0.0, 0.005], [0.0, 0.0, -0.005]])
    visible = points[..., 2] > RACK_TOP + 0.006

    def contrast(camera):
        image = robo.image(camera).astype(np.float32)
        hi, lo = image.max(axis=2), image.min(axis=2)
        white = hi / 255.0 * np.clip(1.0 - (hi - lo) / np.maximum(hi, 1.0) / 0.35, 0.0, 1.0)
        K, T, _ = camK(camera)
        q = (samples - T[:3, 3]) @ T[:3, :3]
        depth = np.maximum(-q[..., 2], 0.02)
        rows, cols = K[1, 2] - K[1, 1] * q[..., 1] / depth, K[0, 2] + K[0, 0] * q[..., 0] / depth
        inside = (rows >= 1) & (rows < image.shape[0] - 1) & (cols >= 1) & (cols < image.shape[1] - 1)
        valid = visible & (inside & (-q[..., 2] > 0.02)).all(axis=-1)
        values = np.zeros(rows.shape)
        values[valid] = white[rows[valid].astype(int), cols[valid].astype(int)]
        count = valid.sum(axis=1)
        return np.divide((values[..., 0] - values[..., 1]).sum(axis=1), count,
                         out=np.zeros(len(centers)), where=count >= 5)

    score = np.minimum(contrast('cam_left_wrist'), contrast('cam_right_wrist'))
    best = int(np.argmax(score))
    if score[best] < 0.18:
        return None
    axis, center = axes[best], centers[best]
    center = center - b[best] * axis / (axis @ along)
    return center, axis


def carry_laptop(front, yaw, slot_c, slot_th):
    """Align the held base to the rack. Return hinge geometry, False, or 'insertion-held'."""
    from pyrualean.hosts.robodojo_kinematics import angles, orientation

    arm = 'left'
    th_g = 140.0
    GRL[0] = 0.075
    g = lid_point(front, yaw, th_g, GRL[0], 0.0)
    pre = lid_point(front, yaw, th_g, 0.16, 0.0)
    robo.set_gripper(arm, robo.CLOSE)
    robo.set_gripper(arm, robo.OPEN, opening=0.4)
    pit = 180.0 - th_g
    m = mv([pre[0], pre[1], pre[2] + 0.02], arm, robo.KEEP, pitch=pit, yaw=yaw, roll=90, tag='lid-pre')
    if m.ik_error:
        m = mv([pre[0], pre[1], pre[2] + 0.02], arm, robo.KEEP, pitch=pit, yaw=yaw, roll=-90, tag='lid-pre2')
        if m.ik_error:
            return False
    roll = m.roll
    mv(pre, arm, robo.KEEP, path='line', tag='lid-pre-low')
    m = mv(g, arm, robo.KEEP, path='line', tag='lid-in')
    gr = robo.set_gripper(arm, robo.CLOSE)
    print('lid grasp at', r3(m.final_xyz), 'want', r3(g), 'roll %.0f' % roll, 'opening %.3f width %s hold %s'
          % (gr.opening, gr.width_m, gr.holding))
    if not gr.holding:
        robo.set_gripper(arm, robo.OPEN, opening=0.35)
        mv(pre, arm, robo.KEEP, path='line', tag='lid-out1')
        g = lid_point(front, yaw, th_g, 0.112, 0.0)
        m = mv(g, arm, robo.KEEP, path='line', tag='lid-in2')
        gr = robo.set_gripper(arm, robo.CLOSE)
        print('lid grasp 2 at', r3(m.final_xyz), 'opening %.3f hold %s' % (gr.opening, gr.holding))
        GRL[0] = 0.112
    if not gr.holding:
        robo.set_gripper(arm, robo.OPEN, opening=0.25)
        mv(pre, arm, robo.KEEP, path='line', tag='lid-out')
        return False
    t = math.radians(yaw)
    ey = np.array([-math.sin(t), math.cos(t)])
    p = np.array(m.final_xyz, float)
    # round 7: the hinge-to-pinch distance from the measured hinge and the reached grasp point (not the plan)
    hg = front + HINGE_DY * ey
    de = float(np.dot(p[:2] - hg, ey)); dzz = float(p[2] - (RISER_TOP + HINGE_DZ))
    r_true = math.hypot(de, dzz)
    print('pinch radius %.4f (plan %.3f) lid angle %.1f' % (r_true, GRL[0], math.degrees(math.atan2(dzz, de))))
    if 0.05 < r_true < 0.125:
        GRL[0] = r_true
    mv([p[0], p[1], p[2] + 0.02], arm, robo.CLOSE, path='line', tag='lift1')
    mv([p[0], p[1], p[2] + 0.04], arm, robo.CLOSE, pitch=30, yaw=yaw, roll=roll, path='line', tag='lift1b')
    q = p[:2] - 0.05 * ey
    mv([q[0], q[1], 0.98], arm, robo.CLOSE, pitch=18, yaw=yaw, roll=roll, path='line', tag='lift2')
    q = p[:2] - 0.10 * ey
    m = mv([q[0], q[1], 1.05], arm, robo.CLOSE, pitch=10, yaw=yaw, roll=roll, path='line', tag='lift3')
    robo.set_gripper(arm, robo.CLOSE)
    st = robo.state().left
    print('lifted', r3(st.tcp_pos), 'g %.3f' % st.gripper, 'step', steps())
    show_laptop('lifted')
    # carry: pointing perpendicular to the slot (towards +x), hinge over the slot line
    hd = wrap(slot_th - 90.0)
    if abs(hd) > 90:
        hd = wrap(hd + 180.0)
    h = np.array([math.cos(math.radians(hd)), math.sin(math.radians(hd))])
    yaw_c = wrap(hd - 90.0)
    GR = GRL[0]
    reach_h = GR * math.cos(math.radians(10))
    tcp_xy = np.array(slot_c, float) - reach_h * h
    z_ins = SLOT_BOTTOM + 0.003 + HINGE_DY + GR * math.sin(math.radians(10))
    # round 10: turn slowly in place, then translate along h in short lines.  v16's carry turned the yaw 90 deg in
    # one 15-action line (8 deg per action); the lid then turned in the pinch about its normal (opening 0.02 -> 0.007
    # during the settle, kept probe p28 l13) and the hanging base reached the rack 10-15 deg off the slot.
    cur = np.array(robo.state().left.tcp_pos, float)
    y0 = float(m.yaw)
    dyaw = wrap(yaw_c - y0)
    nturn = max(1, int(math.ceil(abs(dyaw) / 5.0)))
    for k in range(1, nturn + 1):
        mt = mv(cur, arm, robo.CLOSE, pitch=10, yaw=wrap(y0 + dyaw * k / nturn), roll=roll, path='line', tag='turn%d' % k)
        if k % 2 == 0 or k == nturn:
            robo.set_gripper(arm, robo.CLOSE)
    for _ in range(3):
        robo.set_gripper(arm, robo.CLOSE)
    tgt = np.array([tcp_xy[0], tcp_xy[1], z_ins + 0.09])
    cur = np.array(robo.state().left.tcp_pos, float)
    d = float(np.linalg.norm(tgt - cur))
    nseg = max(1, int(math.ceil(d / 0.04)))
    for k in range(1, nseg + 1):
        m = mv(cur + (tgt - cur) * k / nseg, arm, robo.CLOSE, pitch=10, yaw=yaw_c, roll=roll, path='line', tag='cl%d' % k)
        if m.steps_used == 0:
            # round 10 (p29 l0): a 4 cm line piece can leave the reach at the carry orientation; auto follows the
            # line where it can and swings only the short rest (v16 carried with auto all the way)
            m = mv(cur + (tgt - cur) * k / nseg, arm, robo.CLOSE, pitch=10, yaw=yaw_c, roll=roll, tag='cl%da' % k)
    if not m.reached:
        m = mv(tgt, arm, robo.CLOSE, pitch=10, yaw=yaw_c, roll=roll, tag='carry')
    print('slow carry: turn %.0f in %d, %d segs, reached %s g %.3f step %d' % (dyaw, nturn, nseg, m.reached,
          robo.state().left.gripper, steps()))
    m = mv([tcp_xy[0], tcp_xy[1], z_ins + 0.06], arm, robo.CLOSE, path='line', tag='over-slot')
    robo.set_gripper(arm, robo.CLOSE)
    show_laptop('over slot')
    hover = z_ins + 0.075
    m = mv([*tcp_xy, hover], arm, robo.CLOSE, path='line', tag='hover')
    if not m.reached or m.blocked:
        return 'insertion-held'
    s0 = steps()
    for _ in range(10):
        robo.set_gripper(arm, robo.CLOSE)
    print('settle wait', steps() - s0, 'calls, gL %.3f' % robo.state().left.gripper)
    t = math.radians(slot_th)
    along = np.array([math.cos(t), math.sin(t), 0.0])
    across = np.array([along[1], -along[0], 0.0])
    height = hover - HINGE_DY - GR * math.sin(math.radians(10))
    clearance = (0.0144 - 0.0053) / 2
    for attempt in range(3):
        edge = held_laptop_edge(slot_c, slot_th, height)
        if edge is None:
            return 'insertion-held'
        base, direction = edge
        st = robo.state().left
        tcp = np.array(st.tcp_pos)
        width_error = abs((base - [*slot_c, 0.0]) @ across) + HALF_W * abs(direction @ across)
        if width_error <= clearance and abs(direction[2]) <= math.sin(math.radians(5.0)):
            break
        if attempt == 2:
            return 'insertion-held'
        x, y, z = np.cross(direction, along)
        K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        rotate = np.eye(3) + K + K @ K / (1.0 + direction @ along)
        pitch, yaw, roll = angles(rotate @ orientation(st.pitch, st.yaw, st.roll))
        height = max(base[2], RACK_TOP + 0.008 + HALF_W * abs(direction[2]))
        target = np.array([*slot_c, height]) - rotate @ (base - tcp)
        m = mv(target, arm, robo.CLOSE, pitch=pitch, yaw=yaw, roll=roll, path='line', tag='align-base')
        if not m.reached or m.blocked:
            return 'insertion-held'
        for _ in range(4):
            robo.set_gripper(arm, robo.CLOSE)
    tcp_xy = tcp[:2]
    z_ins = tcp[2] + SLOT_BOTTOM + 0.004 - base[2]
    m = mv([*tcp_xy, z_ins + 0.02], arm, robo.CLOSE, path='line', tag='ins1')
    if not m.reached or m.blocked:
        return 'insertion-held'
    m = mv([*tcp_xy, z_ins - 0.004], arm, robo.CLOSE, path='line', tag='ins2')
    if m.ik_error or m.dist_to_target_m > 0.012 or m.orientation_error_deg > 4.0:
        return 'insertion-held'
    show_laptop('inserted?')
    # let go and back off along the pointing axis
    # round 7: open fully (a 0.35 opening dragged the lid on the way out and toppled the laptop, kept probe p19)
    robo.set_gripper(arm, robo.OPEN)
    pt = orientation(st.pitch, st.yaw, st.roll)[:, 0]
    p0 = np.array(robo.state().left.tcp_pos, float)
    for k in (1, 2, 3):
        p = p0 - 0.02 * k * pt
        mv(p, arm, robo.OPEN, path='line', tag='release-back%d' % k)
    mv([p[0], p[1], p[2] + 0.04], arm, robo.OPEN, path='line', tag='release-up')
    show_laptop('released')
    # leave sideways (away from the laptop, -h) and high before homing: the home swing toppled it (p20 l5)
    q = np.array(robo.state().left.tcp_pos, float)
    mv([q[0] - 0.08 * h[0], q[1] - 0.08 * h[1], max(q[2] + 0.04, 1.0)], arm, robo.OPEN, path='line', tag='release-away')
    show_laptop('away')
    robo.set_gripper(arm, robo.OPEN)
    robo.home(arm)
    hinge = np.array([*slot_c, SLOT_BOTTOM + 0.004 + HINGE_DY])
    return hinge, h, slot_th


def close_lid_down(hinge, h, slot_th):
    arm = 'right'
    yaw_p = wrap(slot_th - 180.0)
    robo.set_gripper(arm, robo.CLOSE)
    robo.home(arm)
    for side in (-1.0,):
        hs = -side * h  # side -1: the lid's side (it stays towards the carrying gripper, -h, after the release)

        def F(b, r=0.085, o=0.014):
            bb = math.radians(b)
            dh, dz = -math.sin(bb), -math.cos(bb)
            nh, nz = -math.cos(bb), math.sin(bb)
            xy = hinge[:2] + (r * dh + o * nh) * hs
            return [xy[0], xy[1], hinge[2] + r * dz + o * nz]

        p = F(100)
        ori = None
        for (pp, yy, rr) in ((90, yaw_p, None), (65, 0.0, 0.0), (45, 0.0, 0.0)):
            m = mv([p[0], p[1], p[2] + 0.05], arm, robo.CLOSE, pitch=pp, yaw=yy, roll=rr, tag='ld-above%+d p%d' % (side, pp))
            if m.steps_used > 0 and m.dist_to_target_m < 0.02:
                ori = (pp, yy, rr)
                break
        if ori is None:
            continue
        for b in (100, 85, 70, 55, 40, 27, 16, 8):
            m = mv(F(b), arm, robo.CLOSE, pitch=ori[0], yaw=ori[1], roll=ori[2], tag='ld%d' % b)
        for b in (25, 14):
            m = mv(F(b, r=0.10), arm, robo.CLOSE, pitch=ori[0], yaw=ori[1], roll=ori[2], tag='ldb%d' % b)
        print('lid down side %+d end' % side, r3(m.final_xyz), 'want', r3(F(8)), 'blocked', m.blocked)
        p = m.final_xyz
        mv([p[0] - 0.03 * hs[0], p[1] - 0.03 * hs[1], p[2] + 0.03], arm, robo.CLOSE, tag='ld-off')
        mv([p[0] - 0.03 * hs[0], p[1] - 0.03 * hs[1], hinge[2] + 0.08], arm, robo.CLOSE, tag='ld-up')
    robo.set_gripper(arm, robo.OPEN)
    return True


def close_lid_sweep(hinge, h, slot_th, r=0.07, pcap=40.0):
    """Round 7: right arm closes the lid of the standing laptop by sweeping the hinge arc with the push kept
    along the lid's normal (pitch = 90 + lid elevation, capped at pcap), from the lid's release pose (elevation
    ~+10 on the -h side) down to hanging against the base."""
    arm = 'right'
    hd = math.degrees(math.atan2(h[1], h[0]))
    yaw = wrap(hd - 90.0)
    robo.set_gripper(arm, robo.CLOSE)
    robo.home(arm)

    def T(phi, s, rr=r):
        f = math.radians(phi)
        du, dz = -math.cos(f), math.sin(f)
        nu, nz = math.sin(f), math.cos(f)
        pit = max(90.0 + phi, pcap)
        pt = math.radians(min(pit, 90.0))
        pu, pz = math.cos(pt), -math.sin(pt)
        cu = rr * du + s * nu - 0.013 * pu
        cz = rr * dz + s * nz - 0.013 * pz
        return [hinge[0] + cu * h[0], hinge[1] + cu * h[1], hinge[2] + cz], min(pit, 90.0)

    p, pit = T(8, 0.03)
    m = None
    for pp in (90.0, 80.0, 70.0):
        m = mv(p, arm, robo.CLOSE, pitch=pp, yaw=yaw, roll=0, tag='sw-pre%d' % pp)
        if m.steps_used > 0 and m.dist_to_target_m < 0.02:
            break
    if m.steps_used == 0:
        print('sweep: pre out of reach')
        return False
    p, pit = T(8, 0.012)
    m = mv(p, arm, robo.CLOSE, pitch=pit, yaw=yaw, roll=0, path='line', tag='sw-touch')
    trace = []
    last = None
    show_laptop('pre-sweep')
    # slow: the hinge drive (damping 3, max 1 N m, asset) passes a fast push on to the base, which then topples
    for phi in [6 - 3 * k for k in range(31)]:
        p, pit = T(phi, -0.001)
        m = mv(p, arm, robo.CLOSE, pitch=pit, yaw=yaw, roll=0, path='line', tag='sw%d' % phi)
        if m.steps_used == 0:
            m = mv(p, arm, robo.CLOSE, pitch=pit, yaw=yaw, roll=0, tag='sw%da' % phi)
        if m.blocked or phi % 15 == 0:
            trace.append((phi, int(m.blocked), round(float(m.dist_to_target_m), 3)))
        last = m
        if m.blocked and phi <= -64:
            break
    print('sweep trace', trace, 'end', r3(last.final_xyz), 'step', steps())
    # back off outwards (+n of the last angle, i.e. towards -h) and up
    q = np.array(robo.state().right.tcp_pos, float)
    mv([q[0] - 0.035 * h[0], q[1] - 0.035 * h[1], q[2] + 0.01], arm, robo.CLOSE, path='line', tag='sw-off')
    for dz in (0.08, 0.05, 0.03):
        m = mv([q[0] - 0.06 * h[0], q[1] - 0.06 * h[1], q[2] + dz], arm, robo.CLOSE, path='line', tag='sw-up')
        if m.steps_used > 0:
            break
    show_laptop('swept')
    robo.set_gripper(arm, robo.OPEN)
    robo.home(arm)
    return True


