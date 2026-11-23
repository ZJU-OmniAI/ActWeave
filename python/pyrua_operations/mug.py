# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0; see licenses/PyRUA-Lean.LICENSE.
# Modified by ActWeave: extracted composable functions; task orchestration excluded.
# Source: PyRUA_RSI/programs/hang_mugs.py at e754cf43c822b91f4728777a78071fa4e012c371.

import cv2


TABLE_Z = 0.765


TAN22 = math.tan(math.radians(22.0))


HOLDERS = {
    'std': dict(base_r=0.079, base_top=0.777, pole_r=0.0125, pole_top=1.105, peg_r=0.0045, tip_r=0.0885,
                low=0.9425, mid=1.0265, high=1.1085),
    'rnd': dict(base_r=0.0625, base_top=0.775, pole_r=0.0105, pole_top=1.060, peg_r=0.0034, tip_r=0.069,
                low=0.928, mid=0.998, high=1.067),
}


STEPS = [0]


def say(*a):
    print(' '.join(str(x) for x in a))


def f3(v):
    return '(%s)' % ','.join('%.3f' % x for x in v)


def cam_mats(name):
    m = robo.camera_meta(name)
    return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


def project(K, E, P):
    P = np.atleast_2d(np.asarray(P, float))
    loc = (P - E[:3, 3]) @ E[:3, :3]
    d = -loc[:, 2]
    return np.stack([K[0, 0] * loc[:, 0] / d + K[0, 2], -K[1, 1] * loc[:, 1] / d + K[1, 2]], 1), d


def on_plane(K, E, cols, rows, z):
    cols = np.asarray(cols, float) + 0.5
    rows = np.asarray(rows, float) + 0.5
    d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(len(cols))], 1) @ E[:3, :3].T
    s = (z - E[2, 3]) / d[:, 2]
    return E[:2, 3][None, :] + d[:, :2] * s[:, None]


def peg_segments(H, hx, hy, psi):
    out = []
    for level, angs in (('low', (0.0, math.pi)), ('high', (0.0, math.pi)), ('mid', (0.5 * math.pi, -0.5 * math.pi))):
        zt = H[level]
        for a in angs:
            c, s = math.cos(psi + a), math.sin(psi + a)
            tip = (hx + H['tip_r'] * c, hy + H['tip_r'] * s, zt)
            r0 = H['pole_r'] * 0.5
            root = (hx + r0 * c, hy + r0 * s, zt - (H['tip_r'] - r0) * TAN22)
            out.append((level, a, root, tip))
    return out


def render_parts(K, E, H, pose, box, pegs=True):
    hx, hy, psi = pose
    c0, r0, c1, r1 = box
    can = np.zeros((r1 - r0, c1 - c0), np.uint8)
    off = np.array([c0, r0], float)

    def px(P):
        uv, d = project(K, E, P)
        return uv - off, d
    ang = np.linspace(0, 2 * math.pi, 36, endpoint=False)
    rings = []
    for z in (TABLE_Z, H['base_top']):
        P = np.c_[hx + H['base_r'] * np.cos(ang), hy + H['base_r'] * np.sin(ang), np.full(len(ang), z)]
        rings.append(px(P)[0])
    hull = cv2.convexHull(np.round(np.concatenate(rings) * 4).astype(np.int32))
    cv2.fillConvexPoly(can, hull, 1, lineType=cv2.LINE_8, shift=2)
    a, da = px([(hx, hy, H['base_top'])])
    b, db = px([(hx, hy, H['pole_top'])])
    th = max(1, int(round(2 * H['pole_r'] * K[0, 0] / float(0.5 * (da[0] + db[0])))))
    cv2.line(can, tuple(int(v) for v in np.round(a[0])), tuple(int(v) for v in np.round(b[0])), 1, th)
    if pegs:
        for level, an, root, tip in peg_segments(H, hx, hy, psi):
            a, da = px([root])
            b, db = px([tip])
            th = max(1, int(round(2 * H['peg_r'] * K[0, 0] / float(0.5 * (da[0] + db[0])))))
            cv2.line(can, tuple(int(v) for v in np.round(a[0])), tuple(int(v) for v in np.round(b[0])), 1, th)
    return can


def edge_score(G, sil):
    b = sil - cv2.erode(sil, np.ones((3, 3), np.uint8))
    if np.count_nonzero(b) < 20:
        return 0.0
    return float(G[b > 0].mean())


def contrast_score(lab, sil, ring_px=6):
    inside = sil > 0
    if inside.sum() < 30:
        return -1e9
    ring = (cv2.dilate(sil, np.ones((2 * ring_px + 1, 2 * ring_px + 1), np.uint8)) > 0) & ~inside
    a = lab[inside]
    b = lab[ring]
    if len(b) < 30:
        return -1e9
    return float(np.sum((a.mean(0) - b.mean(0)) ** 2) / (a.var(0).sum() + 25.0))


def gauss_fit(X):
    m = X.mean(0)
    C = np.cov(X.T) + np.eye(3) * 4.0
    return m, np.linalg.inv(C), math.log(np.linalg.det(C))


def loglik(L, g):
    m, Ci, ld = g
    D = L.reshape(-1, 3) - m
    return (-0.5 * np.einsum('ij,jk,ik->i', D, Ci, D) - 0.5 * ld).reshape(L.shape[:2])


def fit_holder(im_rgb, K, E, H, init_xy, span=0.036):
    lab = cv2.cvtColor(im_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hx0, hy0 = init_xy
    pts = [(hx0 + dx, hy0 + dy, z) for dx in (-0.17, 0.17) for dy in (-0.17, 0.17) for z in (TABLE_Z, H['pole_top'] + 0.02)]
    uv, _ = project(K, E, pts)
    c0 = int(max(0, uv[:, 0].min())); c1 = int(min(im_rgb.shape[1], uv[:, 0].max()))
    r0 = int(max(0, uv[:, 1].min())); r1 = int(min(im_rgb.shape[0], uv[:, 1].max()))
    bx = (c0, r0, c1, r1)
    L = lab[r0:r1, c0:c1]
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    G = np.sqrt((gx ** 2 + gy ** 2).sum(2))
    G = G / (np.percentile(G, 90) + 1e-6)
    best = None
    for step, sp in ((0.006, span), (0.002, 0.008)):
        cx, cy = (hx0, hy0) if best is None else best[1:3]
        n = int(round(sp / step))
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                p = (cx + i * step, cy + j * step, 0.0)
                sil = render_parts(K, E, H, p, bx, pegs=False)
                s = edge_score(G, sil) + 0.3 * min(contrast_score(L, sil), 5.0)
                if best is None or s > best[0]:
                    best = (s, p[0], p[1])
    sA, hx, hy = best
    sil = render_parts(K, E, H, (hx, hy, 0.0), bx, pegs=False)
    core = cv2.erode(sil, np.ones((5, 5), np.uint8)) > 0
    ringb = (cv2.dilate(sil, np.ones((41, 41), np.uint8)) > 0) & ~(cv2.dilate(sil, np.ones((13, 13), np.uint8)) > 0)
    gh = gauss_fit(L[core])
    gb = gauss_fit(L[ringb])
    mask = (loglik(L, gh) > loglik(L, gb)).astype(np.uint8)

    def iou(p):
        s = render_parts(K, E, H, p, bx)
        return np.count_nonzero(s & mask) / max(1, np.count_nonzero(s | mask))
    bestB = None
    for psi_deg in range(-30, 31, 2):
        p = (hx, hy, math.radians(psi_deg))
        v = iou(p)
        if bestB is None or v > bestB[0]:
            bestB = (v, p)
    v, p = bestB
    for step_xy, step_a, n in ((0.002, math.radians(1.0), 2), (0.001, math.radians(0.5), 1)):
        improved = True
        while improved:
            improved = False
            for dx in range(-n, n + 1):
                for dy in range(-n, n + 1):
                    for da in range(-n, n + 1):
                        q = (p[0] + dx * step_xy, p[1] + dy * step_xy, p[2] + da * step_a)
                        w = iou(q)
                        if w > v + 1e-6:
                            v, p, improved = w, q, True
    return p, v


def find_holder(im, K, E):
    inits = []
    for prompt in ('the wooden mug rack', 'wooden mug tree', 'mug rack'):
        try:
            s = robo.locate(prompt)
        except Exception as e:
            continue
        if s.found and s.center_xyz is not None:
            x, y = s.center_xyz[0], s.center_xyz[1]
            if -0.4 < x < 0.4 and -0.15 < y < 0.2:
                inits.append((x, y))
                if len(inits) >= 2:
                    break
    if not inits:
        inits = [(0.0, 0.03)]
    best = None
    tried = []
    for ini in inits:
        if any(abs(ini[0] - t[0]) < 0.01 and abs(ini[1] - t[1]) < 0.01 for t in tried):
            continue
        tried.append(ini)
        for var in ('std', 'rnd'):
            p, v = fit_holder(im, K, E, HOLDERS[var], ini)
            if best is None or v > best[1]:
                best = (p, v, var)
    if best[1] < 0.3:   # weak fit: widen the search around the first estimate
        for dx in (-0.06, 0.0, 0.06):
            for dy in (-0.05, 0.05):
                ini = (inits[0][0] + dx, inits[0][1] + dy)
                for var in ('std', 'rnd'):
                    p, v = fit_holder(im, K, E, HOLDERS[var], ini)
                    if v > best[1]:
                        best = (p, v, var)
    return best


MUGS = {
    0: (0.0747, 0.0553, 0.0804, 0.0572, 0.0699, 0.0520, 0.0260, 0.0360),
    1: (0.0686, 0.0455, 0.0655, 0.0477, 0.0609, 0.0335, 0.0240, 0.0350),
    2: (0.0686, 0.0375, 0.0528, 0.0381, 0.0470, 0.0350, 0.0200, 0.0300),
    3: (0.0686, 0.0430, 0.0530, 0.0440, 0.0446, 0.0380, 0.0230, 0.0400),
    4: (0.0762, 0.0317, 0.0490, 0.0323, 0.0435, 0.0390, 0.0210, 0.0420),
    5: (0.0686, 0.0319, 0.0532, 0.0322, 0.0467, 0.0345, 0.0180, 0.0370),
    6: (0.0686, 0.0385, 0.0600, 0.0396, 0.0471, 0.0440, 0.0220, 0.0200),
    7: (0.0686, 0.0354, 0.0689, 0.0362, 0.0486, 0.0350, 0.0240, 0.0240),
    8: (0.0686, 0.0447, 0.0667, 0.0465, 0.0536, 0.0400, 0.0260, 0.0300),
    9: (0.0762, 0.0293, 0.0460, 0.0298, 0.0384, 0.0450, 0.0150, 0.0360),
    10: (0.0762, 0.0318, 0.0589, 0.0326, 0.0444, 0.0395, 0.0210, 0.0510),
    11: (0.0800, 0.0332, 0.0605, 0.0350, 0.0528, 0.0444, 0.0280, 0.0450),
    12: (0.0820, 0.0388, 0.0610, 0.0413, 0.0558, 0.0445, 0.0250, 0.0410),
    13: (0.0820, 0.0387, 0.0614, 0.0413, 0.0558, 0.0445, 0.0250, 0.0410),
    14: (0.0690, 0.0405, 0.0658, 0.0445, 0.0608, 0.0354, 0.0230, 0.0370),
}


GRASP = {0: (0.016, (30, 45, 15), 0.0), 1: (0.052, (0, 15), 0.006), 2: (0.016, (30, 45, 15), 0.0),
         3: (0.034, (0, 15, 30), 0.006), 4: (0.016, (30, 45, 15), 0.0), 5: (0.026, (30, 45, 15), 0.0),
         6: (0.016, (30, 45, 15), 0.0), 7: (0.016, (30, 45, 15), 0.0), 8: (0.036, (0, 15, 30), 0.008),
         9: (0.016, (30, 45, 15), 0.0), 10: (0.016, (30, 45, 15), 0.0), 11: (0.016, (30, 45, 15), 0.0),
         12: (0.009, (30, 45, 15), 0.0), 13: (0.009, (30, 45, 15), 0.0), 14: (0.007, (30, 45, 15), 0.0)}


GRASP7 = {0: (0.0104, 0.0028), 1: (0.0115, 0.0033), 2: (0.0328, 0.0028), 3: (0.0286, 0.0014), 4: (0.0372, 0.0023),
          5: (0.0315, 0.0025), 6: (0.0278, 0.0039), 7: (0.0312, 0.0081), 8: (0.0275, 0.0063), 9: (0.0377, 0.0023),
          10: (0.0369, 0.0046), 11: (0.041, 0.0033), 12: (0.0202, 0.0018), 13: (0.0202, 0.0018), 14: (0.0108, 0.0039)}


SETS = {'std': list(range(10)), 'rnd': [10, 11, 12, 13, 14]}


FORCE_MODE = [None]


def identify(tv, var):
    """soft identification of the mug model from the top view (rim radius + handle reach, each projected onto the
    candidate's own rim plane). Returns (best id, weights, geometry dict)."""
    camz = tv['camz']
    zu = tv['top']
    sc = []
    for m in SETS[var]:
        H = MUGS[m][0]
        s = (camz - (TABLE_Z + H)) / max(0.02, camz - zu)
        r, R = tv['r'] * s, tv['R'] * s
        e = ((r - MUGS[m][1]) / 0.0015) ** 2 + ((R - MUGS[m][2]) / 0.0025) ** 2
        sc.append((e, m, s))
    sc.sort()
    e0 = sc[0][0]
    w = {}
    for e, m, s in sc:
        if e - e0 < 6.0:
            w[m] = math.exp(-0.5 * (e - e0))
    tot = sum(w.values())
    for m in w:
        w[m] /= tot
    best = sc[0][1]
    cs = tv.get('cols') or {}
    if var == 'rnd':
        # round 12: model 14 is the only pink mug of the random set (13 renders white, 12 black, 11 green, 10 white with a red
        # handle); SAM3's colour prompts on the mug's own box decide 14 / not 14 (the old dark-pixel test called every white
        # 13 a 14); pink alone does not override a clear other size (a white 10 in a pink room)
        pk = cs.get('pink', 0.0)
        ot = max(cs.get('white', 0.0), cs.get('black', 0.0), cs.get('ghost', 0.0))
        is14 = None
        if pk >= 0.5 and pk > ot + 0.2:
            is14 = True
        elif ot >= 0.5 and ot > pk + 0.2:
            is14 = False
        elif 14 in w and tv.get('dark') is not None and tv['dark'] > 0.45:
            is14 = False
        if is14 is True and 14 not in w:
            is14 = None
        if is14 is True and len(w) > 1:
            w = {14: 1.0}
        elif is14 is False and 14 in w:
            if len(w) > 1:
                w.pop(14)
            else:
                m2 = [t for t in sc if t[1] != 14][0]
                w = {m2[1]: 1.0}
        tot = sum(w.values())
        for m in w:
            w[m] /= tot
        if is14 is not None:
            nb = max(w, key=lambda m: w[m])
            if nb != best or cs:
                say(' colour pink %.2f white %.2f black %.2f ghost %.2f: model %s (size %s)' % (
                    pk, cs.get('white', 0), cs.get('black', 0), cs.get('ghost', 0), nb, best))
            best = nb
    if var == 'std' and best in (0, 1) and tv.get('red', 0) >= 30:
        # round 10: a red handle = model 8 (read as 1 half the time, as 0 at the table's far ends): body grasp
        say(' red handle (%d px): model 8, not %d' % (tv['red'], best))
        best = 8
        w = {8: 1.0}
    g = {}
    for i, key in enumerate(('H', 'r_app', 'R_app', 'rim_r', 'hole_dx', 'hole_z', 'hole_w', 'hole_h')):
        g[key] = sum(w[m] * MUGS[m][i] for m in w)
    # the body axis seen on the candidate plane
    s = sum(w[m] * dict((mm, ss) for _, mm, ss in sc)[m] for m in w)
    g['cx'] = tv['camx'] + (tv['cx'] - tv['camx']) * s
    g['cy'] = tv['camy'] + (tv['cy'] - tv['camy']) * s
    g['err'] = e0
    mode = 'handle' if best in (0, 1) else 'body'
    if FORCE_MODE[0]:
        mode = FORCE_MODE[0]
    g['p14'] = w.get(14, 0.0)
    g['mode'] = mode
    g['depth'], g['pitches'], g['fwd'] = GRASP[best]
    if mode == 'body':
        # round 7: closing line straight above the centre of mass (no gravity torque about the fingers), near its height
        g['depth'], g['fwd'] = GRASP7[best]
        g['pitches'] = (30, 45)
    return best, w, g


MUG_PROMPTS = ['mug', 'coffee mug', 'cup', 'teacup', 'ceramic mug', 'white mug', 'black mug', 'gray mug',
               'yellow mug', 'brown mug', 'red mug', 'green mug', 'purple mug', 'pink mug', 'blue mug',
               'orange mug', 'silver mug', 'pink cup', 'pink cup in the foreground']


def find_mugs(holder_xy, prompts_head=None, wrists=True):
    cands = []
    cams = ('cam_head', 'cam_left_wrist', 'cam_right_wrist') if wrists else ('cam_head',)
    for cam in cams:
        prompts = (prompts_head or MUG_PROMPTS) if cam == 'cam_head' else ['mug', 'cup']
        for p in prompts:
            try:
                s = robo.locate(p, camera=cam)
            except Exception:
                continue
            if not s.found or s.center_xyz is None or (s.score or 0) < 0.25:
                continue
            x, y, z = s.center_xyz
            if not (-0.52 < x < 0.52 and -0.33 < y < 0.08):
                continue
            if math.hypot(x - holder_xy[0], y - holder_xy[1]) < 0.095:
                continue
            if s.views >= 2 and s.height_m is not None and not (0.035 < s.height_m < 0.12):
                continue
            if (s.width_m or 0) > 0.16:
                continue
            cands.append((x, y, s.score, s.height_m if s.views >= 2 else None, p, cam))
    clusters = []
    for c in sorted(cands, key=lambda c: -c[2]):
        for cl in clusters:
            if math.hypot(c[0] - cl['x'], c[1] - cl['y']) < 0.045:
                cl['n'] += 1
                if c[3] is not None and cl['h'] is None:
                    cl['h'] = c[3]
                cl['ps'][c[4]] = max(cl['ps'].get(c[4], 0.0), c[2])
                break
        else:
            clusters.append(dict(x=c[0], y=c[1], score=c[2], n=1, h=c[3], prompt=c[4], cam=c[5], ps={c[4]: c[2]}))
    for cl in clusters:
        # round 13: head-camera colour words (model 14 is the only pink mug of the random set): plan a likely 14 first
        pk = max([v for k, v in cl['ps'].items() if 'pink' in k] or [0.0])
        ot = max([v for k, v in cl['ps'].items() if k in ('white mug', 'black mug', 'green mug', 'gray mug')] or [0.0])
        cl['pink'] = pk - ot if pk >= 0.4 else -1.0
    clusters.sort(key=lambda cl: -(cl['score'] + 0.05 * min(cl['n'], 6)))
    return clusters


VAR = ['std']


def top_view(arm, gx, gy, top_guess, vyaw=0.0, weak=False):
    """measure a mug from straight above: rim-plane circle centre and radius, handle direction and extent.
    round 9: vyaw turns the viewing direction about the mug (0 = from the robot's side, as before)."""
    cam = 'cam_%s_wrist' % arm
    zc = top_guess + 0.125
    sy, cy_ = math.sin(math.radians(vyaw)), math.cos(math.radians(vyaw))
    ox, oy = 0.014 * sy, -0.014 * cy_
    m = mv(arm, [gx + ox, gy + oy, zc - 0.0775], pitch=60, yaw=vyaw, gripper=robo.OPEN)
    if m.ik_error:
        m = mv(arm, [gx + ox, gy + oy, zc - 0.0775 - 0.03], pitch=60, yaw=vyaw, gripper=robo.OPEN)
        if m.ik_error:
            return None, 'view unreachable: %s' % m.ik_error[:60]
    K, E = cam_mats(cam)
    im = robo.image(cam)
    loc = robo.locate('mug', camera=cam)
    H = None
    if loc.found and loc.views >= 2 and loc.height_m is not None and 0.055 < loc.height_m < 0.095:
        H = loc.height_m
    top = TABLE_Z + (H if H is not None else top_guess - TABLE_Z)
    uv0, _ = project(K, E, [(gx, gy, top)])
    cols = {}
    if VAR[0] != 'rnd':
        seg = robo.segment('mug', camera=cam)
        if seg.found and seg.box is not None:
            c0, r0, c1, r1 = [int(round(v)) for v in seg.box]
            if not (c0 - 30 <= uv0[0, 0] <= c1 + 30 and r0 - 30 <= uv0[0, 1] <= r1 + 30):
                seg = None
        else:
            seg = None
    else:
        # round 12 (random half only): SAM3 must find a mug near the view centre (clutter finds nothing from above), else a
        # weak candidate (colour blob, or one prompt below 0.8) is not a mug ('notmug', never retried); a strong one gets
        # the search box. Colour by SAM3 prompts on the same box: 14 pink, 13 white, 12 black, 11 green ghost.
        seg = None
        for p in ('mug', 'cup', 'coffee mug'):
            try:
                s1 = robo.segment(p, camera=cam)
            except Exception:
                continue
            if s1.found and s1.box is not None:
                b = [int(round(v)) for v in s1.box]
                if b[0] - 30 <= uv0[0, 0] <= b[2] + 30 and b[1] - 30 <= uv0[0, 1] <= b[3] + 30:
                    seg = b
                    break
        if seg is None and weak:
            return None, 'notmug'
        if seg is not None:
            c0, r0, c1, r1 = seg
            for nm, p in (('pink', 'pink mug'), ('white', 'white mug'), ('black', 'black mug'), ('ghost', 'ghost mug')):
                cols[nm] = 0.0
                try:
                    s1 = robo.segment(p, camera=cam)
                except Exception:
                    continue
                if s1.found and s1.box is not None:
                    b = [float(v) for v in s1.box]
                    iw = max(0.0, min(b[2], c1) - max(b[0], c0))
                    ih = max(0.0, min(b[3], r1) - max(b[1], r0))
                    ua = (b[2] - b[0]) * (b[3] - b[1]) + (c1 - c0) * (r1 - r0) - iw * ih
                    if ua > 0 and iw * ih / ua > 0.6:
                        cols[nm] = float(s1.score or 0.0)
    if seg is None:
        rad = 0.075 * K[0, 0] / 0.125
        c0, r0, c1, r1 = int(uv0[0, 0] - rad), int(uv0[0, 1] - rad), int(uv0[0, 0] + rad), int(uv0[0, 1] + rad)
    pad = 14
    c0 = max(1, c0 - pad); r0 = max(1, r0 - pad); c1 = min(638, c1 + pad); r1 = min(478, r1 + pad)
    bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    gmask = np.zeros(im.shape[:2], np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, gmask, (c0, r0, c1 - c0, r1 - r0), bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    except Exception as e:
        return None, 'grabcut failed'
    fg = ((gmask == 1) | (gmask == 3)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(fg)
    if n < 2:
        return None, 'no mask'
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fg = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2)
    xy = on_plane(K, E, cnt[:, 0], cnt[:, 1], top)
    keep = np.ones(len(xy), bool)
    cx, cy, r = gx, gy, 0.04
    for it in range(8):
        P = xy[keep]
        A = np.c_[2 * P[:, 0], 2 * P[:, 1], np.ones(len(P))]
        b = (P ** 2).sum(1)
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
        cx, cy = sol[0], sol[1]
        r = math.sqrt(max(1e-6, sol[2] + cx * cx + cy * cy))
        d = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
        res = d - r
        keep = np.abs(res) < max(0.0025, 2.5 * np.median(np.abs(res[keep])))
    d = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
    out = d > r + 0.005
    if out.sum() < 5:
        return None, 'no handle (r %.3f)' % r
    w = d[out] - r
    vx = np.sum(w * (xy[out, 0] - cx)) / w.sum()
    vy = np.sum(w * (xy[out, 1] - cy)) / w.sum()
    th = math.atan2(vy, vx)
    u = np.array([math.cos(th), math.sin(th)])
    proj = (xy - [cx, cy]) @ u
    perp = np.abs((xy - [cx, cy]) @ np.array([-u[1], u[0]]))
    sel = perp < 0.01
    R = float(proj[sel].max()) if sel.any() else float(d.max())
    # round 10: bright red pixels on the mug (model 8's handle is bright red; models 0 / 1 have none)
    fgd = cv2.dilate(fg, np.ones((7, 7), np.uint8)).astype(bool)
    imi = im.astype(np.int32)
    redm = (imi[:, :, 0] > 150) & (imi[:, :, 0] > 2.5 * imi[:, :, 1]) & (imi[:, :, 0] > 2.5 * imi[:, :, 2]) & fgd
    # round 11: share of dark pixels in the mug mask (models 12 / 13 are glossy black, model 14 is pink)
    mx = imi[fg.astype(bool)].max(1) if fg.any() else np.array([255])
    dark = float(np.mean(mx < 80))
    info = dict(cols=cols, red=int(redm.sum()), dark=dark, cx=cx, cy=cy, r=r, R=R, th=th, H=H if H is not None else top - TABLE_Z, top=top,
                fit=float(keep.mean()), area=int(fg.sum()), camx=float(E[0, 3]), camy=float(E[1, 3]),
                camz=float(E[2, 3]))
    return info, None


def rot(pitch, yaw, roll=0.0):
    """gripper rotation (columns: pointing, closing axis, third) for pitch / yaw / roll in degrees."""
    a = math.radians(90.0 + yaw)
    p = math.radians(pitch)
    q = math.radians(roll)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1.0, 0], [-math.sin(p), 0, math.cos(p)]])
    Rx = np.array([[1.0, 0, 0], [0, math.cos(q), -math.sin(q)], [0, math.sin(q), math.cos(q)]])
    return Rz @ Ry @ Rx


def peg_point(Hm, hold, side, level, r):
    hx, hy, psi = hold
    c, s = math.cos(psi), math.sin(psi)
    u = np.array([c, s]) * side
    z = Hm[level] - (Hm['tip_r'] - r) * TAN22
    return np.array([hx + r * u[0], hy + r * u[1], z])


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def mv(arm, xyz, **kw):
    try:
        m = robo.move_to([float(v) for v in xyz], arm=arm, **kw)
    except ValueError as e:
        say(' mv ValueError', str(e)[:80])
        class _M:
            ik_error = 'value error'; reached = False; blocked = False; dist_to_target_m = 9.0; steps_used = 0
        return _M()
    STEPS[0] += m.steps_used
    return m


def grip(arm, cmd, opening=None):
    g = robo.set_gripper(arm, cmd) if opening is None else robo.set_gripper(arm, cmd, opening=opening)
    STEPS[0] += g.steps_used
    return g


def grasp_body(arm, geo, thd):
    """v1's side grasp: pitch 30, pointing along the handle, TCP `depth` below the rim at the body axis."""
    top = TABLE_Z + geo['H']
    zg = max(top - geo['depth'], TABLE_Z + 0.012)
    gyaw0 = wrap(thd - 90.0)
    got = None
    for pitch in geo['pitches']:
        for dl in (0, -20, 20, -35, 35):
            gyaw = wrap(gyaw0 + dl)
            hd = math.radians(gyaw + 90.0)
            gx = geo['cx'] + geo['fwd'] * math.cos(hd)
            gy = geo['cy'] + geo['fwd'] * math.sin(hd)
            m1 = mv(arm, [gx, gy, top + 0.045], pitch=pitch, yaw=gyaw, gripper=robo.OPEN)
            if m1.ik_error or m1.dist_to_target_m > 0.015:
                continue
            m2 = mv(arm, [gx, gy, zg], gripper=robo.OPEN, path='line')
            if m2.ik_error:
                continue
            got = (pitch, gyaw, m2)
            break
        if got:
            break
    if not got:
        return 'reach'
    pitch, gyaw, m2 = got
    g = grip(arm, robo.CLOSE)
    say(' body p%d yaw%.0f blk=%s d=%.3f -> hold=%s w=%s' % (pitch, gyaw, m2.blocked, m2.dist_to_target_m, g.holding,
                                                              None if g.width_m is None else round(g.width_m, 4)))
    if not g.holding or (g.width_m or 0) < 0.03:
        grip(arm, robo.OPEN)
        mv(arm, np.array(robo.state().arm(arm).tcp_pos) + [0, 0, 0.06], gripper=robo.OPEN, path='line')
        return 'nohold'
    return None


def grasp_rim(arm, geo, thd):
    """pinch the rim wall opposite the handle: pitch 60, roll 90 (pads lean inwards), TCP 4 mm inside the outer edge
    and 1.3 cm below the rim; pre-opened to 0.55 with KEEP; straight descent."""
    top = TABLE_Z + geo['H']
    rr = geo['rim_r'] - 0.004
    got = None
    for dl in (0, -25, 25, -45, 45, -65, 65):
        ph = math.radians(thd + dl)
        u = np.array([math.cos(ph), math.sin(ph)])
        P = np.array([geo['cx'], geo['cy']]) - rr * u
        gyaw = wrap(thd + dl - 90.0)
        for pitch in (60, 50):
            G = np.array([P[0], P[1], top - 0.013])
            m1 = mv(arm, G + [0, 0, 0.06], pitch=pitch, yaw=gyaw, roll=90, gripper=robo.KEEP)
            if m1.ik_error or m1.dist_to_target_m > 0.015 or m1.orientation_error_deg > 6:
                continue
            g0 = grip(arm, robo.OPEN, opening=0.55)
            m2 = mv(arm, G, gripper=robo.KEEP, path='line')
            if m2.ik_error:
                continue
            got = (pitch, gyaw, m2, G)
            break
        if got:
            break
    if not got:
        return 'reach'
    pitch, gyaw, m2, G = got
    g = grip(arm, robo.CLOSE)
    say(' rim p%d yaw%.0f blk=%s d=%.3f -> hold=%s w=%s' % (pitch, gyaw, m2.blocked, m2.dist_to_target_m, g.holding,
                                                             None if g.width_m is None else round(g.width_m, 4)))
    if not g.holding or not (0.002 <= (g.width_m or 0) <= 0.03):
        grip(arm, robo.OPEN)
        mv(arm, np.array(robo.state().arm(arm).tcp_pos) + [0, 0, 0.05], gripper=robo.OPEN, path='line')
        return 'nohold'
    return None


def sag_rot(P, tcp, Rg, a_deg):
    """rotate point P about the gripper's third axis through the grasp point, far side down by a_deg."""
    t = Rg[:, 2]
    def rr(v, a):
        a = math.radians(a)
        return v * math.cos(a) + np.cross(t, v) * math.sin(a) + t * np.dot(t, v) * (1 - math.cos(a))
    v = np.asarray(P, float) - tcp
    sgn = 1.0 if rr(v, 10.0)[2] < v[2] else -1.0
    return tcp + rr(v, sgn * a_deg)


def est_sag(arm, geo, th, tcp_g, Rg):
    """far-side-down tilt of a rim-held mug: SAM3's box in the holding arm's wrist image against the projected
    box of the mug (a cylinder) turned by 0..40 deg about the pinch."""
    cam = 'cam_%s_wrist' % arm
    try:
        sg = robo.segment('mug', camera=cam)
    except Exception:
        return None
    if not sg.found or sg.box is None:
        say(' sag: no mask')
        return None
    K, E = cam_mats(cam)
    tcp = np.array(robo.state().arm(arm).tcp_pos)
    lift = tcp - tcp_g
    ang = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    rim = geo['rim_r']
    pts = []
    for z in (0.0, geo['H']):
        for a in ang:
            pts.append((geo['cx'] + rim * math.cos(a), geo['cy'] + rim * math.sin(a), TABLE_Z + z))
    pts = np.array(pts) + lift
    box = [float(v) for v in sg.box]
    best = None
    for a in range(-10, 42, 2):
        P = np.array([sag_rot(p, tcp, Rg, a) for p in pts])
        uv, d = project(K, E, P)
        uv = uv[d > 0.01]
        if len(uv) < 10:
            continue
        pb = [max(0.0, uv[:, 0].min()), max(0.0, uv[:, 1].min()), min(640.0, uv[:, 0].max()), min(480.0, uv[:, 1].max())]
        err = 0.0
        n = 0
        for i, lim in ((0, 0), (1, 0), (2, 640), (3, 480)):
            if abs(box[i] - lim) > 4 and abs(pb[i] - lim) > 4:
                err += abs(box[i] - pb[i])
                n += 1
            elif (abs(box[i] - lim) > 4) != (abs(pb[i] - lim) > 4):
                err += 25
                n += 1
        if n == 0:
            continue
        err /= n
        if best is None or err < best[0]:
            best = (err, a, pb)
    if best is None:
        return None
    say(' sag est %d deg (box err %.0f px) box %s pred %s' % (best[1], best[0], [int(v) for v in box], [int(v) for v in best[2]]))
    if best[0] > 30:
        return None
    return best[1]


def relocation_clear(K, E, xy, radius):
    cx, cy = xy
    points = [(cx, cy, TABLE_Z), (cx + radius, cy, TABLE_Z), (cx - radius, cy, TABLE_Z),
              (cx, cy + radius, TABLE_Z), (cx, cy - radius, TABLE_Z)]
    pixels, depths = project(K, E, points)
    for (col, row), depth in zip(np.rint(pixels).astype(int), depths):
        if depth <= 0.0 or not (0 <= row < 480 and 0 <= col < 640):
            return False
        point = robo.back_project(row, col, 'cam_head')
        if point.xyz[2] > TABLE_Z + 0.012:
            return False
    return True


def hang_one(arm, mug, Hm, hold, side, level, var, tried_modes, move_to_xy=None):
    """grasp mug (measured), thread its handle onto the peg (side -1 = -x', +1 = +x'; level low/high)."""
    weak = mug.get('prompt') == 'blob' or (mug.get('n', 1) <= 1 and mug.get('score', 0) < 0.8)
    tv, err = top_view(arm, mug['x'], mug['y'], TABLE_Z + (mug['h'] or 0.072), weak=weak)
    if tv is None and err == 'notmug' and not mug.get('relocated'):
        say(' no mug seen from above: not a mug')
        return 'notmug', None
    best = wts = geo = None
    if tv is not None:
        best, wts, geo = identify(tv, var)
    bad = tv is None or geo['err'] > 40 or tv['r'] > 0.065
    if bad and (mug.get('alt') or mug.get('relocated')):
        # round 9 (second attempt): the first top view called this mug toppled / unseen; most such verdicts are a failed
        # segmentation (handle hidden behind the body, textured table): look again from higher and from other sides
        say(' view bad (%s): other views' % (err if tv is None else 'r %.3f e %.0f' % (tv['r'], geo['err'])))
        for dz, vy in ((0.03, 0.0), (0.0, 40.0), (0.0, -40.0), (0.03, 70.0 if arm == 'right' else -70.0)):
            tv2, err2 = top_view(arm, mug['x'], mug['y'], TABLE_Z + (mug['h'] or 0.072) + dz, vyaw=vy, weak=weak)
            if tv2 is None:
                say('  alt dz%.2f yaw%.0f: %s' % (dz, vy, err2[:40]))
                continue
            b2, w2, g2 = identify(tv2, var)
            say('  alt dz%.2f yaw%.0f: r %.3f R %.3f e %.0f' % (dz, vy, tv2['r'], tv2['R'], g2['err']))
            if g2['err'] <= 40 and tv2['r'] <= 0.065:
                tv, best, wts, geo, bad = tv2, b2, w2, g2, False
                ALT_OK[0] += 1
                break
        else:
            mug['dead'] = True              # no view fits: do not spend more steps on it
    if tv is None:
        say(' view fail', err)
        return 'view', None
    mode = geo['mode']
    if mode in tried_modes:
        mode = 'body' if mode == 'handle' else 'handle'
    if geo['p14'] > 0.5:
        mode = 'handle'                  # round 11: model 14 hangs by the rim pinch + pitch 45, carried yawed by -30 deg
    thd = math.degrees(tv['th'])
    say(' view c=(%.3f,%.3f) r=%.4f R=%.4f th=%.0f H=%.3f fit=%.2f | id %s (%s) e=%.1f -> c=(%.3f,%.3f) H=%.3f mode %s' % (
        tv['cx'], tv['cy'], tv['r'], tv['R'], thd, tv['H'], tv['fit'], best,
        ','.join('%d:%.2f' % (m, w) for m, w in sorted(wts.items(), key=lambda t: -t[1])[:3]), geo['err'],
        geo['cx'], geo['cy'], geo['H'], mode))
    if geo['err'] > 40 or tv['r'] > 0.065:
        say(' not an upright mug (fit error %.0f): skip' % geo['err'])
        return 'toppled', mode
    if var == 'rnd':
        mug['not14'] = geo['p14'] <= 0.5
    if PROBE[0] and not (var == 'rnd' and geo['p14'] > 0.5):
        mug['dead'] = True
        return 'probe-skip', mode
    if var == 'rnd' and geo['p14'] > 0.5 and YPEG[0] and move_to_xy is None:
        # round 13: model 14 on the front y-peg, carried by the left arm (it points towards +x')
        if arm != 'left':
            h = robo.home(arm)
            STEPS[0] += h.steps_used
        if geo['cx'] > 0.06 or geo['cy'] < -0.30:
            # out of the left arm's pinch reach: the right arm sets it down nearer first (same orientation)
            if arm != 'right':
                h = robo.home(arm)
                STEPS[0] += h.steps_used
            K, E = cam_mats('cam_head')
            for sp in ((-0.06, -0.19), (-0.12, -0.22), (-0.02, -0.24), (-0.10, -0.14), (-0.04, -0.13)):
                if (all(math.hypot(sp[0] - o['x'], sp[1] - o['y']) > 0.11 for o in (KNOWN_REF[0] or [])
                        if o is not mug and not o.get('done'))
                        and relocation_clear(K, E, sp, 0.8 * geo['rim_r'])):
                    spot = sp
                    break
            else:
                return 'hreach', mode
            rr = hang_rim45('right', mug, tv, geo, best, Hm, hold, 1, level, spot)
            if rr != 'relocation-held':
                h = robo.home('right')
                STEPS[0] += h.steps_used
            say(' y14 relocate to %s: %s' % (spot, rr))
            return rr, mode
        YPEG_USED[0] = True
        say(' model 14: left arm, front y-peg')
        return hang_y14('left', mug, tv, geo, Hm, hold), mode
    th = tv['th']
    # aim the peg at the top of the opening (probe: held mugs sit lower than modelled; the peg passed over the handle)
    hole_w = np.array([geo['cx'] + geo['hole_dx'] * math.cos(th), geo['cy'] + geo['hole_dx'] * math.sin(th),
                       TABLE_Z + geo['hole_z'] + (0.0 if mode == 'body' else max(0.0, 0.5 * geo['hole_h'] - 0.0085))])
    if mode == 'handle':
        # round 11: models 0 / 1 (too wide for a body grasp) and model 14: rim pinch + pitch-45 hang (was the handle grip)
        return hang_rim45(arm, mug, tv, geo, best, Hm, hold, side, level, move_to_xy), mode
    r = grasp_body(arm, geo, thd) if mode == 'body' else grasp_rim(arm, geo, thd)
    if r is not None:
        return r, mode
    st = robo.state().arm(arm)
    tcp_g = np.array(st.tcp_pos)
    Rg = rot(st.pitch, st.yaw, st.roll)
    groll = st.roll
    gpitch = st.pitch
    hole_g = Rg.T @ (hole_w - tcp_g)                 # the opening in the gripper's frame
    m3 = mv(arm, tcp_g + [0, 0, 0.09], gripper=robo.CLOSE, path='line')
    st2 = robo.state().arm(arm)
    if st2.gripper < 0.008:
        say(' lost after lift', round(st2.gripper, 3))
        grip(arm, robo.OPEN)
        return 'lost', mode
    if mode == 'rim' and move_to_xy is None:
        sag = est_sag(arm, geo, th, tcp_g, Rg)
        if sag:
            tcp_now = np.array(robo.state().arm(arm).tcp_pos)
            hw = sag_rot(hole_w + (tcp_now - tcp_g), tcp_now, Rg, sag)
            hole_g = Rg.T @ (hw - tcp_now)
    if move_to_xy is not None:
        off = tcp_g[:2] - np.array([geo['cx'], geo['cy']])
        tgt = np.array(move_to_xy) + off
        cur = np.array(robo.state().arm(arm).tcp_pos)
        tyaw = None
        if TURN[0]:
            # round 9: turn the held mug about the vertical so that its handle points away from the robot (+y)
            tyaw = wrap(st.yaw + wrap(90.0 - thd))
            say(' turn: handle %.0f -> 90, yaw %.0f -> %.0f' % (thd, st.yaw, tyaw))
        for k in (1, 2):
            p = cur[:2] + (tgt - cur[:2]) * k / 2.0
            if tyaw is not None and k == 2:
                mt = mv(arm, [p[0], p[1], cur[2]], gripper=robo.CLOSE, yaw=tyaw)
                if mt.ik_error:
                    say(' turn unreachable')
                    mv(arm, [p[0], p[1], cur[2]], gripper=robo.CLOSE)
            else:
                mv(arm, [p[0], p[1], cur[2]], gripper=robo.CLOSE)
        mv(arm, [tgt[0], tgt[1], tcp_g[2] + 0.005], gripper=robo.CLOSE, path='line')
        grip(arm, robo.OPEN)
        cur = np.array(robo.state().arm(arm).tcp_pos)
        if mode == 'rim':
            pdir = Rg[:, 0]
            mv(arm, cur - 0.05 * pdir, gripper=robo.OPEN, path='line')
        mv(arm, np.array(robo.state().arm(arm).tcp_pos) + [0, 0, 0.06], gripper=robo.OPEN, path='line')
        return 'moved', mode
    hx, hy, psi = hold
    th_target = math.degrees(psi) + 90.0
    hyaw = wrap(st.yaw + (th_target - thd))
    r_pre = Hm['tip_r'] + 0.03
    r_ins = Hm['tip_r'] - 0.025
    if mode == 'body':
        pitches = (int(round(gpitch)),) + tuple(p for p in (30, 45, 15) if abs(p - gpitch) > 3)
        # round 5: measure the opening from the side before threading (station 16 cm in front of the peg)
        try:
            Rh0 = rot(pitches[0], hyaw, groll)
            pre0 = peg_point(Hm, hold, side, level, r_pre) - Rh0 @ hole_g
            yv = np.array([-math.sin(psi), math.cos(psi), 0.0])
            stn = pre0 - 0.16 * yv + [0, 0, 0.02]
            res_o, ok_s = observe_at_station(arm, stn, stn + Rh0 @ hole_g, pitches[0], hyaw, groll, psi, side, hole_g, geo)
            if res_o is not None:
                Pm, tcp_s, Rs = res_o
                hole_g = Rs.T @ (Pm - tcp_s)
                say(' obs: using the measured opening')
            else:
                # not seen: the mean droop of the measured ones (9-28 mm below v3's aim point, 12 mugs)
                pass  # round 7: the COM grasp does not droop: aim at the modelled opening centre
                say(' obs: not measured, mean droop applied')
        except Exception as e:
            say(' obs error', repr(e)[:80])
    elif level == 'low':
        pitches = (45, 60, 30)
    else:
        pitches = (30, 45, 15)
    for attempt in range(2):
        res = None
        for hp in pitches:
            Rh = rot(hp, hyaw, groll)
            off = Rh @ hole_g
            pre = peg_point(Hm, hold, side, level, r_pre) - off
            ins = peg_point(Hm, hold, side, level, r_ins) - off
            cur = np.array(robo.state().arm(arm).tcp_pos)
            way = pre + [0, 0, 0.03]
            a, b = cur[:2], way[:2]
            t = np.clip(np.dot([hx, hy] - a, b - a) / max(1e-9, np.dot(b - a, b - a)), 0, 1)
            if np.linalg.norm(a + t * (b - a) - [hx, hy]) < 0.14:
                mid = np.array([way[0], hy - 0.20, max(cur[2], way[2])])
                mm = mv(arm, mid, pitch=hp, yaw=hyaw, roll=groll, gripper=robo.CLOSE)
                if mm.ik_error:
                    continue
            m4 = mv(arm, way, pitch=hp, yaw=hyaw, roll=groll, gripper=robo.CLOSE)
            if m4.ik_error:
                continue
            m5 = mv(arm, pre, gripper=robo.CLOSE, path='line')
            if m5.ik_error:
                continue
            res = (hp, Rh, pre, ins)
            break
        if res is None:
            say(' hang pose unreachable')
            alt = [p for p in ALT_PEGS[0] if p[0] == side and p != (side, level)]
            if attempt == 0 and alt:
                side, level = alt[0]
                LEVEL_USED[0] = alt[0]
                continue
            if VAR[0] == 'rnd' and body_putdown(arm, tcp_g, st):
                say(' put back down')
            return 'hreach', mode
        hp, Rh, pre, ins = res
        st3 = robo.state().arm(arm)
        if st3.gripper < 0.008:
            say(' lost in carry', round(st3.gripper, 3))
            grip(arm, robo.OPEN)
            return 'lost', mode
        hd = np.array([math.cos(math.radians(90 + hyaw)), math.sin(math.radians(90 + hyaw)), 0.0])
        for k, dz in enumerate((0.0, 0.006, -0.006)):
            if k > 0:
                mv(arm, pre + [0, 0, dz], gripper=robo.CLOSE, path='line')
            m6 = mv(arm, ins + [0, 0, dz], gripper=robo.CLOSE, path='line')
            say(' insert p%d yaw%.0f %s reached=%s blk=%s d=%.3f' % (hp, hyaw, f3(ins + [0, 0, dz]), m6.reached, m6.blocked, m6.dist_to_target_m))
            if m6.reached and not m6.blocked:
                ins = ins + [0, 0, dz]
                break
            mv(arm, pre + [0, 0, dz], gripper=robo.CLOSE, path='line')
        else:
            # round 7 (retry stage): a blocked insertion may be a peg that still holds a mug: try the other free peg
            alt = [p for p in ALT_PEGS[0] if p[0] == side and p != (side, level)]
            if attempt == 0 and alt:
                side, level = alt[0]
                LEVEL_USED[0] = alt[0]
                say(' blocked: try peg %s %s' % (side, level))
                mv(arm, pre + [0, 0, 0.04], gripper=robo.CLOSE, path='line')
                continue
            if VAR[0] == 'rnd' and robo.state().arm(arm).gripper > 0.008:
                mv(arm, pre + [0, 0, 0.03], gripper=robo.CLOSE, path='line')
                if body_putdown(arm, tcp_g, st):
                    say(' put back down')
            return 'insert-blocked', mode
        break
    mv(arm, ins - [0, 0, max(0.006, 0.5 * geo['hole_h'] - Hm['peg_r'] - 0.003) if mode == 'body' else 0.006], gripper=robo.CLOSE, path='line')
    grip(arm, robo.OPEN)
    cur = np.array(robo.state().arm(arm).tcp_pos)
    if mode == 'body':
        back = cur - 0.07 * hd + [0, 0, 0.02]
    else:
        pdir = rot(hp, hyaw, groll)[:, 0]
        back = cur - 0.06 * pdir
    m8 = mv(arm, back, gripper=robo.OPEN, path='line')
    if m8.ik_error:
        mv(arm, cur + [0, -0.05, 0.04], gripper=robo.OPEN)
    cur = np.array(robo.state().arm(arm).tcp_pos)
    mv(arm, cur + [0, -0.04, 0.03], gripper=robo.OPEN, path='line')
    return 'done', mode


OBS_POSES = ((0, 0.24), (0, 0.21), (0, 0.27), (15, 0.24), (15, 0.21), (0, 0.18), (30, 0.22), (15, 0.30), (0, 0.31))


OBS_STAT = {}


def body_putdown(arm, tcp_g, st0):
    """round 12: give a body-held mug back to the table where it was taken when its hang cannot go on (home() with the
    mug in hand dropped it: the next look found it lying, 'toppled')"""
    try:
        if robo.state().arm(arm).gripper < 0.008:
            return False
        cur = np.array(robo.state().arm(arm).tcp_pos)
        hi = max(cur[2], tcp_g[2] + 0.09)
        mv(arm, [cur[0], cur[1] - 0.05, hi], gripper=robo.CLOSE, path='line')
        pose = dict(pitch=st0.pitch, yaw=st0.yaw, roll=st0.roll)
        m = mv(arm, [tcp_g[0], tcp_g[1], tcp_g[2] + 0.09], gripper=robo.CLOSE, **pose)
        if not m.reached or m.blocked:
            return False
        down = mv(arm, tcp_g + [0, 0, 0.004], gripper=robo.CLOSE, path='line', **pose)
        if down.ik_error or down.dist_to_target_m > 0.008 or down.orientation_error_deg > 4.0:
            return False
        grip(arm, robo.OPEN)
        mv(arm, np.array(robo.state().arm(arm).tcp_pos) + [0, 0, 0.06], gripper=robo.OPEN, path='line')
        return True
    except Exception as e:
        say(' putdown error', repr(e)[:60])
        return False


def observe_at_station(holder, stn, Hs_pred, hp, hyaw, groll, psi, side, hole_g, geo):
    """round 10: v10's side view plus one more try when it fails. Opening not found / rejected (a light mug against
    the light wall, or the opening hidden): the holder steps back out of view, the observer looks again from a pose
    with a steeper pitch (table behind the handle). View / station unreachable or the observer blocked: the same
    measurement at a second station moved towards the middle of the table (the reading is in the gripper frame, so
    any station works)."""
    r, ok, why, pused = observe_once(holder, stn, Hs_pred, hp, hyaw, groll, psi, side, hole_g, geo, OBS_POSES)
    OBS_STAT[why] = OBS_STAT.get(why, 0) + 1
    if r is not None or STEPS[0] > STEP_LIM[0] - 230:
        return r, ok
    yv = np.array([-math.sin(psi), math.cos(psi), 0.0])
    if why in ('noopen', 'reject', 'noblob') and ok:
        cur = np.array(robo.state().arm(holder).tcp_pos)
        mo = mv(holder, cur - 0.12 * yv + [0, 0, 0.08], gripper=robo.CLOSE, path='line')
        if mo.ik_error:
            return None, ok
        poses = tuple(q for q in ((30, 0.22), (15, 0.24), (30, 0.26), (15, 0.21), (45, 0.22)) if q[0] != pused) + \
            tuple(q for q in ((0, 0.24), (0, 0.21)) if q[0] != pused)
        r2, ok2, why2, _ = observe_once(holder, stn, Hs_pred, hp, hyaw, groll, psi, side, hole_g, geo, poses)
        OBS_STAT['2' + why2] = OBS_STAT.get('2' + why2, 0) + 1
        return r2, ok2
    if why in ('viewun', 'stun', 'blocked'):
        sx = stn[0]
        dx = -math.copysign(min(0.08, abs(sx)), sx)
        sh = np.array([dx, -0.05, 0.0])
        cur = np.array(robo.state().arm(holder).tcp_pos)
        mv(holder, cur - 0.12 * yv + [0, 0, 0.08], gripper=robo.CLOSE, path='line')
        r2, ok2, why2, _ = observe_once(holder, stn + sh, Hs_pred + sh, hp, hyaw, groll, psi, side, hole_g, geo, OBS_POSES)
        OBS_STAT['S' + why2] = OBS_STAT.get('S' + why2, 0) + 1
        if r2 is None and not ok2:
            return None, ok
        return r2, ok2
    return None, ok


def observe_once(holder, stn, Hs_pred, hp, hyaw, groll, psi, side, hole_g, geo, poses):
    """the other arm looks along the rack's x' axis at the station (handle plane face on): one image before the held
    mug arrives, one after; the changed pixels are the mug (and the holding gripper); the enclosed unchanged region
    nearest the predicted opening is the handle opening. Its centroid's ray meets the handle plane (through the grasp
    point, normal = closing axis). Returns (measured opening or None, holder reached the station)."""
    other = 'right' if holder == 'left' else 'left'
    cam = 'cam_%s_wrist' % other
    h = side * np.array([math.cos(psi), math.sin(psi), 0.0])
    Y = math.degrees(math.atan2(-h[0], h[1]))
    grip(other, robo.OPEN, opening=0.8)
    got = None
    blocked = False
    for p, D in poses:
        if True:
            a30 = math.radians(p + 30)
            v = np.array([math.cos(a30) * h[0], math.cos(a30) * h[1], -math.sin(a30)])
            R = rot(p, Y, 0.0)
            tcp = Hs_pred - D * v + 0.0601 * R[:, 0] - 0.0509 * R[:, 2]
            m = mv(other, tcp, pitch=p, yaw=Y, roll=0, gripper=robo.KEEP)
            if getattr(m, 'blocked', False) and not m.ik_error:
                blocked = True          # round 10: the observer ran into something (the holder): stop at once
                break
            if m.ik_error or m.dist_to_target_m > 0.02 or m.orientation_error_deg > 8:
                continue
            got = (p, D)
            break
        if got:
            break
    def back_off():
        cur_o = np.array(robo.state().arm(other).tcp_pos)
        mv(other, cur_o + [0, 0, 0.05], gripper=robo.KEEP, path='line')
        ho = robo.home(other)
        STEPS[0] += ho.steps_used
    if not got:
        say(' obs: view %s' % ('blocked' if blocked else 'unreachable'))
        back_off()
        ms = mv(holder, stn, pitch=hp, yaw=hyaw, roll=groll, gripper=robo.CLOSE)
        return None, not ms.ik_error, 'blocked' if blocked else 'viewun', None
    imA = robo.image(cam).astype(np.int16)
    ms = mv(holder, stn, pitch=hp, yaw=hyaw, roll=groll, gripper=robo.CLOSE)
    if ms.ik_error:
        say(' obs: station unreachable')
        back_off()
        return None, False, 'stun', got[0]
    K, E = cam_mats(cam)
    imB = robo.image(cam).astype(np.int16)
    ss = robo.state().arm(holder)
    tcp_s = np.array(ss.tcp_pos)
    Rs = rot(ss.pitch, ss.yaw, ss.roll)
    Hs = tcp_s + Rs @ hole_g
    back_off()
    uv, d = project(K, E, np.array([Hs]))
    if d[0] < 0.02:
        return None, True, 'behind', got[0]
    pu, pv = float(uv[0, 0]), float(uv[0, 1])
    diff = np.abs(imB - imA).max(2)
    yy, xx = np.mgrid[0:480, 0:640]
    dist = float(np.linalg.norm(Hs - E[:3, 3]))
    exp_a = geo['hole_w'] * geo['hole_h'] * (K[0, 0] / dist) ** 2 * 0.85
    cand = None
    best = None
    for thr, kc in ((22, 3), (22, 5), (14, 3), (14, 5), (35, 3), (22, 7)):
        ch = (diff > thr).astype(np.uint8)
        ch = cv2.morphologyEx(ch, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        ch = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, np.ones((kc, kc), np.uint8))
        nn, lab, st, ce = cv2.connectedComponentsWithStats(ch)
        best = None
        for k in range(1, nn):
            if st[k][4] < 500:
                continue
            msk = lab == k
            dd = np.min(np.hypot(xx[msk] - pu, yy[msk] - pv))
            if best is None or dd < best[0]:
                best = (dd, k, st[k][4])
        if best is None:
            continue
        blob = (lab == best[1]).astype(np.uint8)
        inv = (1 - blob).astype(np.uint8)
        n2, lab2, st2, ce2 = cv2.connectedComponentsWithStats(inv, connectivity=4)
        for k in range(1, n2):
            x, y, w, hh, a = st2[k]
            if x == 0 or y == 0 or x + w >= 640 or y + hh >= 480:
                continue
            if a < 0.2 * exp_a or a > 3.0 * exp_a:
                continue
            dd = math.hypot(ce2[k][0] - pu, ce2[k][1] - pv)
            if dd > 90:
                continue
            if cand is None or dd < cand[0]:
                cand = (dd, k, a, ce2[k][0], ce2[k][1], thr, kc)
        if cand is not None:
            break
    if best is None:
        say(' obs: no changed blob')
        return None, True, 'noblob', got[0]
    say(' obs p%d D%.2f pred (%.0f,%.0f) blob %d px, exp opening %d px%s' % (got[0], got[1], pu, pv, best[2], exp_a,
        '' if cand is None else ' (thr %d close %d)' % (cand[5], cand[6])))
    if cand is None:
        say(' obs: no opening found')
        return None, True, 'noopen', got[0]
    dd, k, a, col, row = cand[:5]
    d3 = np.array([(col + 0.5 - K[0, 2]) / K[0, 0], -(row + 0.5 - K[1, 2]) / K[1, 1], -1.0]) @ E[:3, :3].T
    o = E[:3, 3]
    n = Rs[:, 1]
    den = float(np.dot(d3, n))
    if abs(den) < 1e-3:
        return None, True, 'den', got[0]
    t = float(np.dot(tcp_s - o, n)) / den
    P = o + t * d3
    say(' obs opening px (%.0f,%.0f) area %d off-pred %.0fpx -> %s (model %s, d %.1f mm)' % (
        col, row, a, dd, f3(P), f3(Hs), 1000 * np.linalg.norm(P - Hs)))
    if np.linalg.norm(P - Hs) > 0.035:
        return None, True, 'reject', got[0]
    return (P, tcp_s, Rs), True, 'ok', got[0]


RIM = dict(inset=0.0025, below=0.022, open0=0.40, pitch=45, lift=0.10, aim_up=0.005, lower=0.015, open1=0.45)


def hang_rim45(arm, mug, tv, geo, best, Hm, hold, side, level, move_to_xy=None):
    hx, hy, psi = hold
    is14 = geo['p14'] > 0.5
    ybias = -30.0 if is14 else 0.0
    th = tv['th']
    thd = math.degrees(th)
    cx, cy = geo['cx'], geo['cy']
    top = TABLE_Z + geo['H']
    rr = geo['rim_r'] - RIM['inset']
    zg = top - RIM['below']
    # pinch side: the body must end on the pole's side of the gripper (left peg: the wall at handle + 90 deg)
    sd = side if move_to_xy is None else (-1 if arm == 'left' else 1)
    az = th - sd * math.pi / 2
    P = np.array([cx + rr * math.cos(az), cy + rr * math.sin(az)])
    gyaw = wrap(thd - 90.0)                      # pointing heading = the handle direction
    grip(arm, robo.OPEN, opening=RIM['open0'])   # below 0.9: no half-turn swap of the fingers
    got = None
    for pitch in (90, 80, 70):
        m1 = mv(arm, [P[0], P[1], zg + 0.07], pitch=pitch, yaw=gyaw, roll=0, gripper=robo.KEEP)
        if m1.ik_error or m1.dist_to_target_m > 0.015:
            continue
        m2 = mv(arm, [P[0], P[1], zg], gripper=robo.KEEP, path='line')
        if m2.ik_error:
            continue
        got = (pitch, m2)
        break
    if not got:
        grip(arm, robo.OPEN)
        return 'reach'
    pitch, m2 = got
    g = grip(arm, robo.CLOSE)
    st = robo.state().arm(arm)
    say(' rim45 p%d yaw%.0f(%.0f) at %s blk=%s d=%.3f -> hold=%s w=%s' % (
        pitch, st.yaw, gyaw, f3(st.tcp_pos), m2.blocked, m2.dist_to_target_m, g.holding,
        None if g.width_m is None else round(g.width_m, 4)))
    if not g.holding or not (0.003 <= (g.width_m or 0) <= 0.03):
        grip(arm, robo.OPEN)
        mv(arm, np.array(st.tcp_pos) + [0, 0, 0.06], gripper=robo.OPEN, path='line')
        return 'nohold'
    tcp_g = np.array(st.tcp_pos)
    Rg = rot(st.pitch, st.yaw, st.roll)
    groll = st.roll
    hole_w = np.array([cx + geo['hole_dx'] * math.cos(th), cy + geo['hole_dx'] * math.sin(th), TABLE_Z + geo['hole_z']])
    hole_g = Rg.T @ (hole_w - tcp_g)
    lifted = False
    for dz in (RIM['lift'], 0.07, 0.05):
        m3 = mv(arm, tcp_g + [0, 0, dz], gripper=robo.CLOSE, path='line')
        if not m3.ik_error:
            lifted = True
            break
    if not lifted:
        m3 = mv(arm, tcp_g + [0, -0.03, 0.08], pitch=RIM['pitch'], yaw=st.yaw, roll=groll, gripper=robo.CLOSE)
        if m3.ik_error:
            grip(arm, robo.OPEN)
            mv(arm, tcp_g + [0, 0, 0.05], gripper=robo.OPEN, path='line')
            return 'reach'
    st2 = robo.state().arm(arm)
    if st2.gripper < 0.006:
        say(' rim45 lost after lift', round(st2.gripper, 3))
        grip(arm, robo.OPEN)
        return 'lost'
    if move_to_xy is not None:
        off = tcp_g[:2] - np.array([cx, cy])
        high = st2.tcp_pos[2]
        low = tcp_g[2] + 0.004
        pose = dict(pitch=st.pitch, yaw=st.yaw, roll=st.roll)
        center = np.array(move_to_xy)
        spots = [center]
        if STEPS[0] <= STEP_LIM[0] - 90:
            K, E = cam_mats('cam_head')
            for offset in ((-0.03 if arm == 'right' else 0.03, 0.0), (0.0, 0.03)):
                spot = center + offset
                if relocation_clear(K, E, spot, geo['rim_r']):
                    spots.append(spot)
        for spot in spots:
            if STEPS[0] > STEP_LIM[0] - 90:
                break
            if robo.state().arm(arm).gripper < 0.006:
                return 'lost'
            cur = np.array(robo.state().arm(arm).tcp_pos)
            if cur[2] < high - 0.008:
                lift = mv(arm, [cur[0], cur[1], high], gripper=robo.CLOSE, path='line')
                if lift.ik_error or lift.blocked or lift.dist_to_target_m > 0.008:
                    break
            tgt = spot + off
            travel = mv(arm, [*tgt, high], gripper=robo.CLOSE, **pose)
            if travel.ik_error or travel.blocked or travel.dist_to_target_m > 0.012 or travel.orientation_error_deg > 8.0:
                continue
            if robo.state().arm(arm).gripper < 0.006:
                return 'lost'
            descent = mv(arm, [*tgt, low], gripper=robo.CLOSE, path='line', **pose)
            if descent.ik_error or descent.dist_to_target_m > 0.008 or descent.orientation_error_deg > 4.0:
                continue
            if robo.state().arm(arm).gripper < 0.006:
                return 'lost'
            grip(arm, robo.OPEN, opening=RIM['open0'])
            mv(arm, np.array(robo.state().arm(arm).tcp_pos) + [0, 0, 0.07], gripper=robo.KEEP, path='line')
            MOVED_TO[0] = tuple(np.array(descent.final_xyz[:2]) - off)
            mug['relocated'] = True
            return 'moved'
        if body_putdown(arm, tcp_g, st):
            return 'hreach'
        return 'lost' if robo.state().arm(arm).gripper < 0.006 else 'relocation-held'
    hyaw = wrap(st2.yaw + wrap(math.degrees(psi) + 90.0 + ybias - thd))
    if lifted:
        mt = mv(arm, st2.tcp_pos, gripper=robo.CLOSE, pitch=st2.pitch, yaw=hyaw, roll=groll, path='line')
        if mt.ik_error:
            say(' rim45 turn unreachable')
    hp = RIM['pitch']
    Rh = rot(hp, hyaw, groll)
    off = Rh @ hole_g
    r_pre = Hm['tip_r'] + 0.03
    r_ins = Hm['tip_r'] - 0.025
    up = np.array([0, 0, RIM['aim_up']])
    pre = peg_point(Hm, hold, side, level, r_pre) - off + up
    ins = peg_point(Hm, hold, side, level, r_ins) - off + up
    yv = np.array([-math.sin(psi), math.cos(psi), 0.0])
    xv = np.array([math.cos(psi), math.sin(psi), 0.0])
    cur = np.array(robo.state().arm(arm).tcp_pos)
    way = pre + [0, 0, 0.03] - 0.03 * yv
    for wp in (np.array([0.5 * (cur[0] + way[0]), min(cur[1], way[1]) - 0.02, max(cur[2], way[2]) + 0.02]), way):
        # a pinch holds by friction only: follow lines (no joint swings) while carrying
        m4 = mv(arm, wp, pitch=hp, yaw=hyaw, roll=groll, gripper=robo.CLOSE, path='line')
        if m4.ik_error:
            m4 = mv(arm, wp, pitch=hp, yaw=hyaw, roll=groll, gripper=robo.CLOSE)
        if m4.ik_error:
            say(' rim45 way unreachable', f3(wp), m4.ik_error[:50])
            return 'hreach'
    m5 = mv(arm, pre, gripper=robo.CLOSE, path='line')
    st3 = robo.state().arm(arm)
    if st3.gripper < 0.006:
        say(' rim45 lost in carry', round(st3.gripper, 3))
        grip(arm, robo.OPEN)
        return 'lost'
    for k, dz in enumerate((0.0, 0.006, -0.006)):
        if k > 0:
            mv(arm, pre + [0, 0, dz], gripper=robo.CLOSE, path='line')
        m6 = mv(arm, ins + [0, 0, dz], gripper=robo.CLOSE, path='line')
        say(' rim45 insert yaw%.0f %s reached=%s blk=%s d=%.3f' % (hyaw, f3(ins + [0, 0, dz]), m6.reached, m6.blocked,
                                                                  m6.dist_to_target_m))
        if m6.reached and not m6.blocked:
            ins = ins + [0, 0, dz]
            break
    else:
        mv(arm, pre + [0, 0, 0.03], gripper=robo.CLOSE, path='line')
        return 'insert-blocked'
    mv(arm, ins - [0, 0, RIM['lower']], gripper=robo.CLOSE, path='line')
    grip(arm, robo.OPEN, opening=RIM['open1'])
    cur = np.array(robo.state().arm(arm).tcp_pos)
    back = cur - 0.14 * Rh[:, 0] + 0.05 * side * xv
    m8 = mv(arm, back, gripper=robo.KEEP, path='line')
    if m8.ik_error:
        mv(arm, cur + [0, -0.08, 0.06], gripper=robo.KEEP)
    return 'done'


Y14 = dict(opts=((40, 15), (30, 15), (50, 15), (40, 30), (30, 30), (50, 30)), r_ins=0.05, aim=0.0, lower=0.015,
           open1=0.45, back=0.14)


YPEG = [True]          # the front y-peg is free


YPEG_USED = [False]    # set by hang_one when it took the y-peg path for this mug


def quat_R(q):
    w, x, y, z = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def ypeg_point(Hm, hold, r):
    hx, hy, psi = hold
    a = psi - 0.5 * math.pi
    return np.array([hx + r * math.cos(a), hy + r * math.sin(a), Hm['mid'] - (Hm['tip_r'] - r) * TAN22])


def hang_y14(arm, mug, tv, geo, Hm, hold):
    hx, hy, psi = hold
    th = tv['th']
    thd = math.degrees(th)
    cx, cy = geo['cx'], geo['cy']
    top = TABLE_Z + geo['H']
    rr = geo['rim_r'] - RIM['inset']
    zg = top - RIM['below']
    az = th - math.pi / 2
    P = np.array([cx + rr * math.cos(az), cy + rr * math.sin(az)])
    gyaw = wrap(thd - 90.0)                      # pointing heading = the handle direction
    grip(arm, robo.OPEN, opening=RIM['open0'])   # below 0.9: no half-turn swap of the fingers
    got = None
    for pitch in (90, 80, 70):
        m1 = mv(arm, [P[0], P[1], zg + 0.07], pitch=pitch, yaw=gyaw, roll=0, gripper=robo.KEEP)
        if m1.ik_error or m1.dist_to_target_m > 0.015:
            continue
        m2 = mv(arm, [P[0], P[1], zg], gripper=robo.KEEP, path='line')
        if m2.ik_error:
            continue
        got = (pitch, m2)
        break
    if not got:
        grip(arm, robo.OPEN)
        return 'reach'
    pitch, m2 = got
    g = grip(arm, robo.CLOSE)
    st = robo.state().arm(arm)
    say(' y14 p%d yaw%.0f(%.0f) at %s blk=%s d=%.3f -> hold=%s w=%s' % (
        pitch, st.yaw, gyaw, f3(st.tcp_pos), m2.blocked, m2.dist_to_target_m, g.holding,
        None if g.width_m is None else round(g.width_m, 4)))
    if not g.holding or not (0.003 <= (g.width_m or 0) <= 0.03):
        grip(arm, robo.OPEN)
        mv(arm, np.array(st.tcp_pos) + [0, 0, 0.06], gripper=robo.OPEN, path='line')
        return 'nohold'
    tcp_g = np.array(st.tcp_pos)
    Rg = quat_R(st.eef_quat)
    hole_w = np.array([cx + geo['hole_dx'] * math.cos(th), cy + geo['hole_dx'] * math.sin(th), TABLE_Z + geo['hole_z']])
    hole_g = Rg.T @ (hole_w - tcp_g)
    say(' y14 hole_g %s' % f3(hole_g))

    def put_back():
        mv(arm, tcp_g + [0, 0, 0.06], pitch=st.pitch, yaw=st.yaw, roll=st.roll, gripper=robo.CLOSE, path='line')
        mv(arm, tcp_g + [0, 0, 0.004], gripper=robo.CLOSE, path='line')
        grip(arm, robo.OPEN, opening=RIM['open0'])
        mv(arm, np.array(robo.state().arm(arm).tcp_pos) + [0, 0, 0.06], gripper=robo.KEEP, path='line')

    if hole_g[1] < 0.01:
        # the fingers took the half-turned pose: the body would end on the far side of the gripper, against the pole
        say(' y14 swapped grasp (closing comp %.3f): put back' % hole_g[1])
        grip(arm, robo.OPEN, opening=RIM['open0'])
        mv(arm, tcp_g + [0, 0, 0.06], gripper=robo.KEEP, path='line')
        return 'reach'
    lifted = False
    for dz in (RIM['lift'], 0.07, 0.05):
        m3 = mv(arm, tcp_g + [0, 0, dz], gripper=robo.CLOSE, path='line')
        if not m3.ik_error:
            lifted = True
            break
    st2 = robo.state().arm(arm)
    if not lifted or st2.gripper < 0.006:
        say(' y14 lift failed / lost', lifted, round(st2.gripper, 3))
        grip(arm, robo.OPEN)
        return 'lost' if lifted else 'reach'
    yv = np.array([-math.sin(psi), math.cos(psi), 0.0])
    psid = math.degrees(psi)
    plan = None
    for p, b in Y14['opts']:
        hyaw = wrap(psid + b - 90.0)
        Rh = rot(p, hyaw, 0.0)
        off = Rh @ hole_g
        up = np.array([0, 0, Y14['aim']])
        pre = ypeg_point(Hm, hold, Hm['tip_r'] + 0.03) - off + up
        ins = ypeg_point(Hm, hold, Y14['r_ins']) - off + up
        way = pre + [0, 0, 0.03] - 0.03 * yv
        # turn at pitch 90 first (yaw only), then tilt while carrying
        cur = np.array(robo.state().arm(arm).tcp_pos)
        mt = mv(arm, cur, gripper=robo.CLOSE, pitch=90, yaw=wrap(hyaw), roll=0, path='line')
        if mt.ik_error:
            say(' y14 turn p%d b%d unreachable' % (p, b))
            continue
        mid = np.array([0.5 * (cur[0] + way[0]), min(cur[1], way[1]) - 0.02, max(cur[2], way[2]) + 0.02])
        ok = True
        for alts in ((mid, mid - [0, 0, 0.05], None), (way, pre + [0, 0, 0.012], pre)):
            done_ = False
            for wp in alts:
                if wp is None:
                    done_ = True
                    break
                m4 = mv(arm, wp, pitch=p, yaw=hyaw, roll=0, gripper=robo.CLOSE, path='line')
                if m4.ik_error:
                    m4 = mv(arm, wp, pitch=p, yaw=hyaw, roll=0, gripper=robo.CLOSE)
                if not m4.ik_error:
                    done_ = True
                    break
            if not done_:
                ok = False
                break
        if not ok:
            say(' y14 way p%d b%d unreachable' % (p, b))
            continue
        m5 = mv(arm, pre, pitch=p, yaw=hyaw, roll=0, gripper=robo.CLOSE, path='line')
        if m5.ik_error:
            say(' y14 pre p%d b%d unreachable' % (p, b))
            continue
        plan = (p, b, hyaw, Rh, pre, ins)
        break
    if plan is None:
        say(' y14 no carry option reachable: put back')
        put_back()
        return 'hreach'
    p, b, hyaw, Rh, pre, ins = plan
    st3 = robo.state().arm(arm)
    if st3.gripper < 0.006:
        say(' y14 lost in carry', round(st3.gripper, 3))
        grip(arm, robo.OPEN)
        return 'lost'
    say(' y14 carry p%d b%+d at %s (pre %s)' % (p, b, f3(st3.tcp_pos), f3(pre)))
    for k, dz in enumerate((0.0, 0.006, -0.006)):
        if k > 0:
            mv(arm, pre + [0, 0, dz], gripper=robo.CLOSE, path='line')
        m6 = mv(arm, ins + [0, 0, dz], gripper=robo.CLOSE, path='line')
        say(' y14 insert %s reached=%s blk=%s d=%.3f' % (f3(ins + [0, 0, dz]), m6.reached, m6.blocked,
                                                        m6.dist_to_target_m))
        if m6.reached and not m6.blocked:
            ins = ins + [0, 0, dz]
            break
    else:
        mv(arm, pre + [0, 0, 0.03], gripper=robo.CLOSE, path='line')
        put_back()
        return 'insert-blocked'
    mv(arm, ins - [0, 0, Y14['lower']], gripper=robo.CLOSE, path='line')
    grip(arm, robo.OPEN, opening=Y14['open1'])
    cur = np.array(robo.state().arm(arm).tcp_pos)
    back = cur - Y14['back'] * Rh[:, 0] - 0.05 * yv
    m8 = mv(arm, back, gripper=robo.KEEP, path='line')
    if m8.ik_error:
        mv(arm, cur + [0, -0.08, 0.06], gripper=robo.KEEP)
    return 'done'


STEP_LIM = [700]


PROBE = [False]


MOVED_TO = [None]


KNOWN_REF = [None]


TURN = [False]


ALT_OK = [0]


ALT_PEGS = [[]]


LEVEL_USED = [None]


def peg_occupied(peg, im_ref, hold, Hm):
    """a hung mug's body sits below and in front of its peg: compare that region with the step-0 head image"""
    side, level = peg
    K, E = cam_mats('cam_head')
    im = robo.image('cam_head').astype(np.int16)
    ref = im_ref.astype(np.int16)
    hx, hy, psi = hold
    yv = np.array([-math.sin(psi), math.cos(psi), 0.0])
    P = []
    for rr in (Hm['tip_r'] - 0.035, Hm['tip_r'] - 0.015):
        b = peg_point(Hm, hold, side, level, rr)
        for dz in (-0.03, -0.05):
            for dy in (-0.015, -0.035):
                P.append(b + dy * yv + np.array([0, 0, dz]))
    uv, d = project(K, E, np.array(P))
    diffs = []
    for (cc, rr_), dd in zip(uv, d):
        c, r = int(round(cc)), int(round(rr_))
        if dd < 0.05 or not (3 <= c < 637 and 3 <= r < 477):
            continue
        diffs.append(float(np.abs(im[r - 2:r + 3, c - 2:c + 3] - ref[r - 2:r + 3, c - 2:c + 3]).max(2).mean()))
    v = float(np.mean(diffs)) if diffs else 99.0
    say(' peg %s%s change %.0f' % ('L' if side < 0 else 'R', level[0], v))
    return v


def ypeg_occupied(im_ref, hold, Hm):
    """round 13: a model 14 on the front y-peg hangs below it, in front of the pole: compare that region with step 0"""
    K, E = cam_mats('cam_head')
    im = robo.image('cam_head').astype(np.int16)
    ref = im_ref.astype(np.int16)
    hx, hy, psi = hold
    xv = np.array([math.cos(psi), math.sin(psi), 0.0])
    P = []
    for rr in (0.035, 0.055):
        b = ypeg_point(Hm, hold, rr)
        for dz in (-0.03, -0.05):
            for dx in (-0.015, 0.015):
                P.append(b + dx * xv + np.array([0, 0, dz]))
    uv, d = project(K, E, np.array(P))
    diffs = []
    for (cc, rr_), dd in zip(uv, d):
        c, r = int(round(cc)), int(round(rr_))
        if dd < 0.05 or not (3 <= c < 637 and 3 <= r < 477):
            continue
        diffs.append(float(np.abs(im[r - 2:r + 3, c - 2:c + 3] - ref[r - 2:r + 3, c - 2:c + 3]).max(2).mean()))
    v = float(np.mean(diffs)) if diffs else 99.0
    say(' peg Y change %.0f' % v)
    return v


def arms_aside():
    for arm, x in (('left', -0.30), ('right', 0.30)):
        mv(arm, [x, -0.40, 1.10], pitch=0, yaw=0, gripper=robo.OPEN)


