# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0; see licenses/PyRUA-Lean.LICENSE.
# Modified by ActWeave: extracted composable functions; task orchestration excluded.
# Source: PyRUA_RSI/programs/fasten_screws.py at e754cf43c822b91f4728777a78071fa4e012c371.

import cv2


TZ = 0.765


NUT_H = 0.0191


NUT_TOP = TZ + NUT_H


ZMID = {'bolt': TZ + 0.0263, 'nut': TZ + 0.0096}


COLOURS = ['red', 'blue', 'yellow', 'pink', 'white']


OPEN, CLOSE, KEEP = robo.OPEN, robo.CLOSE, robo.KEEP


SUM = []


STEP = [0]


def say(*a):
    print(*a)


def summ(*a):
    s = ' '.join(str(x) for x in a)
    SUM.append(s)
    print(s)


def f3(p):
    return '(%.4f,%.4f,%.4f)' % (p[0], p[1], p[2])


def f2(p):
    return '(%.4f,%.4f)' % (p[0], p[1])


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def cam(camera):
    m = robo.camera_meta(camera)
    return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


def ray(K, T, r, c):
    d = np.array([(c - K[0, 2]) / K[0, 0], -(r - K[1, 2]) / K[1, 1], -1.0])
    d = T[:3, :3] @ d
    return T[:3, 3].copy(), d / np.linalg.norm(d)


def ray_z(K, T, r, c, z):
    o, d = ray(K, T, r, c)
    return o + d * ((z - o[2]) / d[2])


def project(K, T, p):
    pc = T[:3, :3].T @ (np.asarray(p, float) - T[:3, 3])
    dd = -pc[2]
    return (K[1, 2] - K[1, 1] * pc[1] / dd, K[0, 2] + K[0, 0] * pc[0] / dd)


def cmasks(img):
    I = img.astype(np.int16)
    R, G, B = I[..., 0], I[..., 1], I[..., 2]
    mx = np.maximum(np.maximum(R, G), B)
    mn = np.minimum(np.minimum(R, G), B)
    m = {
        'red': (R > 110) & (R - G > 80) & (R - B > 80),
        'blue': (B > 90) & (B - R > 50) & (B - G > 50),
        'yellow': (R > 120) & (G > 100) & (G - B > 70) & (R - B > 80) & (np.abs(R - G) < 70),
        'pink': (R > 140) & (B > 140) & (R - G > 15) & (B - G > 15) & (np.abs(R - B) < 60),
        'white': (mn > 150) & (mx - mn < 22),
    }
    # pale violet highlights look white: drop white pixels next to violet ones
    pk = cv2.dilate(m['pink'].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    m['white'] = m['white'] & ~pk
    return m


def blobs(mask, min_area=20):
    m = mask.astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in stats[i]]
        if a < min_area:
            continue
        out.append(dict(area=a, box=(x, y, w, h), cen=(float(cents[i][1]), float(cents[i][0])), lab=i))
    return out, lab


def in_obj_region(x, y):
    return -0.49 <= x <= 0.49 and -0.29 <= y <= -0.01


def in_bolt_region(x, y):
    return 0.125 <= abs(x) <= 0.375 and -0.222 <= y <= -0.128


def arm_pixels(K, T):
    """Image points along both grippers (tcp .. eef) for masking the robot's own white parts."""
    st = robo.state()
    pts = []
    for a in ('left', 'right'):
        s = st.arm(a)
        p0 = np.array(s.tcp_pos, float)
        p1 = np.array(s.eef_pos, float)
        for t in np.linspace(-0.15, 1.3, 12):
            p = p0 + t * (p1 - p0)
            try:
                pts.append(project(K, T, p))
            except Exception:
                pass
    return pts


def head_detect(tag, home_pose):
    img = robo.image('cam_head')
    K, T = cam('cam_head')
    ms = cmasks(img)
    roi = np.zeros(img.shape[:2], bool)
    roi[178:352, 25:615] = True
    apx = [] if home_pose else arm_pixels(K, T)
    found = {}
    for c in COLOURS:
        bl, lab = blobs(ms[c] & roi, 20)
        good = []
        for b in bl:
            r, cc = b['cen']
            x, y, w, h = b['box']
            if c == 'white':
                if home_pose:
                    if (cc < 155 or cc > 485) and 245 <= r <= 318:
                        continue
                else:
                    if any(math.hypot(r - pr, cc - pc) < 28 for pr, pc in apx):
                        continue
            pn = ray_z(K, T, r, cc, ZMID['nut'])
            pb = ray_z(K, T, r, cc, ZMID['bolt'])
            if not in_obj_region(pn[0], pn[1]):
                continue
            ri, ci = int(round(r)), int(round(cc))
            solid = bool(lab[min(max(ri, 0), 479), min(max(ci, 0), 639)] == b['lab'])
            b.update(dict(xyn=(float(pn[0]), float(pn[1])), xyb=(float(pb[0]), float(pb[1])), solid=solid,
                          hpx=h, wpx=w, src=tag))
            good.append(b)
        good.sort(key=lambda b: -b['area'])
        found[c] = good
    return found


def sam_locate(prompts, camera='cam_head', box=None, hmin=None, hmax=None):
    """Try several prompts; accept a result whose centroid lies in `box` (x,y,w,h, image px) when given."""
    best = None
    for p in prompts:
        try:
            r = robo.locate(p, camera)
        except Exception as e:
            say('  locate err', p, repr(e)[:80])
            continue
        if not r.found or r.center_xyz is None:
            continue
        if box is not None:
            rr, cc = r.centroid
            x, y, w, h = box
            if not (x - 4 <= cc <= x + w + 4 and y - 4 <= rr <= y + h + 4):
                continue
        if hmin is not None and r.views >= 2 and r.height_m is not None and r.height_m < hmin:
            continue
        if hmax is not None and r.views >= 2 and r.height_m is not None and r.height_m > hmax:
            continue
        key = (r.views, r.score or 0)
        if best is None or key > best[0]:
            best = (key, r, p)
    return None if best is None else (best[1], best[2])


def merge_rounds(f1, f2):
    """Per colour: blobs of the raised-arms image, plus home-image blobs not seen there."""
    out = {}
    for c in COLOURS:
        lst = list(f2[c])
        for b in f1[c]:
            r, cc = b['cen']
            # the home grippers' corners of the head image are seen clear in the second image
            if (cc < 155 or cc > 485) and 245 <= r <= 322:
                continue
            if all(dist(b['xyn'], o['xyn']) > 0.03 for o in lst):
                lst.append(b)
        lst.sort(key=lambda b: -b['area'])
        out[c] = lst
    return out


def classify(found):
    tot = {c: sum(b['area'] for b in found[c][:2]) for c in COLOURS}
    present = [c for c in sorted(COLOURS, key=lambda c: -tot[c]) if tot[c] >= 60][:3]
    out = {}
    for c in present:
        cand = [b for b in found[c] if b['area'] >= 40][:3] or found[c][:1]

        def bscore(b):
            s = 0.0
            if in_bolt_region(*b['xyb']):
                s += 3.0
            s += 0.2 * (b['hpx'] - 21)
            s += 0.6 if b['solid'] else -0.6
            if b.get('h') is not None:
                s += 4.0 if b['h'] >= 0.03 else -4.0
            return s
        # SAM3 height of each candidate (views >= 2 only)
        for b in cand:
            res = sam_locate(['%s bolt' % c, '%s nut' % c], box=b['box']) if b['src'] == 'look' else None
            b['h'] = None
            if res is not None and res[0].views >= 2 and res[0].height_m is not None:
                b['h'] = float(res[0].height_m)
                b['sam'] = (float(res[0].center_xyz[0]), float(res[0].center_xyz[1]))
        cs = sorted(cand, key=bscore, reverse=True)
        bolt = cs[0] if (in_bolt_region(*cs[0]['xyb']) or (cs[0].get('h') or 0) >= 0.03) else None
        nut = None
        rest = [b for b in cs if b is not bolt and not (bolt is not None and dist(b['xyn'], bolt['xyn']) < 0.03)]
        if rest:
            # the nut is the biggest remaining blob of the colour (small blobs are reflections or fragments)
            nut = max(rest, key=lambda b: b['area'])
        if bolt is None and len(cs) == 1:
            nut = cs[0]
        out[c] = {'bolt': bolt, 'nut': nut}
    return present, out


def wrist_nut_xy(arm, colour, guess_xy):
    camname = 'cam_%s_wrist' % arm
    img = robo.image(camname)
    K, T = cam(camname)
    ms = cmasks(img)
    bl, lab = blobs(ms[colour], 200)
    if not bl:
        return None, 'no blob'
    pr, pc = project(K, T, [guess_xy[0], guess_xy[1], NUT_TOP])
    best = None
    for b in bl:
        d = math.hypot(b['cen'][0] - pr, b['cen'][1] - pc)
        if best is None or d < best[0]:
            best = (d, b)
    d, b = best
    if d > 120:
        return None, 'blob far %.0f px' % d
    m = (lab == b['lab']).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cn = max(cnts, key=cv2.contourArea)
    fill = np.zeros_like(m)
    cv2.drawContours(fill, [cn], -1, 1, -1)
    ys, xs = np.nonzero(fill)
    r, c = float(ys.mean()), float(xs.mean())
    p = ray_z(K, T, r, c, TZ + 0.012)
    return (float(p[0]), float(p[1])), 'blob a=%d d=%.0f' % (int(fill.sum()), d)


def mv(arm, xyz, pitch=90.0, yaw=None, grip=KEEP, path='line', tag=''):
    m = robo.move_to([float(xyz[0]), float(xyz[1]), float(xyz[2])], arm=arm, gripper=grip, pitch=pitch,
                     yaw=None if yaw is None else float(yaw), path=path)
    if (not m.reached) or m.blocked or m.ik_error:
        say('  mv[%s] %s t=%s yaw=%s -> f=%s y=%.0f R=%d B=%d s=%d ik=%s' % (
            tag, arm, f3(xyz), None if yaw is None else round(yaw), f3(m.final_xyz), m.yaw, m.reached,
            m.blocked, m.steps_used, (m.ik_error or '')[:50]))
    return m


def grip(arm, cmd, opening=None):
    if opening is None:
        g = robo.set_gripper(arm, cmd)
    else:
        g = robo.set_gripper(arm, cmd, opening=float(opening))
    if g.step is not None:
        STEP[0] = g.step
    return g


def mv_held(arm, xyz, yaw=None, tag=''):
    m = mv(arm, xyz, yaw=yaw, grip=CLOSE, path='line', tag=tag)
    if m.ik_error:
        m = mv(arm, xyz, yaw=yaw, grip=CLOSE, path='auto', tag=tag + '-auto')
    return m


def tcp(arm):
    return np.array(robo.state().arm(arm).tcp_pos, float)


def other(arm):
    return 'right' if arm == 'left' else 'left'


def go_home(arm):
    if robo.state().arm(arm).gripper < 0.95:
        grip(arm, OPEN)
    for _ in range(2):
        h = robo.home(arm)
        if h.reached:
            return True
    return False


def grasp_yaws(xy, others):
    """Grasp yaws closing across the nut's flats, yaw 0 first unless a neighbour is close to a finger."""
    cands = []
    for yaw in (0.0, 60.0, 120.0):
        u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
        clear = 1.0
        for o in others:
            for s in (-1, 1):
                fp = np.array(xy) + s * 0.034 * u
                clear = min(clear, float(np.linalg.norm(fp - np.array(o))) - 0.021)
        cands.append((min(clear, 0.010), -yaw if yaw == 0.0 else -yaw - 1.0, yaw, clear))
    cands.sort(reverse=True)
    return [(c[2], c[3]) for c in cands]


def pick_nut(arm, colour, xy, others):
    """Grasp the nut at xy with `arm`.  Returns (ok, grasp_xy, nut_xy, yaw, moved)."""
    grip(arm, OPEN, opening=0.5)
    moved = False
    for yaw, clear in grasp_yaws(xy, others):
        m = mv(arm, [xy[0], xy[1], 0.865], yaw=yaw, path='auto', tag='above-nut')
        if m.steps_used > 0:
            moved = True
        if not m.reached or m.ik_error:
            continue
        nxy, why = wrist_nut_xy(arm, colour, xy)
        if nxy is None or dist(nxy, xy) > 0.03:
            say('  wrist refine failed:', why, nxy)
            nxy = xy
        elif dist(nxy, xy) > 0.004:
            mv(arm, [nxy[0], nxy[1], 0.865], yaw=yaw, tag='re-above')
            n2, why2 = wrist_nut_xy(arm, colour, nxy)
            if n2 is not None and dist(n2, nxy) < 0.01:
                nxy = n2
        m = mv(arm, [nxy[0], nxy[1], 0.782], yaw=yaw, tag='grasp-down')
        if m.ik_error:
            continue
        g = grip(arm, CLOSE)
        ok = g.holding and g.width_m is not None and 0.028 <= g.width_m <= 0.046
        say('  grasp %s %s nut %s yaw=%.0f w=%s step=%s' % (arm, colour, f2(nxy), yaw, g.width_m, STEP[0]))
        if not ok:
            grip(arm, OPEN, opening=0.5)
            mv(arm, [nxy[0], nxy[1], 0.87], tag='up')
            return False, None, nxy, yaw, True
        gt = tcp(arm)
        mv(arm, [gt[0], gt[1], 0.875], grip=CLOSE, tag='lift')
        return True, (float(gt[0]), float(gt[1])), nxy, yaw, True
    return False, None, None, None, moved


def place_on_table(arm, xy):
    mv_held(arm, [xy[0], xy[1], 0.875], yaw=0.0, tag='to-H')
    mv(arm, [xy[0], xy[1], 0.787], grip=CLOSE, tag='H-down')
    grip(arm, OPEN)
    mv(arm, [xy[0], xy[1], 0.875], tag='H-up')


def turn_down(arm, x, y, yaw0, z0, z1, yaw1=-170.0, step=45.0):
    """Turn clockwise (yaw decreasing) from yaw0 to yaw1 while going down from z0 to z1.  Returns the last yaw."""
    n = max(1, int(math.ceil((yaw0 - yaw1) / step)))
    yl = yaw0
    for i in range(1, n + 1):
        yw = yaw0 + (yaw1 - yaw0) * i / n
        z = z0 + (z1 - z0) * i / n
        m = mv(arm, [x, y, z], yaw=yw, grip=CLOSE, tag='turn')
        if m.ik_error:
            break
        yl = float(m.yaw)
    return yl


def rotate_to(arm, xyz, yaw_from, yaw_to, grip_cmd=KEEP, tag='rot'):
    """Turn the wrist in place in steps of at most 90 deg (a line move takes the short way round)."""
    n = max(1, int(math.ceil(abs(yaw_to - yaw_from) / 90.0)))
    m = None
    for i in range(1, n + 1):
        yw = yaw_from + (yaw_to - yaw_from) * i / n
        m = mv(arm, xyz, yaw=yw, grip=grip_cmd, tag=tag)
        if m.ik_error:
            break
    return m


def thread(arm, colour, bolt_xy, grasp_xy, nut_xy, yaw0):
    bx, by = bolt_xy
    dx, dy = nut_xy[0] - grasp_xy[0], nut_xy[1] - grasp_xy[1]
    u = np.array([math.cos(math.radians(yaw0)), math.sin(math.radians(yaw0))])
    v = np.array([-u[1], u[0]])
    off = (dx * v[0] + dy * v[1]) * v
    if np.linalg.norm(off) > 0.006:
        off = off / np.linalg.norm(off) * 0.006
    tx, ty = bx - off[0], by - off[1]
    mv_held(arm, [tx, ty, 0.875], yaw=yaw0, tag='to-bolt')
    mv(arm, [tx, ty, 0.845], grip=CLOSE, tag='bolt-down')
    m = mv(arm, [tx, ty, 0.826], grip=CLOSE, tag='contact')
    zc = float(m.final_xyz[2])
    yl = turn_down(arm, tx, ty, yaw0, 0.822, 0.797)
    mp = mv(arm, [tx, ty, 0.786], grip=CLOSE, tag='push')
    zp = float(mp.final_xyz[2])
    info = 'contact=%.4f push=%.4f yaw=%.0f' % (zc, zp, yl)
    grip(arm, OPEN, opening=0.6)
    mv(arm, [tx, ty, 0.855], tag='release-up')
    tops = []
    for k in range(3):
        grip(arm, OPEN, opening=0.248)
        mv(arm, [bx, by, 0.855], tag='tap-above')
        m = mv(arm, [bx, by, 0.795], tag='tap')
        tops.append(float(m.final_xyz[2]) - 0.013)
        mv(arm, [bx, by, 0.855], tag='tap-up')
        if k == 2:
            break
        grip(arm, CLOSE)
        m = mv(arm, [bx, by, 0.786], grip=CLOSE, tag='push-closed')
        tops.append(float(m.final_xyz[2]) - 0.013)
        grip(arm, OPEN, opening=0.6)
        mv(arm, [bx, by, 0.855], tag='up')
    info += ' | taps ' + ' '.join('%.4f' % t for t in tops)
    grip(arm, OPEN)
    mv(arm, [bx, by, 0.87], tag='final-up')
    return info, zp


