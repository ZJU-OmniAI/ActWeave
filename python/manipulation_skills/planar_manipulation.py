# Copyright 2026 ActWeave Contributors.
# Portions adapted from PyRUA-Lean / PyRUA-RSI (Apache-2.0); see THIRD_PARTY_NOTICE
# and licenses/PyRUA-Lean.LICENSE.
"""2D tabletop polygon pose fitting, single- and dual-object planar reposing, straightedge alignment, and single/bimanual tabletop pushing."""

import math
import time

import cv2
import numpy as np
from ._common import wrap180


def _build_single_polygon_align(robo, emit, inputs):
    print = emit
    TABLE_Z = 0.765


    T_TOP = 0.780                      # the T block is 15 mm thick


    T_POLY = np.array([(-0.04, -0.03), (-0.02, -0.03), (-0.02, -0.01), (0.04, -0.01), (0.04, 0.01),
                       (-0.02, 0.01), (-0.02, 0.03), (-0.04, 0.03)])


    PAD_POLY = np.array([(-0.042, -0.034), (-0.022, -0.034), (-0.022, -0.01), (0.042, -0.01), (0.042, 0.01),
                         (-0.022, 0.01), (-0.022, 0.034), (-0.042, 0.034)])


    T_CENTROID_X = -0.010              # area centroid of the T outline (local x)


    PAD_CENTROID_X = -0.0116


    def cam_of(name):
        m = robo.camera_meta(name)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def project(K, E, P):
        """world points (N,3) -> continuous image coords (col, row); pixel (r, c) covers [r, r+1) x [c, c+1)."""
        loc = (np.asarray(P, float) - E[:3, 3]) @ E[:3, :3]
        d = -loc[:, 2]
        return np.stack([K[0, 0] * loc[:, 0] / d + K[0, 2], -K[1, 1] * loc[:, 1] / d + K[1, 2]], 1)


    def on_plane(K, E, rows, cols, z):
        rows = np.asarray(rows, float) + 0.5
        cols = np.asarray(cols, float) + 0.5
        d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(len(rows))], 1) @ E[:3, :3].T
        s = (z - E[2, 3]) / d[:, 2]
        return E[:2, 3][None, :] + d[:, :2] * s[:, None]


    def place(poly, x, y, phi):
        c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
        return np.stack([x + c * poly[:, 0] - s * poly[:, 1], y + s * poly[:, 0] + c * poly[:, 1]], 1)


    def render(K, E, poly, pose, zs, box, ss):
        """coverage (0..1 per pixel of box) of the prism with outline poly at pose, between heights zs."""
        r0, r1, c0, c1 = box
        can = np.zeros(((r1 - r0) * ss, (c1 - c0) * ss), np.uint8)
        xy = place(poly, *pose)
        rings = []
        for z in zs:
            p = project(K, E, np.c_[xy, np.full(len(xy), z)])
            q = (p - [c0, r0]) * ss - 0.5
            rings.append(q)
            cv2.fillPoly(can, [np.round(q * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        if len(zs) > 1:
            a, b = rings[0], rings[-1]
            n = len(xy)
            for i in range(n):
                j = (i + 1) % n
                quad = np.array([a[i], a[j], b[j], b[i]])
                cv2.fillPoly(can, [np.round(quad * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        return can.reshape(r1 - r0, ss, c1 - c0, ss).mean(axis=(1, 3))


    def colour_masks(im):
        im = im.astype(np.int16)
        r, g, b = im[..., 0], im[..., 1], im[..., 2]
        sat = im.max(2) - im.min(2)
        mean = im.mean(2)
        red = (r > 120) & (r - g > 85) & (r - b > 60)
        blue = (b > 195) & (b - np.maximum(r, g) > 85)
        robot = (mean < 40) & (sat < 30)            # the arms' black parts: neither object nor table
        return red, blue, robot


    def solidity(m):
        pts = cv2.findNonZero(m.astype(np.uint8))
        if pts is None or len(pts) < 5:
            return 0.0
        hull = cv2.convexHull(pts)
        return float(m.sum()) / max(cv2.contourArea(hull) + 0.5 * cv2.arcLength(hull, True) + 1.0, 1.0)


    def t_regions(K, E, im, min_px):
        im16 = im.astype(np.int16)
        r, g, b = im16[..., 0], im16[..., 1], im16[..., 2]
        mx = np.maximum(r, g)
        red = (r > 120) & (r - g > 85) & (r - b > 60)
        blue = (b > 195) & (b - mx > 85)
        loose = (b > 90) & (b - mx > 40) & (b * 10 > 13 * mx)
        out = []
        for k, sm in enumerate((red, blue)):
            for m, area, (cr, cc) in components(sm, min_px):
                if k == 1:
                    px = math.sqrt(px_area_m2(K, E, cr, cc, T_TOP))
                    band = int(min(25, max(2, round(0.010 / px))))
                    near = cv2.dilate(m.astype(np.uint8), np.ones((2 * band + 1, 2 * band + 1), np.uint8)).astype(bool)
                    far = cv2.dilate(m.astype(np.uint8), np.ones((4 * band + 1, 4 * band + 1), np.uint8)).astype(bool) & ~near
                    if far.any() and loose[far].mean() < 0.15:
                        m = m | (loose & near)
                        n2, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
                        if n2 > 2:      # keep the part that holds the strict component
                            keep = np.unique(lab[sm & m])
                            m = np.isin(lab, keep[keep > 0])
                out.append((m, int(m.sum()), (cr, cc)))
        return out


    def px_area_m2(K, E, r, c, z):
        p = on_plane(K, E, np.array([r, r + 1, r]), np.array([c, c, c + 1]), z)
        a, b = p[1] - p[0], p[2] - p[0]
        return abs(a[0] * b[1] - a[1] * b[0])


    def pad_regions(K, E, im, exclude, tol=10, step=4):
        """uniform regions (flood fill, fixed range) of the pad's size on the work area of the table"""
        H, W = im.shape[:2]
        corners = np.array([[x, y, TABLE_Z] for x, y in ((-0.52, -0.31), (0.52, -0.31), (0.52, -0.04), (-0.52, -0.04))])
        q = project(K, E, corners)
        roi = np.zeros((H, W), np.uint8)
        cv2.fillPoly(roi, [np.round(q).astype(np.int32)], 1)
        roi = roi.astype(bool) & ~exclude
        sm = cv2.GaussianBlur(np.ascontiguousarray(im).astype(np.uint8), (3, 3), 0)
        done = np.zeros((H + 2, W + 2), np.uint8)
        out = []
        flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (1 << 8)
        rr, cc = np.nonzero(roi[::step, ::step])
        for r, c in zip(rr * step, cc * step):
            if done[r + 1, c + 1]:
                continue
            m = np.zeros((H + 2, W + 2), np.uint8)
            n, _, _, rect = cv2.floodFill(sm, m, (int(c), int(r)), (0, 0, 0), (tol,) * 3, (tol,) * 3, flags)
            done |= m
            if n < 60 or n > 6000:
                continue
            x0, y0, w, h = rect
            if w > 120 or h > 90:
                continue
            reg = cv2.dilate(m[1:-1, 1:-1], np.ones((3, 3), np.uint8)).astype(bool)
            if not 0.45 < solidity(reg) < 0.85:
                continue
            ys, xs = np.nonzero(reg)
            cr, ccen = ys.mean(), xs.mean()
            area = n * px_area_m2(K, E, cr, ccen, TABLE_Z)
            if not (0.6 * 0.00264 < area < 1.6 * 0.00264):
                continue
            xy = on_plane(K, E, ys, xs, TABLE_Z)
            sd = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(xy.T)), 0.0))
            dev = abs(math.log(max(sd[0], 1e-6) / 0.01473)) + abs(math.log(max(sd[1], 1e-6) / 0.02502))
            if dev > 0.6:
                continue
            out.append((reg, int(reg.sum()), (cr, ccen), dev))
        out.sort(key=lambda t: t[3])
        return [o[:3] for o in out[:12]]


    def search(K, E, poly, zs, obs, known, box, ss, starts, stages):
        """best (iou, x, y, phi) over the starts, refined by stages of (step_xy, step_phi, n_xy, n_phi)."""
        def iou(pose):
            cov = render(K, E, poly, pose, zs, box, ss)
            return float((cov * obs * known).sum()) / max(float((np.maximum(cov, obs) * known).sum()), 1e-6)
        best = None
        for st in starts:
            x0, y0, p0 = st[1:]
            for (dxy, dph, nxy, nph) in stages:
                cand = []
                for ph in p0 + dph * np.arange(-nph, nph + 1):
                    for dx in dxy * np.arange(-nxy, nxy + 1):
                        for dy in dxy * np.arange(-nxy, nxy + 1):
                            cand.append((iou((x0 + dx, y0 + dy, ph)), x0 + dx, y0 + dy, ph))
                cur = max(cand)
                x0, y0, p0 = cur[1:]
            if best is None or cur[0] > best[0]:
                best = cur
        return best


    def components(mask, min_px):
        n, lab, st, ce = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        return [(lab == i, int(st[i, cv2.CC_STAT_AREA]), (ce[i][1], ce[i][0])) for i in range(1, n)
                if st[i, cv2.CC_STAT_AREA] >= min_px]


    def fit_shape(K, E, im, which, near=None, down=1, max_dist=0.08, exclude=None):
        """Fit the T block ('T') or the pad ('pad') in one image.  near: expected world xy (or None).
        Returns dict(iou, x, y, phi, px) or None."""
        if down > 1:
            h, w = im.shape[0] // down, im.shape[1] // down
            im = im[:h * down, :w * down].reshape(h, down, w, down, 3).mean(axis=(1, 3))
            K = K.copy(); K[0, 0] /= down; K[1, 1] /= down; K[0, 2] /= down; K[1, 2] /= down
        red, blue, robot = colour_masks(im)
        free = ~robot
        if which == 'T':
            poly, zs, zmid, cx_loc, min_px = T_POLY, [TABLE_Z, T_TOP], T_TOP - 0.004, T_CENTROID_X, 40
            regions = t_regions(K, E, im, max(10, min_px // down ** 2))
        else:
            poly, zs, zmid, cx_loc, min_px = PAD_POLY, [TABLE_Z], TABLE_Z, PAD_CENTROID_X, 60
            excl = robot.copy()
            if exclude is not None:
                excl |= exclude
            regions = pad_regions(K, E, im, excl, step=max(2, 4 // down))

            im16 = im.astype(np.int16)
            gray = ((im16.max(2) - im16.min(2)) < 28) & (im16.mean(2) > 95) & (im16.mean(2) < 215) & ~excl
            regions = regions + components(gray, max(15, min_px // down ** 2))
        cands = []
        for m, area, (cr, cc) in regions:
            rr, cc_ = np.nonzero(m)
            xy = on_plane(K, E, rr, cc_, zmid)
            c = xy.mean(0)
            if near is not None and math.hypot(c[0] - near[0], c[1] - near[1]) > max_dist:
                continue
            if which == 'pad' and not (-0.55 < c[0] < 0.55 and -0.33 < c[1] < -0.03):
                continue
            ext = xy.max(0) - xy.min(0)
            if ext.max() > 0.16 or ext.max() < 0.035:
                continue
            if not 0.4 < solidity(m) < 0.9:
                continue
            cands.append((area, m, rr, cc_, c))
        if not cands:
            return None
        out = None
        for area, m, rr, cc_, c in (cands[:16] if which == 'pad' else sorted(cands, key=lambda t: -t[0])[:8]):
            H, W = m.shape
            pad = max(6, int(0.15 * max(rr.max() - rr.min(), cc_.max() - cc_.min())))
            box = (max(rr.min() - pad, 0), min(rr.max() + pad + 1, H), max(cc_.min() - pad, 0), min(cc_.max() + pad + 1, W))
            r0, r1, c0, c1 = box
            obs = m[r0:r1, c0:c1].astype(float)
            known = free[r0:r1, c0:c1].astype(float)
            ss = 4 if (r1 - r0) * (c1 - c0) < 9000 else 2
            starts = []
            for ph in range(0, 360, 15):
                u = (math.cos(math.radians(ph)), math.sin(math.radians(ph)))
                starts.append((0, c[0] - cx_loc * u[0], c[1] - cx_loc * u[1], float(ph)))
            coarse = [search(K, E, poly, zs, obs, known, box, ss, [s], [(0.004, 7.5, 2, 1)]) for s in starts]
            coarse.sort(reverse=True)
            best = search(K, E, poly, zs, obs, known, box, ss, coarse[:3],
                          [(0.002, 2.5, 2, 2), (0.001, 1.0, 1, 2), (0.0005, 0.4, 1, 1)])
            model_px = float(render(K, E, poly, best[1:], zs, box, ss).sum())
            ratio = area / max(model_px, 1.0)
            if not 0.45 < ratio < 1.8:
                continue
            if out is None or best[0] > out['iou']:
                out = {'iou': best[0], 'x': best[1], 'y': best[2], 'phi': wrap180(best[3]), 'px': int(area),
                       'ratio': round(ratio, 2)}
        return out


    def t_silhouette(K, E, T, shape, grow=7):
        cov = render(K, E, T_POLY, (T['x'], T['y'], T['phi']), [TABLE_Z, T_TOP], (0, shape[0], 0, shape[1]), 1)
        return cv2.dilate((cov > 0.0).astype(np.uint8), np.ones((grow, grow), np.uint8)).astype(bool)


    def see(which, camera='cam_head', near=None, down=1, max_dist=0.08):
        K, E = cam_of(camera)
        im = robo.image(camera)
        return fit_shape(K, E, im, which, near=near, down=down, max_dist=max_dist)


    S_STEM = 0.006          # grasp point: on the stem, this far from the T's origin towards the stem tip


    Z_ABOVE = 0.86          # hover height of the grasp point (wrist camera looks down on the T)


    Z_GRIP = 0.782          # grasp height (fingertips ~6 mm above the table; arrives ~2.5 mm higher)


    BASE_X = {'left': -0.30, 'right': 0.30}


    STEPS = [0]


    def say(*a):
        print(*a)


    def see_pad(T, camera='cam_head'):
        K, E = cam_of(camera)
        im = robo.image(camera)
        ex = t_silhouette(K, E, T, im.shape[:2]) if T is not None else None
        return fit_shape(K, E, im, 'pad', exclude=ex)


    def see_T_head():
        T = see('T')
        if T is not None and T['iou'] >= 0.85:
            return T
        # several T-like things, or a poor fit: let SAM3 say which one is the block
        best = None
        for prompt in ('blue T-shaped block', 'red T-shaped block', 'T-shaped block'):
            try:
                L = robo.locate(prompt)
            except Exception:
                continue
            if L.found and L.center_xyz is not None and (L.score or 0) > 0.5 and (best is None or L.score > best.score):
                best = L
        if best is not None:
            T2 = see('T', near=(best.center_xyz[0], best.center_xyz[1]), max_dist=0.05)
            if T2 is not None and (T is None or T2['iou'] > T['iou'] - 0.05):
                return T2
        return T


    def used(r):
        try:
            STEPS[0] += int(r.steps_used)
        except Exception:
            pass
        return r


    def unit(phi):
        return np.array([math.cos(math.radians(phi)), math.sin(math.radians(phi))])


    def j1_deg(arm, x, y):
        return math.degrees(math.atan2(-(x - BASE_X[arm]), y + 0.45))


    def fmt(T):
        return None if T is None else '(%.4f, %.4f, %.1f iou %.2f)' % (T['x'], T['y'], T['phi'], T['iou'])


    def pose_err(T, P):
        return math.hypot(T['x'] - P['x'], T['y'] - P['y']) * 1000.0, abs(wrap180(T['phi'] - P['phi']))


    def move(arm, xyz, **kw):
        m = used(robo.move_to([float(v) for v in xyz], arm=arm, **kw))
        if not m.reached:
            say('  move %s %s -> reached False d=%.4f ik=%s blocked=%s' % (arm, np.round(xyz, 3), m.dist_to_target_m, m.ik_error, m.blocked))
        return m


    def wrist(arm):
        return 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'


    def grasp_options(arm, T, goal):
        """(cost, g0, delta) for the two finger assignments and the two ways round."""
        delta = wrap180(goal['phi'] - T['phi'])
        s0 = np.array([T['x'], T['y']]) + S_STEM * unit(T['phi'])
        s1 = np.array([goal['x'], goal['y']]) + S_STEM * unit(goal['phi'])
        out = []
        for k in (90.0, -90.0):
            g0 = wrap180(T['phi'] + k)
            for d in (delta, delta - 360.0 if delta > 0 else delta + 360.0):
                ja = wrap180(j1_deg(arm, *s0) - g0)
                jb = ja + (j1_deg(arm, *s1) - j1_deg(arm, *s0)) - d
                worst = max(abs(ja), abs(jb))
                if worst <= 168.0:
                    out.append((worst / 10.0 + abs(d), g0, d))
        return sorted(out)


    def look_T(arm, near, high=False):
        W = None
        try:
            W = see('T', camera=wrist(arm), near=near, down=2)
        except Exception as e:
            say('  wrist fit error', repr(e)[:80])
        if W is not None and W['iou'] < 0.75:
            W = None
        return W


    def segment(arm, T, goal, tag):
        """Grasp the T's stem with arm, carry it to goal (x, y, phi), release, look again.
        Returns the T as seen from above after the release (or None)."""
        opts = grasp_options(arm, T, goal)
        if not opts:
            say(tag, 'no grasp option')
            return None
        _, g0, d = opts[0]
        k = wrap180(g0 - T['phi'])
        s0 = np.array([T['x'], T['y']]) + S_STEM * unit(T['phi'])
        used(robo.set_gripper(arm, robo.OPEN, opening=0.6))
        m = move(arm, [s0[0], s0[1], Z_ABOVE], pitch=90, yaw=g0, path='auto')
        if not m.reached and len(opts) > 1:
            _, g0, d = opts[1]
            k = wrap180(g0 - T['phi'])
            m = move(arm, [s0[0], s0[1], Z_ABOVE], pitch=90, yaw=g0, path='auto')
        if not m.reached:
            return None
        W = look_T(arm, (T['x'], T['y']))
        if W is not None and math.hypot(W['x'] - T['x'], W['y'] - T['y']) < 0.03 and abs(wrap180(W['phi'] - T['phi'])) < 20:
            T = W
            d = d + wrap180(wrap180(goal['phi'] - T['phi']) - wrap180(d))
            g0 = wrap180(T['phi'] + k)
            s0 = np.array([T['x'], T['y']]) + S_STEM * unit(T['phi'])
            move(arm, [s0[0], s0[1], Z_ABOVE], pitch=90, yaw=g0, path='line')
        say(tag, arm, 'T', fmt(T), 'goal (%.4f, %.4f, %.1f)' % (goal['x'], goal['y'], goal['phi']), 'g0 %.1f turn %.1f' % (g0, d))
        m = move(arm, [s0[0], s0[1], Z_GRIP], path='line')
        if not m.reached and m.dist_to_target_m > 0.012:
            used(robo.set_gripper(arm, robo.OPEN))
            move(arm, [s0[0], s0[1], Z_ABOVE], gripper=robo.OPEN, path='line')
            return None
        gr = used(robo.set_gripper(arm, robo.CLOSE))
        if not gr.holding or not (0.012 < (gr.width_m or 0) < 0.03):
            say(tag, 'grasp failed', gr.opening, gr.width_m)
            used(robo.set_gripper(arm, robo.OPEN))
            move(arm, [s0[0], s0[1], Z_ABOVE], gripper=robo.OPEN, path='line')
            return look_T(arm, (T['x'], T['y']))
        s_now = np.array(robo.state().arm(arm).tcp_pos[:2])
        rel = np.array([T['x'], T['y']]) - s_now
        # after the close the stem's centre line passes through the grasp point: keep the along-stem offset
        u = unit(T['phi'])
        rel = (rel @ u) * u
        gc = np.array([goal['x'], goal['y']])
        ang = math.radians(d)
        Rm = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        s1 = gc - Rm @ rel
        dist = float(np.linalg.norm(s1 - s_now))
        n = max(1, int(math.ceil(max(dist / 0.04, abs(d) / 20.0))))
        ok = True
        for i in range(1, n + 1):
            f = i / n
            a = math.radians(d * f)
            Ri = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            c_i = np.array([T['x'], T['y']]) * (1 - f) + gc * f
            s_i = c_i - Ri @ rel
            m = move(arm, [s_i[0], s_i[1], Z_GRIP], gripper=robo.CLOSE, pitch=90, yaw=g0 + d * f, path='line')
            if not m.reached and (m.ik_error or m.dist_to_target_m > 0.015):
                ok = False
                break
        # release: take the squeeze off, open FULLY (a partly open gripper can still drag or lift the T
        # with its fingertips), then lift straight up with the gripper commanded open
        st = robo.state().arm(arm)
        used(robo.set_gripper(arm, robo.OPEN, opening=min(1.0, st.gripper + 0.012)))
        used(robo.set_gripper(arm, robo.OPEN))
        tcp = robo.state().arm(arm).tcp_pos
        move(arm, [tcp[0], tcp[1], Z_ABOVE], gripper=robo.OPEN, path='line')
        W = look_T(arm, (goal['x'], goal['y']) if ok else (tcp[0], tcp[1]))
        say(tag, 'after release', fmt(W), 'carried ok' if ok else 'carry stopped')
        return W


    def clear_arm(arm):
        st = robo.state().arm(arm)
        if st.gripper < 0.9:
            used(robo.set_gripper(arm, robo.OPEN))
        if st.tcp_pos[2] < Z_ABOVE - 0.01:
            move(arm, [st.tcp_pos[0], st.tcp_pos[1], Z_ABOVE], gripper=robo.OPEN, path='line')
        for _ in range(3):
            h = used(robo.home(arm))
            if h.reached or h.truncated:
                break
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'object_top_z': (lambda: T_TOP),
        'object_polygon': (lambda: T_POLY),
        'target_polygon': (lambda: PAD_POLY),
        'object_centroid_x': (lambda: T_CENTROID_X),
        'stem_offset': (lambda: S_STEM),
        'grasp_z': (lambda: Z_GRIP),
        'approach_z': (lambda: Z_ABOVE),
        'step_count': (lambda: STEPS),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_detect_target_pad = see_pad
    _fn_detect_target_pad.__name__ = 'detect_target_pad'
    _fn_detect_target_pad.__doc__ = 'Detect the target planar pad pose in a camera view excluding object T.'
    _fn_detect_polygon_head = see_T_head
    _fn_detect_polygon_head.__name__ = 'detect_polygon_head'
    _fn_detect_polygon_head.__doc__ = 'Detect a single tabletop polygon block pose from the head view.'
    _fn_fit_polygon = fit_shape
    _fn_fit_polygon.__name__ = 'fit_polygon'
    _fn_fit_polygon.__doc__ = 'Fit a polygon block or target pad silhouette in one RGB image.'
    _fn_pose_error = pose_err
    _fn_pose_error.__name__ = 'pose_error'
    _fn_pose_error.__doc__ = 'Compute planar translation (m) and heading (deg) error between T and goal P.'
    _fn_repose_grasp_options = grasp_options
    _fn_repose_grasp_options.__name__ = 'repose_grasp_options'
    _fn_repose_grasp_options.__doc__ = 'Rank grasp finger assignments and rotation directions from T to goal.'
    _fn_repose_segment = segment
    _fn_repose_segment.__name__ = 'repose_segment'
    _fn_repose_segment.__doc__ = 'Grasp a polygon block across its stem, move to goal (x, y, phi), release, and re-check.'
    _fn_clear_arm = clear_arm
    _fn_clear_arm.__name__ = 'clear_arm'
    _fn_clear_arm.__doc__ = 'Move an arm clear of the head camera view.'
    return {'queries': {'workspace_info': workspace_info, 'detect_target_pad': _fn_detect_target_pad, 'detect_polygon_head': _fn_detect_polygon_head, 'fit_polygon': _fn_fit_polygon, 'pose_error': _fn_pose_error, 'repose_grasp_options': _fn_repose_grasp_options}, 'actions': {'repose_segment': _fn_repose_segment, 'clear_arm': _fn_clear_arm}, 'values': _value_getters}


def _build_dual_polygon_swap(robo, emit, inputs):
    print = emit
    TABLE_Z = 0.765


    T_TOP = 0.780


    T_POLY = np.array([(-0.04, -0.03), (-0.02, -0.03), (-0.02, -0.01), (0.04, -0.01), (0.04, 0.01),
                       (-0.02, 0.01), (-0.02, 0.03), (-0.04, 0.03)])


    T_CENTROID_X = -0.010


    def say(*a):
        print(*a)


    def cam_of(name):
        m = robo.camera_meta(name)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def project(K, E, P):
        loc = (np.asarray(P, float) - E[:3, 3]) @ E[:3, :3]
        d = -loc[:, 2]
        return np.stack([K[0, 0] * loc[:, 0] / d + K[0, 2], -K[1, 1] * loc[:, 1] / d + K[1, 2]], 1)


    def on_plane(K, E, rows, cols, z):
        rows = np.asarray(rows, float) + 0.5
        cols = np.asarray(cols, float) + 0.5
        d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(len(rows))], 1) @ E[:3, :3].T
        s = (z - E[2, 3]) / d[:, 2]
        return E[:2, 3][None, :] + d[:, :2] * s[:, None]


    def place(poly, x, y, phi):
        c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
        return np.stack([x + c * poly[:, 0] - s * poly[:, 1], y + s * poly[:, 0] + c * poly[:, 1]], 1)


    def render(K, E, poly, pose, zs, box, ss):
        r0, r1, c0, c1 = box
        can = np.zeros(((r1 - r0) * ss, (c1 - c0) * ss), np.uint8)
        xy = place(poly, *pose)
        rings = []
        for z in zs:
            p = project(K, E, np.c_[xy, np.full(len(xy), z)])
            q = (p - [c0, r0]) * ss - 0.5
            rings.append(q)
            cv2.fillPoly(can, [np.round(q * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        if len(zs) > 1:
            a, b = rings[0], rings[-1]
            n = len(xy)
            for i in range(n):
                j = (i + 1) % n
                quad = np.array([a[i], a[j], b[j], b[i]])
                cv2.fillPoly(can, [np.round(quad * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        return can.reshape(r1 - r0, ss, c1 - c0, ss).mean(axis=(1, 3))


    def solidity(m):
        pts = cv2.findNonZero(m.astype(np.uint8))
        if pts is None or len(pts) < 5:
            return 0.0
        hull = cv2.convexHull(pts)
        return float(m.sum()) / max(cv2.contourArea(hull) + 0.5 * cv2.arcLength(hull, True) + 1.0, 1.0)


    def px_area_m2(K, E, r, c, z):
        p = on_plane(K, E, np.array([r, r + 1, r]), np.array([c, c, c + 1]), z)
        a, b = p[1] - p[0], p[2] - p[0]
        return abs(a[0] * b[1] - a[1] * b[0])


    def components(mask, min_px):
        n, lab, st, ce = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        return [(lab == i, int(st[i, cv2.CC_STAT_AREA]), (ce[i][1], ce[i][0])) for i in range(1, n)
                if st[i, cv2.CC_STAT_AREA] >= min_px]


    def colour_regions(K, E, im, colour, min_px):
        im16 = im.astype(np.int16)
        r, g, b = im16[..., 0], im16[..., 1], im16[..., 2]
        mx = np.maximum(r, g)
        out = []
        if colour == 'red':
            sm = (r > 120) & (r - g > 85) & (r - b > 60)
            return components(sm, min_px)
        sm = (b > 195) & (b - mx > 85)
        loose = (b > 90) & (b - mx > 40) & (b * 10 > 13 * mx)
        for m, area, (cr, cc) in components(sm, min_px):
            px = math.sqrt(px_area_m2(K, E, cr, cc, T_TOP))
            band = int(min(25, max(2, round(0.010 / px))))
            near = cv2.dilate(m.astype(np.uint8), np.ones((2 * band + 1, 2 * band + 1), np.uint8)).astype(bool)
            far = cv2.dilate(m.astype(np.uint8), np.ones((4 * band + 1, 4 * band + 1), np.uint8)).astype(bool) & ~near
            if far.any() and loose[far].mean() < 0.15:
                m = m | (loose & near)
                n2, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
                if n2 > 2:
                    keep = np.unique(lab[sm & m])
                    m = np.isin(lab, keep[keep > 0])
            out.append((m, int(m.sum()), (cr, cc)))
        return out


    def search(K, E, poly, zs, obs, known, box, ss, starts, stages):
        def iou(pose):
            cov = render(K, E, poly, pose, zs, box, ss)
            return float((cov * obs * known).sum()) / max(float((np.maximum(cov, obs) * known).sum()), 1e-6)
        best = None
        for st in starts:
            x0, y0, p0 = st[1:]
            cur = None
            for (dxy, dph, nxy, nph) in stages:
                cand = []
                for ph in p0 + dph * np.arange(-nph, nph + 1):
                    for dx in dxy * np.arange(-nxy, nxy + 1):
                        for dy in dxy * np.arange(-nxy, nxy + 1):
                            cand.append((iou((x0 + dx, y0 + dy, ph)), x0 + dx, y0 + dy, ph))
                cur = max(cand)
                x0, y0, p0 = cur[1:]
            if best is None or cur[0] > best[0]:
                best = cur
        return best


    def fit_T(camera, colour, near=None, max_dist=0.08, down=1):
        """Fit the T of one colour in the current image of camera.  Returns dict(iou, x, y, phi, px) or None."""
        K, E = cam_of(camera)
        im = robo.image(camera)
        if down > 1:
            h, w = im.shape[0] // down, im.shape[1] // down
            im = im[:h * down, :w * down].reshape(h, down, w, down, 3).mean(axis=(1, 3))
            K = K.copy(); K[0, 0] /= down; K[1, 1] /= down; K[0, 2] /= down; K[1, 2] /= down
        im16 = np.asarray(im).astype(np.int16)
        free = ~((im16.mean(2) < 40) & ((im16.max(2) - im16.min(2)) < 30))
        zs, zmid = [TABLE_Z, T_TOP], T_TOP - 0.004
        regions = colour_regions(K, E, im, colour, max(10, 40 // down ** 2))
        cands = []
        for m, area, (cr, cc) in regions:
            rr, cc_ = np.nonzero(m)
            xy = on_plane(K, E, rr, cc_, zmid)
            c = xy.mean(0)
            if near is not None and math.hypot(c[0] - near[0], c[1] - near[1]) > max_dist:
                continue
            if not (-0.45 < c[0] < 0.45 and -0.40 < c[1] < 0.05):
                continue
            ext = xy.max(0) - xy.min(0)
            if ext.max() > 0.16 or ext.max() < 0.03:
                continue
            if not 0.4 < solidity(m) < 0.9:
                continue
            cands.append((area, m, rr, cc_, c))
        if not cands:
            return None
        out = None
        for area, m, rr, cc_, c in sorted(cands, key=lambda t: -t[0])[:3]:
            H, W = m.shape
            pad = max(6, int(0.15 * max(rr.max() - rr.min(), cc_.max() - cc_.min())))
            box = (max(rr.min() - pad, 0), min(rr.max() + pad + 1, H), max(cc_.min() - pad, 0), min(cc_.max() + pad + 1, W))
            r0, r1, c0, c1 = box
            obs = m[r0:r1, c0:c1].astype(float)
            known = free[r0:r1, c0:c1].astype(float)
            ss = 4 if (r1 - r0) * (c1 - c0) < 9000 else 2
            starts = []
            for ph in range(0, 360, 15):
                u = (math.cos(math.radians(ph)), math.sin(math.radians(ph)))
                starts.append((0, c[0] - T_CENTROID_X * u[0], c[1] - T_CENTROID_X * u[1], float(ph)))
            coarse = [search(K, E, T_POLY, zs, obs, known, box, ss, [s], [(0.004, 7.5, 2, 1)]) for s in starts]
            coarse.sort(reverse=True)
            best = search(K, E, T_POLY, zs, obs, known, box, ss, coarse[:3],
                          [(0.002, 2.5, 2, 2), (0.001, 1.0, 1, 2), (0.0005, 0.4, 1, 1)])
            model_px = float(render(K, E, T_POLY, best[1:], zs, box, ss).sum())
            ratio = area / max(model_px, 1.0)
            if not 0.45 < ratio < 1.8:
                continue
            if out is None or best[0] > out['iou']:
                out = {'iou': best[0], 'x': best[1], 'y': best[2], 'phi': wrap180(best[3]), 'px': int(area),
                       'ratio': round(ratio, 2)}
        return out


    S_STEM = 0.006          # grasp point on the stem, this far from the T's origin towards the stem tip


    Z_GRIP = 0.782          # grasp / put-down height of the grasp point (arrives ~2.5 mm higher)


    Z_LOOKS = (0.86, 0.845, 0.83, 0.815)   # hover heights for a wrist look (the first one the arm reaches)


    Z_CARRY = 0.835         # carry height (T bottom ~3 cm above the other T's top)


    GRASP_OPEN = 0.45       # 5.1 cm between the fingers before a grasp (stem 2 cm)


    RELEASE_OPEN = 0.7      # 7.8 cm between the fingers after a put-down


    BASE = {'left': (-0.30, -0.45), 'right': (0.30, -0.45)}


    TOL_MM, TOL_DEG = 6.0, 1.0


    J6_LIM = 172.0


    STEPS = [0]


    def used(r):
        try:
            STEPS[0] += int(r.steps_used)
        except Exception:
            pass
        return r


    def unit(phi):
        return np.array([math.cos(math.radians(phi)), math.sin(math.radians(phi))])


    def j1_deg(arm, x, y):
        return math.degrees(math.atan2(-(x - BASE[arm][0]), y - BASE[arm][1]))


    def fmt(T):
        return 'None' if T is None else '(%.4f, %.4f, %.1f; iou %.2f)' % (T['x'], T['y'], T['phi'], T.get('iou', 0.0))


    def stem_pt(T, s=S_STEM):
        return np.array([T['x'], T['y']]) + s * unit(T['phi'])


    def wrist(arm):
        return 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'


    def tcp(arm):
        return np.array(robo.state().arm(arm).tcp_pos, float)


    def move(arm, xyz, **kw):
        m = used(robo.move_to([float(v) for v in xyz], arm=arm, **kw))
        if not m.reached:
            say('  move %s %s: reached False d=%.4f steps=%d ik=%s blocked=%s note=%s' % (
                arm, np.round(np.asarray(xyz, float), 3), m.dist_to_target_m, m.steps_used, m.ik_error, m.blocked,
                (m.note or '')[:60]))
        return m


    def hover(arm, xy, yaw=None, path='auto', gripper=0):
        """move the grasp point over xy at the highest look height the arm reaches (pointing down)."""
        m = None
        for z in Z_LOOKS:
            kw = {'pitch': 90}
            if yaw is not None:
                kw['yaw'] = float(yaw)
            m = move(arm, [xy[0], xy[1], z], path=path, gripper=gripper, **kw)
            if m.reached or m.steps_used > 0 and not m.ik_error:
                return m
        return m


    def plan_turn(arm, A, G, via=()):
        """finger assignment k (grasp yaw = A.phi + k) and turn d (deg, signed) carrying A to G that keep
        joint6 (~ joint1 - yaw) inside its limits at the grasp, at the via points and at the put-down."""
        delta = wrap180(G['phi'] - A['phi'])
        sA = stem_pt(A)
        sG = stem_pt(G)
        best = None
        for k in (90.0, -90.0):
            g0 = wrap180(A['phi'] + k)
            ja = wrap180(j1_deg(arm, *sA) - g0)
            for d in (delta, delta - 360.0 if delta > 0 else delta + 360.0):
                js = [ja] + [ja + j1_deg(arm, *v) - j1_deg(arm, *sA) for v in via]
                js.append(ja + j1_deg(arm, *sG) - j1_deg(arm, *sA) - d)
                worst = max(abs(j) for j in js)
                cost = abs(d) + (1000.0 if worst > J6_LIM else 0.0) + 0.02 * worst
                if best is None or cost < best[0]:
                    best = (cost, k, d, worst)
        return best


    def look(arm, colour, near, max_dist=0.05):
        try:
            W = fit_T(wrist(arm), colour, near=near, max_dist=max_dist, down=2)
        except Exception as e:
            say('  wrist fit error', repr(e)[:80])
            return None
        if W is not None and W['iou'] < 0.7:
            say('  wrist fit poor', fmt(W))
            return None
        return W


    def pick(arm, T, colour, k, lift_z=Z_CARRY):
        """grasp T across its stem with grasp yaw T.phi + k after refining T from the wrist camera.
        Returns (T refined, s = offset of the grasp point along the stem) or (T, None) on failure."""
        used(robo.set_gripper(arm, robo.OPEN, opening=GRASP_OPEN))
        g = wrap180(T['phi'] + k)
        hover(arm, stem_pt(T), yaw=g)
        W = look(arm, colour, (T['x'], T['y']))
        if W is not None and math.hypot(W['x'] - T['x'], W['y'] - T['y']) < 0.02 and abs(wrap180(W['phi'] - T['phi'])) < 12:
            say('  %s %s wrist %s (before %s)' % (arm, colour, fmt(W), fmt(T)))
            T = dict(W)
        else:
            say('  %s %s wrist look rejected: %s; keep %s' % (arm, colour, fmt(W), fmt(T)))
        g = wrap180(T['phi'] + k)
        sp = stem_pt(T)
        cur = tcp(arm)
        st = robo.state().arm(arm)
        if math.hypot(cur[0] - sp[0], cur[1] - sp[1]) > 0.002 or abs(wrap180(st.yaw - g)) > 1.0:
            move(arm, [sp[0], sp[1], cur[2]], pitch=90, yaw=g, path='line')
        move(arm, [sp[0], sp[1], Z_GRIP], pitch=90, yaw=g, path='line')
        gr = used(robo.set_gripper(arm, robo.CLOSE))
        if not gr.holding or not (0.012 < (gr.width_m or 0.0) < 0.03):
            say('  %s grasp failed: opening %.3f width %s' % (colour, gr.opening, gr.width_m))
            used(robo.set_gripper(arm, robo.OPEN, opening=GRASP_OPEN))
            move(arm, [sp[0], sp[1], Z_LOOKS[0]], gripper=0, path='line')
            return T, None
        now = tcp(arm)
        rel = now[:2] - np.array([T['x'], T['y']])
        s = float(rel @ unit(T['phi']))
        lat = float(rel @ unit(T['phi'] + 90.0))
        st = robo.state().arm(arm)
        say('  %s held: width %.4f z %.4f s %.4f lat %.4f yaw %.1f (asked %.1f) j6 %.0f' % (
            colour, gr.width_m, now[2], s, lat, st.yaw, g, math.degrees(st.joints[5])))
        move(arm, [now[0], now[1], lift_z], gripper=robo.CLOSE, path='line')
        return T, s


    def carry_turn(arm, start_xy, goal_xy, yaw0, d, z):
        """line moves from start to goal at height z turning the held block by d degrees (pieces <= 40 deg)."""
        n = max(1, int(math.ceil(abs(d) / 40.0)))
        for i in range(1, n + 1):
            f = i / n
            p = np.asarray(start_xy) * (1 - f) + np.asarray(goal_xy) * f
            m = move(arm, [p[0], p[1], z], gripper=robo.CLOSE, pitch=90, yaw=wrap180(yaw0 + d * f), path='line')
            if m.steps_used == 0 and m.ik_error:
                move(arm, [p[0], p[1], z], gripper=robo.CLOSE, pitch=90, yaw=wrap180(yaw0 + d * f), path='auto')


    def carry_to(arm, G, s, k, z):
        """carry the held block (grasp point s along its stem, grasp yaw = heading + k) over goal G at
        height z, turning it the way round that keeps joint6 inside its limits."""
        st = robo.state().arm(arm)
        now = np.array(st.tcp_pos, float)
        sp = np.array([G['x'], G['y']]) + s * unit(G['phi'])
        g_goal = wrap180(G['phi'] + k)
        delta = wrap180(g_goal - st.yaw)
        j6 = math.degrees(st.joints[5])
        dj1 = j1_deg(arm, *sp) - j1_deg(arm, now[0], now[1])
        opts = [delta, delta - 360.0 if delta > 0 else delta + 360.0]
        feas = [d for d in opts if abs(j6 + dj1 - d) <= J6_LIM]
        d = min(feas, key=abs) if feas else min(opts, key=lambda v: abs(j6 + dj1 - v))
        say('  carry %s: yaw %.1f -> %.1f turn %.1f (j6 %.0f -> %.0f)' % (arm, st.yaw, g_goal, d, j6, j6 + dj1 - d))
        carry_turn(arm, now[:2], sp, st.yaw, d, z)
        return sp, g_goal


    def put_down(arm, G, s, k):
        """lower the held block onto the table at goal G, release (squeeze off, open), lift to a look height."""
        sp = np.array([G['x'], G['y']]) + s * unit(G['phi'])
        g = wrap180(G['phi'] + k)
        move(arm, [sp[0], sp[1], Z_GRIP], gripper=robo.CLOSE, pitch=90, yaw=g, path='line')
        st = robo.state().arm(arm)
        used(robo.set_gripper(arm, robo.OPEN, opening=min(1.0, st.gripper + 0.012)))
        used(robo.set_gripper(arm, robo.OPEN, opening=RELEASE_OPEN))
        now = tcp(arm)
        hover(arm, now[:2], path='line', gripper=0)


    def check(arm, colour, G, tag):
        W = look(arm, colour, (G['x'], G['y']))
        if W is None:
            say('  %s check: not seen' % tag)
            return None, None
        e_mm = math.hypot(W['x'] - G['x'], W['y'] - G['y']) * 1000.0
        e_deg = wrap180(W['phi'] - G['phi'])
        say('  %s check: %s err %.1f mm %.2f deg, steps %d' % (tag, fmt(W), e_mm, e_deg, STEPS[0]))
        return W, (e_mm, e_deg)


    def correct(arm, colour, C, G, tag):
        """re-grasp the block at C, lift it 1.5 cm, turn and shift it over G, put it down."""
        p = plan_turn(arm, C, G)
        if p[3] > J6_LIM:
            say('  %s: no wrist-feasible correction' % tag)
            return False
        k = p[1]
        C2, s = pick(arm, C, colour, k, lift_z=Z_GRIP + 0.015)
        if s is None:
            return False
        carry_to(arm, G, s, k, Z_GRIP + 0.015)
        put_down(arm, G, s, k)
        return True


    def place_and_fix(arm, colour, G, s, k, tag):
        put_down(arm, G, s, k)
        W, err = check(arm, colour, G, tag)
        for c in range(2):
            if err is None or (err[0] <= TOL_MM and abs(err[1]) <= TOL_DEG):
                break
            if STEPS[0] > 330:
                break
            say('  %s correction %d' % (tag, c + 1))
            if not correct(arm, colour, W, G, tag):
                break
            W, err = check(arm, colour, G, tag)
        return W


    def head_both():
        return fit_T('cam_head', 'red'), fit_T('cam_head', 'blue')
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'object_top_z': (lambda: T_TOP),
        'object_polygon': (lambda: T_POLY),
        'object_centroid_x': (lambda: T_CENTROID_X),
        'carry_z': (lambda: Z_CARRY),
        'look_heights': (lambda: Z_LOOKS),
        'tol_mm': (lambda: TOL_MM),
        'tol_deg': (lambda: TOL_DEG),
        'step_count': (lambda: STEPS),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_fit_colored_polygon = fit_T
    _fn_fit_colored_polygon.__name__ = 'fit_colored_polygon'
    _fn_fit_colored_polygon.__doc__ = 'Fit a colored polygon block pose from a specified camera view.'
    _fn_detect_colored_pair = head_both
    _fn_detect_colored_pair.__name__ = 'detect_colored_pair'
    _fn_detect_colored_pair.__doc__ = 'Detect both colored polygon blocks from the head view.'
    _fn_plan_planar_turn = plan_turn
    _fn_plan_planar_turn.__name__ = 'plan_planar_turn'
    _fn_plan_planar_turn.__doc__ = 'Plan grasp orientation and signed turn angle carrying block A to goal G.'
    _fn_verify_planar_pose = check
    _fn_verify_planar_pose.__name__ = 'verify_planar_pose'
    _fn_verify_planar_pose.__doc__ = 'Verify a colored polygon block pose against goal G from the wrist view.'
    _fn_pick_polygon = pick
    _fn_pick_polygon.__name__ = 'pick_polygon'
    _fn_pick_polygon.__doc__ = 'Refine from wrist view and grasp a colored polygon block across its stem. Returns (pose, hold) or (pose, None).'
    _fn_carry_polygon = carry_to
    _fn_carry_polygon.__name__ = 'carry_polygon'
    _fn_carry_polygon.__doc__ = 'Carry a held polygon block to goal pose G at height z.'
    _fn_put_down_polygon = put_down
    _fn_put_down_polygon.__name__ = 'put_down_polygon'
    _fn_put_down_polygon.__doc__ = 'Lower a held polygon block onto goal G, release gently, and lift to inspect.'
    _fn_place_and_refine = place_and_fix
    _fn_place_and_refine.__name__ = 'place_and_refine'
    _fn_place_and_refine.__doc__ = 'Place a held polygon block at goal G and iteratively correct residual error.'
    _fn_correct_polygon_pose = correct
    _fn_correct_polygon_pose.__name__ = 'correct_polygon_pose'
    _fn_correct_polygon_pose.__doc__ = 'Re-grasp a misplaced polygon block at C, lift slightly, align to G, and release.'
    return {'queries': {'workspace_info': workspace_info, 'fit_colored_polygon': _fn_fit_colored_polygon, 'detect_colored_pair': _fn_detect_colored_pair, 'plan_planar_turn': _fn_plan_planar_turn, 'verify_planar_pose': _fn_verify_planar_pose}, 'actions': {'pick_polygon': _fn_pick_polygon, 'carry_polygon': _fn_carry_polygon, 'put_down_polygon': _fn_put_down_polygon, 'place_and_refine': _fn_place_and_refine, 'correct_polygon_pose': _fn_correct_polygon_pose}, 'values': _value_getters}


def _build_straightedge_align(robo, emit, inputs):
    print = emit
    def find(prompts, camera='cam_head'):
        for p in prompts:
            s = robo.locate(p, camera=camera)
            if s.found and s.center_xyz is not None:
                return p, s
        return None, None


    def ray_plane(r, c, z, camera='cam_head'):
        m = robo.camera_meta(camera)
        K = np.array(m['intrinsic_matrix'])
        E = np.array(m['extrinsic_matrix'])
        d = E[:3, :3] @ np.array([(c - K[0, 2]) / K[0, 0], -(r - K[1, 2]) / K[1, 1], -1.0])
        o = E[:3, 3]
        return o + d * ((z - o[2]) / d[2])


    def align_selected(bar, cubes):
        bx, by, bz = bar.center_xyz
        ax = np.radians(bar.long_axis_deg or 0.0)
        if abs(np.degrees(ax)) > 25:
            ax = 0.0
        cubes = list(cubes)
        # clumps: two cubes closer than ~4.7 cm in x but at different y collide when the bar pushes

        # gripper pointing straight down, fingertips just above the table.
        def plan_nudge(cs):
            best = None
            for i in range(len(cs)):
                for j in range(len(cs)):
                    if i == j:
                        continue
                    dx = cs[i][0] - cs[j][0]
                    dy = abs(cs[i][1] - cs[j][1])
                    if abs(dx) >= 0.047 or dy < 0.035:
                        continue
                    d = 1.0 if dx > 0 else -1.0          # move i away from j
                    s = 0.056 - abs(dx)
                    nx = cs[i][0] + d * s
                    if abs(nx) > 0.17:
                        continue
                    ok, gap = True, 1.0
                    for k, c in enumerate(cs):
                        if k == i:
                            continue
                        ddx, ddy = abs(nx - c[0]), abs(c[1] - cs[i][1])
                        if ddy < 0.035 and ddx < 0.045 and k != j:
                            ok = False                    # would run into k on the way
                        if ddy >= 0.035:
                            gap = min(gap, ddx)
                    if not ok or gap < 0.047:
                        continue
                    key = (round(s, 3), -gap)
                    if best is None or key < best[0]:
                        best = (key, i, d, s)
            return best

        for _ in range(2):
            nd = plan_nudge(cubes)
            if nd is None:
                break
            _, i, d, s = nd
            cxi, cyi = cubes[i][0], cubes[i][1]
            arm = 'left' if cxi < 0 else 'right'
            x0 = cxi - d * 0.05                      # beside the cube, on the side it is pushed from
            x1 = cxi + d * s - d * 0.030             # finger face ~3 cm from the cube's centre at the end
            print('nudge cube', i, (round(cxi, 3), round(cyi, 3)), 'by', round(d * s, 3), 'with', arm)
            m = robo.move_to([x0, cyi, 0.85], arm=arm, pitch=90, yaw=0, gripper=robo.CLOSE, path='auto')
            print('  above', m.reached, m.final_xyz, m.ik_error)
            if not m.reached:
                break
            m = robo.move_to([x0, cyi, 0.787], arm=arm, gripper=robo.CLOSE, path='line')
            print('  down', m.reached, m.final_xyz, m.blocked)
            if m.blocked or m.final_xyz[2] > 0.80:
                robo.move_to([x0, cyi, 0.85], arm=arm, gripper=robo.CLOSE, path='line')
                break
            m = robo.move_to([x1, cyi, 0.787], arm=arm, gripper=robo.CLOSE, path='line')
            print('  push', m.reached, m.final_xyz, m.blocked)
            m = robo.move_to([m.final_xyz[0] - d * 0.01, cyi, 0.85], arm=arm, gripper=robo.OPEN, path='line')
            cubes[i] = (cxi + d * s, cyi, cubes[i][2])
            # re-measure the cubes (colour blobs; the arm is above them, so only trust blobs near the old places)
            try:
                img = robo.image('cam_head')
                hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
                mk = ((hsv[..., 0] > 135) & (hsv[..., 0] < 170) & (hsv[..., 1] > 120) & (hsv[..., 2] > 100)).astype(np.uint8)
                n, lab, st, cen = cv2.connectedComponentsWithStats(mk)
                pts = []
                for k in range(1, n):
                    if st[k, cv2.CC_STAT_AREA] >= 250:
                        c, r = cen[k]
                        p = ray_plane(r, c, 0.79)
                        pts.append((float(p[0]), float(p[1])))
                for k in range(len(cubes)):
                    near = [p for p in pts if np.hypot(p[0] - cubes[k][0], p[1] - cubes[k][1]) < 0.025]
                    if near:
                        p = min(near, key=lambda p: np.hypot(p[0] - cubes[k][0], p[1] - cubes[k][1]))
                        cubes[k] = (p[0], p[1], cubes[k][2])
            except Exception as exc:  # noqa: BLE001
                print('re-measure failed', exc)
            print('  cubes now', [(round(c[0], 3), round(c[1], 3)) for c in cubes])

        GRIP_Z, PUSH_Z, UP_Z = 0.782, 0.7835, 0.86
        YAW = {'left': -90.0, 'right': 90.0}
        cx = [c[0] for c in cubes]

        def clear(x):
            return min([abs(x - c) for c in cx], default=1.0)

        # each arm on its own side, inside the bar's ends; as far from every block as possible
        # (capped: beyond 5 cm a block cannot meet a finger), then as far out as possible
        half = 0.235 * abs(np.cos(ax))
        lo_l, hi_l = max(bx - half, -0.225), -0.10
        lo_r, hi_r = 0.10, min(bx + half, 0.225)
        best = None
        for xl in np.arange(lo_l, hi_l + 1e-9, 0.005):
            for xr in np.arange(lo_r, hi_r + 1e-9, 0.005):
                score = min(clear(xl), clear(xr), 0.05) + 0.02 * min(-xl - 0.10, 0.02) + 0.02 * min(xr - 0.10, 0.02) \
                    + 0.01 * (xr - xl)
                if best is None or score > best[0]:
                    best = (score, xl, xr)
        gx = {'left': float(best[1]), 'right': float(best[2])}
        print('grip clearance', round(min(clear(gx['left']), clear(gx['right'])), 3))
        gy = {a: float(by + (gx[a] - bx) * np.tan(ax)) for a in gx}
        print('grips', gx, gy)

        def move(arm, x, y, z, grip, path='line'):
            m = robo.move_to([x, y, z], arm=arm, pitch=90, yaw=YAW[arm], gripper=grip, path=path)
            if not m.reached:
                print('  not reached', arm, round(x, 3), round(y, 3), round(z, 3), 'final', m.final_xyz,
                      'yaw', m.yaw, 'blocked', m.blocked, m.ik_error)
            return m

        # both arms down onto the bar, then close
        for a in ('left', 'right'):
            move(a, gx[a], gy[a], UP_Z, robo.OPEN, path='auto')
            move(a, gx[a], gy[a], GRIP_Z, robo.OPEN)
            y_now = robo.state().arm(a).yaw
            d = (y_now - YAW[a] + 180) % 360 - 180
            if abs(d) > 90:
                YAW[a] = ((YAW[a] + 180 + 180) % 360) - 180
                print('  yaw of', a, 'taken as', YAW[a], '(arm at', y_now, ')')
        for a in ('left', 'right'):
            print(robo.set_gripper(a, robo.CLOSE))

        # square the bar up (both grips to the same y), then push in 1 cm alternating steps
        y0 = float(np.mean(list(gy.values())))
        for a in ('left', 'right'):
            move(a, gx[a], y0, PUSH_Z, robo.CLOSE)
        far = max([c[1] for c in cubes], default=-0.075)
        ty = float(np.clip(far + 0.02, y0 + 0.03, -0.03))
        print('push from', y0, 'to', ty)
        n = max(2, int(np.ceil((ty - y0) / 0.01)))
        for y in np.linspace(y0, ty, n + 1)[1:]:
            for a in ('left', 'right'):
                move(a, gx[a], float(y), PUSH_Z, robo.CLOSE)

        # settle: back off and press once more, so a block left at an angle turns flat against the bar
        for a in ('left', 'right'):
            move(a, gx[a], ty - 0.015, PUSH_Z, robo.CLOSE)
        for y in (ty - 0.005, ty + 0.005):
            for a in ('left', 'right'):
                move(a, gx[a], y, PUSH_Z, robo.CLOSE)
        ty += 0.005

        # back off a little, let go, lift, go home
        for a in ('left', 'right'):
            move(a, gx[a], ty - 0.01, PUSH_Z, robo.CLOSE)
        for a in ('left', 'right'):
            print(robo.set_gripper(a, robo.OPEN))
        for a in ('left', 'right'):
            move(a, gx[a], ty - 0.04, UP_Z, robo.OPEN)
        for _ in range(4):
            h = robo.home('both')
            print(h)
            if h.reached:
                break
        for side in ['left', 'middle', 'right']:
            print(side, robo.locate(f'the {side} pink cube'))
        print('step', robo.state().step)
    _value_getters = {
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_locate_rigid_item = find
    _fn_locate_rigid_item.__name__ = 'locate_rigid_item'
    _fn_locate_rigid_item.__doc__ = 'Locate a tabletop rigid item using semantic prompt candidates.'
    _fn_project_pixel_to_plane = ray_plane
    _fn_project_pixel_to_plane.__name__ = 'project_pixel_to_plane'
    _fn_project_pixel_to_plane.__doc__ = 'Project an image pixel (r, c) onto horizontal plane z.'
    _fn_align_with_straightedge = align_selected
    _fn_align_with_straightedge.__name__ = 'align_with_straightedge'
    _fn_align_with_straightedge.__doc__ = 'Grasp a rigid straightedge bar and push selected blocks into collinear alignment.'
    return {'queries': {'workspace_info': workspace_info, 'locate_rigid_item': _fn_locate_rigid_item, 'project_pixel_to_plane': _fn_project_pixel_to_plane}, 'actions': {'align_with_straightedge': _fn_align_with_straightedge}, 'values': _value_getters}


def _build_tabletop_push(robo, emit, inputs):
    print = emit
    TABLE = 0.765


    DRAWER_TOP = 0.968


    STAND = (-0.15, 0.10)


    ZP = 0.783                  # grasp-point height for pushing (fingertips ~5 mm above the table)


    LOG = []


    NSTEP = [0]


    STEP_LIM = [1000]


    def say(*a):
        s = " ".join(str(x) for x in a)
        LOG.append(s)
        print(s)


    def f3(v):
        return "(" + ",".join("%.3f" % float(x) for x in v) + ")"


    def mv(xyz, arm, gripper=0, pitch=None, yaw=None, roll=None, path="auto", tag="", quiet=False):
        r = robo.move_to([float(v) for v in xyz], arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, roll=roll, path=path)
        NSTEP[0] += r.steps_used
        if not quiet or not r.reached or r.blocked:
            extra = ""
            if r.blocked:
                extra += " BLK"
            if r.ik_error:
                extra += " ik"
            say("mv %s %s %s %s fin=%s st=%d p=%.0f y=%.0f%s" % (tag, arm[0], f3(xyz), "ok" if r.reached else "MISS",
                                                             f3(r.final_xyz), r.steps_used, r.pitch, r.yaw, extra))
        return r


    def grip(arm, cmd, opening=None, tag=""):
        if opening is None:
            g = robo.set_gripper(arm, cmd)
        else:
            g = robo.set_gripper(arm, cmd, opening=float(min(1.0, max(0.05, opening))))
        NSTEP[0] = g.step if g.step is not None else NSTEP[0] + g.steps_used
        if g.step_limit:
            STEP_LIM[0] = int(g.step_limit)
        say("grip %s %s %s op=%.3f hold=%s w=%s step=%s" % (tag, arm[0], "C" if cmd > 0 else "O", g.opening, g.holding,
                                                            None if g.width_m is None else round(g.width_m, 4), g.step))
        return g


    PARK = (-0.30, -0.20, 1.10)


    def park():
        r = mv(list(PARK), "left", gripper=robo.OPEN, pitch=0, yaw=0, roll=0, path="auto", tag="park")
        if not r.reached and r.steps_used == 0:
            mv([PARK[0], PARK[1], 1.05], "left", gripper=robo.OPEN, path="auto", tag="park2")
        return r


    def home(arm):
        h = None
        for _ in range(3):
            h = robo.home(arm)
            NSTEP[0] += h.steps_used
            if h.reached:
                break
        say("home %s reached=%s err=%.3f" % (arm, h.reached, h.max_joint_error_rad))
        return h


    def cam_mats(camera="cam_head"):
        m = robo.camera_meta(camera)
        return np.array(m["intrinsic_matrix"], float), np.array(m["extrinsic_matrix"], float)


    def pix_to_z(row, col, z, camera="cam_head"):
        K, T = cam_mats(camera)
        d = np.array([(col - K[0, 2]) / K[0, 0], -(row - K[1, 2]) / K[1, 1], -1.0])
        w = T[:3, :3] @ d
        o = T[:3, 3]
        t = (z - o[2]) / w[2]
        return o + t * w


    def loc1(p, camera="cam_head"):
        try:
            s = robo.locate(p, camera=camera)
        except Exception:
            return None
        if not s.found or s.center_xyz is None:
            return None
        return s


    QUIET = [False]


    def loc(prompts, ok, camera="cam_head", tag="", stop=0.6):
        best = None
        for p in prompts:
            s = loc1(p, camera)
            if s is None:
                continue
            if not ok(s):
                if not QUIET[0]:
                    say("loc reject %s %s c=%s h=%s sc=%.2f" % (tag, p, f3(s.center_xyz), s.height_m, s.score or 0))
                continue
            if best is None or (s.score or 0) > (best.score or 0):
                best = s
            if (s.score or 0) > stop:
                break
        if QUIET[0]:
            pass
        elif best is not None:
            say("loc %s c=%s top=%.3f h=%.3f L=%.3f W=%.3f ax=%.0f v=%d sc=%.2f" % (
                tag, f3(best.center_xyz), best.top_z, best.height_m, best.length_m, best.width_m,
                best.long_axis_deg, best.views, best.score or 0))
        else:
            say("loc %s NOT FOUND" % tag)
        return best


    def inbox(s, x0, x1, y0, y1):
        c = s.center_xyz
        return x0 < c[0] < x1 and y0 < c[1] < y1


    def fwd(h):
        r = math.radians(h)
        return np.array([-math.sin(r), math.cos(r)])


    PAD = [None]


    def find_pad():
        for p in ["black rectangular mouse mat", "black mouse pad", "mouse pad", "mouse mat"]:
            try:
                s = robo.segment(p)
            except Exception:
                continue
            if not s.found or s.centroid is None:
                continue
            r, c = s.centroid
            xyz = pix_to_z(r, c, TABLE + 0.004)
            if 0.28 < xyz[0] < 0.58 and -0.18 < xyz[1] < 0.12 and s.area_px > 1500:
                say("pad %s %s area=%d sc=%.2f" % (p, f3(xyz), s.area_px, s.score or 0))
                return xyz
            say("pad reject %s %s area=%d" % (p, f3(xyz), s.area_px))
        xyz = dark_pad()
        if xyz is not None:
            return xyz
        say("pad NOT FOUND, using the pad's placement-range centre")
        return np.array([0.425, -0.025, TABLE])


    def dark_pad():
        """The mouse pad as the dark table pixels right of the keyboard (head image projected on the table)."""
        try:
            im = np.asarray(robo.image("cam_head"))
            hsv = cv2.cvtColor(np.ascontiguousarray(im[..., :3]), cv2.COLOR_RGB2HSV)
            dark = hsv[..., 2] < 55
            K, T = cam_mats()
            rr, cc = np.nonzero(dark)
            if len(rr) < 200:
                return None
            d = np.stack([(cc - K[0, 2]) / K[0, 0], -(rr - K[1, 2]) / K[1, 1], -np.ones(len(rr))], 1)
            w = d @ T[:3, :3].T
            o = T[:3, 3]
            t = (TABLE + 0.004 - o[2]) / w[:, 2]
            P = o[None, :] + t[:, None] * w
            sel = (P[:, 0] > 0.30) & (P[:, 0] < 0.62) & (P[:, 1] > -0.17) & (P[:, 1] < 0.14) & (t > 0)
            if sel.sum() < 800:
                say("dark pad: %d px" % int(sel.sum()))
                return None
            Q = P[sel]
            c = np.median(Q, 0)
            say("pad (dark pixels) %s n=%d" % (f3(c), len(Q)))
            return np.array([c[0], c[1], TABLE])
        except Exception as e:
            say("dark pad error", repr(e)[:80])
            return None


    def mouse_like(s):
        return (s.length_m or 0) < 0.17 and (s.height_m or 0) < 0.08 and (s.top_z or 0) < 0.84


    class Seen:
        def __init__(self, xyz, gy, ax, src):
            self.center_xyz, self.grasp_yaw, self.long_axis_deg, self.src = xyz, gy, ax, src


    def find_mouse(x0=-0.06, x1=0.52, y0=-0.37, y1=0.12, rescue=False):
        m = loc(["mouse", "computer mouse", "wireless mouse", "gaming mouse"],
                lambda s: inbox(s, x0, x1, y0, y1) and mouse_like(s), tag="mouse")
        if m is not None or not rescue:
            return m

        # else), so every reading was rejected; the head ray through the mask centroid at the mouse's half height is where
        # it is (the one-view place is good, only the height is wrong)
        for p in ("computer mouse", "mouse"):
            s = loc1(p)
            if s is None or s.centroid is None or (s.score or 0) < 0.6:
                continue
            if not ((s.width_m or 1) < 0.08 and (s.length_m or 1) < 0.15):
                continue
            q = pix_to_z(float(s.centroid[0]), float(s.centroid[1]), TABLE + 0.017)
            if not (x0 < q[0] < x1 and y0 < q[1] < y1) or q[0] < 0.02:
                continue
            say("mouse rescue: %s h=%.3f -> ray at the half height (%.3f,%.3f)" % (p, s.height_m or 0, q[0], q[1]))
            return Seen((float(q[0]), float(q[1]), TABLE + 0.017), float(s.grasp_yaw), float(s.long_axis_deg), "ray")
        return None


    def do_mouse1(m0):
        m = find_mouse(rescue=True) if m0 is None else m0
        if PAD[0] is None:
            PAD[0] = find_pad()
        pad = PAD[0]
        if m is None:
            return False
        mx, my = m.center_xyz[0], m.center_xyz[1]
        gy, ax = m.grasp_yaw, m.long_axis_deg
        grip("right", robo.OPEN)
        mp, za = None, None
        for (p_, z_) in ((90, 0.85), (90, 0.825), (90, 0.805), (75, 0.83), (60, 0.83), (45, 0.83)):
            ys = [gy] if p_ == 90 else [gy, gy - 180.0 if gy > 0 else gy + 180.0]
            for y_ in ys:
                r = mv([mx, my, z_], "right", gripper=robo.OPEN, pitch=p_, yaw=y_, roll=0, tag="m-above%d" % p_)
                if r.reached:
                    mp, za, gy = p_, z_, y_
                    break
            if mp is not None:
                break
        if mp is None:
            say("mouse out of reach")
            home("right")
            return False
        m2 = loc(["mouse", "computer mouse"], lambda s: inbox(s, mx - 0.05, mx + 0.05, my - 0.05, my + 0.05) and mouse_like(s),
                 tag="mouse2")
        if m2 is None and getattr(m, "src", None) == "ray":
            m2 = loc(["computer mouse", "mouse"], lambda s: inbox(s, mx - 0.04, mx + 0.04, my - 0.04, my + 0.04) and mouse_like(s),
                     camera="cam_right_wrist", tag="mouse2w")
        if m2 is not None:
            g2 = float(m2.grasp_yaw)
            if abs(((g2 - gy) + 180.0) % 360.0 - 180.0) > 90:     # the same closing line, the reachable heading
                g2 = g2 - 180.0 if g2 > 0 else g2 + 180.0
            mx, my, gy, ax = m2.center_xyz[0], m2.center_xyz[1], g2, m2.long_axis_deg
            r = mv([mx, my, za], "right", gripper=robo.OPEN, pitch=mp, yaw=gy, roll=0, path="line", tag="m-align")
        cur_yaw = robo.state().right.yaw
        r = mv([mx, my, 0.783 + (0.004 if mp < 90 else 0.0)], "right", gripper=robo.OPEN, pitch=mp, yaw=cur_yaw, roll=0,
               path="line", tag="m-down")
        g = grip("right", robo.CLOSE, tag="mouse")
        if not g.holding:
            mv([mx, my, 0.85], "right", gripper=robo.OPEN, path="line", tag="m-up-miss")
            home("right")
            return False
        mv([mx, my, 0.85], "right", gripper=robo.CLOSE, path="line", tag="m-lift")
        # turn the mouse so that its long axis lies along y (its local y axis then points to +x)
        dz = (90.0 - ax) if ax > 0 else (-90.0 - ax)
        ty = cur_yaw + dz
        tx = float(np.clip(pad[0] + 0.025, 0.37, 0.49))
        tyy = float(np.clip(pad[1] - 0.02, -0.10, 0.03))
        say("mouse axis %.0f -> turn %.0f, gripper yaw %.0f -> %.0f, target %s" % (ax, dz, cur_yaw, ty, f3([tx, tyy, 0])))
        r = mv([tx, tyy, 0.84], "right", gripper=robo.CLOSE, pitch=mp, yaw=ty, roll=0, path="auto", tag="m-carry")
        if r.steps_used == 0:
            tx -= 0.03
            r = mv([tx, tyy, 0.84], "right", gripper=robo.CLOSE, pitch=mp, yaw=ty, roll=0, path="auto", tag="m-carry2")
        r = mv([tx, tyy, 0.797], "right", gripper=robo.CLOSE, pitch=mp, yaw=ty, roll=0, path="line", tag="m-lower")
        grip("right", robo.OPEN, tag="mouse-release")
        mv([tx, tyy, 0.86], "right", gripper=robo.OPEN, path="line", tag="m-up")
        home("right")
        return True


    FIG_L = [None]


    FIG_GREEN = [0.0]


    def green_share(prompt="figurine"):
        try:
            s = robo.segment(prompt)
            if not s.found or s.box is None:
                return 0.0
            b = [float(v) for v in list(s.box)[:4]]
            c0, r0, c1, r1 = int(max(0, b[0])), int(max(0, b[1])), int(min(639, b[2])), int(min(479, b[3]))
            if c1 - c0 < 4 or r1 - r0 < 4:
                return 0.0
            im = robo.image("cam_head")[r0:r1 + 1, c0:c1 + 1]
            hsv = cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2HSV)
            g = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 1] > 80) & (hsv[..., 2] > 50)
            return float(g.mean())
        except Exception as e:
            say("green check error", repr(e)[:80])
            return 0.0


    CACTUS = [None]


    def is_mech():
        L = FIG_L[0]
        return L is not None and L[0] > 0.135 and FIG_GREEN[0] <= 0.19 and not is_cactus()


    def is_cactus():
        L, g = FIG_L[0], FIG_GREEN[0]
        if L is not None:
            c = L[0] < 0.125 and g >= 0.08
            if CACTUS[0] is None or c:
                CACTUS[0] = c
            return CACTUS[0]
        if CACTUS[0] is not None:
            return CACTUS[0]
        return 0.08 <= g < 0.30


    BASE_P = ["the round base of the figurine", "figurine base", "circular base"]


    def fig_read(prompt, cam, tag, R, w=1):
        s = loc1(prompt, cam)
        if s is None:
            return None
        c = s.center_xyz
        if not (-0.62 < c[0] < 0.08 and -0.38 < c[1] < 0.075):
            return None
        if c[0] < -0.48:
            c = (-0.47, c[1])
        R.append((float(c[0]), float(c[1]), w))
        say("  est %s %s (%.3f,%.3f) sc=%.2f v=%d" % (tag, prompt[:14], c[0], c[1], s.score or 0, s.views))
        return s


    def consensus(R, rad=0.035):
        """The reading with the most (weighted) agreement within rad, then the weighted median of that cluster."""
        best = None
        for (x, y, w) in R:
            sw = sum(w2 for (x2, y2, w2) in R if math.hypot(x2 - x, y2 - y) < rad)
            if best is None or sw > best[0]:
                best = (sw, x, y)
        if best is None:
            return None
        pts = [(x2, y2, w2) for (x2, y2, w2) in R if math.hypot(x2 - best[1], y2 - best[2]) < rad]
        xs, ys = [], []
        for (x2, y2, w2) in pts:
            xs += [x2] * w2
            ys += [y2] * w2
        return (float(np.median(xs)), float(np.median(ys))), best[0], len(R)


    def locate_fig():
        R = []
        fig_read(BASE_P[0], "cam_head", "he0", R)
        fig_read("figurine", "cam_head", "he0", R)
        mv([-0.30, -0.20, 1.10], "left", gripper=robo.OPEN, path="auto", tag="look-up")
        fig_read(BASE_P[0], "cam_head", "he1", R)
        fig_read("figurine", "cam_head", "he1", R)
        g1 = green_share()
        FIG_GREEN[0] = g1 if g1 >= 0.08 else max(g1, green_share("green cactus toy"))
        if len(R) < 3:
            for p in BASE_P[1:] + ["small statue", "toy figure", "green cactus toy", "cactus in a pot"]:
                fig_read(p, "cam_head", "he1", R)
                if len(R) >= 3:
                    break
        cs = consensus(R)
        if cs is None:
            return None
        ref = cs[0]
        # tilted look from above-behind with the wrist camera: the head camera then measures with two views
        r = mv([ref[0], ref[1] - 0.06, 1.05], "left", gripper=robo.OPEN, pitch=55, yaw=0, roll=0, tag="look55")
        if r.steps_used > 0 or r.reached:
            fig_read(BASE_P[0], "cam_left_wrist", "le", R)
            fig_read("figurine", "cam_head", "he2", R, w=2)
            w = fig_read("figurine", "cam_left_wrist", "le", R)
            if w is not None and w.length_m is not None:
                FIG_L[0] = (round(float(w.length_m), 3), round(float(w.width_m), 3), round(float(w.long_axis_deg), 0))
        cs = consensus(R)
        c = cs[0] if cs is not None else ref
        if is_cactus():
            c = (c[0] + 0.008, c[1])
        say("fig base estimate (%.3f,%.3f) support %s of %d" % (c[0], c[1], cs[1] if cs else None, len(R)))
        return c


    FIG_CANDS = [(0, 0.115), (0, 0.13), (30, 0.12), (45, 0.125), (60, 0.13), (0, 0.15), (45, 0.145), (60, 0.15)]


    FIG_CANDS_SMALL = [(0, 0.14), (45, 0.14), (60, 0.14), (30, 0.14), (0, 0.155), (45, 0.155)]


    def ang_sep(a, b):
        """Angle between two lines on the table (degrees, 0..90)."""
        return abs(((a - b) + 90.0) % 180.0 - 90.0)


    def grip_yaws():
        L = FIG_L[0]
        if L is None or is_cactus() or is_mech() or L[0] < 1.3 * max(L[1], 0.01):
            return [0.0]
        a = float(L[2])
        if ang_sep(0.0, a) >= 25:
            return [0.0]
        out = []
        for y in (a + 45.0, a - 45.0):
            y = ((y + 90.0) % 180.0) - 90.0
            if -62 <= y <= 62:
                out.append(round(y, 1))
        out.sort(key=lambda y: abs(y - 15.0))      # the left arm reaches left-forward headings best
        return out + [0.0]


    def fig_attempt_grasp(c, level_only=False):
        small = is_cactus()
        cands = list(FIG_CANDS_SMALL if small else FIG_CANDS)
        if level_only:
            cands = [(p_, h_) for (p_, h_) in cands if p_ == 0]
        yaws = grip_yaws()
        say("fig cands %s (green %.2f) yaws %s" % ("small" if small else "default", FIG_GREEN[0], yaws))
        tried_above = {}
        i = 0
        empties = 0
        while i < len(cands) and i < 12:
            p, h = cands[i]
            i += 1
            if p not in tried_above:
                yw_ok = None
                for yw in yaws:
                    for za in (1.0, 0.985, 1.015):
                        r = mv([c[0], c[1], za], "left", gripper=robo.OPEN, pitch=p, yaw=yw, roll=0, tag="f-above%d" % p)
                        if r.reached:
                            yw_ok = yw
                            break
                    if yw_ok is not None:
                        break
                tried_above[p] = yw_ok
                if yw_ok is None:
                    continue
            elif tried_above[p] is None:
                continue
            else:
                st = robo.state().left
                if abs(st.pitch - p) > 5 or abs(st.tcp_pos[2] - 1.0) > 0.03 or ang_sep(st.yaw, tried_above[p]) > 5:
                    r = mv([c[0], c[1], 1.0], "left", gripper=robo.OPEN, pitch=p, yaw=tried_above[p], roll=0, path="line",
                           tag="f-reab")
                    if not r.reached:
                        continue
            yw = tried_above[p]
            zg = TABLE + h
            r = mv([c[0], c[1], zg], "left", gripper=robo.OPEN, pitch=p, yaw=yw, roll=0, path="line", tag="f-down%d" % p)
            fz = r.final_xyz[2]
            if r.steps_used == 0:
                continue
            if fz > zg + 0.012 and not r.blocked:
                mv([c[0], c[1], 1.0], "left", gripper=robo.OPEN, path="line", tag="f-up-ik")
                continue
            if fz > zg + 0.012 and r.blocked:
                say("fig: descent blocked %.3f above target (fingers on a wide part): grasping there" % (fz - zg))
            g = grip("left", robo.CLOSE, tag="fig")
            w = g.width_m or 0
            if g.holding and 0.02 <= w <= 0.05:
                tcp = np.array(robo.state().left.tcp_pos)
                return p, tcp, w
            grip("left", robo.OPEN)
            if p == 0:

                cur = robo.state().left.tcp_pos
                b = -fwd(robo.state().left.yaw)
                rb = mv([cur[0] + 0.10 * b[0], cur[1] + 0.10 * b[1], cur[2]], "left", gripper=robo.OPEN, pitch=0, yaw=yw,
                        roll=0, path="line", tag="f-backout")
                if rb.steps_used > 0:
                    cur = robo.state().left.tcp_pos
                    mv([cur[0], cur[1], 1.0], "left", gripper=robo.OPEN, path="line", tag="f-bo-up", quiet=True)
            mv([c[0], c[1], 1.0], "left", gripper=robo.OPEN, path="line", tag="f-up-miss")
            if not g.holding and not r.blocked:
                empties += 1
                if empties >= 2:
                    say("fig: closed on nothing twice: the estimate is wrong")
                    return None
            if g.holding and w > 0.05 and h + 0.025 <= 0.175:
                cands.insert(i, (p, round(h + 0.025, 3)))           # squeezed a wide part: try higher
            if g.holding and w < 0.02 and h + 0.02 <= 0.175:
                cands.insert(i, (p, round(h + 0.02, 3)))            # a thin part (an arm): try higher
        return None


    def fig_needs_lift_off(hg):
        return is_mech() or (hg >= 0.15 and not is_cactus())


    def fig_place(p, tcp, width, target):
        hg = tcp[2] - TABLE
        zl = min(tcp[2] + 0.10, 1.10)
        mv([tcp[0], tcp[1], zl], "left", gripper=robo.CLOSE, path="line", tag="f-lift")
        if robo.state().left.gripper < 0.01:
            say("fig: dropped on lift")
            return False
        zs = ([DRAWER_TOP + 0.02 + hg] if p <= 30 else []) + [TABLE + 0.11 + hg, TABLE + 0.09 + hg]
        r = None
        for z in zs:
            z = min(z, 1.14)
            cur = robo.state().left.tcp_pos
            r0 = mv([cur[0], cur[1], z], "left", gripper=robo.CLOSE, path="line", tag="f-zc")
            if not r0.reached:
                continue
            high = (z - hg) > DRAWER_TOP + 0.003
            if not high and target[0] - cur[0] > 0.04:
                # low carry: away from the drawer's front corner first, then forward to the stand
                r1 = mv([target[0], min(cur[1], -0.09), z], "left", gripper=robo.CLOSE, path="line", tag="f-carry1")
                if r1.steps_used == 0:
                    r1 = mv([target[0], min(cur[1], -0.09), z], "left", gripper=robo.CLOSE, path="auto", tag="f-carry1b")
            r = mv([target[0], target[1], z], "left", gripper=robo.CLOSE, path="line", tag="f-carry2")
            if r.steps_used == 0:
                r = mv([target[0], target[1], z], "left", gripper=robo.CLOSE, path="auto", tag="f-carry2b")
            if r.reached:
                break
        if robo.state().left.gripper < 0.01:
            say("fig: dropped during the carry")
            return False
        if r is None or not r.reached:
            say("fig: cannot reach the stand")
        cur = robo.state().left.tcp_pos
        tx, ty, zc0 = float(cur[0]), float(cur[1]), float(cur[2])
        zr = TABLE + hg + 0.004
        # The gripper's finger rail (+-9 cm across, 7 cm behind the grasp point) meets the drawer's top edge when the
        # gripper points straight ahead over the stand (the put-downs that stopped 4-9 cm up): turn it to the left first,

        fz = None
        for yw in (45, 30, 60, 0):
            r = mv([tx, ty, zc0], "left", gripper=robo.CLOSE, pitch=p, yaw=yw, roll=0, path="auto", tag="f-turn%d" % yw)
            if not r.reached:
                continue
            # let it stop swinging, lower to 4 mm above the table
            grip("left", robo.CLOSE, tag="settle")
            r = mv([tx, ty, zr], "left", gripper=robo.CLOSE, pitch=p, yaw=yw, roll=0, path="line", tag="f-lower%d" % yw)
            if r.steps_used == 0:
                continue
            fz = r.final_xyz[2]
            if fz <= zr + 0.015:
                break
            say("fig: put-down at yaw %d blocked %.3f above the table" % (yw, fz - zr))
            mv([tx, ty, zc0], "left", gripper=robo.CLOSE, pitch=p, yaw=yw, roll=0, path="line", tag="f-reup")
            fz = None
        if fz is None:
            cur = robo.state().left.tcp_pos
            r = mv([tx, ty, zr], "left", gripper=robo.CLOSE, path="line", tag="f-lower")
            fz = r.final_xyz[2]
        if fz > zr + 0.015:
            say("fig: put-down blocked %.3f above the table; lifting, shifting 1 cm right / 1.2 cm near, again" % (fz - zr))
            mv([tx, ty, fz + 0.02], "left", gripper=robo.CLOSE, path="line", tag="f-relift")
            tx += 0.010
            ty -= 0.012
            mv([tx, ty, fz + 0.02], "left", gripper=robo.CLOSE, path="line", tag="f-shift")
            mv([tx, ty, zr], "left", gripper=robo.CLOSE, path="line", tag="f-lower2")
        grip("left", robo.CLOSE, tag="settle2")
        st = robo.state().left
        PLACED[0] = {"p": float(p), "yaw": float(st.yaw), "z": float(st.tcp_pos[2]), "hg": hg,
                     "x": float(st.tcp_pos[0]), "y": float(st.tcp_pos[1])}
        FIG_PUT[0] = True
        grip("left", robo.OPEN, tag="fig-release")
        if abs(p) <= 5 and not fig_needs_lift_off(hg):

            back_out(float(st.yaw))
            return True


        fz = robo.state().left.tcp_pos[2]
        r = mv([tx, ty, fz + 0.11], "left", gripper=robo.OPEN, path="line", tag="f-up")
        if r.steps_used == 0:
            mv([tx, ty, fz + 0.08], "left", gripper=robo.OPEN, path="auto", tag="f-up2")
        cur = robo.state().left.tcp_pos
        mv([cur[0], -0.06, max(cur[2], 1.0)], "left", gripper=robo.OPEN, path="auto", tag="f-back")
        home("left")
        return True


    HANDOFF = (-0.30, -0.04)


    FIG_PUT = [False]


    PLACED = [None]


    WIDE_PUSHED = [False]


    ALARM_AT = [None]


    def fig_handoff(tcp):
        hx, hy = HANDOFF
        if ALARM_AT[0] is not None and math.hypot(ALARM_AT[0][0] - hx, ALARM_AT[0][1] - hy) < 0.12:
            hx = -0.20
            if math.hypot(ALARM_AT[0][0] - hx, ALARM_AT[0][1] - hy) < 0.12:
                say("fig: hand-over point taken by the clock")
                return None
        hg = tcp[2] - TABLE
        mv([tcp[0], tcp[1], min(tcp[2] + 0.10, 1.10)], "left", gripper=robo.CLOSE, path="line", tag="h-lift")
        if robo.state().left.gripper < 0.01:
            say("fig: dropped on lift")
            return None
        zc = TABLE + 0.11 + hg
        cur = robo.state().left.tcp_pos
        mv([cur[0], cur[1], zc], "left", gripper=robo.CLOSE, path="line", tag="h-zc")
        r = mv([hx, hy, zc], "left", gripper=robo.CLOSE, path="line", tag="h-carry")
        if r.steps_used == 0:
            r = mv([hx, hy, zc], "left", gripper=robo.CLOSE, path="auto", tag="h-carry2")
        if not r.reached:
            say("fig: hand-over point not reached")
            return None
        grip("left", robo.CLOSE, tag="h-settle")
        zr = TABLE + hg + 0.004
        r = mv([hx, hy, zr], "left", gripper=robo.CLOSE, path="line", tag="h-lower")
        grip("left", robo.CLOSE, tag="h-settle2")
        cur = robo.state().left.tcp_pos
        bx, by = float(cur[0]), float(cur[1])
        grip("left", robo.OPEN, tag="h-release")
        fz = robo.state().left.tcp_pos[2]
        r = mv([bx, by, fz + 0.11], "left", gripper=robo.OPEN, path="line", tag="h-up")
        if r.steps_used == 0:
            mv([bx, by, fz + 0.08], "left", gripper=robo.OPEN, path="auto", tag="h-up2")
        say("fig handed over at (%.3f,%.3f)" % (bx, by))
        return (bx, by)


    FIX_REF = {"cactus": ((0.004, 0.002), 0.020), "wide": ((0.030, -0.018), 0.033), "other": ((0.006, 0.000), 0.018)}


    def base_reading():
        pts = []
        for p in BASE_P:
            s = loc1(p)
            if s is not None and math.hypot(s.center_xyz[0] - STAND[0], s.center_xyz[1] - STAND[1]) < 0.15:
                pts.append((float(s.center_xyz[0]), float(s.center_xyz[1])))
        b = loc1("figurine")
        up = b is not None and (b.height_m or 0) > 0.14
        if not pts:
            return None, up, b
        # the largest group of readings that agree within 2.5 cm (one prompt sometimes reads a neighbour)
        best = None
        for q in pts:
            grp = [r for r in pts if math.hypot(r[0] - q[0], r[1] - q[1]) < 0.025]
            if best is None or len(grp) > len(best):
                best = grp
        if len(best) == 1 and len(pts) >= 2:
            say("fig check: base readings disagree %s" % " ".join(f3(q) for q in pts))
            return None, up, b
        c = (float(np.mean([q[0] for q in best])), float(np.mean([q[1] for q in best])))
        return c, up, b


    POT_R = 0.0275


    BASE_R = 0.046          # Iron Man 0.0425 / Goku 0.049 (round bases, asset meshes)


    HEAD = [None]


    def head_cam():
        if HEAD[0] is None:
            K, T = cam_mats("cam_head")
            HEAD[0] = (K, T, np.linalg.inv(T))
        return HEAD[0]


    def tab_pt(row, col, z=TABLE):
        K, T, _ = head_cam()
        d = np.array([(col - K[0, 2]) / K[0, 0], -(row - K[1, 2]) / K[1, 1], -1.0])
        w = T[:3, :3] @ d
        o = T[:3, 3]
        t = (z - o[2]) / w[2]
        return o + t * w


    def proj_head(p):
        K, T, Ti = head_cam()
        q = Ti @ np.array([p[0], p[1], p[2], 1.0])
        return K[1, 1] * (-q[1]) / (-q[2]) + K[1, 2], K[0, 0] * q[0] / (-q[2]) + K[0, 2]


    def row_for_y(y, col):
        lo, hi = 0.0, 479.0
        for _ in range(30):
            m = (lo + hi) / 2
            if tab_pt(m, col)[1] > y:
                lo = m
            else:
                hi = m
        return (lo + hi) / 2


    def centre_from_front(row_b, col_c, r):
        """Base centre from the lowest image row of a round base (its front edge on the table) and its centre column."""
        yc = float(tab_pt(row_b, col_c)[1]) + r
        return float(tab_pt(row_for_y(yc, col_c), col_c)[0]), yc


    def pot_reading():
        im = robo.image("cam_head")
        rs, cs = [], []
        for x in (STAND[0] - 0.13, STAND[0] + 0.13):
            for y in (STAND[1] - 0.13, STAND[1] + 0.12):
                r_, c_ = proj_head((x, y, TABLE))
                rs.append(r_)
                cs.append(c_)
        r0, r1 = int(max(0, min(rs) - 40)), int(min(479, max(rs) + 2))
        c0, c1 = int(max(0, min(cs))), int(min(639, max(cs)))
        hsv = cv2.cvtColor(np.ascontiguousarray(im[r0:r1 + 1, c0:c1 + 1]), cv2.COLOR_RGB2HSV)
        H, S = hsv[..., 0].astype(int), hsv[..., 1].astype(int)
        m = ((H >= 11) & (H <= 25) & (S >= 205)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        if n <= 1:
            return None
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[i, cv2.CC_STAT_AREA] < 80:
            return None
        mm = lab == i
        rows = np.where(mm.sum(1) >= 3)[0]
        if len(rows) < 6:
            return None
        rb = int(rows.max())
        band = mm[max(0, rb - 4):rb + 1]
        cols = np.where(band.any(0))[0]
        if cols.max() - cols.min() < 6:
            return None
        cc = c0 + (cols.min() + cols.max()) / 2.0
        return centre_from_front(r0 + rb + 0.5, cc, POT_R)


    def box_reading(r=None, wmax=0.15, near=None, rad=0.12, quiet=False):
        r = BASE_R if r is None else r
        near = STAND if near is None else near
        for p in BASE_P:
            try:
                s = robo.segment(p, "cam_head")
            except Exception:
                continue
            if not s.found or s.box is None:
                continue
            b = [float(v) for v in np.array(s.box, float).ravel()]
            if len(b) != 4:
                continue
            cc = (b[0] + b[2]) / 2
            c = centre_from_front(b[3] + 0.5, cc, r)
            wl = tab_pt(b[3], b[0])
            wr = tab_pt(b[3], b[2])
            w = float(wr[0] - wl[0])
            if math.hypot(c[0] - near[0], c[1] - near[1]) < rad and 0.05 < w < wmax:
                return c
            if not quiet and not QUIET[0]:
                say("box reject %s c=(%.3f,%.3f) w=%.3f" % (p[:10], c[0], c[1], w))
        return None


    HULK_R, MECH_R = 0.06, 0.071


    def precise_base():
        try:
            if is_cactus():
                c = pot_reading()
            elif is_mech():
                c = box_reading(MECH_R, 0.22)
            elif WIDE_PUSHED[0]:
                c = box_reading(HULK_R, 0.22)
            else:
                c = box_reading()
        except Exception as e:
            say("precise error", repr(e)[:100])
            return None
        if c is not None and math.hypot(c[0] - STAND[0], c[1] - STAND[1]) > 0.12:
            return None
        return c


    def fig_correct(wide, scale=1.0, nfix=2, reserve=330):
        kind = "wide" if wide else ("cactus" if is_cactus() else "other")
        ref, thr = FIX_REF[kind]
        thr = thr * scale
        for it in range(nfix + 1):
            pc = None if kind == "wide" else precise_base()
            b = loc1("figurine")
            up = b is not None and (b.height_m or 0) > 0.14
            hb = None if b is None else round(float(b.height_m or 0), 3)
            if pc is not None:
                c, rf = pc, (0.0, 0.0)
                th = max(0.006, (0.010 if kind == "cactus" else 0.013) * scale)
                src = "img"
            else:
                c, up2, b2 = base_reading()
                rf, th, src = ref, thr, "loc"
            if c is None:
                say("fig check: base not found; body h=%s" % hb)
                return
            dev = (c[0] - STAND[0] - rf[0], c[1] - STAND[1] - rf[1])
            say("fig check %d %s: base (%.3f,%.3f) dev (%.3f,%.3f) |%.3f| thr %.3f kind %s body h=%s" % (
                it, src, c[0], c[1], dev[0], dev[1], math.hypot(*dev), th, kind, hb))
            if not up or math.hypot(*dev) < th or it == nfix:
                return
            P = PLACED[0]
            if P is None or abs(P["p"]) > 5:
                say("fig fix: not after a level put-down")
                return
            if NSTEP[0] > STEP_LIM[0] - reserve:
                say("fig fix: no step budget (%d of %d)" % (NSTEP[0], STEP_LIM[0]))
                return
            if math.hypot(*dev) > (0.10 if src == "img" else 0.13):
                say("fig fix: too far, not trusted")
                return
            if not fix_once(dev, P, at=(c if src == "img" else None)):
                return


    def lift_off():
        cur = robo.state().left.tcp_pos
        r = mv([cur[0], cur[1], cur[2] + 0.11], "left", gripper=robo.OPEN, path="line", tag="lift-off")
        if r.steps_used == 0:
            mv([cur[0], cur[1], cur[2] + 0.08], "left", gripper=robo.OPEN, path="auto", tag="lift-off2")
        cur = robo.state().left.tcp_pos
        mv([cur[0], -0.06, max(cur[2], 1.0)], "left", gripper=robo.OPEN, path="auto", tag="lift-back")
        home("left")


    def back_out(yw):
        cur = np.array(robo.state().left.tcp_pos, float)
        b = -fwd(yw)
        r = mv([cur[0] + 0.10 * b[0], cur[1] + 0.10 * b[1], cur[2]], "left", gripper=robo.OPEN, pitch=0, yaw=yw, roll=0,
               path="line", tag="fix-out")
        if r.steps_used == 0:
            mv([cur[0], cur[1], cur[2] + 0.05], "left", gripper=robo.OPEN, path="line", tag="fix-out-up")
        cur = robo.state().left.tcp_pos
        mv([cur[0], cur[1], cur[2] + 0.10], "left", gripper=robo.OPEN, path="line", tag="fix-up")
        cur = robo.state().left.tcp_pos
        r = mv([cur[0], min(cur[1], -0.06), max(cur[2], 1.0)], "left", gripper=robo.OPEN, path="auto", tag="fix-back")
        if r.steps_used == 0:
            mv([cur[0], cur[1], max(cur[2], 1.06)], "left", gripper=robo.OPEN, path="line", tag="fix-back-up")
        home("left")


    def fix_once(dev, P, at=None):

        # several cm off, and gripping at them missed)
        gx, gy = (P["x"], P["y"]) if at is None else (float(at[0]), float(at[1]))
        z, yw = P["z"], P["yaw"]
        grip("left", robo.OPEN, tag="fix-open")
        r = None
        for za in (z + 0.11, z + 0.08):
            r = mv([gx, gy, za], "left", gripper=robo.OPEN, pitch=0, yaw=yw, roll=0, path="auto", tag="fix-above")
            if r.reached:
                break
        if r is None or not r.reached:
            say("fig fix: cannot get above it")
            home("left")
            return False
        r = mv([gx, gy, z], "left", gripper=robo.OPEN, pitch=0, yaw=yw, roll=0, path="line", tag="fix-down")
        fz = r.final_xyz[2]
        if fz > z + 0.02:
            say("fig fix: descent stopped %.3f high: leave it" % (fz - z))
            mv([gx, gy, z + 0.11], "left", gripper=robo.OPEN, path="line", tag="fix-up0")
            home("left")
            return False
        g = grip("left", robo.CLOSE, tag="fix")
        w = g.width_m or 0
        if not g.holding or not (0.012 <= w <= 0.065):
            say("fig fix: no grip (w %.3f): leave it" % w)
            grip("left", robo.OPEN, tag="fix-open2")
            cur = robo.state().left.tcp_pos
            mv([cur[0], cur[1], cur[2] + 0.11], "left", gripper=robo.OPEN, path="line", tag="fix-up1")
            home("left")
            return False
        cur = np.array(robo.state().left.tcp_pos, float)
        zl = cur[2] + 0.010
        mv([cur[0], cur[1], zl], "left", gripper=robo.CLOSE, pitch=0, yaw=yw, roll=0, path="line", tag="fix-lift", quiet=True)
        d = math.hypot(*dev)
        n = max(1, int(math.ceil(d / 0.005)))
        for i in range(1, n + 1):
            mv([cur[0] - dev[0] * i / n, cur[1] - dev[1] * i / n, zl], "left", gripper=robo.CLOSE, pitch=0, yaw=yw, roll=0,
               path="line", tag="fix-slide", quiet=True)
        tx, ty = cur[0] - dev[0], cur[1] - dev[1]
        P["x"], P["y"] = float(tx), float(ty)
        r = mv([tx, ty, cur[2] - 0.001], "left", gripper=robo.CLOSE, pitch=0, yaw=yw, roll=0, path="line", tag="fix-lower")
        grip("left", robo.CLOSE, tag="fix-settle")
        grip("left", robo.OPEN, tag="fix-release")
        if fig_needs_lift_off(P["hg"]):
            lift_off()
        else:
            back_out(yw)
        say("fig fix: moved by (%.3f,%.3f), step %d" % (-dev[0], -dev[1], NSTEP[0]))
        return True


    def alarm_ok(s):
        c = s.center_xyz
        if not (-0.52 < c[0] < 0.06 and -0.37 < c[1] < 0.07):
            return False
        if not (0.03 < (s.height_m or 0) < 0.12 and (s.length_m or 0) < 0.12):
            return False
        if FIG_PUT[0] and math.hypot(c[0] - STAND[0], c[1] - STAND[1]) < 0.06:
            return False
        return True


    def alarm_loose(s):
        c = s.center_xyz
        if not (-0.52 < c[0] < 0.06 and -0.37 < c[1] < 0.07):
            return False
        if not (0.02 < (s.height_m or 0) < 0.13 and (s.length_m or 0) < 0.13):
            return False
        if FIG_PUT[0] and math.hypot(c[0] - STAND[0], c[1] - STAND[1]) < 0.06:
            return False
        return (s.score or 0) >= 0.5


    def find_alarm():
        mv([-0.30, -0.20, 1.10], "left", gripper=robo.OPEN, path="auto", tag="look-up")
        a = loc(["alarm clock", "white alarm clock", "beige box", "white box"],
                lambda s: alarm_ok(s) and (s.views >= 2 or (s.score or 0) > 0.8), tag="alarm")
        if a is None:

            a = loc(["beige box", "alarm clock", "white alarm clock"], alarm_loose, tag="alarm1v")
        if a is None:
            mv([-0.30, -0.22, 1.20], "left", gripper=robo.OPEN, pitch=0, yaw=0, roll=0, path="auto", tag="look-up2")
            a = loc(["alarm clock", "beige box", "white box", "small white box"], alarm_ok, tag="alarm2")
        return a


    ALARM_DONE = [False]


    def do_alarm(a):
        ax_, ay_ = a.center_xyz[0], a.center_xyz[1]
        grip("left", robo.OPEN)
        got = None
        st = robo.state().left.tcp_pos
        if st[2] < 0.99:
            mv([st[0], st[1], 1.0], "left", gripper=robo.OPEN, path="line", tag="a-rise")
        for p, gz in ((0, TABLE + 0.046), (30, TABLE + 0.050), (45, TABLE + 0.054), (60, TABLE + 0.056)):


            off = 0.004 * (p / 45.0) - (0.006 if p >= 30 else 0.0)
            r = mv([ax_, ay_ - off, 1.0], "left", gripper=robo.OPEN, pitch=p, yaw=0, roll=0, tag="a-above%d" % p)
            if not r.reached:
                r = mv([ax_, ay_ - off, 0.95], "left", gripper=robo.OPEN, pitch=p, yaw=0, roll=0, tag="a-above%db" % p)
                if not r.reached:
                    continue
            r = mv([ax_, ay_ - off, gz], "left", gripper=robo.OPEN, pitch=p, yaw=0, roll=0, path="line", tag="a-down%d" % p)
            if r.steps_used == 0:
                continue
            got = p
            break
        if got is None:
            say("alarm: no grasp pose")
            park()
            return False
        p = got
        g = grip("left", robo.CLOSE, tag="alarm")
        if not g.holding:
            grip("left", robo.OPEN)
            mv([ax_, ay_, 0.95], "left", gripper=robo.OPEN, path="line", tag="a-up-miss")
            park()
            return False
        tcp = robo.state().left.tcp_pos
        hg = tcp[2] - TABLE
        zc = DRAWER_TOP + 0.05 + hg
        r = mv([tcp[0], tcp[1], zc], "left", gripper=robo.CLOSE, path="line", tag="a-lift")
        tx = -0.40
        for ty in ((0.13, 0.11, 0.09, 0.07) if p <= 30 else (0.10, 0.085, 0.07)):
            r = mv([tx, ty, zc], "left", gripper=robo.CLOSE, path="auto", tag="a-carry")
            if r.steps_used > 0:
                break
        ty = r.final_xyz[1]
        tx = r.final_xyz[0]
        if robo.state().left.gripper < 0.01:
            say("alarm: dropped during the carry")
            grip("left", robo.OPEN)
            park()
            return False


        zr = DRAWER_TOP + 0.003 + hg
        r = mv([tx, ty, zr + 0.02], "left", gripper=robo.CLOSE, path="line", tag="a-lower")
        grip("left", robo.CLOSE, tag="a-settle")
        r = mv([tx, ty, zr], "left", gripper=robo.CLOSE, path="line", tag="a-lower2")
        grip("left", robo.OPEN, tag="alarm-release")
        cur = robo.state().left.tcp_pos
        mv([cur[0], cur[1], cur[2] + 0.07], "left", gripper=robo.OPEN, path="line", tag="a-up")
        mv([-0.33, -0.06, cur[2] + 0.07], "left", gripper=robo.OPEN, path="line", tag="a-back")
        ALARM_DONE[0] = True
        park()
        return True


    def find_kb(lift=True):
        k = loc(["keyboard", "white computer keyboard", "computer keyboard"],
                lambda s: inbox(s, -0.2, 0.36, -0.33, 0.12) and (s.length_m or 0) > 0.22,
                tag="kb")
        if k is not None or not lift:
            return k

        # with the right arm lifted out of the head camera's view, then home it
        st = robo.state().right.tcp_pos
        if abs(st[0] - 0.30) < 0.03 and abs(st[1] + 0.207) < 0.03:
            mv([0.30, -0.20, 1.10], "right", gripper=robo.OPEN, path="auto", tag="kb-look-up")
            k = loc(["keyboard", "white computer keyboard", "computer keyboard"],
                    lambda s: inbox(s, -0.2, 0.36, -0.33, 0.12) and (s.length_m or 0) > 0.22, tag="kb-up")
            home("right")
        return k


    def push(arm, sx, sy, ex, ey, yaw, tag):
        """Open fingers spread across the push direction; approach from above, then 1 cm steps (no sliding on)."""
        r = mv([sx, sy, 0.84], arm, gripper=robo.OPEN, pitch=90, yaw=yaw, tag=tag + "-above")
        if r.steps_used == 0 and not r.reached:
            return False
        r = mv([sx, sy, ZP], arm, gripper=robo.OPEN, pitch=90, yaw=yaw, path="line", tag=tag + "-down")
        cur_yaw = r.yaw
        d = math.hypot(ex - sx, ey - sy)
        n = max(1, int(math.ceil(d / 0.01)))
        stuck = 0
        for i in range(1, n + 1):
            t = i / n
            r = mv([sx + (ex - sx) * t, sy + (ey - sy) * t, ZP], arm, gripper=robo.OPEN, pitch=90, yaw=cur_yaw,
                   path="line", tag=tag, quiet=True)
            if r.steps_used == 0 or (r.blocked and r.dist_to_target_m > 0.006):
                stuck += 1
                if stuck >= 2:
                    break
            else:
                stuck = 0
        fin = robo.state().arm(arm).tcp_pos
        say("push %s end %s" % (tag, f3(fin)))
        mv([fin[0] - 0.01 * np.sign(ex - sx), fin[1] - 0.01 * np.sign(ey - sy), 0.85], arm, gripper=robo.OPEN, path="line", tag=tag + "-up")
        return True


    def push2(xl, xr, sy, ey, tag, park_left):
        """Both arms, fingers open and spread along x, pointing down; alternate 1 cm steps along +y."""
        X = {"left": xl, "right": xr}
        yaws = {}
        for arm in ("right", "left"):
            r = None
            for dy in (0.0, 0.02, 0.035):
                r = mv([X[arm], sy + dy, 0.84], arm, gripper=robo.OPEN, pitch=90, yaw=0, tag=tag + "-above")
                if r.reached:
                    break
            if r is None or not r.reached:
                say("push2 %s: %s arm cannot reach the start" % (tag, arm))
                for a2 in ("left", "right"):
                    cur = robo.state().arm(a2).tcp_pos
                    if cur[2] < 0.83:
                        mv([cur[0], cur[1], 0.86], a2, gripper=robo.OPEN, path="line", tag=tag + "-abort")
                if park_left:
                    park()
                else:
                    home("left")
                home("right")
                return False
        Y = {}
        for arm in ("right", "left"):
            cur = robo.state().arm(arm).tcp_pos
            r = mv([X[arm], cur[1], ZP], arm, gripper=robo.OPEN, pitch=90, yaw=0, path="line", tag=tag + "-down")
            yaws[arm] = r.yaw
            Y[arm] = float(cur[1])
        y0 = max(Y.values())
        n = max(1, int(math.ceil((ey - y0) / 0.01)))
        stuck = {"left": 0, "right": 0}
        for i in range(1, n + 1):
            y = y0 + (ey - y0) * i / n
            for arm in ("left", "right"):
                if stuck[arm] >= 2:
                    continue
                r = mv([X[arm], y, ZP], arm, gripper=robo.OPEN, pitch=90, yaw=yaws[arm], path="line", tag=tag, quiet=True)
                if r.steps_used == 0 or (r.blocked and r.dist_to_target_m > 0.006):
                    stuck[arm] += 1
                else:
                    stuck[arm] = 0
            if stuck["left"] >= 2 or stuck["right"] >= 2:
                say("push2 %s: stuck at y %.3f (%s)" % (tag, y, stuck))
                break
        fl = robo.state().left.tcp_pos
        fr = robo.state().right.tcp_pos
        say("push2 %s end L %s R %s" % (tag, f3(fl), f3(fr)))
        for arm, f in (("left", fl), ("right", fr)):
            mv([f[0], f[1] - 0.01, 0.85], arm, gripper=robo.OPEN, path="line", tag=tag + "-up")
        if park_left:
            park()
        else:
            home("left")
        home("right")
        return True


    PUSHES = [0]


    LOW_APP = [False]


    def fig_seen(exp, tag, rad=0.12, wrist=False):
        park()
        R = []
        for p, w_ in ((BASE_P[0], 2), ("figurine base", 1), ("the base of the statue", 1)):
            s = loc1(p)
            if s is None:
                continue
            c = s.center_xyz
            if math.hypot(c[0] - exp[0], c[1] - exp[1]) < rad:
                R.append((float(c[0]), float(c[1]), w_))
                say("  seen %s %s (%.3f,%.3f) v=%d" % (tag, p[:12], c[0], c[1], s.views))
        rect = None
        if wrist:
            r = None
            for (dy, z, pt) in ((-0.03, 1.03, 60), (-0.06, 1.0, 55), (-0.10, 0.98, 45)):
                r = mv([exp[0], exp[1] + dy, z], "left", gripper=robo.OPEN, pitch=pt, yaw=0, roll=0, path="auto", tag="look" + tag)
                if r.reached:
                    break
            if r is not None and r.reached:
                for p, w_ in (("figurine", 0), (BASE_P[0], 2)):
                    w = loc1(p, "cam_left_wrist")
                    if w is not None and math.hypot(w.center_xyz[0] - exp[0], w.center_xyz[1] - exp[1]) < rad:
                        if w_ > 0 and w.views >= 2:
                            R.append((float(w.center_xyz[0]), float(w.center_xyz[1]), w_))
                        say("  seen %s wrist %s (%.3f,%.3f) v=%d L=%.3f W=%.3f ax=%.0f" % (tag, p[:12], w.center_xyz[0], w.center_xyz[1],
                                                                                        w.views, w.length_m, w.width_m, w.long_axis_deg))
                        if p == "figurine" and w.length_m is not None and 0.08 < w.length_m < 0.26:
                            rect = (float(w.length_m), float(w.width_m), float(w.long_axis_deg))
            park()
        cs = consensus(R, rad=0.03)

        # within 1 cm at the start poses where locate() is 1-3 cm off next to the drawer
        bx = None
        try:
            bx = box_reading(HULK_R, 0.22, near=exp, rad=rad, quiet=True)
        except Exception as e:
            say("box error", repr(e)[:80])
        if bx is not None and (cs is None or math.hypot(bx[0] - cs[0][0], bx[1] - cs[0][1]) < 0.045):
            say("seen %s: box (%.3f,%.3f), loc %s" % (tag, bx[0], bx[1], None if cs is None else f3(cs[0])))
            return np.array(bx, float), rect
        if cs is None:
            say("seen %s: nothing near %s" % (tag, f3(exp)))
            return None, rect
        say("seen %s: (%.3f,%.3f) support %s of %d" % (tag, cs[0][0], cs[0][1], cs[1], cs[2]))
        return np.array(cs[0], float), rect


    def half_ext(rect, ang):
        if rect is None:
            return 0.09
        L, W, ax = rect
        a = math.radians(ax - ang)
        return float(np.clip(0.5 * (L * abs(math.cos(a)) + W * abs(math.sin(a))), 0.065, 0.115))


    def high_approach(sxy, yaws, G, tag):
        for pt, zh in ((75, 0.97), (90, 0.97), (90, 1.02), (60, 1.0), (45, 1.02)) + (((90, 0.93),) if LOW_APP[0] else ()):
            for yw in yaws:
                if abs(yw) >= 170 and pt < 90:      # tilted with the camera behind = pointing back at the robot
                    continue
                r = mv([sxy[0], sxy[1], zh], "left", gripper=G, pitch=pt, yaw=yw, roll=0, path="auto", tag=tag + "-high")
                if r.steps_used > 0 and np.linalg.norm(np.array(r.final_xyz[:2]) - np.array(sxy[:2])) < 0.05:
                    return True
        say("push %s: no high approach over %s: not coming down through the figurine" % (tag, f3(sxy)))
        return False


    def push_line(sxy, exy, yaw, tag):
        p = None
        cur = robo.state().left.tcp_pos
        yaws = (180, 170, -170) if yaw == 180 else ((90, 100, 80) if yaw == 90 else (yaw,))
        grip("left", robo.OPEN, opening=0.8, tag=tag + "-op8")
        G = robo.KEEP
        if cur[2] > 0.96 and not high_approach(sxy, yaws, G, tag):
            grip("left", robo.OPEN)
            return None
        for yw in yaws:
            r = mv([sxy[0], sxy[1], 0.86], "left", gripper=G, pitch=90, yaw=yw, roll=0, path="auto", tag=tag + "-above")
            if r.reached:
                p, yaw = 90, yw
                break
        if p is None:
            G = robo.OPEN
            grip("left", robo.OPEN)
            if abs(yaw) >= 170:
                yaw = 0
            for pt in (75, 60):
                r = mv([sxy[0], sxy[1], 0.86], "left", gripper=G, pitch=pt, yaw=yaw, roll=0, path="auto", tag=tag + "-above")
                if r.reached:
                    p = pt
                    break
        if p is None:
            return None
        zp = ZP + (0.0 if p == 90 else 0.006)
        r = mv([sxy[0], sxy[1], zp], "left", gripper=G, pitch=p, yaw=yaw, roll=0, path="line", tag=tag + "-down")
        if r.steps_used == 0 or r.final_xyz[2] > zp + 0.02:
            say("push %s: the descent stopped at z %.3f (on the figurine?)" % (tag, r.final_xyz[2]))
            cur = robo.state().left.tcp_pos
            mv([cur[0], cur[1], 0.90], "left", gripper=G, path="line", tag=tag + "-abort")
            if G == robo.KEEP:
                grip("left", robo.OPEN)
            return None
        d = math.hypot(exy[0] - sxy[0], exy[1] - sxy[1])
        n = max(1, int(math.ceil(d / 0.01)))
        stuck = 0
        for i in range(1, n + 1):
            t = i / n
            q = [sxy[0] + (exy[0] - sxy[0]) * t, sxy[1] + (exy[1] - sxy[1]) * t, zp]
            r = mv(q, "left", gripper=G, pitch=p, yaw=yaw, roll=0, path="line", tag=tag, quiet=True)
            if r.steps_used == 0 and p > 60 and G != robo.KEEP:
                # out of reach pointing this steeply: tilt the gripper where it stands, then go on
                for p2 in (75, 60):
                    if p2 >= p:
                        continue
                    zp2 = ZP + 0.006
                    cur = robo.state().left.tcp_pos
                    r2 = mv([cur[0], cur[1], zp2], "left", gripper=robo.OPEN, pitch=p2, yaw=yaw, roll=0, path="line",
                            tag=tag + "-tilt%d" % p2)
                    if r2.steps_used > 0:
                        p, zp = p2, zp2
                        r = mv([q[0], q[1], zp], "left", gripper=robo.OPEN, pitch=p, yaw=yaw, roll=0, path="line", tag=tag,
                               quiet=True)
                        break
            if r.steps_used == 0 or (r.blocked and r.dist_to_target_m > 0.006):
                stuck += 1
                if stuck >= 2:
                    break
            else:
                stuck = 0
        fin = np.array(robo.state().left.tcp_pos, float)
        say("push %s end %s p=%d y=%d" % (tag, f3(fin), p, yaw))
        u = np.array([exy[0] - sxy[0], exy[1] - sxy[1]]) / max(d, 1e-6)
        mv([fin[0] - 0.025 * u[0], fin[1] - 0.025 * u[1], fin[2]], "left", gripper=G, path="line", tag=tag + "-back")
        mv([fin[0] - 0.025 * u[0], fin[1] - 0.025 * u[1], 0.90], "left", gripper=G, path="line", tag=tag + "-up")
        if G == robo.KEEP:
            grip("left", robo.OPEN)
        return fin


    def push_axis(c, rect, k, target, tag, lat=None, wrist_last=False, e_start=None, e_end=None, tol=0.012, budget=3, amax=0.09,
                  short=0.015, split=None):
        ang = 0.0 if k == 0 else 90.0
        yaw = 90 if k == 0 else 180
        ok = True
        for it in range(budget):
            rem = target - c[k]
            if rem < tol or PUSHES[0] >= 10:
                break
            e = half_ext(rect, ang) if e_end is None else e_end
            es = max(e, e_start if e_start is not None else e)
            adv = min(rem - short, amax) if rem > 0.05 else rem
            if split is not None and it == 0 and rem > split + 0.04:
                adv = rem - split
            s = np.array(c, float)
            s[k] = c[k] - es - 0.04
            en = np.array(c, float)
            en[k] = c[k] - e - 0.008 + adv
            if lat is not None:
                s[1 - k] = en[1 - k] = float(np.clip(c[1 - k], lat[0], lat[1]))
            say("push %s%d: centre %.3f -> %.3f (target %.3f), half extent %.3f, pusher %.3f -> %.3f" % (
                tag, it, c[k], c[k] + adv, target, e, s[k], en[k]))
            PUSHES[0] += 1
            fin = push_line(s, en, yaw, "%s%d" % (tag, it))
            if fin is None:
                ok = False
                break
            exp = np.array(c, float)
            exp[k] = c[k] + adv
            c2, r2 = fig_seen(exp, "%s%d" % (tag, it), wrist=wrist_last and target - exp[k] < 0.03)
            if c2 is None:
                return c, rect, False
            if r2 is not None:
                rect = r2
            o = float(c2[k] - fin[k])
            if 0.04 < o < 0.14 and c2[k] - c[k] > 0.02:
                e_end = o - 0.008
                e_start = max(e_start if e_start is not None else 0.0, e_end + 0.01)
                say("push %s%d: contact offset %.3f" % (tag, it, o))
            c = c2
        return c, rect, ok
    _value_getters = {
        'table_z': (lambda: TABLE),
        'elevated_surface_z': (lambda: DRAWER_TOP),
        'target_mat': (lambda: PAD),
        'stand_target': (lambda: STAND),
        'push_z': (lambda: ZP),
        'tall_item_left_ref': (lambda: FIG_L),
        'upright_put_target': (lambda: FIG_PUT),
        'base_reference': (lambda: BASE_P),
        'fix_reference': (lambda: FIX_REF),
        'low_approach_z': (lambda: LOW_APP),
        'park_poses': (lambda: PARK),
        'placed_items': (lambda: PLACED),
        'green_profile': (lambda: FIG_GREEN),
        'alternate_profile': (lambda: CACTUS),
        'wide_pushed_state': (lambda: WIDE_PUSHED),
        'device_target': (lambda: ALARM_AT),
        'push_log': (lambda: PUSHES),
        'base_radius': (lambda: BASE_R),
        'secondary_radius': (lambda: POT_R),
        'head_ref': (lambda: HEAD),
        'upright_candidates': (lambda: FIG_CANDS),
        'step_count': (lambda: NSTEP),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_detect_target_mat = find_pad
    _fn_detect_target_mat.__name__ = 'detect_target_mat'
    _fn_detect_target_mat.__doc__ = 'Detect the rectangular tabletop target mat pose from the head view.'
    _fn_detect_compact_slider = find_mouse
    _fn_detect_compact_slider.__name__ = 'detect_compact_slider'
    _fn_detect_compact_slider.__doc__ = 'Detect a compact tabletop sliding item within a bounding XY search region.'
    _fn_measure_tall_base = precise_base
    _fn_measure_tall_base.__name__ = 'measure_tall_base'
    _fn_measure_tall_base.__doc__ = 'Measure the base center of a tall upright tabletop item.'
    _fn_push_planar = push
    _fn_push_planar.__name__ = 'push_planar'
    _fn_push_planar.__doc__ = 'Approach from above with spread fingers across push direction and push linearly in 1 cm steps from (sx, sy) to (ex, ey).'
    _fn_bimanual_push = push2
    _fn_bimanual_push.__name__ = 'bimanual_push'
    _fn_bimanual_push.__doc__ = 'Use both arms with open spread fingers pointing down in alternating 1 cm steps to push a wide planar object straight forward.'
    _fn_push_along_axis = push_axis
    _fn_push_along_axis.__name__ = 'push_along_axis'
    _fn_push_along_axis.__doc__ = 'Iteratively push an upright base along axis k (0=x, 1=y, increasing) until center reaches target.'
    _fn_grasp_upright_item = fig_attempt_grasp
    _fn_grasp_upright_item.__name__ = 'grasp_upright_item'
    _fn_grasp_upright_item.__doc__ = 'Execute a centered grasp on an upright object at base center c. Returns (pitch, tcp, width) or None.'
    _fn_place_upright_item = fig_place
    _fn_place_upright_item.__name__ = 'place_upright_item'
    _fn_place_upright_item.__doc__ = "Carry a grasped upright item (grasp point tcp, base center directly below) to target XY (see workspace_info()['stand_target']) and set down stably."
    _fn_handover_upright_item = fig_handoff
    _fn_handover_upright_item.__name__ = 'handover_upright_item'
    _fn_handover_upright_item.__doc__ = 'Place a pitched upright item at a central handover spot, release, and lift. Returns base xy or None.'
    _fn_correct_upright_pose = fig_correct
    _fn_correct_upright_pose.__name__ = 'correct_upright_pose'
    _fn_correct_upright_pose.__doc__ = "Inspect and finely correct an upright item's seated base position."
    _fn_align_compact_slider = do_mouse1
    _fn_align_compact_slider.__name__ = 'align_compact_slider'
    _fn_align_compact_slider.__doc__ = 'Grasp, orient, and place a compact sliding item onto the target mat.'
    _fn_reposition_upright_device = do_alarm
    _fn_reposition_upright_device.__name__ = 'reposition_upright_device'
    _fn_reposition_upright_device.__doc__ = 'Grasp and reposition a compact standing device onto an elevated flat surface.'
    _fn_locate_tall_item = locate_fig
    _fn_locate_tall_item.__name__ = 'locate_tall_item'
    _fn_locate_tall_item.__doc__ = "Triangulate a tall upright object's base center across three left-arm wrist views."
    _fn_detect_upright_device = find_alarm
    _fn_detect_upright_device.__name__ = 'detect_upright_device'
    _fn_detect_upright_device.__doc__ = 'Locate a compact standing device on the tabletop.'
    _fn_detect_wide_panel = find_kb
    _fn_detect_wide_panel.__name__ = 'detect_wide_panel'
    _fn_detect_wide_panel.__doc__ = "Detect a wide rectangular tabletop panel's bounding extent."
    return {'queries': {'workspace_info': workspace_info, 'detect_target_mat': _fn_detect_target_mat, 'detect_compact_slider': _fn_detect_compact_slider, 'measure_tall_base': _fn_measure_tall_base}, 'actions': {'push_planar': _fn_push_planar, 'bimanual_push': _fn_bimanual_push, 'push_along_axis': _fn_push_along_axis, 'grasp_upright_item': _fn_grasp_upright_item, 'place_upright_item': _fn_place_upright_item, 'handover_upright_item': _fn_handover_upright_item, 'correct_upright_pose': _fn_correct_upright_pose, 'align_compact_slider': _fn_align_compact_slider, 'reposition_upright_device': _fn_reposition_upright_device, 'locate_tall_item': _fn_locate_tall_item, 'detect_upright_device': _fn_detect_upright_device, 'detect_wide_panel': _fn_detect_wide_panel}, 'values': _value_getters}


MODES = {'single_polygon_align': _build_single_polygon_align, 'dual_polygon_swap': _build_dual_polygon_swap, 'straightedge_align': _build_straightedge_align, 'tabletop_push': _build_tabletop_push}
DEFAULT_MODE = None


def open_mode(mode, robo, emit, inputs):
    selected = DEFAULT_MODE if mode is None else mode
    if selected not in MODES:
        valid = ', '.join(sorted(MODES))
        raise ValueError(f'Unknown mode {selected!r}; choose one of: {valid}')
    return MODES[selected](robo, emit, inputs)
