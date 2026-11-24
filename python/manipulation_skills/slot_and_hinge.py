# Copyright 2026 ActWeave Contributors.
# Portions adapted from PyRUA-Lean / PyRUA-RSI (Apache-2.0); see THIRD_PARTY_NOTICE
# and licenses/PyRUA-Lean.LICENSE.
"""Vertical-slot appliance insertion and lever actuation, hinged enclosure closing and rack storage, and handled-vessel hook hanging."""

import math
import time

import cv2
import numpy as np
from ._common import heading_of_yaw, wrap90, yaw_of_heading


def _build_vertical_slot_appliance(robo, emit, inputs):
    print = emit
    TOP = 0.894


    HALF_T = 0.0059      # half the slice thickness (1.18 cm)


    GAP_C = 0.0123       # slice centre -> centre of the gap to its neighbour (spacing 2.45 cm)


    OPEN_G = 0.22        # grasp opening


    REL_OPEN = 0.50


    DEPTH = 0.016        # grasp point below the tops (fingertips ~2.8 cm into the gap, 2 cm above the rack)


    CLEAR = 0.0045       # inner finger pad to the target's inner face


    GAIN = np.ones(3)


    SUMMARY = []


    def P(*a):
        print(*a)


    def f3(v):
        return "(%.3f,%.3f,%.3f)" % tuple(float(x) for x in v[:3])


    KEY_TAGS = ("descend", "fdescend", "lower", "seat", "lev-press", "fupright")


    def mv(arm, xyz, pitch=None, yaw=None, roll=None, grip=0, path="auto", tag=""):
        xyz = [float(v) for v in xyz]
        try:
            r = robo.move_to(xyz, arm=arm, gripper=grip, pitch=pitch, yaw=yaw, roll=roll, path=path)
        except ValueError as e:
            P("mv", tag, "ValueError", e)
            return None
        if r.reached and not r.blocked and tag not in KEY_TAGS:
            return r
        P("mv %s %s %s p%s y%s: ok=%s d=%.3f z=%.3f blk=%s %s st=%d%s" % (
            tag, arm[0], f3(xyz), pitch, None if yaw is None else round(yaw, 1), int(r.reached),
            r.dist_to_target_m, r.final_xyz[2], int(r.blocked), r.path, r.steps_used,
            (" ik=" + r.ik_error[:50]) if r.ik_error else ""))
        return r


    def moved(r, tol=0.03):
        return r is not None and r.path is not None and r.dist_to_target_m < tol


    def cam_mats(camera):
        m = robo.camera_meta(camera)
        return np.array(m["intrinsic_matrix"], float), np.array(m["extrinsic_matrix"], float)


    def to_plane(rows, cols, K, E, z):
        rows = np.asarray(rows, float)
        cols = np.asarray(cols, float)
        d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(len(rows))], 1) @ E[:3, :3].T
        o = E[:3, 3]
        t = (z - o[2]) / d[:, 2]
        return o[None, :] + d * t[:, None]


    def balanced(img):
        return np.clip(img.astype(np.float32) * GAIN[None, None, :], 0, 255)


    def bread_mask(img):
        a = balanced(img)
        R, G, B = a[..., 0], a[..., 1], a[..., 2]
        return ((G - B) > 28) & (G > 130) & (R > 150) & (R - G < 70)


    def white_mask(img, sat=28, vmin=95):
        a = balanced(img)
        mx, mn = a.max(2), a.min(2)
        return ((mx - mn) < sat) & (mx > vmin), mx


    def ang(v):
        return math.degrees(math.atan2(v[1], v[0]))


    def unit(a_deg):
        a = math.radians(a_deg)
        return np.array([math.cos(a), math.sin(a)])


    def head_rough():
        nonlocal GAIN
        img = robo.image("cam_head")
        K, E = cam_mats("cam_head")
        GAIN = np.ones(3)
        try:
            sg = robo.segment("toaster", "cam_head")
            if sg.found and sg.box is not None:
                b = [int(round(float(v))) for v in list(sg.box)[:4]]
                c0, r0, c1, r1 = b
                if c1 - c0 > 8 and r1 - r0 > 8:
                    dc, dr = (c1 - c0) // 5, (r1 - r0) // 5
                    reg = img[r0 + dr:r1 - dr, c0 + dc:c1 - dc].reshape(-1, 3).astype(np.float32)
                    mxr = reg.max(1)
                    sel = reg[(mxr > 120) & (mxr < 252)]
                    if len(sel) > 50:
                        ref = np.median(sel, axis=0)
                        GAIN = np.clip(225.0 / np.maximum(ref, 1.0), 0.6, 2.5)
                        GAIN = GAIN / max(1.0, GAIN.min())
        except Exception as e:
            P("segment toaster failed", e)
        P("white balance gains", np.round(GAIN, 2))
        m = bread_mask(img)
        m[390:, :] = False
        bread = None
        n, lab, stats, cent = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        best = None
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 60:
                continue
            rr, cc = np.nonzero(lab == i)
            W = to_plane(rr, cc, K, E, 0.885)
            c = np.median(W[:, :2], 0)
            if not (-0.42 < c[0] < 0.04 and -0.25 < c[1] < 0.03):
                continue
            sc = len(rr)
            if sc > 6000:
                continue
            if best is None or sc > best[0]:
                best = (sc, c)
        if best is not None:
            bread = best[1]
        sam = None
        for prompt in ("slices of bread in a toast rack", "bread slices", "bread", "toast rack", "slices of toast"):
            try:
                sg = robo.segment(prompt, "cam_head")
                if sg.found and sg.centroid is not None:
                    bp = robo.back_project(int(sg.centroid[0]), int(sg.centroid[1]), "cam_head")
                    xy = np.array(bp.xyz[:2], float)
                    if -0.42 < xy[0] < 0.04 and -0.25 < xy[1] < 0.03:
                        sam = xy
                        break
            except Exception as e:
                P("segment bread failed", e)
        P("bread colour blob", None if bread is None else np.round(bread, 3), "sam", None if sam is None else np.round(sam, 3))
        if sam is not None and (bread is None or np.linalg.norm(bread - sam) > 0.06):
            bread = sam
        wm, _ = white_mask(img)
        wm[:90, :] = False
        wm[335:, :] = False
        rr, cc = np.nonzero(wm)
        toaster = None
        if len(rr) > 100:
            W = to_plane(rr, cc, K, E, 0.92)
            ok = (W[:, 0] > 0.02) & (W[:, 0] < 0.48) & (W[:, 1] > -0.25) & (W[:, 1] < 0.1)
            if ok.sum() > 100:
                toaster = np.median(W[ok, :2], 0) + np.array([0.03, 0.06])
        P("head rough: bread", None if bread is None else np.round(bread, 3), "toaster",
          None if toaster is None else np.round(toaster, 3))
        return bread, toaster


    MODELS = {
        "t0": dict(sy=(-0.026, 0.0255), sx=0.0035, lev=0.0065, lev_z=0.886, top=0.925, L=0.2135, trav=0.064),
        "t1": dict(sy=(-0.030, 0.0305), sx=0.0, lev=0.011, lev_z=0.855, top=0.920, L=0.227, trav=0.052),
        "t2": dict(sy=(-0.025, 0.025), sx=-0.0045, lev=0.009, lev_z=0.889, top=0.941, L=0.247, trav=0.086),
        "t4": dict(sy=(-0.017, 0.017), sx=0.0, lev=0.0125, lev_z=0.885, top=0.930, L=0.226, trav=0.043),
    }


    FLOOR = {"t0": 0.797, "t1": 0.827}


    def sam_box(prompt, cam, grow=0.12):
        try:
            sg = robo.segment(prompt, cam)
        except Exception as e:
            P("segment failed", prompt, e)
            return None
        if not sg.found or sg.box is None:
            return None
        c0, r0, c1, r1 = [float(v) for v in list(sg.box)[:4]]
        if c1 - c0 < 10 or r1 - r0 < 10:
            return None
        gc, gr = grow * (c1 - c0), grow * (r1 - r0)
        return (int(max(0, c0 - gc)), int(max(0, r0 - gr)), int(min(640, c1 + gc)), int(min(480, r1 + gr)), float(sg.score or 0))


    def finish_fit(fit, cen):
        mdl = MODELS[fit["model"]]
        u = fit["u"]
        lx = -u
        ly = np.array([-lx[1], lx[0]])
        fit["cen"] = cen
        fit["lx"], fit["ly"] = lx, ly
        fit["slots"] = [cen + mdl["sx"] * lx + o * ly for o in mdl["sy"]]
        fit["lever"] = cen + (mdl["L"] / 2 + mdl["lev"]) * lx
        fit["top"] = mdl["top"]
        SUMMARY.append("toaster %s W=%.3f L=%.3f v=%.0f" % (fit["model"], fit["W"], fit["L"], fit["meanv"]))
        P("toaster: model %s centre (%.3f,%.3f) yaw %.1f slots %s lever (%.3f,%.3f)" % (
            fit["model"], cen[0], cen[1], ang(lx), [tuple(np.round(s, 3)) for s in fit["slots"]],
            fit["lever"][0], fit["lever"][1]))
        return fit


    def locate_toaster():
        best = None
        for prompt in ("toaster", "white toaster", "white box"):
            try:
                s = robo.locate(prompt, "cam_head")
            except Exception as e:
                P("locate failed", prompt, e)
                continue
            if not s.found or s.center_xyz is None or s.width_m is None or s.length_m is None or s.long_axis_deg is None:
                continue
            c = np.array(s.center_xyz[:2], float)
            P("locate %s: c (%.3f,%.3f) L %.3f W %.3f axis %.1f views %s note %s" % (
                prompt, c[0], c[1], s.length_m, s.width_m, s.long_axis_deg, s.views, (s.note or "")[:40]))
            if not (0.03 < c[0] < 0.42 and -0.16 < c[1] < 0.0):
                continue
            if not (0.10 < s.width_m < 0.185 and 0.17 < s.length_m < 0.30):
                continue
            sc = (s.views or 1) - 0.5 * bool(s.note)
            if best is None or sc > best[0]:
                best = (sc, s, c)
        if best is None:
            P("locate toaster: nothing usable")
            return None
        s, c = best[1], best[2]
        u = unit(float(s.long_axis_deg))
        if u[1] < 0:
            u = -u
        W, L = float(s.width_m), float(s.length_m)
        fit = {"c": c, "L": L, "W": W, "u": u, "side": np.array([u[1], -u[0]]), "meanv": 0.0, "border_frac": 0.0,
               "front": -L / 2, "back": L / 2, "front_on_border": False, "back_on_border": False}
        fit["model"] = "t4" if W < 0.143 else "t2"
        # the footprint includes the lever tab in front (t2 2.3 cm, t4 2 cm): its middle is ~1.1 cm in front of the body's
        SUMMARY.append("locate-fit")
        return finish_fit(fit, c + 0.011 * u)


    T2_PRESS = [0]


    def press_t2(fit):
        u = np.asarray(fit["u"], float)
        yaw = yaw_of_heading(u)
        sc = np.asarray(fit["lever"], float)
        robo.set_gripper("right", robo.CLOSE)
        st = robo.state().right.tcp_pos
        if st[2] < 1.0:
            mv("right", [st[0], st[1], 1.0], grip=1, path="line", tag="t2-up0")
        offs = (0.014, 0.006, 0.022, 0.0)
        k0 = T2_PRESS[0]
        T2_PRESS[0] += 1
        for j in range(2):
            back = offs[(k0 + j) % len(offs)]
            done = False
            for pitch in (50, 60, 40):
                g = sc - back * u
                a = g - 0.045 * u
                r = mv("right", [a[0], a[1], 0.935], pitch=pitch, yaw=yaw, roll=0, grip=1, path="auto", tag="t2-a%d" % pitch)
                if not moved(r, 0.012):
                    continue
                r = mv("right", [g[0], g[1], 0.888], grip=1, path="line", tag="t2-over")
                if not moved(r, 0.012):
                    mv("right", [a[0], a[1], 0.935], grip=1, path="line", tag="t2-out")
                    continue
                z = 0.888
                nst = 0
                for zt in (0.858, 0.828, 0.800):
                    r = mv("right", [g[0], g[1], zt], grip=1, path="line", tag="t2-press")
                    nst += r.steps_used if r is not None else 0
                    z = float(robo.state().right.tcp_pos[2])
                    if z > zt + 0.012:
                        break
                P("t2 lever press: pitch %d back %.3f ended at z %.3f (%d steps)" % (pitch, back, z, nst))
                c = robo.state().right.tcp_pos
                mv("right", [c[0] - 0.05 * u[0], c[1] - 0.05 * u[1], c[2] + 0.01], grip=1, path="line", tag="t2-back")
                c = robo.state().right.tcp_pos
                mv("right", [c[0], c[1], max(c[2] + 0.06, 0.94)], grip=1, path="line", tag="t2-up")
                done = True
                if z < 0.812:
                    SUMMARY.append("t2 press %.3f" % z)
                    return True
                break
            if not done:
                P("t2 lever: no reachable press pose (back %.3f)" % back)
        return False


    def press_lever(fit, order=((10, 0.0145, 0.011), (30, 0.015, 0.011), (55, 0.015, 0.011), (90, 0.022, 0.013))):
        if fit["model"] == "t2" and press_t2(fit):
            return True
        mdl = MODELS[fit["model"]]
        lever = np.asarray(fit["lever"], float)
        u = np.asarray(fit["u"], float)
        yaw = yaw_of_heading(u)
        top = mdl["lev_z"]
        zb = top - mdl["trav"] - 0.004
        robo.set_gripper("right", robo.CLOSE)
        st = robo.state().right.tcp_pos
        if st[2] < 1.0:
            mv("right", [st[0], st[1], 1.0], grip=1, path="line", tag="lev-up0")
        for pitch, back, low in order:
            g = lever - back * u
            a = g - 0.03 * u
            r = mv("right", [a[0], a[1], top + 0.05], pitch=pitch, yaw=yaw, roll=0, grip=1, path="auto", tag="lev-a%d" % pitch)
            if not moved(r, 0.012):
                continue
            r = mv("right", [g[0], g[1], top + 0.03 + (0.002 if pitch < 50 else 0.0)], pitch=pitch, yaw=yaw, roll=0, grip=1,
                   path="line", tag="lev-over")
            if not moved(r, 0.012):
                continue
            r = mv("right", [g[0], g[1], zb + low], grip=1, path="line", tag="lev-press")
            z = robo.state().right.tcp_pos[2]

            stall = 0
            for _ in range(8):
                if z <= zb + low + 0.012 or stall >= 2 or mdl["trav"] < 0.01:
                    break
                mv("right", [g[0], g[1], max(zb + low, z - 0.012)], grip=1, path="line", tag="lev-push")
                z2 = robo.state().right.tcp_pos[2]
                stall = stall + 1 if z2 > z - 0.003 else 0
                z = min(z, z2)
            P("lever press: pitch %d ended at z %.3f (target %.3f, lever top at rest %.3f)" % (pitch, z, zb + low, top))
            if pitch < 80:
                # slide back off the lever before rising (rising from under its lip would lift it again)
                for bk, pth in ((0.04, "line"), (0.025, "line"), (0.04, "auto"), (0.015, "line")):
                    b = g - bk * u
                    rb = mv("right", [b[0], b[1], z + 0.004], grip=1, path=pth, tag="lev-back")
                    if moved(rb, 0.01):
                        break
                else:
                    sd = np.array([-u[1], u[0]])
                    for sgn in (1.0, -1.0):
                        b = g - 0.015 * u + sgn * 0.035 * sd
                        rb = mv("right", [b[0], b[1], z + 0.006], grip=1, path="line", tag="lev-side")
                        if moved(rb, 0.012):
                            break
            st = robo.state().right.tcp_pos
            mv("right", [st[0], st[1], st[2] + 0.07], grip=1, path="line", tag="lev-up")
            if z < zb + low + 0.02 or mdl["trav"] < 0.01:
                return True
            P("lever press stopped high: next pose")
        P("lever: no reachable press pose")
        return False


    def find_bands(Pxy):
        best = None
        for th in np.arange(-28.0, 28.1, 1.0):
            n = unit(th)
            s = Pxy @ n
            h, _ = np.histogram(s, bins=np.arange(s.min() - 0.002, s.max() + 0.003, 0.001))
            sc = float((h.astype(float) ** 2).sum())
            if best is None or sc > best[0]:
                best = (sc, th)
        th = best[1]
        n = unit(th)
        u = np.array([-n[1], n[0]])
        s = Pxy @ n
        t = Pxy @ u
        edges = np.arange(s.min() - 0.002, s.max() + 0.003, 0.001)
        h, _ = np.histogram(s, bins=edges)
        hs = np.convolve(h, np.ones(3) / 3.0, mode="same")
        on = hs > 0.22 * hs.max()
        bands = []
        i = 0
        while i < len(on):
            if on[i]:
                j = i
                while j + 1 < len(on) and on[j + 1]:
                    j += 1
                lo, hi = edges[i], edges[j + 1]
                sel = (s >= lo) & (s <= hi)
                if hi - lo >= 0.004 and sel.sum() > 60:
                    tc = t[sel]
                    bands.append({"s": float(np.median(s[sel])), "lo": float(lo), "hi": float(hi),
                                  "t0": float(np.percentile(tc, 3)), "t1": float(np.percentile(tc, 97)),
                                  "n_px": int(sel.sum())})
                i = j + 1
            else:
                i += 1
        for b in bands:
            b["len"] = b["t1"] - b["t0"]
            b["w"] = b["hi"] - b["lo"]
        return th, n, u, s, t, bands


    def look_at(arm, xy, H=0.11, shift_ok=False):
        """Wrist camera of `arm` about H above the slice tops over xy, looking (nearly) straight down, with
        the fingers along the slices (heading across the table towards the other side)."""
        side = 90.0 if arm == "right" else -90.0
        st = robo.state().arm(arm)
        if abs(st.gripper - OPEN_G) > 0.03:
            robo.set_gripper(arm, robo.CLOSE)
            robo.set_gripper(arm, robo.OPEN, opening=OPEN_G)
        for pitch, yaw, hh in ((60, side, H), (60, side, H - 0.025), (45, side, H), (60, 0.0, H), (45, 0.0, H)):
            hd = heading_of_yaw(yaw)
            if pitch == 60:
                g = np.asarray(xy) - 0.014 * hd
                z = TOP + hh - 0.0775
            else:
                g = np.asarray(xy) - 0.035 * hd
                z = TOP + hh - 0.070
            r = mv(arm, [g[0], g[1], z], pitch=pitch, yaw=yaw, roll=0, path="auto", tag="look")
            if moved(r, 0.02) and r.orientation_error_deg < 6:
                return "cam_%s_wrist" % arm

        # repairs): look from a point shifted toward the table centre; the camera still sees the rack from 4-7 cm aside
        sgn = 1.0 if arm == "left" else -1.0
        for dx in ((0.04, 0.07) if shift_ok else ()):
            for pitch, yaw, hh in ((60, side, H), (45, side, H)):
                hd = heading_of_yaw(yaw)
                q = np.asarray(xy, float) + np.array([sgn * dx, 0.0])
                g = q - (0.014 if pitch == 60 else 0.035) * hd
                z = TOP + hh - (0.0775 if pitch == 60 else 0.070)
                r = mv(arm, [g[0], g[1], z], pitch=pitch, yaw=yaw, roll=0, path="auto", tag="look-s")
                if moved(r, 0.02) and r.orientation_error_deg < 6:
                    P("look: shifted %.2f toward the centre" % dx)
                    return "cam_%s_wrist" % arm
        return None


    FALLBACK = [False]


    def box_bright_mask(img, cam):
        """Fallback when the colour mask fails (random tables / coloured light): the bright pixels inside
        the SAM3 box of the slices (slice tops are lit, the gaps between them are dark)."""
        box = None
        for prompt in ("slices of bread", "bread", "toast"):
            box = sam_box(prompt, cam, grow=0.03)
            if box is not None:
                break
        if box is None:
            return None
        c0, r0, c1, r1 = box[:4]
        a = balanced(img)[r0:r1, c0:c1]
        g = a.max(2).astype(np.uint8)
        thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = np.zeros(img.shape[:2], bool)
        m[r0:r1, c0:c1] = g > thr
        P("view: box fallback", box[:4], "otsu", thr, "px", int(m.sum()))
        return m


    def view(cam, centre, radius):
        img = robo.image(cam)
        K, E = cam_mats(cam)
        m = bread_mask(img)
        rr, cc = np.nonzero(m)
        W = to_plane(rr, cc, K, E, TOP)[:, :2] if len(rr) else np.zeros((0, 2))
        W = W[np.linalg.norm(W - np.asarray(centre)[None, :], axis=1) < radius] if len(W) else W
        if len(W) < 200:
            P("view: few bread px", len(rr), len(W))
            m = box_bright_mask(img, cam)
            if m is None:
                return None
            rr, cc = np.nonzero(m)
            if len(rr) < 200:
                return None
            W = to_plane(rr, cc, K, E, TOP)[:, :2]
            W = W[np.linalg.norm(W - np.asarray(centre)[None, :], axis=1) < radius]
            if len(W) < 200:
                P("view: few px near centre", len(W))
                return None
        th, n, u, s, t, bands = find_bands(W)
        bands = [b for b in bands if b["len"] > 0.05 and b["w"] < 0.034]
        if not bands and not FALLBACK[0]:
            FALLBACK[0] = True
            try:
                m2 = box_bright_mask(img, cam)
                if m2 is not None:
                    rr2, cc2 = np.nonzero(m2)
                    if len(rr2) >= 200:
                        W2 = to_plane(rr2, cc2, K, E, TOP)[:, :2]
                        W2 = W2[np.linalg.norm(W2 - np.asarray(centre)[None, :], axis=1) < radius]
                        if len(W2) >= 200:
                            th, n, u, s, t, bands = find_bands(W2)
                            bands = [b for b in bands if b["len"] > 0.05 and b["w"] < 0.034]
            finally:
                FALLBACK[0] = False
        camx = float(E[:3, 3][:2] @ n)
        P("view %s th %.1f cam_s %.3f bands(s,lo,hi,len)=%s" % (
            cam, th, camx, [(round(b["s"], 3), round(b["lo"], 3), round(b["hi"], 3), round(b["len"], 3)) for b in bands]))
        if not bands:
            return None
        return {"th": th, "n": n, "u": u, "s": s, "t": t, "bands": bands, "cam_s": camx}


    def measure_target(arm, guess, o, th0=0.0):
        """Camera right above the gap inside the guessed outermost slice.  The target's outer edge is clean
        (its outer face is turned away from the camera): centre = edge - 6 mm.  The gap between it and the
        neighbour is seen from straight above: the inner finger goes into its middle."""
        th = th0
        res = None
        for it in range(2):
            n = unit(th)
            cam_xy = guess - o * GAP_C * n
            cam = look_at(arm, cam_xy)
            if not cam:
                return res
            v = view(cam, guess, 0.075)
            if v is None:
                return res
            n = v["n"]
            th = v["th"]
            gs = float(guess @ n)
            cands = [b for b in v["bands"] if -0.026 < o * (b["s"] - gs) < 0.035 and 0.005 < b["w"] < 0.032]
            if not cands:
                P("target: no band near the guess")
                return res
            b = max(cands, key=lambda q: o * q["s"])
            sel = (v["s"] >= b["lo"] - 0.002) & (v["s"] <= b["hi"] + 0.002)
            ss = v["s"][sel]
            edge = float(np.percentile(ss, 98.5)) if o > 0 else float(np.percentile(ss, 1.5))
            sc = edge - o * HALF_T
            inner = float(np.percentile(ss, 1.5)) if o > 0 else float(np.percentile(ss, 98.5))
            g_t = sc - o * GAP_C
            g = g_t
            nb = [q for q in v["bands"] if 0.012 < o * (sc - q["s"]) < 0.040]
            gap_w = None
            if nb:
                q = max(nb, key=lambda q: o * q["s"])
                sq = v["s"][(v["s"] >= q["lo"] - 0.002) & (v["s"] <= q["hi"] + 0.002)]
                nb_edge = float(np.percentile(sq, 98.5)) if o > 0 else float(np.percentile(sq, 1.5))
                gap_w = o * (inner - nb_edge)
                g_seen = 0.5 * (inner + nb_edge)
                if 0.002 < gap_w < 0.016 and abs(g_seen - g_t) < 0.005:
                    g = 0.5 * (g + g_seen) if gap_w > 0.010 else g_seen
            tm = 0.5 * (b["t0"] + b["t1"])
            T = sc * n + tm * v["u"]
            P("target %s: band [%.3f,%.3f] edge %.3f -> centre s %.3f, gap %s -> finger at s %.3f (cam_s %.3f) xy (%.3f,%.3f) len %.3f" % (
                arm, b["lo"], b["hi"], edge, sc, None if gap_w is None else round(gap_w, 4), g, v["cam_s"], T[0], T[1], b["len"]))
            res = {"T": T, "g": g, "sc": sc, "th": th, "n": n, "u": v["u"], "tm": tm, "len": b["len"]}
            if abs(v["cam_s"] - g) < 0.008:
                return res
            guess = T
        return res


    GRASP_TRIES = ((0.0, 0.22, 0.016), (0.0015, 0.26, 0.022), (-0.0015, 0.26, 0.022), (0.003, 0.28, 0.026))


    PULL = 0.012


    GOOD_W = 0.0145      # width of a full-thickness grip (a pinched top edge reads ~0.010 and slips out on the lift)


    LAST_DEPTH = [DEPTH]


    def set_open(arm, opening):
        st = robo.state().arm(arm)
        if abs(st.gripper - opening) > 0.03:
            robo.set_gripper(arm, robo.CLOSE)
            gg = robo.set_gripper(arm, robo.OPEN, opening=opening)
            P("opening now %.3f" % gg.opening)


    def grasp(arm, tgt, o, pitches, allow_pull=False, du=0.0, tries=None, prefer_full=False):
        th = tgt["th"]
        n = tgt["n"]
        yaw = wrap90(th)
        edge = tgt["sc"] + o * HALF_T
        weak = None
        pfirst = None
        tl = GRASP_TRIES if tries is None else tries
        for attempt, (delta, opn, depth) in enumerate(tl):
            hg = (0.002 + 0.109 * opn) / 2.0
            sg = edge - o * (2 * HALF_T + CLEAR - hg) + o * delta
            G = sg * n + (tgt["tm"] + du) * tgt["u"]
            set_open(arm, opn)
            pused = None
            plist = pitches if pfirst is None else (pfirst,) + tuple(q for q in pitches if q != pfirst)
            for p in plist:
                r = mv(arm, [G[0], G[1], TOP + 0.022], pitch=p, yaw=yaw, roll=0, path="auto", tag="hover")
                if moved(r, 0.012) and r.orientation_error_deg < 4:
                    pused = p
                    break
            if pused is None:
                P("grasp: no reachable hover")
                return None
            pfirst = pused
            r = mv(arm, [G[0], G[1], TOP - depth], path="line", tag="descend")
            LAST_GRASP[0] = (np.array(G, float), float(robo.state().arm(arm).tcp_pos[2]), pused, yaw)
            z = robo.state().arm(arm).tcp_pos[2]
            if z > TOP - 0.006:
                P("grasp: blocked at %.3f (attempt %d)" % (z, attempt))
                mv(arm, [G[0], G[1], TOP + 0.03], path="line", tag="back")
                continue
            g = robo.set_gripper(arm, robo.CLOSE)
            P("grip %s p%d z %.3f att %d: holding=%s width=%s" % (arm, pused, z, attempt, g.holding, g.width_m))
            WEAK[0] = False
            if g.holding and g.width_m is not None and GOOD_W <= g.width_m < 0.03:
                LAST_DEPTH[0] = depth
                return pused
            if g.holding and g.width_m is not None and PINCH_MIN <= g.width_m < GOOD_W:
                deeper = prefer_full and g.width_m < 2 * HALF_T and any(d > depth for _, _, d in tl[attempt + 1:])
                if not deeper:
                    LAST_DEPTH[0] = depth
                    WEAK[0] = True
                    P("grasp: pinched (%.4f): kept, slow lift" % g.width_m)
                    return pused
            if allow_pull and g.holding and g.width_m is not None and 0.004 < g.width_m < GOOD_W:

                # Pull the pinched top outward (the slice tilts away from its neighbour), let go, measure again.
                pl = G + o * PULL * n
                r = mv(arm, [pl[0], pl[1], z], grip=1, path="line", tag="pull")
                robo.set_gripper(arm, robo.OPEN, opening=opn)
                st = robo.state().arm(arm)
                mv(arm, [st.tcp_pos[0], st.tcp_pos[1], TOP + 0.03], path="line", tag="pull-up")
                return "pulled"
            if g.holding and g.width_m is not None and 0.004 < g.width_m < GOOD_W and attempt == len(tl) - 1:
                LAST_DEPTH[0] = depth
                P("grasp: keeping a narrow grip")
                return pused
            robo.set_gripper(arm, robo.OPEN, opening=opn)
            mv(arm, [G[0], G[1], TOP + 0.03], path="line", tag="back")
        return None


    def rz(a):
        c, s_ = math.cos(a), math.sin(a)
        return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


    def ry(a):
        c, s_ = math.cos(a), math.sin(a)
        return np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])


    def rx(a):
        c, s_ = math.cos(a), math.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s_], [0.0, s_, c]])


    def orient(p, y, r):
        return rz(math.radians(90.0 + y)) @ ry(math.radians(p)) @ rx(math.radians(r))


    def wrap180(d):
        while d > 180:
            d -= 360
        while d <= -180:
            d += 360
        return d


    def angles_of(R):
        pt = R[:, 0]
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -pt[2]))))
        yaw = math.degrees(math.atan2(pt[1], pt[0])) - 90.0
        base = orient(pitch, yaw, 0.0)
        rest = base.T @ R
        roll = math.degrees(math.atan2(rest[2, 1], rest[1, 1]))
        return pitch, wrap180(yaw), wrap180(roll)


    def tilted(n2, u2, alpha_deg, p_deg):
        """Gripper angles whose pointing direction lies in the plane of a slice leaning alpha (top towards +n),
        heading along the slice (u) at pitch ~p, fingers closing along the slice normal.  Also the slice's up."""
        a = math.radians(alpha_deg)
        pp = math.radians(p_deg)
        n3 = np.array([n2[0], n2[1], 0.0])
        u3 = np.array([u2[0], u2[1], 0.0])
        z3 = np.array([0.0, 0.0, 1.0])
        up = math.cos(a) * z3 + math.sin(a) * n3
        nn = math.cos(a) * n3 - math.sin(a) * z3
        d = math.cos(pp) * u3 - math.sin(pp) * up
        best = None
        for jaw in (nn, -nn):
            R = np.stack([d, jaw, np.cross(d, jaw)], 1)
            ang3 = angles_of(R)
            if best is None or abs(ang3[2]) < abs(best[2]):
                best = ang3
        return best, up


    def project(K, E, Q):
        o = E[:3, 3]
        pc = (Q - o[None, :]) @ E[:3, :3]
        zc = -pc[:, 2]
        zc_s = np.where(zc > 1e-3, zc, 1e-3)
        cols = K[0, 2] + K[0, 0] * pc[:, 0] / zc_s
        rows = K[1, 2] - K[1, 1] * pc[:, 1] / zc_s
        ok = (zc > 0.01) & (cols >= 0) & (cols < 639.5) & (rows >= 0) & (rows < 479.5)
        return rows, cols, ok


    FZ = np.arange(0.848, 0.8905, 0.002)     # rows of the front view (above the rack's dividers, top 0.841)


    FS = 0.0005                              # sample step along the rack axis


    def front_view(arm, tgt, o):
        n, u = tgt["n"], tgt["u"]
        sc, tm = tgt["sc"], tgt["tm"]
        yaw = wrap90(yaw_of_heading(u))
        if heading_of_yaw(yaw) @ u < 0:
            yaw = wrap180(yaw + 180.0)
        s_cam = sc - o * 0.012
        cam = None
        for pitch, back, z in ((5, 0.11, 0.895), (5, 0.08, 0.895), (20, 0.10, 0.92), (35, 0.10, 0.96), (50, 0.10, 1.00)):
            xy = s_cam * n + (tm - 0.0585 - back) * u
            r = mv(arm, [xy[0], xy[1], z], pitch=pitch, yaw=yaw, roll=0, path="auto", tag="front%d" % pitch)
            if moved(r, 0.02) and r.orientation_error_deg < 6:
                cam = "cam_%s_wrist" % arm
                break
        if cam is None:
            return None
        img = robo.image(cam)
        K, E = cam_mats(cam)
        P("KE", np.round(K[[0, 1, 0, 1], [0, 1, 2, 2]], 2).tolist(), np.round(E[:3, :4], 4).tolist(), "sc %.4f tm %.4f n %s" % (sc, tm, np.round(n, 4).tolist()))
        out = analyze_front(img, K, E, sc, tm, n, u, o)
        if out is not None:
            out["cam"] = cam
        return out


    def analyze_front(img, K, E, sc, tm, n, u, o):
        S = sc + np.arange(-0.05, 0.05 + 1e-9, FS)
        ns = len(S)
        fy = tm - 0.0585
        Q = []
        for z in FZ:
            for sv in S:
                q = sv * n + fy * u
                Q.append((q[0], q[1], z))
        Q = np.array(Q)
        rr, cc, ok = project(K, E, Q)
        a = balanced(img).max(2)
        V = np.full(len(Q), np.nan)
        V[ok] = a[np.round(rr[ok]).astype(int), np.round(cc[ok]).astype(int)]
        V = V.reshape(len(FZ), ns)
        good = V[np.isfinite(V)]
        if good.size < 200:
            P("front: too few samples")
            return None
        thr, _ = cv2.threshold(np.clip(good, 0, 255).astype(np.uint8).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        B = np.nan_to_num(V, nan=0.0) > thr
        rows = []
        win = np.abs(S - (sc - o * 0.008)) < 0.035
        for i, z in enumerate(FZ):
            if not np.all(np.isfinite(V[i][win])):
                continue
            b = B[i].copy()
            # drop bright / dark specks of one sample
            for j in range(1, ns - 1):
                if b[j - 1] == b[j + 1] and b[j] != b[j - 1]:
                    b[j] = b[j - 1]
            idx = np.nonzero(b)[0]
            if len(idx) == 0:
                continue
            rel = (S - sc) * o           # outward positive
            cand = [j for j in idx if -0.012 <= rel[j] <= 0.032]
            if not cand:
                continue
            jt = max(cand, key=lambda j: rel[j])     # outermost bright sample = target's outer edge
            # walk inward: bright run of the target, then the dark gap, then the neighbour
            step = -1 if o > 0 else 1
            j = jt
            while 0 <= j < ns and b[j] and abs(S[j] - S[jt]) < 0.03:
                j += step
            g0 = j
            while 0 <= j < ns and not b[j] and abs(S[j] - S[g0]) < 0.03:
                j += step
            g1 = j
            e_t = S[jt] + o * FS / 2
            if 0 <= g1 < ns and g1 != g0 and abs(S[g0] - S[jt]) < 0.028:
                gin, gout = S[g1] + o * FS / 2, S[g0] - o * FS / 2     # neighbour side, target side
                rows.append((z, e_t, gout, gin))
            else:
                rows.append((z, e_t, None, None))
        if len(rows) < 6:
            P("front: few rows", len(rows), "thr", thr)
            return None
        Z = np.array([r[0] for r in rows])
        ET = np.array([r[1] for r in rows])
        kk = np.polyfit(Z - 0.87, ET, 1)
        res = ET - np.polyval(kk, Z - 0.87)
        keep = np.abs(res) < 0.0025
        if keep.sum() >= 5:
            kk = np.polyfit(Z[keep] - 0.87, ET[keep], 1)
        gaps = [(r[0], r[2], r[3]) for r in rows if r[2] is not None]
        out = {"thr": float(thr), "et": kk, "rows": rows, "gaps": gaps}
        P("front %s: thr %.0f rows %d edge s(0.87) %.4f slope %.3f (lean %.1f deg); gaps %s" % (
            "", thr, len(rows), kk[1], kk[0], math.degrees(math.atan(kk[0] * o)) * o,
            [(round(z, 3), round(o * (go - gi) * 1000, 1)) for z, go, gi in gaps[::3]]))
        return out


    def finger_t(h):
        """Finger thickness (m) h above its tip (3 mm at the tip, ~13 mm 3.6 cm up: link7 mesh)."""
        return 0.003 + 0.010 * max(0.0, h) / 0.036


    def front_grasp(arm, tgt, o, pitches):
        fv = front_view(arm, tgt, o)
        if fv is None:
            return None
        gaps = fv["gaps"]
        if len(gaps) < 5:
            P("front grasp: gap not seen")
            return None
        Z = np.array([g[0] for g in gaps])
        GO = np.array([g[1] for g in gaps])
        GI = np.array([g[2] for g in gaps])
        W = o * (GO - GI)
        C = 0.5 * (GO + GI)
        kc = np.polyfit(Z - 0.87, C, 1)
        res = C - np.polyval(kc, Z - 0.87)
        keep = np.abs(res) < 0.002
        if keep.sum() >= 4:
            kc = np.polyfit(Z[keep] - 0.87, C[keep], 1)
        slope = float(kc[0])
        alpha = math.degrees(math.atan(slope))
        if abs(alpha) > 25:
            P("front grasp: lean %.1f implausible" % alpha)
            return None
        n, u = tgt["n"], tgt["u"]
        opn = OPEN_G
        hg = (0.002 + 0.109 * opn) / 2.0
        tf_pad = finger_t(0.013)
        zg = None
        for pitch in pitches:
            sp = math.sin(math.radians(pitch))
            for zt in np.arange(0.856, 0.8865, 0.002):
                ztip = zt - 0.013 * sp
                if ztip < 0.846:
                    continue
                ok = True
                for z, w in zip(Z, W):
                    if z < ztip - 0.001:
                        continue
                    need = finger_t((z - ztip) / max(sp, 0.3)) + 0.0015
                    if w < need:
                        ok = False
                        break
                if ok:
                    zg = zt
                    break
            if zg is not None:
                break
        P("front grasp: lean %.1f, gap widths %s -> grasp z %s" % (alpha, [round(1000 * w, 1) for w in W[::3]],
                                                                    None if zg is None else round(zg, 3)))
        if zg is None:
            return None
        set_open(arm, opn)
        for pitch in pitches:
            (pp, yy, rr), up = tilted(n, u, alpha, pitch)
            s_g = float(np.polyval(kc, zg - 0.87)) + o * (hg + tf_pad / 2.0)
            G2 = s_g * n + tgt["tm"] * u
            G = np.array([G2[0], G2[1], zg])
            Hp = G + 0.045 * up
            r = mv(arm, Hp, pitch=pp, yaw=yy, roll=rr, path="auto", tag="fhover%d" % pitch)
            if not (moved(r, 0.012) and r.orientation_error_deg < 4):
                continue
            r = mv(arm, G, path="line", tag="fdescend")
            z = robo.state().arm(arm).tcp_pos[2]
            if z > zg + 0.006:
                P("front grasp: blocked at %.3f (target %.3f)" % (z, zg))
                mv(arm, Hp, path="line", tag="fback")
                return None
            LAST_GRASP[0] = (np.array(G2, float), float(z), pitch, wrap90(tgt["th"]))
            g = robo.set_gripper(arm, robo.CLOSE)
            P("fgrip %s p%d z %.3f: holding=%s width=%s" % (arm, pitch, z, g.holding, g.width_m))
            if not (g.holding and g.width_m is not None and g.width_m > 0.006):
                robo.set_gripper(arm, robo.OPEN, opening=opn)
                mv(arm, Hp, path="line", tag="fback")
                return None
            c = np.array(robo.state().arm(arm).tcp_pos)
            mv(arm, c + 0.06 * up, grip=1, path="line", tag="flift")
            c = np.array(robo.state().arm(arm).tcp_pos)
            mv(arm, [c[0], c[1], max(c[2], zg + 0.13)], grip=1, path="line", tag="frise")
            st = robo.state().arm(arm)
            if st.gripper < 0.02:
                P("front grasp: lost on the lift")
                return "lost"
            c = st.tcp_pos
            r = mv(arm, c, pitch=pitch, yaw=wrap90(tgt["th"]), roll=0, grip=1, path="auto", tag="fupright")
            st = robo.state().arm(arm)
            P("after front lift: opening %.3f tcp %s" % (st.gripper, f3(st.tcp_pos)))
            if st.gripper < 0.02:
                return "lost"
            LAST_DEPTH[0] = TOP - zg
            return pitch
        return None


    WEAK = [False]


    PINCH_MIN = 0.006


    def lift(arm):
        st = robo.state().arm(arm)
        c = st.tcp_pos
        if WEAK[0]:
            z = c[2]
            while z < TOP + 0.064:
                z = min(TOP + 0.065, z + (0.005 if z < TOP + 0.01 else 0.012))
                mv(arm, [c[0], c[1], z], grip=1, path="line", tag="slift")
                if robo.state().arm(arm).gripper < 0.02:
                    break
        else:
            mv(arm, [c[0], c[1], TOP + 0.065], grip=1, path="line", tag="lift")
        st = robo.state().arm(arm)
        P("after lift: opening %.3f tcp %s" % (st.gripper, f3(st.tcp_pos)))
        return st.gripper > 0.02 and st.tcp_pos[2] > TOP + 0.03


    def slice_geometry(pg, pc):
        """Grasped at pitch pg, carried at pitch pc: slice centre offset (along heading, z) from the grasp
        point and the depth of its lowest corner below the grasp point."""
        d = math.radians(pg - pc)
        cdist = 0.058 - LAST_DEPTH[0]
        off_h = cdist * math.sin(d)
        off_z = -cdist * math.cos(d)
        low = off_z - (0.0585 * abs(math.sin(d)) + 0.058 * math.cos(d))
        return off_h, off_z, low


    def gentle(arm, xyz, pc, yaw, tag):
        st = robo.state().arm(arm)
        c = np.array(st.tcp_pos, float)
        t = np.array(xyz, float)
        k = int(math.ceil(np.linalg.norm(t - c) / 0.015))
        r = None
        for i in range(1, k + 1):
            q = c + (t - c) * (i / float(k))
            r = mv(arm, q, pitch=pc, yaw=yaw, roll=0, grip=1, path="line", tag=tag)
            if not moved(r, 0.02):
                return mv(arm, t, pitch=pc, yaw=yaw, roll=0, grip=1, path="auto", tag=tag + "a")
            if robo.state().arm(arm).gripper < 0.02:
                P("gentle: slice lost on the way")
                return r
        return r


    SEAT_TOL = 0.004


    def reseat(arm, g, zd, z0, fit, slot):
        lx = np.asarray(fit["lx"], float)
        ly = np.asarray(fit["ly"], float)
        cen = np.asarray(fit["cen"], float)
        away = ly if float((np.asarray(slot, float) - cen) @ ly) >= 0 else -ly     # away from the other slot
        g0 = np.asarray(g, float)
        best = (z0, g0)
        tried = 0
        for da, dl in ((0.003, 0.0), (0.0, 0.003), (0.0, -0.003), (0.006, 0.0), (-0.003, 0.0), (0.003, 0.004),
                       (0.003, -0.004)):
            gg = g0 + da * away + dl * lx
            c = robo.state().arm(arm).tcp_pos
            mv(arm, [c[0], c[1], best[0] + 0.010], grip=1, path="line", tag="rs-up")
            mv(arm, [gg[0], gg[1], best[0] + 0.010], grip=1, path="line", tag="rs-side")
            mv(arm, [gg[0], gg[1], zd], grip=1, path="line", tag="rs-down")
            z3 = float(robo.state().arm(arm).tcp_pos[2])
            tried += 1
            if robo.state().arm(arm).gripper < 0.02:
                P("reseat: slice lost")
                break
            if z3 < best[0] - 0.0015:
                best = (z3, gg)
            if z3 <= zd + 0.0025:
                break
        c = robo.state().arm(arm).tcp_pos
        if float(np.linalg.norm(np.asarray(c[:2]) - best[1])) > 0.0015 or c[2] > best[0] + 0.003:
            mv(arm, [c[0], c[1], best[0] + 0.010], grip=1, path="line", tag="rs-up")
            mv(arm, [best[1][0], best[1][1], best[0] + 0.010], grip=1, path="line", tag="rs-side")
            mv(arm, [best[1][0], best[1][1], zd], grip=1, path="line", tag="rs-best")
        z = float(robo.state().arm(arm).tcp_pos[2])
        P("reseat: z %.3f -> %.3f (target %.3f) after %d tries" % (z0, z, zd, tried))
        SUMMARY.append("reseat %.3f->%.3f" % (z0 - zd, z - zd))
        return z, best[1]


    REL_UP1 = 0.010


    SLOT_D = {"t0": 0.0515, "t1": 0.0605, "t2": 0.050, "t4": 0.034}   # slot centre to slot centre (MODELS sy)


    PROUD = {"t0": False, "t1": True, "t2": True, "t4": True}


    def release(arm, model):
        robo.set_gripper(arm, robo.OPEN, opening=REL_OPEN)
        st = robo.state().arm(arm)
        c = np.array(st.tcp_pos, float)
        if model in ("t0", "t1"):


            mv(arm, [c[0], c[1], c[2] + 0.08], grip=0, path="line", tag="away")
            robo.set_gripper(arm, robo.OPEN)
            return
        mv(arm, [c[0], c[1], c[2] + REL_UP1], grip=0, path="line", tag="rel-up")
        wide = 1.0
        if len(STATE["used"]) > 0 and PROUD.get(model, True):
            hg = SLOT_D.get(model, 0.05) - 0.017
            wide = max(REL_OPEN, min(1.0, (2.0 * hg - 0.002) / 0.109))
        if wide >= 0.99:
            robo.set_gripper(arm, robo.OPEN)
        else:
            robo.set_gripper(arm, robo.OPEN, opening=wide)
        st = robo.state().arm(arm)
        c1 = np.array(st.tcp_pos, float)
        pr = math.radians(float(st.pitch))
        hd = heading_of_yaw(float(st.yaw))
        pdir = np.array([math.cos(pr) * hd[0], math.cos(pr) * hd[1], -math.sin(pr)])
        r = mv(arm, c1 - 0.03 * pdir, grip=0, path="line", tag="rel-back")
        c2 = np.array(robo.state().arm(arm).tcp_pos, float)
        mv(arm, [c2[0], c2[1], max(c2[2] + 0.01, c[2] + 0.08)], grip=0, path="line", tag="away")
        robo.set_gripper(arm, robo.OPEN)
        P("release: wide %.2f back-out %s" % (wide, "ok" if moved(r, 0.01) else "no"))


    def place(arm, slot, fit, pg):
        """Carry the held slice over the slot (slice plane along the slot), lower it and let go.
        The carry pitch is the grasp pitch when the slot is reachable that way (the slice stays level);
        otherwise flatter (the slice turns in its own plane by the difference)."""
        ly = fit["ly"]
        yaw = wrap90(ang(ly))
        hd = heading_of_yaw(yaw)
        top_t = fit["top"]
        st = robo.state().arm(arm)
        cur = np.array(st.tcp_pos)
        yaw_g = st.yaw if st.pitch < 85 else None
        cands = [pg, 60, 45, 30, 20, 0] if arm == "left" else [pg, 60, 45, 30]
        seen = []
        for pc in cands:
            if pc in seen or pc > pg or (arm == "left" and pg - pc > 20):


                continue
            seen.append(pc)
            off_h, off_z, low = slice_geometry(pg, pc)
            g = np.asarray(slot) - off_h * hd
            zc = top_t + 0.018 - low
            zsafe = TOP + 0.02 - low          # the held slice clears the other slices' tops
            if pc != pg:
                # turn in place (the slice turns in its own plane), rising so that it clears everything
                st = robo.state().arm(arm)
                c = st.tcp_pos
                r = mv(arm, [c[0], c[1], max(c[2], zsafe)], pitch=pc, yaw=wrap90(st.yaw) if st.pitch < 85 else None,
                       roll=0, grip=1, path="auto", tag="turn%d" % pc)
                if not moved(r, 0.02):
                    continue
            st = robo.state().arm(arm)
            c = np.array(st.tcp_pos)
            zt = max(zc, zsafe)
            mid = 0.5 * (c[:2] + g)
            r = mv(arm, [c[0], c[1], max(c[2], min(zt, c[2] + 0.06))], grip=1, path="line", tag="rise")
            if WEAK[0] and pc == pg:

                r = gentle(arm, [mid[0], mid[1], zt], pc, yaw, "mid%d" % pc)
                r = gentle(arm, [g[0], g[1], zc], pc, yaw, "over%d" % pc)
            else:
                r = mv(arm, [mid[0], mid[1], zt], pitch=pc, yaw=yaw, roll=0, grip=1, path="auto", tag="mid%d" % pc)
                r = mv(arm, [g[0], g[1], zc], pitch=pc, yaw=yaw, roll=0, grip=1, path="auto", tag="over%d" % pc)
            if not moved(r, 0.012):
                r = mv(arm, [g[0], g[1], zc - 0.02], pitch=pc, yaw=yaw, roll=0, grip=1, path="auto", tag="over%db" % pc)
                if not moved(r, 0.012):
                    continue
            st = robo.state().arm(arm)
            if st.gripper < 0.02:
                P("place: slice lost during carry")
                return False
            zr = top_t - 0.06 - low
            zr = max(zr, top_t + (0.018 if pc >= 50 else 0.02))
            r = mv(arm, [g[0], g[1], zr], grip=1, path="line", tag="lower")
            z = robo.state().arm(arm).tcp_pos[2]
            if z > zr + 0.005:

                # it then fell in tilted): lift a little, nudge along then across the slot, keep the deepest
                lxv = fit["lx"]
                best = (z, g)
                for dv in ((0.003, 0.0), (-0.003, 0.0), (0.006, 0.0), (-0.006, 0.0), (0.0, 0.003), (0.0, -0.003),
                           (0.009, 0.0), (-0.009, 0.0)):
                    gg = g + dv[0] * lxv + dv[1] * ly
                    mv(arm, [best[1][0], best[1][1], best[0] + 0.012], grip=1, path="line", tag="nudge-up")
                    mv(arm, [gg[0], gg[1], best[0] + 0.012], grip=1, path="line", tag="nudge-side")
                    r = mv(arm, [gg[0], gg[1], zr], grip=1, path="line", tag="nudge-down")
                    z2 = robo.state().arm(arm).tcp_pos[2]
                    if z2 < best[0] - 0.002:
                        best = (z2, gg)
                    if z2 <= zr + 0.005:
                        break
                if abs(robo.state().arm(arm).tcp_pos[2] - best[0]) > 0.003:
                    mv(arm, [best[1][0], best[1][1], best[0] + 0.012], grip=1, path="line", tag="nudge-up")
                    mv(arm, [best[1][0], best[1][1], zr], grip=1, path="line", tag="nudge-best")
                z = robo.state().arm(arm).tcp_pos[2]
                g = best[1]
                P("nudged: z %.3f (target %.3f)" % (z, zr))


            if z <= zr + 0.02:
                fl = FLOOR.get(fit["model"])
                zd = (fl + 0.002 - low) if fl is not None else zr - 0.02
                zd = max(zd, top_t + (0.004 if pc >= 50 else 0.008))
                if zd < z - 0.003:
                    mv(arm, [g[0], g[1], zd], grip=1, path="line", tag="seat")
                    z2 = robo.state().arm(arm).tcp_pos[2]
                    if z2 > zd + SEAT_TOL:
                        z2, g = reseat(arm, g, zd, z2, fit, slot)
                    mv(arm, [g[0], g[1], z2 + 0.003], grip=1, path="line", tag="unload")
                    P("seated: z %.3f (deep target %.3f)" % (z2, zd))
                    z = z2 + 0.003
            P("release at z %.3f (target %.3f) pitch %d" % (z, zr, pc))
            release(arm, fit["model"])
            return True
        P("place: no reachable pose over the slot")
        return False


    HOME_TCP = {}


    LAST_GRASP = [None]


    def put_back(arm):
        if LAST_GRASP[0] is None:
            return
        G, z, p, yaw = LAST_GRASP[0]
        st = robo.state().arm(arm)
        c = st.tcp_pos
        mv(arm, [c[0], c[1], max(c[2], TOP + 0.08)], grip=1, path="line", tag="pb-up")
        mv(arm, [G[0], G[1], TOP + 0.08], pitch=p, yaw=yaw, roll=0, grip=1, path="auto", tag="pb-over")
        mv(arm, [G[0], G[1], z + 0.004], grip=1, path="line", tag="pb-down")
        robo.set_gripper(arm, robo.OPEN, opening=0.26)
        st = robo.state().arm(arm)
        mv(arm, [st.tcp_pos[0], st.tcp_pos[1], TOP + 0.06], path="line", tag="pb-away")
        P("put the slice back")


    def safe_home(arm):
        arms = ("left", "right") if arm == "both" else (arm,)
        for a in arms:
            c = robo.state().arm(a).tcp_pos
            if c[2] < 1.0:
                mv(a, [c[0], c[1], min(1.05, c[2] + 0.08)], path="line", tag="up-home")
            h0 = HOME_TCP.get(a)
            c = robo.state().arm(a).tcp_pos
            if h0 is not None and math.hypot(c[0] - h0[0], c[1] - h0[1]) > 0.05:
                mv(a, [h0[0], h0[1], max(1.0, h0[2], min(c[2], 1.05))], path="auto", tag="to-home")
        h = None
        for _ in range(3):
            h = robo.home(arm)
            if h.reached:
                return
        if h is not None:
            P("home %s not reached: joint error %.3f" % (arm, h.max_joint_error_rad))
            SUMMARY.append("home %s err %.3f" % (arm, h.max_joint_error_rad))


    HO_S = (-0.08, -0.17)    # left grasp point at the hand-over spot (both arms reach every pose there: library IK, design aid)


    HO_DU = -0.045           # left grasp point along the top edge from the slice centre, toward the robot


    HO_D_MIN = 0.042         # right grasp point at least this far (+x) from the left one (finger clearance ~1 cm)


    HO_H = 0.111             # slice standing on its bottom edge: top edge at its centre above the table (asset mesh)


    HO_H_END = 0.1097        # ... and at 4.5 cm from the centre toward the robot


    HO_PL = (45, 60, 30)     # left grasp pitches (left-arm grips held 50% at pitch 45, 22% at 60 over rounds 1-10)


    HO_PR = 60               # right grip / carry pitch (the slot is reached that way)


    HO_W = [0.0]


    def ho_turn_back_and_put(pg, yaw_g):
        """The right arm did not take the slice: the left arm turns it back and puts it where it took it."""
        st = robo.state().arm("left")
        c = st.tcp_pos
        mv("left", [c[0], c[1], 1.0], grip=1, path="line", tag="ho-up2")
        mv("left", [c[0], c[1], 1.0], pitch=pg, yaw=yaw_g, roll=0, grip=1, path="line", tag="ho-unturn")
        put_back("left")


    def ho_spot(fit):
        lx = np.asarray(fit["lx"], float)
        ly = np.asarray(fit["ly"], float)
        cen = np.asarray(fit["cen"], float)
        L = max(float(fit.get("L", 0.24)), 0.24)
        W = max(float(fit.get("W", 0.15)), 0.15)
        xmin = cen[0] - 0.5 * (L * abs(lx[0]) + W * abs(ly[0]))
        return (min(HO_S[0], xmin - 0.12), HO_S[1])


    def handover(fit, tgt, used):
        o = 1.0
        S = ho_spot(fit)
        pg = None
        pitches = HO_PL
        for rm in range(2):
            if rm == 1:

                tgt2 = measure_target("left", tgt["T"], o, tgt["th"])
                if tgt2 is None:
                    return "nograsp"
                tgt = tgt2
            t0 = tgt["tm"] - 0.5 * tgt["len"]
            du = max(HO_DU, t0 + 0.006 - tgt["tm"])      # stay 6 mm inside the near end of the band seen
            d_est = max(-du, HO_D_MIN)
            previous = LAST_GRASP[0]
            pg = grasp("left", tgt, o, pitches, allow_pull=False, du=du, tries=GRASP_TRIES[2 * rm:2 * rm + 2], prefer_full=True)
            if pg is not None:
                break
            if rm == 0 and LAST_GRASP[0] is not previous and LAST_GRASP[0][1] <= TOP - 0.006:
                failed_pitch = LAST_GRASP[0][2]
                pitches = tuple(p for p in HO_PL if p != failed_pitch) + (failed_pitch,)
        if pg is None:
            return "nograsp"
        G, z_g, pused, yaw_g = LAST_GRASP[0]
        weak = WEAK[0]
        HO_W[0] = float(robo.state().arm("left").gripper) * 0.109 + 0.002
        if not lift("left"):
            return "liftlost"
        depth_g = (TOP - 0.0015) - z_g               # left grasp point below the top edge at its place on the slice
        # rise until the slice clears the other slices' tops, carry to the spot, turn it into the x-z plane
        c = robo.state().arm("left").tcp_pos
        zc = 1.0
        if weak:
            gentle("left", [c[0], c[1], zc], pg, yaw_g, "ho-up")
            gentle("left", [S[0], S[1], zc], pg, yaw_g, "ho-carry")
        else:
            mv("left", [c[0], c[1], zc], grip=1, path="line", tag="ho-up")
            mv("left", [S[0], S[1], zc], pitch=pg, yaw=yaw_g, roll=0, grip=1, path="line", tag="ho-carry")
        r = mv("left", [S[0], S[1], zc], pitch=pg, yaw=-90.0, roll=0, grip=1, path="line", tag="ho-turn")
        st = robo.state().arm("left")
        if st.gripper < 0.02:
            P("ho: slice lost on the carry")
            return "lost"
        if not moved(r, 0.015):
            P("ho: turn not reached")
            ho_turn_back_and_put(pg, yaw_g)
            return "back"

        below = HO_H_END - depth_g
        zt = 0.765 + below
        mv("left", [S[0], S[1], zt + 0.02], grip=1, path="line", tag="ho-down")
        r = mv("left", [S[0], S[1], zt - 0.008], grip=1, path="line", tag="ho-set")
        st = robo.state().arm("left")
        lc = st.tcp_pos
        P("ho: left set at z %.3f (contact %.3f) opening %.3f yaw %.0f" % (lc[2], zt, st.gripper, st.yaw))
        if st.gripper < 0.02:
            P("ho: slice lost at the set-down")
            return "lost"
        # the right arm grips the top edge at the slice centre, pointing -x
        ztop = 0.765 + HO_H
        xg = lc[0] + d_est
        yg = lc[1]
        zg = ztop - 0.020
        set_open("right", 0.30)
        mv("right", [xg + 0.12, yg, 1.0], pitch=HO_PR, yaw=90.0, roll=0, path="auto", tag="ho-r-far")
        mv("right", [xg, yg, 1.0], pitch=HO_PR, yaw=90.0, roll=0, path="line", tag="ho-r-over")
        held = None
        for k, (dy, dz) in enumerate(((0.0, 0.0), (0.0, -0.006), (0.004, -0.004), (-0.004, -0.004))):
            r = mv("right", [xg, yg + dy, zg + 0.05], pitch=HO_PR, yaw=90.0, roll=0, path="line", tag="ho-r-hover")
            if not moved(r, 0.012):
                r = mv("right", [xg, yg + dy, zg + 0.05], pitch=HO_PR, yaw=90.0, roll=0, path="auto", tag="ho-r-hover2")
                if not moved(r, 0.012):
                    P("ho: right hover not reached")
                    break
            r = mv("right", [xg, yg + dy, zg + dz], path="line", tag="ho-r-down")
            zr = robo.state().arm("right").tcp_pos[2]
            g = robo.set_gripper("right", robo.CLOSE)
            P("ho: right grip try %d z %.3f (target %.3f): holding=%s width=%s" % (k, zr, zg + dz, g.holding, g.width_m))
            if g.holding and g.width_m is not None and g.width_m >= PINCH_MIN:
                held = (g.width_m, zr)
                break
            robo.set_gripper("right", robo.OPEN, opening=0.30)
            mv("right", [xg, yg + dy, zg + 0.05], path="line", tag="ho-r-back")
        if held is None:
            robo.set_gripper("right", robo.OPEN)
            safe_home("right")
            ho_turn_back_and_put(pg, yaw_g)
            return "back"
        # the left lets go and leaves; the right lifts the slice
        robo.set_gripper("left", robo.OPEN)
        c = robo.state().arm("left").tcp_pos
        mv("left", [c[0], c[1], c[2] + 0.04], path="line", tag="ho-l-up")
        mv("left", [c[0] - 0.10, c[1] - 0.02, c[2] + 0.07], path="line", tag="ho-l-back")
        mv("left", [-0.25, -0.20, 1.0], pitch=30, yaw=0, roll=0, path="auto", tag="ho-l-park")
        safe_home("left")
        LAST_DEPTH[0] = max(0.012, min(0.03, ztop - held[1]))
        WEAK[0] = held[0] < GOOD_W
        if not lift("right"):
            P("ho: lost on the right lift")
            return "lost"
        free = [i for i in range(len(fit["slots"])) if i not in used]
        si = max(free, key=lambda i: fit["slots"][i][0])
        ok = place("right", fit["slots"][si], fit, HO_PR)
        SUMMARY.append("ho grip L%.3f R%.3f %s" % (HO_W[0], held[0], "placed" if ok else "not placed"))
        if ok:
            used.append(si)
            return "placed"
        return "lost"


    STATE = {"placed": 0, "fit": None, "used": [], "lever": False, "bread": None}


    def toaster_fit(img, K, E, z, box=None):
        wm, mx = white_mask(img, sat=30, vmin=90)
        if box is not None:
            keep = np.zeros_like(wm)
            keep[box[1]:box[3], box[0]:box[2]] = True
            wm = wm & keep
        m = wm.astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
        best = None
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 4000:
                continue
            cx, cy = cent[i]
            sc = area - 60 * math.hypot(cx - 320, cy - 240)
            if best is None or sc > best[0]:
                best = (sc, i)
        if best is None:
            return None
        comp = (lab == best[1]).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2)
        border = (cnt[:, 0] <= 3) | (cnt[:, 0] >= 636) | (cnt[:, 1] <= 3) | (cnt[:, 1] >= 476)
        W = to_plane(cnt[:, 1], cnt[:, 0], K, E, z)[:, :2]
        (cxm, cym), (w, h), angd = cv2.minAreaRect((W * 1000).astype(np.float32))
        c = np.array([cxm, cym]) / 1000.0
        L, Wd = max(w, h) / 1000.0, min(w, h) / 1000.0
        v1 = unit(angd)
        long_dir = v1 if w >= h else np.array([-v1[1], v1[0]])
        if long_dir[1] < 0:
            long_dir = -long_dir
        fill = np.zeros_like(comp)
        cv2.drawContours(fill, [cnt.reshape(-1, 1, 2)], -1, 1, -1)
        inside = fill.astype(bool) & wm
        meanv = float(mx[inside].mean()) if inside.any() else 0.0
        side = np.array([long_dir[1], -long_dir[0]])
        good = ~border
        s_u = (W - c[None, :]) @ long_dir
        front = float(np.percentile(s_u[good], 2)) if good.sum() > 20 else -L / 2
        back = float(np.percentile(s_u[good], 98)) if good.sum() > 20 else L / 2
        return {"c": c, "L": L, "W": Wd, "u": long_dir, "side": side, "meanv": meanv,
                "border_frac": float(border.mean()), "front": front, "back": back,
                "front_on_border": bool((border & (s_u < -L / 2 + 0.01)).any()),
                "back_on_border": bool((border & (s_u > L / 2 - 0.01)).any())}

    TOASTERS = ("t0", "t1")

    def classify(fit):
        if TOASTERS == ("t2", "t4"):
            return "t4" if fit["W"] < 0.142 else "t2"
        return "t1" if fit["meanv"] < 215 else "t0"

    def toaster_look(center):
        for pitch, dy, z in ((45, -0.12, 1.08), (30, -0.15, 1.10), (45, -0.10, 1.04), (60, -0.05, 1.04)):
            r = mv("right", [center[0], center[1] + dy, z], pitch=pitch, yaw=0, roll=0, path="auto", tag="tlook")
            if moved(r):
                return True
        return False

    def measure_toaster(rough):
        center = np.array(rough, float)
        fit = None
        for it in range(3):
            if not toaster_look(center):
                break
            img = robo.image("cam_right_wrist")
            K, E = cam_mats("cam_right_wrist")
            box = sam_box("toaster", "cam_right_wrist")
            if box is not None and (box[2] - box[0]) * (box[3] - box[1]) > 0.8 * 640 * 480:
                box = None
            P("toaster box", box)
            f = toaster_fit(img, K, E, 0.925, box)
            if f is None and box is not None:
                box = None
                f = toaster_fit(img, K, E, 0.925)
            if f is None:
                P("toaster: no fit")
                break
            model = classify(f)
            f = toaster_fit(img, K, E, MODELS[model]["top"], box) or f
            model = classify(f)
            f["model"] = model
            P("toaster look %d: model %s c=(%.3f,%.3f) L=%.3f W=%.3f yaw=%.1f meanv=%.0f border=%.2f" % (
                it, model, f["c"][0], f["c"][1], f["L"], f["W"], ang(-f["u"]), f["meanv"], f["border_frac"]))
            fit = f
            if f["border_frac"] < 0.02:
                break
            center = f["c"]
        if fit is None:
            return None
        mdl = MODELS[fit["model"]]
        u = fit["u"]
        if fit["back_on_border"] and not fit["front_on_border"]:
            cen = fit["c"] + (fit["front"] + mdl["L"] / 2) * u
        elif fit["front_on_border"] and not fit["back_on_border"]:
            cen = fit["c"] + (fit["back"] - mdl["L"] / 2) * u
        else:
            cen = fit["c"]
        cen = cen + 0.012 * u
        lx = -u
        ly = np.array([-lx[1], lx[0]])
        fit["cen"] = cen
        fit["lx"], fit["ly"] = lx, ly
        fit["slots"] = [cen + mdl["sx"] * lx + o * ly for o in mdl["sy"]]
        fit["lever"] = cen + (mdl["L"] / 2 + mdl["lev"]) * lx
        fit["top"] = mdl["top"]
        SUMMARY.append("toaster %s W=%.3f L=%.3f v=%.0f" % (fit["model"], fit["W"], fit["L"], fit["meanv"]))
        P("toaster: model %s centre (%.3f,%.3f) yaw %.1f slots %s lever (%.3f,%.3f)" % (
            fit["model"], cen[0], cen[1], ang(lx), [tuple(np.round(s, 3)) for s in fit["slots"]],
            fit["lever"][0], fit["lever"][1]))
        return fit
    _value_getters = {
        'slab_top_z': (lambda: TOP),
        'slab_half_thickness': (lambda: HALF_T),
        'floor_z': (lambda: FLOOR),
        'insert_depth': (lambda: DEPTH),
        'last_depth': (lambda: LAST_DEPTH),
        'appliance_state': (lambda: STATE),
        'summary_log': (lambda: SUMMARY),
        'appliance_models': (lambda: MODELS),
        'appliance_profiles': (lambda: TOASTERS),
        'grasp_tries': (lambda: GRASP_TRIES),
        'last_grasp': (lambda: LAST_GRASP),
        'fallback_specs': (lambda: FALLBACK),
        'pull_offset': (lambda: PULL),
        'key_tags': (lambda: KEY_TAGS),
        'force_z': (lambda: FZ),
        'force_step': (lambda: FS),
        'handover_spot': (lambda: HO_S),
        'handover_du': (lambda: HO_DU),
        'handover_d_min': (lambda: HO_D_MIN),
        'handover_h': (lambda: HO_H),
        'handover_h_end': (lambda: HO_H_END),
        'handover_pitch_left': (lambda: HO_PL),
        'handover_pitch_right': (lambda: HO_PR),
        'handover_width': (lambda: HO_W),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_rough_head_locate = head_rough
    _fn_rough_head_locate.__name__ = 'rough_head_locate'
    _fn_rough_head_locate.__doc__ = 'Estimate rough appliance and rack positions from the head view.'
    _fn_slab_geometry = slice_geometry
    _fn_slab_geometry.__name__ = 'slab_geometry'
    _fn_slab_geometry.__doc__ = 'Compute held thin-slab center offset (along heading, z) and lowest corner depth for grasp pitch pg and carry pitch pc.'
    _fn_locate_appliance_head = locate_toaster
    _fn_locate_appliance_head.__name__ = 'locate_appliance_head'
    _fn_locate_appliance_head.__doc__ = 'Measure the slotted appliance pose from head-camera semantic localization.'
    _fn_measure_appliance_wrist = measure_toaster
    _fn_measure_appliance_wrist.__name__ = 'measure_appliance_wrist'
    _fn_measure_appliance_wrist.__doc__ = 'Measure the slotted appliance pose via wrist-camera contour fitting near rough XY.'
    _fn_actuate_lever = press_lever
    _fn_actuate_lever.__name__ = 'actuate_lever'
    _fn_actuate_lever.__doc__ = 'Press the front actuation lever smoothly to the bottom of its travel and retract.'
    _fn_grasp_slab = grasp
    _fn_grasp_slab.__name__ = 'grasp_slab'
    _fn_grasp_slab.__doc__ = 'Top-grasp a thin standing slab from its rack slot with lateral clearance. Returns grasp pitch used or None.'
    _fn_front_grasp_slab = front_grasp
    _fn_front_grasp_slab.__name__ = 'front_grasp_slab'
    _fn_front_grasp_slab.__doc__ = 'Grasp a thin slab using a tilted front-gap approach aligned with the slab lean.'
    _fn_lift_slab = lift
    _fn_lift_slab.__name__ = 'lift_slab'
    _fn_lift_slab.__doc__ = 'Lift a grasped slab clear of its rack dividers.'
    _fn_insert_slab = place
    _fn_insert_slab.__name__ = 'insert_slab'
    _fn_insert_slab.__doc__ = 'Carry a held slab aligned with the target vertical slot, lower, and release safely.'
    _fn_reseat_slab = reseat
    _fn_reseat_slab.__name__ = 'reseat_slab'
    _fn_reseat_slab.__doc__ = 'Lift slightly, apply small lateral/longitudinal nudges, and re-lower a high-seated slab.'
    _fn_handover_slab = handover
    _fn_handover_slab.__name__ = 'handover_slab'
    _fn_handover_slab.__doc__ = 'Stage a far-rack slab upright on the tabletop for right-arm transfer.'
    _fn_measure_slot_target = measure_target
    _fn_measure_slot_target.__name__ = 'measure_slot_target'
    _fn_measure_slot_target.__doc__ = 'Capture a wrist view over the outermost slab gap to refine target edge pose.'
    return {'queries': {'workspace_info': workspace_info, 'rough_head_locate': _fn_rough_head_locate, 'slab_geometry': _fn_slab_geometry, 'locate_appliance_head': _fn_locate_appliance_head}, 'actions': {'measure_appliance_wrist': _fn_measure_appliance_wrist, 'actuate_lever': _fn_actuate_lever, 'grasp_slab': _fn_grasp_slab, 'front_grasp_slab': _fn_front_grasp_slab, 'lift_slab': _fn_lift_slab, 'insert_slab': _fn_insert_slab, 'reseat_slab': _fn_reseat_slab, 'handover_slab': _fn_handover_slab, 'measure_slot_target': _fn_measure_slot_target}, 'values': _value_getters}


def _build_hinged_enclosure(robo, emit, inputs):
    print = emit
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

        # one 15-action line (8 deg per action); the lid then turned in the pinch about its normal (opening 0.02 -> 0.007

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

        robo.set_gripper(arm, robo.OPEN)
        pt = orientation(st.pitch, st.yaw, st.roll)[:, 0]
        p0 = np.array(robo.state().left.tcp_pos, float)
        for k in (1, 2, 3):
            p = p0 - 0.02 * k * pt
            mv(p, arm, robo.OPEN, path='line', tag='release-back%d' % k)
        mv([p[0], p[1], p[2] + 0.04], arm, robo.OPEN, path='line', tag='release-up')
        show_laptop('released')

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
    _value_getters = {
        'table_z': (lambda: TABLE),
        'rack_top_z': (lambda: RACK_TOP),
        'slot_bottom_z': (lambda: SLOT_BOTTOM),
        'riser_top_z': (lambda: RISER_TOP),
        'head_intrinsic': (lambda: KH),
        'head_intrinsic_inv': (lambda: KHi),
        'lid_heading': (lambda: TH),
        'curved_item_specs': (lambda: HS),
        'base_edge': (lambda: BASE_EDGE),
        'band_center': (lambda: BAND_C),
        'pivot_distance': (lambda: PIVOT_D),
        'pinch_z': (lambda: Z_PINCH),
        'tcp_thread': (lambda: TCP_THREAD),
        'tcp_lower': (lambda: TCP_LOWER),
        'hinge_dy': (lambda: HINGE_DY),
        'hinge_dz': (lambda: HINGE_DZ),
        'lid_radius': (lambda: LID_R),
        'grasp_length': (lambda: GRL),
        'push_params': (lambda: PUSH),
        'rack_length': (lambda: RACK_L),
        'rack_wall_thickness': (lambda: RACK_WT),
        'rack_reference_image': (lambda: RACK_IMG),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_detect_hinged_body = laptop_frame
    _fn_detect_hinged_body.__name__ = 'detect_hinged_body'
    _fn_detect_hinged_body.__doc__ = 'Estimate the hinged clamshell body front edge and heading yaw.'
    _fn_detect_vertical_rack_head = rack_head
    _fn_detect_vertical_rack_head.__name__ = 'detect_vertical_rack_head'
    _fn_detect_vertical_rack_head.__doc__ = 'Estimate coarse vertical slot-rack pose from head-camera grey silhouette.'
    _fn_fit_vertical_rack = rack_fit
    _fn_fit_vertical_rack.__name__ = 'fit_vertical_rack'
    _fn_fit_vertical_rack.__doc__ = 'Fit precise vertical rack slot center and orientation from grey mask.'
    _fn_fit_stand = stand_fit
    _fn_fit_stand.__name__ = 'fit_stand'
    _fn_fit_stand.__doc__ = 'Fit the tabletop hanging stand center and heading.'
    _fn_detect_curved_item = headset_info
    _fn_detect_curved_item.__name__ = 'detect_curved_item'
    _fn_detect_curved_item.__doc__ = 'Detect the curved band item center and orientation.'
    _fn_verify_curved_item = headset_check
    _fn_verify_curved_item.__name__ = 'verify_curved_item'
    _fn_verify_curved_item.__doc__ = 'Verify whether the curved item is seated on its stand.'
    _fn_twist_hinged_lid = twist_lid
    _fn_twist_hinged_lid.__name__ = 'twist_hinged_lid'
    _fn_twist_hinged_lid.__doc__ = 'Pinch the open hinged lid corner and rotate it toward closed angle th_end.'
    _fn_push_hinged_lid = push_lid
    _fn_push_hinged_lid.__name__ = 'push_hinged_lid'
    _fn_push_hinged_lid.__doc__ = 'Push the hinged lid closed along its arc from an offset xoff.'
    _fn_carry_and_insert_body = carry_laptop
    _fn_carry_and_insert_body.__name__ = 'carry_and_insert_body'
    _fn_carry_and_insert_body.__doc__ = 'Grasp the clamshell base, align with the vertical rack slot, and insert.'
    _fn_close_lid_down = close_lid_down
    _fn_close_lid_down.__name__ = 'close_lid_down'
    _fn_close_lid_down.__doc__ = 'Close an upright hinged lid by downward contact along the hinge frame.'
    _fn_close_lid_sweep = close_lid_sweep
    _fn_close_lid_sweep.__name__ = 'close_lid_sweep'
    _fn_close_lid_sweep.__doc__ = 'Sweep the right arm along the hinge arc keeping push along lid normal to close a standing lid.'
    _fn_pivot_hang_curved = pivot_hang
    _fn_pivot_hang_curved.__name__ = 'pivot_hang_curved'
    _fn_pivot_hang_curved.__doc__ = 'Grasp a curved band item, pivot over stand (sxy, sth), and hang it.'
    return {'queries': {'workspace_info': workspace_info, 'detect_hinged_body': _fn_detect_hinged_body, 'detect_vertical_rack_head': _fn_detect_vertical_rack_head, 'fit_vertical_rack': _fn_fit_vertical_rack, 'fit_stand': _fn_fit_stand, 'detect_curved_item': _fn_detect_curved_item, 'verify_curved_item': _fn_verify_curved_item}, 'actions': {'twist_hinged_lid': _fn_twist_hinged_lid, 'push_hinged_lid': _fn_push_hinged_lid, 'carry_and_insert_body': _fn_carry_and_insert_body, 'close_lid_down': _fn_close_lid_down, 'close_lid_sweep': _fn_close_lid_sweep, 'pivot_hang_curved': _fn_pivot_hang_curved}, 'values': _value_getters}


def _build_hook_hanging(robo, emit, inputs):
    print = emit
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

            pk = max([v for k, v in cl['ps'].items() if 'pink' in k] or [0.0])
            ot = max([v for k, v in cl['ps'].items() if k in ('white mug', 'black mug', 'green mug', 'gray mug')] or [0.0])
            cl['pink'] = pk - ot if pk >= 0.4 else -1.0
        clusters.sort(key=lambda cl: -(cl['score'] + 0.05 * min(cl['n'], 6)))
        return clusters


    VAR = ['std']


    def top_view(arm, gx, gy, top_guess, vyaw=0.0, weak=False):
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

        fgd = cv2.dilate(fg, np.ones((7, 7), np.uint8)).astype(bool)
        imi = im.astype(np.int32)
        redm = (imi[:, :, 0] > 150) & (imi[:, :, 0] > 2.5 * imi[:, :, 1]) & (imi[:, :, 0] > 2.5 * imi[:, :, 2]) & fgd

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
            mode = 'handle'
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

        hole_w = np.array([geo['cx'] + geo['hole_dx'] * math.cos(th), geo['cy'] + geo['hole_dx'] * math.sin(th),
                           TABLE_Z + geo['hole_z'] + (0.0 if mode == 'body' else max(0.0, 0.5 * geo['hole_h'] - 0.0085))])
        if mode == 'handle':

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

                    pass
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
                    blocked = True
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


    YPEG = [True]


    YPEG_USED = [False]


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
    def _resolve_hm(hm):
        return HOLDERS[hm] if isinstance(hm, str) else hm

    def _resolve_side(side):
        if isinstance(side, str):
            low = side.strip().lower()
            if low == 'left':
                return -1
            if low == 'right':
                return 1
        return side

    def _wrap_peg_occupied(peg, im_ref, hold, Hm):
        return peg_occupied(peg, im_ref, hold, _resolve_hm(Hm))

    def _wrap_ypeg_occupied(im_ref, hold, Hm):
        return ypeg_occupied(im_ref, hold, _resolve_hm(Hm))

    def _wrap_hang_one(arm, mug, Hm, hold, side, level, var, tried_modes, move_to_xy=None):
        return hang_one(arm, mug, _resolve_hm(Hm), hold, _resolve_side(side), level, var, tried_modes, move_to_xy)

    def _wrap_hang_rim45(arm, mug, tv, geo, best, Hm, hold, side, level, move_to_xy=None):
        return hang_rim45(arm, mug, tv, geo, best, _resolve_hm(Hm), hold, _resolve_side(side), level, move_to_xy)

    def _wrap_hang_y14(arm, mug, tv, geo, Hm, hold):
        return hang_y14(arm, mug, tv, geo, _resolve_hm(Hm), hold)
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'rack_profiles': (lambda: HOLDERS),
        'vessel_profiles': (lambda: MUGS),
        'rack_variant': (lambda: VAR),
        'hook_sets': (lambda: SETS),
        'force_mode': (lambda: FORCE_MODE),
        'grasp_specs': (lambda: GRASP),
        'rim_specs': (lambda: RIM),
        'front_hook_specs': (lambda: Y14),
        'front_hook_xy': (lambda: YPEG),
        'front_hook_used': (lambda: YPEG_USED),
        'known_reference': (lambda: KNOWN_REF),
        'obs_poses': (lambda: OBS_POSES),
        'obs_stats': (lambda: OBS_STAT),
        'vessel_prompts': (lambda: MUG_PROMPTS),
        'level_used': (lambda: LEVEL_USED),
        'alt_ok': (lambda: ALT_OK),
        'alt_hooks': (lambda: ALT_PEGS),
        'probe_state': (lambda: PROBE),
        'turn_state': (lambda: TURN),
        'moved_to': (lambda: MOVED_TO),
        'step_count': (lambda: STEPS),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_detect_hook_rack = find_holder
    _fn_detect_hook_rack.__name__ = 'detect_hook_rack'
    _fn_detect_hook_rack.__doc__ = 'Fit the multi-hook rack pose and return (pose, score, variant).'
    _fn_detect_vessels = find_mugs
    _fn_detect_vessels.__name__ = 'detect_vessels'
    _fn_detect_vessels.__doc__ = 'Detect handled vessels on the tabletop excluding rack_xy.'
    _fn_estimate_vessel_profile = identify
    _fn_estimate_vessel_profile.__name__ = 'estimate_vessel_profile'
    _fn_estimate_vessel_profile.__doc__ = 'Estimate vessel rim radius and handle geometry from top view. Returns (best_id, weights, geometry_dict).'
    _fn_side_hook_occupied = _wrap_peg_occupied
    _fn_side_hook_occupied.__name__ = 'side_hook_occupied'
    _fn_side_hook_occupied.__doc__ = 'Check whether a side hook is occupied by comparing against reference image im_ref.'
    _fn_front_hook_occupied = _wrap_ypeg_occupied
    _fn_front_hook_occupied.__name__ = 'front_hook_occupied'
    _fn_front_hook_occupied.__doc__ = 'Check whether the front hook is occupied relative to im_ref.'
    _fn_hang_on_side_hook = _wrap_hang_one
    _fn_hang_on_side_hook.__name__ = 'hang_on_side_hook'
    _fn_hang_on_side_hook.__doc__ = "Measure, grasp, and thread a handled vessel onto a side hook (Hm: holder model dict or variant string; side: -1/'left' or 1/'right')."
    _fn_hang_angled_rim = _wrap_hang_rim45
    _fn_hang_angled_rim.__name__ = 'hang_angled_rim'
    _fn_hang_angled_rim.__doc__ = "Hang a handled vessel via an angled rim-grasp trajectory onto a side hook (Hm: holder model dict or variant string; side: -1/'left' or 1/'right')."
    _fn_hang_on_front_hook = _wrap_hang_y14
    _fn_hang_on_front_hook.__name__ = 'hang_on_front_hook'
    _fn_hang_on_front_hook.__doc__ = 'Hang a handled vessel onto a front-facing hook.'
    _fn_return_vessel_to_surface = body_putdown
    _fn_return_vessel_to_surface.__name__ = 'return_vessel_to_surface'
    _fn_return_vessel_to_surface.__doc__ = 'Return a body-grasped vessel safely back onto the tabletop when a hang attempt cannot proceed.'
    _fn_clear_arms = arms_aside
    _fn_clear_arms.__name__ = 'clear_arms'
    _fn_clear_arms.__doc__ = 'Move both arms aside to clear the head camera view.'
    return {'queries': {'workspace_info': workspace_info, 'detect_hook_rack': _fn_detect_hook_rack, 'detect_vessels': _fn_detect_vessels, 'estimate_vessel_profile': _fn_estimate_vessel_profile, 'side_hook_occupied': _fn_side_hook_occupied, 'front_hook_occupied': _fn_front_hook_occupied}, 'actions': {'hang_on_side_hook': _fn_hang_on_side_hook, 'hang_angled_rim': _fn_hang_angled_rim, 'hang_on_front_hook': _fn_hang_on_front_hook, 'return_vessel_to_surface': _fn_return_vessel_to_surface, 'clear_arms': _fn_clear_arms}, 'values': _value_getters}


MODES = {'vertical_slot_appliance': _build_vertical_slot_appliance, 'hinged_enclosure': _build_hinged_enclosure, 'hook_hanging': _build_hook_hanging}
DEFAULT_MODE = None


def open_mode(mode, robo, emit, inputs):
    selected = DEFAULT_MODE if mode is None else mode
    if selected not in MODES:
        valid = ', '.join(sorted(MODES))
        raise ValueError(f'Unknown mode {selected!r}; choose one of: {valid}')
    return MODES[selected](robo, emit, inputs)
