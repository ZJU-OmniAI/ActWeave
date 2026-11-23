# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0; see licenses/PyRUA-Lean.LICENSE.
# Modified by ActWeave: extracted composable functions; task orchestration excluded.
# Source: PyRUA_RSI/programs/sort_nesting_dolls_by_size.py at e754cf43c822b91f4728777a78071fa4e012c371.

import heapq


import cv2


TABLE_Z = 0.765


HEIGHTS = [0.050, 0.070, 0.090, 0.110, 0.130]


LOOK_PITCH = 60.0   # at pitch 60 the wrist camera looks straight down, 7.75 cm above and 1.4 cm ahead


CAM_UP, CAM_AHEAD = 0.0775, 0.014


LOOK_H = [0.29, 0.26, 0.23, 0.20]   # camera heights above the table for the looks (first that is reached)


ZONE_X = (-0.49, 0.49)   # dolls spawn with centres in x [-0.45, 0.45], y [-0.25, -0.05] (task config)


ZONE_Y = (-0.30, -0.01)


LIM = [1050]


NA = [0]


KIND = ["doll"]


KINDS = {
    "duck": ["yellow duck", "rubber duck", "yellow rubber duck", "small yellow duck", "large yellow duck",
             "the smallest yellow duck", "the largest yellow duck", "tiny yellow duck", "yellow duck toy"],
    "doll": ["nesting doll", "matryoshka doll", "gold figurine", "red and white doll", "red nesting doll",
             "green and gold figurine", "small nesting doll", "large nesting doll", "the smallest nesting doll",
             "the largest nesting doll", "red and gold doll", "tiny doll"],
    "penguin": ["penguin toy", "black and white penguin", "black and white nesting doll", "penguin doll",
                "small penguin", "large penguin", "black and white owl", "the smallest penguin",
                "the largest penguin", "black round toy"],
}


LOOK_PROMPTS = {"duck": ["yellow duck", "rubber duck", "toy", "yellow toy", "small yellow duck", "duck"],
                "doll": ["nesting doll", "gold figurine", "the smallest nesting doll", "matryoshka doll", "doll",
                         "green and gold figurine", "red and white doll", "small nesting doll", "figurine", "toy",
                         "painted wooden doll", "green doll"],
                "penguin": ["penguin toy", "black and white nesting doll", "black and white penguin", "doll",
                            "small penguin", "toy", "the smallest penguin", "figurine", "black and white owl", "nesting doll"]}


TABLES = {"duck": [[2850, 5950, 10400, 16900, 26300]],
          "doll": [[1300, 2700, 4850, 8300, 13900], [1260, 2500, 4500, 7650, 11600], [2000, 3750, 7050, 10550, 15900]],
          "penguin": [[2000, 3750, 7050, 10550, 15900], [1300, 2700, 4850, 8300, 13900]]}


OBL_BH = [60.0, 86.0, 118.0, 150.0, 187.0]


OBL_PITCH, OBL_D = 30.0, 0.26


def say(*a):
    print(" ".join(str(x) for x in a))


def r3(v):
    return "(" + ",".join("%.3f" % float(c) for c in v) + ")"


def count(r):
    try:
        NA[0] += int(r.steps_used or 0)
    except Exception:
        pass
    return r


def mv(arm, xyz, pitch=None, yaw=None, roll=None, gripper=0, path="line", tag="", quiet=False):
    try:
        r = robo.move_to([float(xyz[0]), float(xyz[1]), float(xyz[2])], arm=arm, gripper=gripper,
                         pitch=pitch, yaw=yaw, roll=roll, path=path)
    except ValueError as e:
        say("  mv", tag, "ValueError", e)
        return None
    count(r)
    if not r.reached and not quiet:
        say("  mv %s %s %s %s d=%.3f%s%s" % (tag, arm, path, r3(xyz), r.dist_to_target_m,
            " ik" if r.ik_error else "", " BLK" if r.blocked else ""))
    return r


def mv_try(arm, xyz, pitch=None, yaw=None, roll=None, gripper=0, tag=""):
    """line first, then auto"""
    r = mv(arm, xyz, pitch, yaw, roll, gripper, "line", tag, quiet=True)
    if r is not None and (r.reached or r.steps_used > 0 and r.dist_to_target_m < 0.02):
        return r
    if r is None or r.steps_used == 0:
        r = mv(arm, xyz, pitch, yaw, roll, gripper, "auto", tag + "/a")
    return r


def ok(r, tol=0.02):
    return r is not None and (r.reached or r.dist_to_target_m < tol)


def grip(arm, cmd, opening=None):
    try:
        if opening is None:
            g = robo.set_gripper(arm, cmd)
        else:
            g = robo.set_gripper(arm, cmd, opening=opening)
        count(g)
        try:
            if g.step is not None:
                NA[0] = max(NA[0], int(g.step))
            if g.step_limit:
                LIM[0] = int(g.step_limit)
        except Exception:
            pass
        return g
    except Exception as e:
        say("  grip err", e)
        return None


AT_SURVEY = {"left": False, "right": False}


def cam_mats(cam):
    meta = robo.camera_meta(cam)
    return np.array(meta["intrinsic_matrix"], float), np.array(meta["extrinsic_matrix"], float)


def project(K, Tm, P):
    """world point -> (row, col, depth)"""
    P = np.asarray(P, float)
    pc = (P - Tm[:3, 3]) @ Tm[:3, :3]
    z = -pc[..., 2]
    u = K[0, 2] + K[0, 0] * pc[..., 0] / z
    v = K[1, 2] - K[1, 1] * pc[..., 1] / z
    return v, u, z


def ray_plane(K, Tm, row, col, zp):
    d = np.array([(col - K[0, 2]) / K[0, 0], -(row - K[1, 2]) / K[1, 1], -1.0])
    dw = Tm[:3, :3] @ d
    o = Tm[:3, 3]
    if abs(dw[2]) < 1e-6:
        return None
    s = (zp - o[2]) / dw[2]
    if s <= 0:
        return None
    return o + s * dw


class Doll:
    def __init__(self, xyz, obs):
        self.x, self.y = float(xyz[0]), float(xyz[1])
        self.obs = [obs]
        self.h = None        # measured height (locate)
        self.L = None
        self.W = None
        self.score = obs.get("score") or 0.0
        self.prompt = obs.get("prompt")
        self.sam = None      # SAM3 mask area seen straight down from LOOK_H[0] (scaled)
        self.blob = None     # colour-blob area, same scale
        self.looked = False
        self.fresh = False
        self.rank = None
        self.slot = None
        self.done = False
        self.src = obs.get("note") or "sweep"
        self.bh = None       # oblique-look mask box height (px at OBL_D)
        self.oarea = None

    def size3(self):
        h = self.h if self.h else 0.06
        L = self.L if self.L else 0.05
        W = self.W if self.W else 0.04
        return (h * max(L, 0.02) * max(W, 0.02)) ** (1.0 / 3.0)

    def hx(self):
        if self.rank is not None:
            return [0.020, 0.027, 0.034, 0.041, 0.049][self.rank]
        return 0.045

    def hy(self):
        if self.rank is not None:
            return [0.025, 0.034, 0.043, 0.053, 0.063][self.rank]
        return 0.06

    def height(self):
        if self.rank is not None:
            return HEIGHTS[self.rank]
        return self.h if self.h else 0.10

    def __repr__(self):
        return "D[r%s (%.3f,%.3f) sam=%s blob=%s h=%s s=%.2f]" % (self.rank, self.x, self.y,
            int(self.sam) if self.sam else "-", int(self.blob) if self.blob else "-",
            "%.3f" % self.h if self.h else "?", self.score)


def in_zone(xyz):
    return ZONE_X[0] <= xyz[0] <= ZONE_X[1] and ZONE_Y[0] <= xyz[1] <= ZONE_Y[1]


def sight_ok(s):
    if not s.found or s.center_xyz is None:
        return False
    if s.score is not None and s.score < 0.3:
        return False
    if not in_zone(s.center_xyz):
        return False
    if s.height_m is not None and (s.height_m < 0.025 or s.height_m > 0.20):
        return False
    if s.length_m is not None and s.length_m > 0.18:
        return False
    return True


def obs_of(s, prompt, cam):
    return {"xyz": s.center_xyz, "h": s.height_m, "L": s.length_m, "W": s.width_m, "score": s.score,
            "views": s.views, "note": s.note, "prompt": prompt, "cam": cam, "top": s.top_z}


def add_obs(dolls, s, prompt, cam, merge=0.045):
    o = obs_of(s, prompt, cam)
    best, bd = None, 1e9
    for d in dolls:
        dd = math.hypot(d.x - s.center_xyz[0], d.y - s.center_xyz[1])
        if dd < bd:
            best, bd = d, dd
    if best is not None and bd < merge:
        best.obs.append(o)
        good = (o["views"] or 1) >= 2 and not o["note"]
        if good and (o["score"] or 0) > best.score - 0.2:
            best.x, best.y = float(s.center_xyz[0]), float(s.center_xyz[1])
        if (o["score"] or 0) > best.score:
            best.score, best.prompt = o["score"], prompt
        return False
    dolls.append(Doll(s.center_xyz, o))
    return True


def safe_locate(prompt, cam):
    try:
        return robo.locate(prompt, camera=cam)
    except Exception as e:
        say("  locate err", prompt, cam, e)
        return None


def safe_segment(prompt, cam):
    try:
        return robo.segment(prompt, camera=cam)
    except Exception as e:
        say("  segment err", prompt, cam, e)
        return None


def sweep(kind):
    dolls = []
    for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        for p in KINDS[kind]:
            s = safe_locate(p, cam)
            if s is not None and sight_ok(s):
                new = add_obs(dolls, s, p, cam)
                if new:
                    say("  new %s '%s' %s h=%.3f sc=%.2f v=%d" % (cam[4:], p, r3(s.center_xyz), s.height_m or 0,
                        s.score or 0, s.views))
        if len(dolls) >= 7:
            break
    for d in dolls:
        good = [o for o in d.obs if (o["views"] or 1) >= 2 and not o["note"] and o["h"]]
        src = good if good else [o for o in d.obs if o["h"]]
        if src:
            d.h = float(np.median([o["h"] for o in src]))
            d.L = float(np.median([o["L"] for o in src if o["L"]] or [0.05]))
            d.W = float(np.median([o["W"] for o in src if o["W"]] or [0.04]))
    return dolls


FINGER_ROWS = 225


def blob_at(img, rc, cr):
    """area / centroid of the not-table-coloured blob at pixel rc in a straight-down wrist image"""
    im = cv2.GaussianBlur(np.ascontiguousarray(img), (7, 7), 0)
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32)
    H, W = lab.shape[:2]
    excl = np.zeros((H, W), bool)
    excl[FINGER_ROWS:, :175] = True
    excl[FINGER_ROWS:, 465:] = True
    band = np.zeros((H, W), bool)
    band[:45, :] = True
    band[:, :45] = True
    band[:, W - 45:] = True
    band[H - 45:, :] = True
    band &= ~excl
    ref = np.median(lab[band], axis=0)
    d = np.sqrt(((lab - ref) ** 2 * np.array([0.35, 1.0, 1.0], np.float32)).sum(2))
    spread = float(np.percentile(d[band], 75))
    thr = max(14.0, 2.5 * spread)
    fg = ((d > thr) & ~excl).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lbl, stats, cents = cv2.connectedComponentsWithStats(fg, 8)
    r0, c0 = int(round(rc[0])), int(round(rc[1]))
    best = None
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a < 300:
            continue
        cy, cx = cents[i][1], cents[i][0]
        dist = math.hypot(cy - r0, cx - c0)
        inside = 0 <= r0 < H and 0 <= c0 < W and lbl[r0, c0] == i
        if not inside and dist > cr:
            continue
        q = (0 if inside else 1, dist)
        if best is None or q < best[0]:
            best = (q, a, (cy, cx), stats[i])
    if best is None:
        return None
    st = best[3]
    touches = st[cv2.CC_STAT_LEFT] <= 1 or st[cv2.CC_STAT_TOP] <= 1 or \
        st[cv2.CC_STAT_LEFT] + st[cv2.CC_STAT_WIDTH] >= W - 1 or st[cv2.CC_STAT_TOP] + st[cv2.CC_STAT_HEIGHT] >= H - 1
    return {"area": float(best[1]), "c": best[2], "w": int(st[cv2.CC_STAT_WIDTH]), "h": int(st[cv2.CC_STAT_HEIGHT]),
            "edge": bool(touches), "thr": thr}


def look(d, kind, arm, keep_area=False):
    """straight-down wrist look at d from a fixed camera height; area + position"""
    cam = "cam_left_wrist" if arm == "left" else "cam_right_wrist"
    st = robo.state().arm(arm)
    if st.gripper > 0.88 or st.gripper < 0.80:
        grip(arm, robo.OPEN, opening=0.85)    # an opening < 0.9 makes the pose exact (no half turn)
    hc_used, r = None, None
    for hc in LOOK_H:
        r = mv_try(arm, [d.x, d.y - CAM_AHEAD, TABLE_Z + hc - CAM_UP], pitch=LOOK_PITCH, yaw=0.0, roll=0.0, tag="look")
        if ok(r, 0.015):
            hc_used = hc
            break
    if hc_used is None:
        say("  look: no pose for", d)
        return False
    try:
        K, Tm = cam_mats(cam)
        img = np.asarray(robo.image(cam))
    except Exception as e:
        say("  look err", e)
        return False
    cam_z = Tm[2, 3]
    hg = d.height() if d.rank is not None else 0.08
    exp = project(K, Tm, [d.x, d.y, TABLE_Z + 0.5 * hg])
    k = ((LOOK_H[0] - 0.04) / max(0.05, cam_z - TABLE_Z - 0.04)) ** 2   # area as if seen from LOOK_H[0]
    sam = None
    prompts = [d.prompt] + [p for p in LOOK_PROMPTS[kind] if p != d.prompt]
    for p in prompts[:10]:
        s = safe_segment(p, cam)
        if s is None or not s.found or s.centroid is None:
            continue
        off = math.hypot(s.centroid[0] - exp[0], s.centroid[1] - exp[1])
        if off < 75 and s.area_px > 600 and (s.score or 0) > 0.25:
            sam = (s.area_px, s.centroid, s.score, p, off)
            break
    b = blob_at(img, (exp[0], exp[1]), 75)
    # position from the mask centroid (camera nearly straight above: the height assumed hardly matters)
    src = None
    lim = 0.07
    used = False
    if sam is not None:
        src = sam[1]
    elif b is not None and not b["edge"] and blob_plausible(b["area"] * k, d, kind):
        src = b["c"]
        if d.rank is not None:
            lim = 0.02      # v18: blob-only corrections of a known doll stay small (merged blobs moved it 3-5 cm)
    if src is not None:
        P = ray_plane(K, Tm, src[0], src[1], TABLE_Z + 0.5 * hg)
        if P is not None and math.hypot(P[0] - d.x, P[1] - d.y) < lim:
            d.x, d.y = float(P[0]), float(P[1])
            d.fresh = True
            used = True
    if not keep_area:
        d.sam = sam[0] * k if sam is not None else None
        d.blob = b["area"] * k if (b is not None and not b["edge"]) else None
        if sam is not None:
            d.prompt = sam[3]
        d.looked = True
    say("  look %s hc=%.2f sam=%s blob=%s -> (%.3f,%.3f)" % (arm[0], hc_used,
        "%d/%.2f/%dpx'%s'" % (sam[0], sam[2], sam[4], sam[3]) if sam else "-",
        "%d%s" % (b["area"], "E" if b["edge"] else "") if b else "-", d.x, d.y))
    if keep_area:
        return used
    return sam is not None or (b is not None and not b["edge"])


def blob_plausible(a, d, kind):
    """a straight-down blob area (scaled to LOOK_H[0]) that the doll could have"""
    if d.rank is None:
        return area_ok(a, kind)
    lo = 0.45 * min(t[d.rank] for t in TABLES[kind])
    hi = 1.6 * max(t[d.rank] for t in TABLES[kind])
    return lo <= a <= hi


def oblique(d, kind, arm, refine=False):
    """look at d from the front-above (camera 60 deg down, OBL_D from its middle): box height of a centred mask"""
    cam = "cam_left_wrist" if arm == "left" else "cam_right_wrist"
    hg = d.height() if d.rank is not None else 0.08
    M = np.array([d.x, d.y, TABLE_Z + 0.5 * hg])
    cp = math.radians(OBL_PITCH + 30.0)
    C = M - OBL_D * np.array([0.0, math.cos(cp), -math.sin(cp)])
    pr = math.radians(OBL_PITCH)
    off = -0.0601 * np.array([0, math.cos(pr), -math.sin(pr)]) + 0.0509 * np.array([0, math.sin(pr), math.cos(pr)])
    tcp = C - off
    r = mv_try(arm, list(tcp), pitch=OBL_PITCH, yaw=0.0, roll=0.0, tag="obl")
    gp_used = OBL_PITCH
    if not ok(r, 0.02):
        r = None
        for gp, D in ((42.0, 0.24), (50.0, 0.22)):
            cp2 = math.radians(gp + 30.0)
            C2 = M - D * np.array([0.0, math.cos(cp2), -math.sin(cp2)])
            pr2 = math.radians(gp)
            off2 = -0.0601 * np.array([0, math.cos(pr2), -math.sin(pr2)]) + 0.0509 * np.array([0, math.sin(pr2), math.cos(pr2)])
            r = mv_try(arm, list(C2 - off2), pitch=gp, yaw=0.0, roll=0.0, tag="obl2")
            if ok(r, 0.02):
                gp_used = gp
                break
        if not ok(r, 0.02):
            say("  obl: no pose", r3(tcp))
            return False
    try:
        K, Tm = cam_mats(cam)
    except Exception as e:
        say("  obl err", e)
        return False
    exp = project(K, Tm, M)
    dist = float(np.linalg.norm(M - Tm[:3, 3]))
    hit = None
    for p in ([d.prompt] + [q for q in KINDS[kind] if q != d.prompt])[:8]:
        sg = safe_segment(p, cam)
        if sg is None or not sg.found or sg.centroid is None or (sg.score or 0) < 0.5 or sg.box is None:
            continue
        o = math.hypot(sg.centroid[0] - exp[0], sg.centroid[1] - exp[1])
        if o > 60:
            continue
        try:
            bh = float(sg.box[3] - sg.box[1]) * dist / OBL_D
        except Exception:
            continue
        hit = (bh, sg.area_px * (dist / OBL_D) ** 2, sg.score, o, sg.centroid, p)
        break
    if hit is None:
        say("  obl (%.3f,%.3f): no centred mask" % (d.x, d.y))
        return False
    if gp_used == OBL_PITCH:
        d.bh, d.oarea = hit[0], hit[1]
    if not d.fresh or refine:
        h_est = d.height() if d.rank is not None else min(0.14, max(0.045, hit[0] / 1350.0))
        P = ray_plane(K, Tm, hit[4][0], hit[4][1], TABLE_Z + 0.5 * h_est)
        if P is not None and math.hypot(P[0] - d.x, P[1] - d.y) < 0.05:
            d.x, d.y = float(P[0]), float(P[1])
            d.fresh = True
    say("  obl%s (%.3f,%.3f) bh=%.0f a=%d sc=%.2f off=%dpx '%s'" % ("" if gp_used == OBL_PITCH else "@%d" % gp_used, d.x, d.y, hit[0], hit[1], hit[2] or 0, hit[3], hit[5]))
    return True


def fit_table(vals, tab, sig=0.06, sprior=0.10):
    import itertools
    lv = [math.log(v) for v in vals]
    best = None
    for sub in itertools.combinations(range(5), len(vals)):
        lr = [math.log(tab[k]) for k in sub]
        c = sum(a - b for a, b in zip(lv, lr)) / (len(lv) + (sig / sprior) ** 2)
        res = sum((a - b - c) ** 2 for a, b in zip(lv, lr)) / sig ** 2 + (c / sprior) ** 2
        if best is None or res < best[0]:
            best = (res, sub, c)
    return best


def fit_ranks(vals, kind):
    """vals: areas (sorted ascending) of some dolls; the increasing ranks that best fit one of the kind's
    absolute area tables (one free scale factor with a prior of ~12%)"""
    import itertools
    lv = [math.log(v) for v in vals]
    best = None
    for ti, tab in enumerate(TABLES[kind]):
        for sub in itertools.combinations(range(5), len(vals)):
            lr = [math.log(tab[k]) for k in sub]
            n = len(lv)
            c = sum(a - b for a, b in zip(lv, lr)) / (n + (0.05 / 0.12) ** 2)   # shrunk scale
            res = sum((a - b - c) ** 2 for a, b in zip(lv, lr)) / 0.05 ** 2 + (c / 0.12) ** 2
            if best is None or res < best[0]:
                best = (res, sub, c, ti)
    return best


def area_ok(a, kind):
    """a straight-down SAM3 area that some doll of the kind could have"""
    lo = min(t[0] for t in TABLES[kind]) * 0.55
    hi = max(t[4] for t in TABLES[kind]) * 1.45
    return lo <= a <= hi


def rank_dolls(dolls, kind):
    n = len(dolls)
    if n != 5:
        order = sorted(dolls, key=lambda d: d.sam or (d.blob or 0) or d.size3() * 1e5)
        for k, d in enumerate(order):
            d.rank = k
        say("rank (n=%d) by area/size" % n)
        return order
    obl = sorted([d for d in dolls if d.bh and 45 < d.bh < 215], key=lambda d: d.bh)
    if kind != "duck" and len(obl) >= 3 and len(obl) < 5:
        # joint assignment: oblique box heights where measured, straight-down SAM areas against the kind's tables,
        # else the 3D height (weak); one shared scale for the box heights
        import itertools
        def cst(d, k, c):
            if d.bh and 45 < d.bh < 215:
                return (math.log(d.bh / OBL_BH[k]) - c) ** 2 / 0.08 ** 2
            if d.sam and area_ok(d.sam, kind):
                return min((math.log(d.sam / t[k])) ** 2 for t in TABLES[kind]) / 0.18 ** 2
            if d.h:
                return (math.log(max(0.02, d.h) / HEIGHTS[k])) ** 2 / 0.5 ** 2
            return 0.0
        bestp = None
        for perm in itertools.permutations(range(5)):
            for c in (-0.06, -0.03, 0.0, 0.03, 0.06):
                tot = sum(cst(d, k, c) for d, k in zip(dolls, perm)) + (c / 0.05) ** 2
                if bestp is None or tot < bestp[0]:
                    bestp = (tot, perm, c)
        for d, k in zip(dolls, bestp[1]):
            d.rank = k
        say("rank jointly (cost %.1f, scale %.2f): %s" % (bestp[0], bestp[2], [(int(d.bh) if d.bh else None,
            int(d.sam) if d.sam else None, d.rank) for d in dolls]))
        return sorted(dolls, key=lambda d: d.rank)
    if kind != "duck" and len(obl) >= 3:
        fr = fit_table([d.bh for d in obl], OBL_BH)
        for d, k in zip(obl, fr[1]):
            d.rank = k
        rest = [d for d in dolls if d not in obl]
        free = [k for k in range(5) if k not in fr[1]]
        rest.sort(key=lambda d: d.sam or (d.size3() * 1e5))
        for d, k in zip(rest, free):
            d.rank = k
        say("rank by oblique box (fit %.1f): %s | rest %s" % (fr[0], [(int(d.bh), d.rank) for d in obl],
            [(d.sam, d.rank) for d in rest]))
        return sorted(dolls, key=lambda d: d.rank)
    meas = sorted([d for d in dolls if d.sam], key=lambda d: d.sam)
    # blob areas count as measurements only where they agree with SAM3 on the dolls that have both
    both = [d for d in dolls if d.sam and d.blob]
    rb = None
    if len(both) >= 2:
        rs = [d.sam / d.blob for d in both]
        med = float(np.median(rs))
        if all(abs(math.log(r / med)) < 0.2 for r in rs):
            rb = med
    extra = [d for d in dolls if not d.sam and d.blob and rb is not None and kind == "duck"]
    area = {id(d): d.sam for d in meas}
    for d in extra:
        area[id(d)] = d.blob * rb
    meas = sorted([d for d in dolls if id(d) in area], key=lambda d: area[id(d)])
    rest = sorted([d for d in dolls if id(d) not in area], key=lambda d: d.size3())
    if len(meas) == 5:
        ranks = [0, 1, 2, 3, 4]
        mode = "area"
    elif meas:
        fr = fit_ranks([area[id(d)] for d in meas], kind)
        ranks = list(fr[1])
        mode = "fit%.1f/t%d" % (fr[0], fr[3])
    else:
        ranks = []
        mode = "size3"
    for d, k in zip(meas, ranks):
        d.rank = k
    free = [k for k in range(5) if k not in ranks]
    for d, k in zip(rest, free):
        d.rank = k
    say("rank by %s (blob x%s): %s | rest %s" % (mode, "%.2f" % rb if rb else "-",
        [(int(area[id(d)]), d.rank) for d in meas], [(round(d.size3(), 3), d.rank) for d in rest]))
    return sorted(dolls, key=lambda d: d.rank)


_ZX = [-0.22, -0.18, -0.15, -0.05, 0.05, 0.15, 0.25, 0.35, 0.45]


_ZY = [-0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0]


_ZT = [[0.78, 0.88, 0.92, 1.00, 1.04, 1.04, 1.06, 1.06, 1.04],
       [0.70, 0.86, 0.92, 1.00, 1.06, 1.08, 1.10, 1.10, 1.08],
       [0.70, 0.86, 0.90, 1.00, 1.06, 1.08, 1.10, 1.10, 1.08],
       [0.70, 0.82, 0.88, 1.00, 1.06, 1.10, 1.12, 1.12, 1.10],
       [0.70, 0.78, 0.84, 0.98, 1.04, 1.08, 1.10, 1.10, 1.08],
       [0.70, 0.70, 0.78, 0.94, 1.02, 1.06, 1.08, 1.08, 1.06],
       [0.70, 0.70, 0.78, 0.88, 0.98, 1.04, 1.06, 1.06, 1.04]]


def zcap(arm, x, y):
    x = -x if arm == "left" else x
    if x < _ZX[0] - 0.01:
        return 0.70
    x = min(max(x, _ZX[0]), _ZX[-1])
    y = min(max(y, _ZY[0]), _ZY[-1])
    i = max(0, min(len(_ZX) - 2, int(np.searchsorted(_ZX, x) - 1)))
    j = max(0, min(len(_ZY) - 2, int(np.searchsorted(_ZY, y) - 1)))
    tx = (x - _ZX[i]) / (_ZX[i + 1] - _ZX[i])
    ty = (y - _ZY[j]) / (_ZY[j + 1] - _ZY[j])
    a = _ZT[j][i] * (1 - tx) + _ZT[j][i + 1] * tx
    b = _ZT[j + 1][i] * (1 - tx) + _ZT[j + 1][i + 1] * tx
    return a * (1 - ty) + b * ty


CLUTTER = []


def build_clutter(dolls):
    """grid cells (2 cm) of the table whose head-image pixels are not table-coloured, away from the dolls"""
    del CLUTTER[:]
    try:
        K, Tm = cam_mats("cam_head")
        img = np.asarray(robo.image("cam_head"))
    except Exception as e:
        say("  clutter err", e)
        return
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    bg = np.stack([cv2.medianBlur(np.ascontiguousarray(lab[:, :, c]), 61) for c in range(3)], 2)
    dd = np.sqrt(((lab.astype(np.float32) - bg.astype(np.float32)) ** 2).sum(2))
    fg = (dd > 28).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    for dl in dolls:
        h = dl.height()
        v0, u0, _ = project(K, Tm, [dl.x, dl.y, TABLE_Z])
        v1, u1, _ = project(K, Tm, [dl.x, dl.y, TABLE_Z + h])
        r0 = int(min(v0, v1) - 14); r1 = int(max(v0, v1) + 14)
        c0 = int(min(u0, u1) - 32); c1 = int(max(u0, u1) + 32)
        fg[max(0, r0):max(0, r1), max(0, c0):max(0, c1)] = 0
    H, W = fg.shape
    for x in np.arange(-0.50, 0.501, 0.02):
        for y in np.arange(-0.32, 0.021, 0.02):
            v, u, _ = project(K, Tm, [x, y, TABLE_Z])
            r, c = int(round(float(v))), int(round(float(u)))
            if 2 <= r < H - 2 and 2 <= c < W - 2 and fg[r - 2:r + 3, c - 2:c + 3].mean() > 0.4:
                CLUTTER.append((float(x), float(y)))
    say("clutter cells:", len(CLUTTER), sorted(set((round(x, 1), round(y, 1)) for x, y in CLUTTER))[:30])


def body_r(o):
    if o.rank is None:
        return 0.05
    if KIND[0] == "doll":
        return [0.016, 0.022, 0.027, 0.033, 0.039][o.rank]
    return o.hy()


GX = [round(-0.52 + 0.02 * i, 3) for i in range(53)]


GY = [round(-0.30 + 0.02 * j, 3) for j in range(16)]


def plan_carry(d, arm, rel, x0, y0, x1, y1, dolls):
    """-> (waypoints [(x, y)], zc, bad length) for carrying d from (x0, y0) to (x1, y1)"""
    others = [o for o in dolls if o is not d]
    rd = body_r(d)
    nx, ny = len(GX), len(GY)
    zmax = np.zeros((nx, ny))
    hobs = np.zeros((nx, ny))
    for i, x in enumerate(GX):
        for j, y in enumerate(GY):
            zmax[i, j] = zcap(arm, x, y) - 0.025
            h = 0.0
            for o in others:
                if math.hypot(x - o.x, y - o.y) < rd + body_r(o) + 0.025:
                    h = max(h, o.height())
            if 0 < len(CLUTTER) < 80:
                for cx, cy in CLUTTER:
                    if abs(x - cx) < rd + 0.02 and abs(y - cy) < rd + 0.02:
                        h = max(h, 0.07)
            hobs[i, j] = h
    zreq = TABLE_Z + rel + hobs + 0.03
    zreq = np.maximum(zreq, TABLE_Z + rel + 0.04)

    def cell(x, y):
        i = int(round((x - GX[0]) / 0.02)); j = int(round((y - GY[0]) / 0.02))
        return min(max(i, 0), nx - 1), min(max(j, 0), ny - 1)

    s0, s1 = cell(x0, y0), cell(x1, y1)
    # v18: the lowest level whose path clears every known doll (v16 took the highest reachable one: ~10 native
    # actions more lifting and lowering per carry); never below 7 cm (10 cm on cluttered tables) under the doll
    floor = TABLE_Z + rel + (0.07 if len(CLUTTER) < 80 else 0.10)
    zfull = float(max(zreq[s0], zreq[s1], floor))
    ztopr = float(min(zmax[s0], zmax[s1]))
    levels = sorted(set([round(float(v), 3) for v in np.arange(zfull, ztopr + 0.0001, 0.02)] + [round(ztopr, 3)]))
    if levels[0] > ztopr + 1e-6:
        levels = [round(ztopr, 3)]
    zlow = levels[0]
    best = None
    for zc in levels:
        bad = (zreq > zc + 1e-6) | (zmax < zc - 1e-6)
        dist = np.full((nx, ny), 1e9)
        prev = {}
        dist[s0] = 0.0
        pq = [(0.0, s0)]
        while pq:
            dv, c = heapq.heappop(pq)
            if dv > dist[c] + 1e-12:
                continue
            if c == s1:
                break
            i, j = c
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    a, b = i + di, j + dj
                    if not (0 <= a < nx and 0 <= b < ny):
                        continue
                    L = 0.02 * math.hypot(di, dj)
                    w = L * (41.0 if bad[a, b] else 1.0)
                    if dv + w < dist[a, b] - 1e-12:
                        dist[a, b] = dv + w
                        prev[(a, b)] = c
                        heapq.heappush(pq, (dv + w, (a, b)))
        if dist[s1] >= 1e8:
            continue
        cells = [s1]
        while cells[-1] != s0:
            cells.append(prev[cells[-1]])
        cells.reverse()
        badlen = 0.0
        plen = 0.0
        for k in range(1, len(cells)):
            L = 0.02 * math.hypot(cells[k][0] - cells[k - 1][0], cells[k][1] - cells[k - 1][1])
            plen += L
            near_end = (math.hypot(GX[cells[k][0]] - x0, GY[cells[k][1]] - y0) < 0.045 or
                        math.hypot(GX[cells[k][0]] - x1, GY[cells[k][1]] - y1) < 0.045)
            if bad[cells[k]] and not near_end:
                badlen += L
        key = (round(badlen, 2), plen + 2.0 * (zc - zlow))
        if best is None or key < best[0]:
            best = (key, cells, zc, badlen, bad)
        if badlen == 0.0 and plen < math.hypot(x1 - x0, y1 - y0) + 0.03:
            break
    if best is None:
        return [(x1, y1)], min(zmax[s0], zmax[s1]), 9.0
    _, cells, zc, badlen, bad = best
    pts = [(GX[i], GY[j]) for i, j in cells]
    pts[0] = (x0, y0)
    pts[-1] = (x1, y1)

    def seg_ok(p, q):
        n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / 0.01))
        for t in range(1, n):
            x = p[0] + (q[0] - p[0]) * t / n
            y = p[1] + (q[1] - p[1]) * t / n
            if math.hypot(x - x0, y - y0) < 0.045 or math.hypot(x - x1, y - y1) < 0.045:
                continue
            c = cell(x, y)
            if bad[c]:
                return False
        return True

    out = []
    k = 0
    while k < len(pts) - 1:
        m = len(pts) - 1
        while m > k + 1 and not seg_ok(pts[k], pts[m]):
            m -= 1
        out.append(pts[m])
        k = m
    return out, float(zc), badlen


def grasp_geom(d):
    h = d.height()
    rel = 0.80 * h                       # grasp point above the doll's bottom
    width = [0.028, 0.039, 0.050, 0.061, 0.072][d.rank] if d.rank is not None else 0.07
    # the two smallest: pinch near the centre of mass (44% / 50% of the height) so the carry cannot swing them
    # (a 5 cm doll pinched at its head turned ~30 deg in the grip and was put down tilted); the housing still
    # clears their tops there
    if d.rank == 0:
        rel, width = 0.022, 0.038
    elif d.rank == 1:
        rel, width = 0.035, 0.048
    opening = min(1.0, (width + 0.035) / 0.109)
    return rel, opening


HEAD_KT = []


def head_refine(d, kind):
    """position of d from a head-camera mask near where it should be (both arms must be clear of it)"""
    try:
        if not HEAD_KT:
            HEAD_KT.append(cam_mats("cam_head"))
        K, Tm = HEAD_KT[0]
    except Exception as e:
        say("  head_refine err", e)
        return False
    hg = d.height()
    exp = project(K, Tm, [d.x, d.y, TABLE_Z + 0.5 * hg])
    prompts = [d.prompt] + [p for p in KINDS[kind] if p != d.prompt][:9]
    for p in prompts:
        s = safe_segment(p, "cam_head")
        if s is None or not s.found or s.centroid is None or (s.score or 0) < 0.25 or s.area_px < 60:
            continue
        off = math.hypot(s.centroid[0] - exp[0], s.centroid[1] - exp[1])
        if off < 30:
            P = ray_plane(K, Tm, s.centroid[0], s.centroid[1], TABLE_Z + 0.5 * hg)
            if P is not None and math.hypot(P[0] - d.x, P[1] - d.y) < 0.05:
                say("  head refine '%s' off=%dpx (%.3f,%.3f) -> (%.3f,%.3f)" % (p, off, d.x, d.y, P[0], P[1]))
                d.x, d.y = float(P[0]), float(P[1])
                return True
    say("  head refine: nothing near", d)
    return False


def pick(d, arm, kind):
    rel, opening = grasp_geom(d)
    if not d.fresh:
        x0, y0 = d.x, d.y
        hok = head_refine(d, kind)
        if hok and math.hypot(d.x - x0, d.y - y0) < 0.010:
            d.fresh = True      # v18: the head camera finds it where it was: no wrist look
    if not d.fresh:
        if not look(d, kind, arm, keep_area=True):
            say("  pick: no fresh look for", d, "(head %s)" % hok)
            if kind != "duck":
                bh0, oa0 = d.bh, d.oarea
                oblique(d, kind, arm, refine=True)
                d.bh, d.oarea = bh0, oa0
    zg = TABLE_Z + rel
    grip(arm, robo.OPEN, opening=min(opening, 0.88) if opening < 0.9 else 1.0)
    za = max(zg + 0.05, TABLE_Z + d.height() + 0.03)
    if not AT_SURVEY[arm]:
        st = robo.state().arm(arm).tcp_pos
        if math.hypot(st[0] - d.x, st[1] - d.y) > 0.05 and st[2] > za + 0.03:
            mv_try(arm, [d.x, d.y, max(st[2], za)], pitch=LOOK_PITCH, yaw=0.0, roll=0.0, tag="over")
    r = mv_try(arm, [d.x, d.y, za], pitch=LOOK_PITCH, yaw=0.0, roll=0.0, tag="above")
    if not ok(r):
        say("  pick: above not reached", d)
        return None
    r = mv(arm, [d.x, d.y, zg], tag="down")
    if r is None or not ok(r, 0.015):
        say("  pick: descent failed", d, r.blocked if r else None)
        mv(arm, [d.x, d.y, za], tag="back-up")
        d.fresh = False
        return None
    g = grip(arm, robo.CLOSE)
    say("  grip %s op=%.3f w=%s hold=%s" % (arm, g.opening, g.width_m, g.holding))
    if not g.holding:
        grip(arm, robo.OPEN)
        mv(arm, [d.x, d.y, za], tag="miss-up")
        d.fresh = False
        return None
    return zg


def place(d, arm, zg_pick, X, Y, dolls):
    rel = zg_pick - TABLE_Z
    x_from, y_from = d.x, d.y
    pts, zc, badlen = plan_carry(d, arm, rel, d.x, d.y, X, Y, dolls)
    say("  carry zc=%.3f via %s%s" % (zc, [(round(a, 2), round(b, 2)) for a, b in pts[:-1]],
                                      " BAD %.2f" % badlen if badlen > 0 else ""))
    zc = max(zc, zg_pick + 0.03)
    for k in range(5):
        r = mv(arm, [d.x, d.y, zc], gripper=robo.CLOSE, tag="lift")
        if ok(r, 0.03) or (r is not None and r.steps_used > 0):
            break
        zc -= 0.03
        if zc < zg_pick + 0.02:
            break
    try:
        gop = robo.state().arm(arm).gripper
    except Exception:
        gop = 1.0
    if gop < 0.008:
        say("  lift: gripper empty (%.3f): dropped" % gop)
        grip(arm, robo.OPEN)
        d.fresh = False
        return False
    r = None
    for (qx, qy) in pts:
        r = mv(arm, [qx, qy, zc], gripper=robo.CLOSE, tag="carry")
        if not ok(r, 0.02):
            r = mv(arm, [qx, qy, zc], gripper=robo.CLOSE, path="auto", tag="carry/a")
        if not ok(r, 0.02):
            break
    if not ok(r, 0.02):
        say("  carry failed; putting it down here")
        st = robo.state().arm(arm).tcp_pos
        X, Y = st[0], st[1]
    # v16: the taller dolls are pressed 6 mm "into" the table before the release: a doll that swung in the grip
    # (it hangs from the pad line, a pivot) is turned flat onto its base by the table instead of being let go tilted
    # (probe 1017-141311 random 15: the 13 cm doll, released tilted, fell over as the gripper rose)
    zp = TABLE_Z + rel + (0.006 if (d.rank is not None and d.rank <= 1) else -0.006)
    mv(arm, [X, Y, zp], gripper=robo.CLOSE, tag="lower", quiet=True)
    if d.rank is None or d.rank >= 2:
        grip(arm, robo.CLOSE)
    grip(arm, robo.OPEN)
    st = robo.state().arm(arm).tcp_pos
    mv(arm, [st[0], st[1], max(st[2] + 0.07, 0.97)], gripper=robo.OPEN, tag="release-up")
    AT_SURVEY[arm] = False
    d.x, d.y = float(X), float(Y)
    for o in dolls:
        if o is not d and (math.hypot(o.x - X, o.y - Y) < 0.17 or math.hypot(o.x - x_from, o.y - y_from) < 0.15):
            o.fresh = False
    d.fresh = False
    return True


def arm_for(x):
    return "left" if x < 0 else "right"


def verify_doll(d, kind):
    X, Yd = d.slot
    d.x, d.y = X, Yd
    d.fresh = False
    arm = arm_for(X)
    newbh = None
    if kind != "duck":
        bh0, oa0 = d.bh, d.oarea
        d.bh = None
        found = oblique(d, kind, arm, refine=True)
        newbh = d.bh
        d.bh, d.oarea = bh0, oa0
        if not found:
            found = look(d, kind, arm, keep_area=True)
    else:
        found = look(d, kind, arm, keep_area=True)
    if not found:
        return "missing", newbh
    if newbh is not None and newbh < 0.72 * OBL_BH[d.rank]:
        return "lying", newbh
    if abs(d.y - Yd) > 0.013 or abs(d.x - X) > 0.03:
        return "off", newbh
    return "ok", newbh


def configure_kind(kind):
    """Select doll, duck or penguin for both grasp and carry-clearance models."""
    if kind not in ('doll', 'duck', 'penguin'):
        raise ValueError('Expected doll, duck or penguin')
    KIND[0] = kind
    return kind


