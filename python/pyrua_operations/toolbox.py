# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0; see licenses/PyRUA-Lean.LICENSE.
# Modified by ActWeave: extracted composable functions; task orchestration excluded.
# Source: PyRUA_RSI/programs/store_tools_in_toolbox.py at e754cf43c822b91f4728777a78071fa4e012c371.

T0 = time.time()


def log_(*a):
    print('[%5.1fs]' % (time.time() - T0), *a)


SLOT_OFF = {'hammer': (-0.06284, 0.01195), 'wrench': (-0.00193, -0.01300),
            'pliers': (0.08467, -0.01836), 'tape': (0.07706, 0.09270)}


Z_TABLE = {'hammer': 0.7767, 'wrench': 0.7719, 'pliers': 0.7766, 'tape': 0.7808}


Z_SLOT = {'hammer': 0.7856, 'wrench': 0.7826, 'pliers': 0.7839, 'tape': 0.7834}


LEN = {'hammer': 0.228, 'wrench': 0.1668, 'pliers': 0.1545, 'tape': 0.0615}


HALF_W = {'hammer': 0.039, 'wrench': 0.021, 'pliers': 0.030, 'tape': 0.031}


BIAS = {'hammer': (-0.0007, -0.0010), 'wrench': (-0.0044, 0.0023), 'pliers': (-0.0007, 0.0022),
        'tape': (0.0024, 0.0035), 'toolbox': (-0.0001, -0.0005)}


GRASP = {
    'hammer': dict(arm='left', gy=-0.012, sx=0.0005, gz=0.7810, open=0.40),
    'wrench': dict(arm='left', gy=0.015, sx=-0.0037, gz=0.7795, open=0.40),
    'pliers': dict(arm='right', gy=-0.022, sx=0.0, gz=0.7815, open=0.85),
    'tape': dict(arm='right', pitch=60, gy=0.0, sx=0.003, gz=0.7830, open=0.80),
}


PITCHES = {'hammer': [80, 75, 70, 65], 'wrench': [70, 65, 60], 'pliers': [90, 85, 80, 75, 70]}


TB_HALF_X = 0.1372            # toolbox half extent across x (model bounding box)


WALL_CLEAR = 0.085            # lift of the grasp point to carry a tool's bottom over the wall


HOVER = 0.006                 # grasp point above its table-grasp height during the hover carry


PROMPTS = {
    'toolbox': ['teal toolbox', 'toolbox', 'teal tool case', 'teal plastic tray'],
    'hammer': ['hammer', 'the hammer', 'claw hammer'],
    'wrench': ['black and silver tool', 'silver wrench with black handle', 'adjustable wrench',
               'metal wrench', 'wrench', 'spanner', 'silver tool', 'black handled tool'],
    'pliers': ['pliers', 'yellow handled pliers', 'the pliers'],
    'tape': ['tape measure', 'yellow tape measure', 'yellow box'],
}


STEP = 0.01


NAT = [0, 900]


def MOVE(*a, **k):
    m = robo.move_to(*a, **k)
    NAT[0] += int(m.steps_used or 0)
    return m


def GRIP(*a, **k):
    g = robo.set_gripper(*a, **k)
    if g.step is not None:
        NAT[0] = int(g.step)
    else:
        NAT[0] += int(g.steps_used or 0)
    if g.step_limit:
        NAT[1] = int(g.step_limit)
    return g


def HOME(*a, **k):
    h = robo.home(*a, **k)
    NAT[0] += int(h.steps_used or 0)
    return h


RX = [-0.45, -0.40, -0.35, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15]


RZ = [0.79, 0.82, 0.85, 0.88]


YMAX = {
  90: [[0.04, 0.052, 0.059, 0.061, 0.059, 0.052, 0.04, 0.021, -0.004, -0.036, -0.076, -0.13, -0.206], [0.028, 0.04, 0.049, 0.051, 0.049, 0.04, 0.028, 0.008, -0.016, -0.05, -0.092, -0.148, -0.229], [0.008, 0.022, 0.029, 0.033, 0.031, 0.022, 0.008, -0.011, -0.037, -0.071, -0.116, -0.178, -0.25], [-0.011, 0.003, 0.01, 0.014, 0.012, 0.003, -0.011, -0.032, -0.058, -0.095, -0.146, -0.215, -0.25]],
  85: [[0.061, 0.073, 0.08, 0.084, 0.08, 0.073, 0.061, 0.044, 0.019, -0.013, -0.055, -0.109, -0.183], [0.049, 0.063, 0.07, 0.072, 0.07, 0.063, 0.049, 0.031, 0.005, -0.027, -0.071, -0.127, -0.208], [0.035, 0.049, 0.056, 0.059, 0.056, 0.049, 0.035, 0.015, -0.011, -0.044, -0.088, -0.15, -0.239], [0.014, 0.028, 0.038, 0.04, 0.038, 0.028, 0.015, -0.006, -0.034, -0.071, -0.118, -0.187, -0.25]],
  80: [[0.082, 0.096, 0.103, 0.105, 0.103, 0.096, 0.082, 0.065, 0.04, 0.008, -0.032, -0.087, -0.16], [0.072, 0.084, 0.091, 0.095, 0.091, 0.084, 0.072, 0.052, 0.028, -0.006, -0.048, -0.104, -0.185], [0.058, 0.07, 0.079, 0.08, 0.079, 0.072, 0.058, 0.038, 0.012, -0.021, -0.065, -0.127, -0.217], [0.042, 0.054, 0.063, 0.066, 0.063, 0.054, 0.042, 0.021, -0.006, -0.041, -0.088, -0.155, -0.25]],
  75: [[0.105, 0.117, 0.124, 0.128, 0.124, 0.117, 0.105, 0.088, 0.063, 0.031, -0.009, -0.064, -0.138], [0.095, 0.107, 0.114, 0.117, 0.114, 0.107, 0.095, 0.075, 0.051, 0.017, -0.025, -0.079, -0.16], [0.08, 0.095, 0.102, 0.103, 0.102, 0.095, 0.08, 0.061, 0.037, 0.001, -0.043, -0.102, -0.19], [0.065, 0.079, 0.086, 0.089, 0.086, 0.079, 0.065, 0.045, 0.017, -0.018, -0.064, -0.129, -0.232]],
  70: [[0.128, 0.14, 0.147, 0.149, 0.147, 0.14, 0.128, 0.109, 0.086, 0.054, 0.014, -0.039, -0.113], [0.117, 0.13, 0.137, 0.138, 0.137, 0.13, 0.117, 0.098, 0.073, 0.042, -0.0, -0.057, -0.134], [0.103, 0.117, 0.124, 0.126, 0.124, 0.117, 0.103, 0.086, 0.059, 0.026, -0.018, -0.076, -0.162], [0.089, 0.102, 0.11, 0.112, 0.11, 0.102, 0.089, 0.068, 0.042, 0.007, -0.039, -0.102, -0.203]],
  65: [[0.149, 0.161, 0.168, 0.172, 0.168, 0.161, 0.149, 0.131, 0.107, 0.077, 0.037, -0.016, -0.087], [0.138, 0.153, 0.16, 0.161, 0.16, 0.153, 0.138, 0.121, 0.096, 0.065, 0.024, -0.03, -0.108], [0.126, 0.14, 0.147, 0.151, 0.147, 0.14, 0.126, 0.109, 0.082, 0.051, 0.007, -0.051, -0.134], [0.112, 0.126, 0.133, 0.137, 0.133, 0.126, 0.112, 0.093, 0.066, 0.033, -0.013, -0.076, -0.171]],
  60: [[0.17, 0.182, 0.189, 0.193, 0.189, 0.182, 0.17, 0.153, 0.13, 0.1, 0.059, 0.008, -0.062], [0.161, 0.174, 0.181, 0.184, 0.181, 0.174, 0.161, 0.144, 0.119, 0.088, 0.047, -0.006, -0.081], [0.151, 0.163, 0.17, 0.172, 0.17, 0.163, 0.151, 0.131, 0.107, 0.073, 0.031, -0.025, -0.106], [0.137, 0.149, 0.158, 0.16, 0.158, 0.149, 0.137, 0.117, 0.091, 0.058, 0.014, -0.048, -0.138]],
}


def ymax(pitch, arm, x, z):
    if arm == 'right':
        x = -x
    x = min(max(x, RX[0]), RX[-1]); z = min(max(z, RZ[0]), RZ[-1])
    i = min(len(RX) - 2, int((x - RX[0]) / 0.05)); fx = (x - RX[i]) / 0.05
    j = 0
    while j < len(RZ) - 2 and z > RZ[j + 1]:
        j += 1
    fz = (z - RZ[j]) / (RZ[j + 1] - RZ[j])
    t = YMAX[pitch]
    a = t[j][i] * (1 - fx) + t[j][i + 1] * fx
    b = t[j + 1][i] * (1 - fx) + t[j + 1][i + 1] * fx
    return a * (1 - fz) + b * fz


def pick_pitch(name, arm, pts, margin=0.012):
    for p in PITCHES[name]:
        if all(y <= ymax(p, arm, x, z) - margin for x, y, z in pts):
            return p
    return PITCHES[name][-1]


def sight(name, camera='cam_head', near=None, avoid=(), xside=None, lmin=None, lmax=None, need2=False):
    best = None
    for p in PROMPTS[name]:
        try:
            s = robo.locate(p, camera=camera, min_score=0.15)
        except Exception as e:
            log_('locate error', p, e)
            continue
        if not s.found or s.center_xyz is None:
            continue
        c = s.center_xyz
        why = ''
        if xside == 'left' and c[0] > -0.12:
            why = 'side'
        if xside == 'right' and c[0] < 0.12:
            why = 'side'
        if any(np.hypot(c[0] - a[0], c[1] - a[1]) < 0.035 for a in avoid):
            why = 'other tool'
        if name == 'wrench' and any(abs(c[0] - a[0]) < 0.04 and abs(c[1] - a[1]) < 0.12 for a in avoid):
            why = 'inside the hammer footprint'
        if near is not None and np.hypot(c[0] - near[0], c[1] - near[1]) > 0.05:
            why = 'far from first sight'
        if lmin is not None and not (lmin <= (s.length_m or 0) <= lmax):
            why = 'size %.3f' % (s.length_m or 0)
        if need2 and s.views < 2:
            why = why or 'one view'
        log_('  %s %s %r: c=(%.4f, %.4f) L=%.3f W=%.3f s=%.2f v=%d %s' % (
            name, camera[4:8], p, c[0], c[1], s.length_m or 0, s.width_m or 0, s.score or 0, s.views,
            ('REJ ' + why) if why else 'ok'))
        if why:
            continue
        if best is None or (s.score or 0) > (best.score or 0):
            best = s
        if (s.score or 0) > 0.5:
            break
    return best


def centre(name, s, use_far_end=False):
    cx, cy = s.center_xyz[0], s.center_xyz[1]
    # round 8: the left gripper hides the hammer's near end only when the hammer lies far left; nearer the
    # toolbox the mask is whole and the far-end estimate was 4-9 mm short (grip off the centre of mass)
    if name == 'hammer' and cx > -0.255 and s.length_m and s.length_m > 0.20:
        use_far_end = False
    # a wrench seen only in part (the near end below the wrist image, or under a gripper): its far end is right
    if name == 'wrench' and s.length_m and s.length_m < 0.15:
        use_far_end = True
    if use_far_end and s.length_m and abs(abs(s.long_axis_deg or 90) - 90) < 15:
        far = cy + s.length_m / 2
        cy = far - LEN[name] / 2
    bx, by = BIAS[name]
    return cx - bx, cy - by


def mv(arm, xyz, pitch, grip=0, path='line', tag=''):
    m = MOVE([float(v) for v in xyz], arm=arm, gripper=grip, pitch=pitch, yaw=0.0, roll=0.0, path=path)
    if m.path is None or m.note or (m.blocked and not m.reached):
        log_('  mv %s %s -> %s r=%s d=%.4f path=%s blk=%s ik=%s' % (
            tag, arm, np.round(xyz, 3).tolist(), m.reached, m.dist_to_target_m, m.path, m.blocked,
            (m.ik_error or '')[:60]))
    return m


def opening(arm):
    return robo.state().arm(arm).gripper


def line(arm, end, pitch, grip, step=STEP, tag='', stop_on_block=False, lost_check=True):
    """Straight line to `end` in pieces of at most `step`; a piece the line cannot follow is tried
    with the auto path.  Returns (last Move, ok)."""
    start = np.array(robo.state().arm(arm).tcp_pos, float)
    end = np.array(end, float)
    n = max(1, int(np.ceil(np.linalg.norm(end - start) / step)))
    m = None
    for k in range(1, n + 1):
        p = start + (end - start) * k / n
        m = mv(arm, p, pitch, grip, tag=tag)
        if m.path is None:
            m = mv(arm, p, pitch, grip, path='auto', tag=tag + ' auto')
            if m.path is None:
                return m, False
        if m.blocked and stop_on_block:
            return m, True
        if lost_check and grip == robo.CLOSE and opening(arm) < 0.01:
            log_('  %s: LOST the tool after %d/%d steps at %s' % (tag, k, n, np.round(p, 3).tolist()))
            return m, False
    return m, True


def grasp(name, cx, cy, pitch):
    g = GRASP[name]
    arm = g['arm']
    GRIP(arm, robo.OPEN, opening=g['open'])
    px, py = cx + g['sx'], cy + g['gy']
    m = mv(arm, [px, py, g['gz'] + 0.06], pitch, robo.KEEP, path='auto', tag='above ' + name)
    if m.path is None:
        return None
    mv(arm, [px, py, g['gz']], pitch, robo.KEEP, tag='down ' + name)
    gr = GRIP(arm, robo.CLOSE)
    log_('  %s grip at (%.4f, %.4f) p%d holding=%s width=%s step=%s' % (name, px, py, pitch, gr.holding, gr.width_m, gr.step))
    if not gr.holding:
        GRIP(arm, robo.OPEN, opening=g['open'])
        mv(arm, [px, py, g['gz'] + 0.06], pitch, robo.KEEP, tag='retreat ' + name)
        return None
    return px, py


def release_up(arm, pitch):
    GRIP(arm, robo.OPEN, opening=0.6)
    GRIP(arm, robo.OPEN)
    cur = robo.state().arm(arm).tcp_pos
    mv(arm, [cur[0], cur[1], cur[2] + 0.06], pitch, robo.OPEN, tag='up')


def place_direct(name, cx, cy, tb_c):
    """v2's carry (used for the tape measure)."""
    g = GRASP[name]
    arm, pitch = g['arm'], g['pitch']
    if grasp(name, cx, cy, pitch) is None:
        return False
    ox, oy = SLOT_OFF[name]
    tx, ty = tb_c[0] + ox + g['sx'], tb_c[1] + oy + g['gy']
    rz = g['gz'] + (Z_SLOT[name] - Z_TABLE[name]) + 0.003
    hz = rz + 0.055
    cur = robo.state().arm(arm).tcp_pos
    m, ok = line(arm, [cur[0], cur[1], hz], pitch, robo.CLOSE, tag='lift ' + name)
    if ok:
        m, ok = line(arm, [tx, ty, hz], pitch, robo.CLOSE, tag='carry ' + name)
    if not ok:
        GRIP(arm, robo.OPEN)
        return False
    m, ok = line(arm, [tx, ty, rz], pitch, robo.CLOSE, tag='lower ' + name, stop_on_block=True)
    log_('  %s lowered to z=%.4f (asked %.4f) opening %.3f' % (name, robo.state().arm(arm).tcp_pos[2], rz, opening(arm)))
    # round 8: open, then back out along the finger direction before lifting; a straight lift (and the home
    # swing after it) carried the tape 5.5 cm back onto the pliers' jaws in 5 of 50 layouts
    GRIP(arm, robo.OPEN, opening=0.6)
    GRIP(arm, robo.OPEN)
    cur = np.array(robo.state().arm(arm).tcp_pos, float)
    back = np.array([0.0, -math.cos(math.radians(pitch)), math.sin(math.radians(pitch))])
    for d in (0.02, 0.04, 0.06):
        mv(arm, cur + back * d, pitch, robo.OPEN, tag='back out')
    cur = robo.state().arm(arm).tcp_pos
    mv(arm, [cur[0], cur[1], cur[2] + 0.04], pitch, robo.OPEN, tag='up')
    return True


def place_staged(name, cx, cy, tb_c):
    g = GRASP[name]
    arm = g['arm']
    side = -1 if arm == 'left' else 1
    ox, oy = SLOT_OFF[name]
    tx, ty = tb_c[0] + ox + g['sx'], tb_c[1] + oy + g['gy']           # grasp point over the slot
    px, py = cx + g['sx'], cy + g['gy']                                # grasp point now
    limit = tb_c[0] + side * (TB_HALF_X + HALF_W[name] + 0.020) + g['sx']
    sx_ = max(px, limit) if side < 0 else min(px, limit)               # staging x: beside the wall
    sy_ = ty
    zh = g['gz'] + WALL_CLEAR
    rz = g['gz'] + (Z_SLOT[name] - Z_TABLE[name]) + 0.002
    pts = [(px, py, g['gz'] + 0.06), (sx_, sy_, zh), (tx, ty, zh), (tx, ty, rz)]
    pitch = pick_pitch(name, arm, pts)
    log_('  %s: now (%.4f, %.4f) staging (%.4f, %.4f) slot (%.4f, %.4f) pitch %d' % (name, px, py, sx_, sy_, tx, ty, pitch))
    if grasp(name, cx, cy, pitch) is None:
        return False
    hz = g['gz'] + HOVER
    m, ok = line(arm, [px, py, hz], pitch, robo.CLOSE, tag='hover-up ' + name)
    if ok:
        m, ok = line(arm, [sx_, sy_, hz], pitch, robo.CLOSE, tag='hover ' + name)
    o1 = opening(arm)
    if not ok:
        log_('  %s: hover failed, opening %.3f' % (name, o1))
        GRIP(arm, robo.OPEN)
        return False
    # round 7: set it down at the staging point and grip it afresh (the hover lets it sag / turn in the pads)
    line(arm, [sx_, sy_, g['gz']], pitch, robo.CLOSE, tag='set ' + name, lost_check=False)
    GRIP(arm, robo.OPEN, opening=g['open'])
    gr = GRIP(arm, robo.CLOSE)
    log_('  %s regrip at staging: holding=%s width=%s' % (name, gr.holding, gr.width_m))
    if not gr.holding:
        GRIP(arm, robo.OPEN)
        return False
    m, ok = line(arm, [sx_, sy_, zh], pitch, robo.CLOSE, tag='lift ' + name)
    if ok:
        m, ok = line(arm, [tx, ty, zh], pitch, robo.CLOSE, tag='over ' + name)
    o2 = opening(arm)
    if not ok:
        log_('  %s: lift-over failed, opening %.3f' % (name, o2))
        GRIP(arm, robo.OPEN)
        return False
    m, ok = line(arm, [tx, ty, rz], pitch, robo.CLOSE, step=0.005, tag='lower ' + name, stop_on_block=True)
    fz = robo.state().arm(arm).tcp_pos[2]
    log_('  %s: hover opening %.3f, over slot %.3f, lowered to z=%.4f (asked %.4f) blocked=%s opening %.3f' % (
        name, o1, o2, fz, rz, m.blocked if m else None, opening(arm)))
    release_up(arm, pitch)
    return True


STAND = {
    'hammer': dict(arm='left', gy=0.080, sx=-0.001, by=-0.114, gz=0.781, open=0.45, low_hw=0.012, rigid=False, cp=40),
    'pliers': dict(arm='right', gy=0.045, sx=0.0, by=-0.079, gz=0.781, open=0.55, low_hw=0.031, rigid=True),
    'wrench': dict(arm='left', gy=0.050, sx=-0.0015, by=-0.0835, gz=0.780, open=0.55, low_hw=0.017, rigid=True),
}


Z_FLOOR = 0.770        # slot floor at the tools' ends (toolbox model)


Z_RIM = 0.815          # toolbox top


LAY_LIFT = 0.010      # lay-down pivot this far above the floor contact (no dragging)


BOT_Z = 0.766          # bottom-end pivot height on the table


def mvp(arm, xyz, pitch, grip, tag='', alts=True):
    """Line move; when the pose is refused, the nearest pitch that is in reach (10-30 deg off).
    Returns the Move; its .pitch is the pitch taken."""
    cands = [pitch]
    if alts:
        for d in (10, 20, 30, 45):
            cands += [pitch - d, pitch + d]
    m = None
    for p in cands:
        if p < -10 or p > 88:
            continue
        m = MOVE([float(v) for v in xyz], arm=arm, gripper=grip, pitch=float(p), yaw=0.0, roll=0.0, path='line')
        if m.path is not None:
            if p != pitch:
                log_('  mvp %s: pitch %.0f instead of %.0f' % (tag, p, pitch))
            return m
    log_('  mvp %s refused %s p%.0f: %s' % (tag, np.round(xyz, 3).tolist(), pitch, (m.ik_error or '')[:70] if m else ''))
    return m


def held(arm):
    return opening(arm) > 0.012


def seg_line(arm, end, pitch, step=0.01, tag='', stop_on_block=False, pitch_to=None):
    """Held straight line in pieces, the pitch going linearly to pitch_to.  (ok, last move)"""
    st = robo.state().arm(arm)
    start = np.array(st.tcp_pos, float); end = np.array(end, float)
    p0 = pitch; p1 = pitch if pitch_to is None else pitch_to
    n = max(1, int(np.ceil(np.linalg.norm(end - start) / step)), int(np.ceil(abs(p1 - p0) / 6.0)))
    m = None
    for k in range(1, n + 1):
        p = start + (end - start) * k / n
        m = mvp(arm, p, p0 + (p1 - p0) * k / n, robo.CLOSE, tag=tag)
        if m.path is None:
            return False, m
        if not held(arm):
            log_('  %s: LOST at %d/%d %s' % (tag, k, n, np.round(p, 3).tolist()))
            return False, m
        if stop_on_block and m.blocked:
            return True, m
    return True, m


def arc(arm, piv, R, sgn, th0, th1, p0, p1, tag='', dth=5.0):
    """Grip point on a circle about the pivot in the y-z plane: G = piv + R (0, sgn cos th, sin th)."""
    n = max(1, int(np.ceil(abs(th1 - th0) / dth)))
    for k in range(1, n + 1):
        th = th0 + (th1 - th0) * k / n
        t = math.radians(th)
        g = [piv[0], piv[1] + sgn * R * math.cos(t), piv[2] + R * math.sin(t)]
        m = mvp(arm, g, p0 + (p1 - p0) * k / n, robo.CLOSE, tag=tag)
        if m.path is None:
            return False
        if not held(arm):
            log_('  %s: LOST at th %.0f' % (tag, th))
            return False
    return True


def place_stand(name, cx, cy, tb_c, grip_pitch=85, carry_pitch=None, lay_pitch=None, obstacle=None, open_=None):
    g = dict(STAND[name])
    if open_ is not None:
        g['open'] = open_
    arm = g['arm']
    side = -1 if arm == 'left' else 1
    ox, oy = SLOT_OFF[name]
    sx_, sy_ = tb_c[0] + ox, tb_c[1] + oy                     # slot centre
    gx, gy = cx + g['sx'], cy + g['gy']                        # grip point now
    bx, by = gx, cy + g['by']                                  # bottom end now
    R = math.hypot(g['gy'] - g['by'], g['gz'] - BOT_Z)
    sgn = 1.0 if g['gy'] > g['by'] else -1.0                   # grip on the +y side of the bottom?
    th0 = math.degrees(math.atan2(g['gz'] - BOT_Z, abs(g['gy'] - g['by'])))
    tbx = sx_ + g['sx']                                        # bottom end x over the slot
    tby = sy_ + g['by']
    if carry_pitch is None:
        carry_pitch = 0 if g['rigid'] else g.get('cp', grip_pitch)
    if lay_pitch is None:
        lay_pitch = grip_pitch
    log_('  %s stand: grip (%.4f, %.4f) bottom (%.4f, %.4f) -> slot bottom (%.4f, %.4f) R %.3f' % (
        name, gx, gy, bx, by, tbx, tby, R))
    # grasp
    GRIP(arm, robo.OPEN, opening=g['open'])
    m = mvp(arm, [gx, gy, g['gz'] + 0.06], grip_pitch, robo.KEEP, tag='above')
    if m.path is None:
        return 'unreachable'
    mvp(arm, [gx, gy, g['gz']], grip_pitch, robo.KEEP, tag='down')
    gr = GRIP(arm, robo.CLOSE)
    log_('  %s grip p%d holding=%s width=%s step=%s/%s' % (name, grip_pitch, gr.holding, gr.width_m, gr.step, gr.step_limit))
    if not gr.holding:
        GRIP(arm, robo.OPEN, opening=g['open'])
        mvp(arm, [gx, gy, g['gz'] + 0.06], grip_pitch, robo.KEEP, tag='retreat')
        return 'missed'
    if name == 'pliers' and not (0.021 <= (gr.width_m or 0) <= 0.032):
        # round 13: every jaw grip of four runs read 0.026; 0.008-0.010 is the jaw tip (the pliers hang from it and fall)
        log_('  pliers jaw grip width %.4f: not across the jaws, let go' % (gr.width_m or 0))
        GRIP(arm, robo.OPEN, opening=g['open'])
        mvp(arm, [gx, gy, g['gz'] + 0.06], grip_pitch, robo.KEEP, tag='retreat')
        return 'bad grip'
    # stand up about the bottom end
    ok = arc(arm, [bx, by, BOT_Z], R, sgn, th0, 90.0, grip_pitch, carry_pitch, tag='stand ' + name)
    log_('  %s stood up: %s opening %.3f tcp %s' % (name, ok, opening(arm), np.round(robo.state().arm(arm).tcp_pos, 3).tolist()))
    if not ok:
        GRIP(arm, robo.OPEN)
        return 'lost standing'
    zs = BOT_Z + R                                             # grip height, standing on the table
    hov = zs - 0.001                                           # bottom resting on the table: it carries the weight
    ok, m = seg_line(arm, [bx, by, hov], carry_pitch, tag='raise ' + name)
    # hanging just above the table: along y to the slot's y, then along x to beside the wall
    wall = tb_c[0] + side * TB_HALF_X
    stx = wall + side * (g['low_hw'] + 0.015)
    if ok:
        lane = tby
        if obstacle is not None:                               # a tool still on the table in the way
            ox_, oy_ = obstacle
            def hits(lane_):
                # the three legs: x = bx (by -> lane), y = lane (bx -> stx), x = stx (lane -> tby)
                legs = [((bx, by), (bx, lane_)), ((bx, lane_), (stx, lane_)), ((stx, lane_), (stx, tby))]
                bad = 0
                for (ax, ay), (cx_, cy_) in legs:
                    for t in np.linspace(0, 1, 41):
                        qx, qy = ax + (cx_ - ax) * t, ay + (cy_ - ay) * t
                        if abs(qx - ox_) < 0.066 and abs(qy - oy_) < 0.058:
                            bad += 1
                            break
                return bad
            if hits(tby):
                cands = [oy_ + d for d in (-0.08, 0.08, -0.10, 0.10, -0.12, 0.12)]
                cands = [c for c in cands if -0.30 < c < 0.06]
                free = [c for c in cands if not hits(c)]
                lane = free[0] if free else (oy_ - 0.08 if oy_ - 0.08 > -0.30 else oy_ + 0.08)
                log_('  %s: lane y %.3f around (%.3f, %.3f) free=%s' % (name, lane, ox_, oy_, bool(free)))
        ok, m = seg_line(arm, [bx, lane, hov], carry_pitch, tag='hang-y ' + name)
    if ok:
        ok, m = seg_line(arm, [stx, lane, hov], carry_pitch, tag='hang-x ' + name)
    if ok and lane != tby:
        ok, m = seg_line(arm, [stx, tby, hov], carry_pitch, tag='hang-y2 ' + name)
    log_('  %s at staging: %s opening %.3f' % (name, ok, opening(arm)))
    if not ok:
        GRIP(arm, robo.OPEN)
        return 'lost hanging'
    # re-grip while it stands on the table: the jaws slide down through the pads during the carry
    GRIP(arm, robo.OPEN, opening=0.30)
    mvp(arm, [stx, tby, hov - 0.004], carry_pitch, robo.KEEP, tag='regrip', alts=False)
    gr = GRIP(arm, robo.CLOSE)
    log_('  %s regrip: holding=%s width=%s' % (name, gr.holding, gr.width_m))
    if not gr.holding:
        GRIP(arm, robo.OPEN)
        return 'lost regrip'
    zhi = Z_RIM + R + 0.013
    ok, m = seg_line(arm, [stx, tby, zhi], carry_pitch, step=0.005, tag='lift ' + name)
    if ok:
        ok, m = seg_line(arm, [tbx, tby, zhi], carry_pitch, step=0.005, tag='over ' + name)
    log_('  %s over the slot end: %s opening %.3f' % (name, ok, opening(arm)))
    if not ok:
        GRIP(arm, robo.OPEN)
        return 'lost over wall'
    zd = Z_FLOOR + R - 0.004
    ok, m = seg_line(arm, [tbx, tby, zd], carry_pitch, step=0.005, tag='lower ' + name, stop_on_block=True)
    fz = robo.state().arm(arm).tcp_pos[2]
    log_('  %s lowered to %.4f (floor contact expected %.4f) blocked=%s opening %.3f' % (
        name, fz, Z_FLOOR + R, m.blocked if m else None, opening(arm)))
    if not ok:
        GRIP(arm, robo.OPEN)
        return 'lost lowering'
    # lay down about the bottom end, now in the slot's end recess
    zp = min(fz, Z_FLOOR + R) - R + LAY_LIFT
    th_end = math.degrees(math.asin(max(0.0, min(0.9, (g['gz'] + 0.006 - zp) / R))))
    lay_pitch = carry_pitch + (90.0 - th_end) if g['rigid'] else lay_pitch
    if g.get('drop_th') is not None:
        th_end = g['drop_th']                                  # tip it toward the slot and let go
        lay_pitch = carry_pitch + (90.0 - th_end) if g['rigid'] else lay_pitch
    ok = arc(arm, [tbx, tby, zp], R, sgn, 90.0, th_end, carry_pitch, lay_pitch, tag='lay ' + name)
    st = robo.state().arm(arm)
    log_('  %s laid: %s tcp %s opening %.3f' % (name, ok, np.round(st.tcp_pos, 4).tolist(), opening(arm)))
    GRIP(arm, robo.OPEN, opening=min(1.0, g['open'] + 0.1))
    GRIP(arm, robo.OPEN)
    cur = robo.state().arm(arm).tcp_pos
    mvp(arm, [cur[0], cur[1], cur[2] + 0.06], lay_pitch, robo.OPEN, tag='up')
    return 'placed' if ok else 'lost laying'


P_HALF = (0.031, 0.0775)     # pliers footprint half extents (x, y), lying (mesh)


HOVER_OUT = 0.010            # set the pliers down 1 cm further from the wall than the staging x (finger clearance)


T_HALF = (0.031, 0.031)      # tape measure footprint half extents (mesh, either way round)


def pliers_staging(tb_c):
    st = STAND['pliers']
    stx = tb_c[0] + TB_HALF_X + st['low_hw'] + 0.015
    tby = tb_c[1] + SLOT_OFF['pliers'][1] + st['by']
    return stx, tby, tby - st['by']          # staging x, bottom-end y, centre y of the pliers lying there


def sweep_hits(path, obj, half=P_HALF, ohalf=T_HALF, margin=0.015):
    """Whether the pliers' footprint moved along the polyline `path` (centres) meets an object at obj."""
    if obj is None:
        return False
    for (ax, ay), (bx_, by_) in zip(path[:-1], path[1:]):
        for t in np.linspace(0, 1, 41):
            qx, qy = ax + (bx_ - ax) * t, ay + (by_ - ay) * t
            if abs(qx - obj[0]) < half[0] + ohalf[0] + margin and abs(qy - obj[1]) < half[1] + ohalf[1] + margin:
                return True
    return False


def hover_route(c, tgt, obj):
    """A route for the lying pliers from centre c to centre tgt that keeps clear of obj: straight, x first or y first."""
    for path in ([c, tgt], [c, (tgt[0], c[1]), tgt], [c, (c[0], tgt[1]), tgt]):
        if not sweep_hits(path, obj):
            return path
    return None


def place_pliers_hover(cx, cy, tb_c, tape_c):
    """Grip the pliers across the handles, hover them 6 mm over the table to the staging spot, set them down,
    grip the jaws and stand them up there (place_stand then has no slide left to do)."""
    g = GRASP['pliers']
    arm = g['arm']
    stx, tby, tcy = pliers_staging(tb_c)
    stx += HOVER_OUT
    route = hover_route((cx, cy), (stx, tcy), tape_c)
    if route is None:
        log_('  pliers hover: no route clear of the tape')
        return None
    px, py = cx + g['sx'], cy + g['gy']
    qx, qy = stx + g['sx'], tcy + g['gy']
    pitch = pick_pitch('pliers', arm, [(px, py, g['gz'] + 0.06), (qx, qy, g['gz'] + HOVER)] +
                       [(r[0] + g['sx'], r[1] + g['gy'], g['gz'] + HOVER) for r in route])
    log_('  pliers hover: from (%.4f, %.4f) to (%.4f, %.4f) via %d legs, pitch %d' % (cx, cy, stx, tcy, len(route) - 1, pitch))
    if grasp('pliers', cx, cy, pitch) is None:
        return 'missed'
    hz = g['gz'] + HOVER
    m, ok = line(arm, [px, py, hz], pitch, robo.CLOSE, tag='p-hover-up')
    for (rx, ry) in route[1:]:
        if not ok:
            break
        m, ok = line(arm, [rx + g['sx'], ry + g['gy'], hz], pitch, robo.CLOSE, tag='p-hover')
    o1 = opening(arm)
    if not ok:
        log_('  pliers hover failed, opening %.3f' % o1)
        GRIP(arm, robo.OPEN)
        return 'lost hover'
    line(arm, [qx, qy, g['gz']], pitch, robo.CLOSE, tag='p-set', lost_check=False)
    GRIP(arm, robo.OPEN)
    cur = np.array(robo.state().arm(arm).tcp_pos, float)
    mv(arm, [cur[0], cur[1], cur[2] + 0.04], pitch, robo.OPEN, tag='p-up')
    ncx, ncy = cur[0] - g['sx'], cur[1] - g['gy']
    log_('  pliers set down at staging: centre (%.4f, %.4f) by reckoning, hover opening %.3f' % (ncx, ncy, o1))
    r = place_stand('pliers', ncx, ncy, tb_c, obstacle=None)
    if r in ('bad grip', 'missed'):
        HOME(arm)
        s5 = sight('pliers', xside='right', lmin=0.12, lmax=0.19, avoid=[tape_c] if tape_c else [])
        if s5 is not None:
            c5 = centre('pliers', s5)
            ax5 = s5.long_axis_deg if s5.long_axis_deg is not None else 0.0
            log_('  pliers re-sighted at (%.4f, %.4f) axis %.0f after a %s jaw grip' % (c5[0], c5[1], ax5, r))
            if abs(abs(ax5) - 90) <= 12:
                r = place_stand('pliers', c5[0], c5[1], tb_c, obstacle=tape_c)
    return r


def park_tape(c, dest):
    """Move the tape measure on the table out of the pliers' staging spot (it is held reliably)."""
    g = GRASP['tape']
    arm, pitch = g['arm'], g['pitch']
    if grasp('tape', c[0], c[1], pitch) is None:
        return None
    cur = robo.state().arm(arm).tcp_pos
    m, ok = line(arm, [cur[0], cur[1], g['gz'] + 0.035], pitch, robo.CLOSE, tag='park-lift')
    dx, dy = dest[0] + g['sx'], dest[1] + g['gy']
    if ok:
        m, ok = line(arm, [dx, dy, g['gz'] + 0.035], pitch, robo.CLOSE, tag='park-carry')
    if ok:
        line(arm, [dx, dy, g['gz'] + 0.001], pitch, robo.CLOSE, tag='park-lower', stop_on_block=True, lost_check=False)
    release_up(arm, pitch)
    HOME('right')
    s2 = sight('tape', xside='right', near=dest, lmin=0.04, lmax=0.08)
    nc = centre('tape', s2) if s2 is not None else None
    log_('  tape parked: ok %s, seen at %s (dest %s)' % (ok, nc, np.round(dest, 3).tolist()))
    return nc


def park_tape_cheap(c, dest):
    """Move the tape measure out of the pliers' hover route: grip, lift 3.5 cm, one line carry, set down, back out."""
    g = GRASP['tape']
    arm, pitch = g['arm'], g['pitch']
    if grasp('tape', c[0], c[1], pitch) is None:
        return None
    cur = robo.state().arm(arm).tcp_pos
    m, ok = line(arm, [cur[0], cur[1], g['gz'] + 0.035], pitch, robo.CLOSE, step=0.02, tag='park-lift')
    dx, dy = dest[0] + g['sx'], dest[1] + g['gy']
    if ok:
        m, ok = line(arm, [dx, dy, g['gz'] + 0.035], pitch, robo.CLOSE, step=0.05, tag='park-carry')
    if ok:
        line(arm, [dx, dy, g['gz'] + 0.001], pitch, robo.CLOSE, tag='park-lower', stop_on_block=True, lost_check=False)
    GRIP(arm, robo.OPEN, opening=0.6)
    GRIP(arm, robo.OPEN)
    cur = np.array(robo.state().arm(arm).tcp_pos, float)
    back = np.array([0.0, -math.cos(math.radians(pitch)), math.sin(math.radians(pitch))])
    mv(arm, cur + back * 0.04, pitch, robo.OPEN, tag='park back out')
    log_('  tape moved aside: ok %s, set down at (%.4f, %.4f)' % (ok, cur[0] - g['sx'], cur[1] - g['gy']))
    return (cur[0] - g['sx'], cur[1] - g['gy']) if ok else None


