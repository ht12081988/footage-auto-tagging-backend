"""
Geometric rule-based action classifier using RTMPose wholebody 133 keypoints.

RTMPose Wholebody 133 keypoint layout:
  0-16  : 17 body keypoints (COCO style)
  17-22 : 6 foot keypoints
  23-90 : 68 face keypoints  (mouth center ≈ index 85)
  91-111: 21 left hand keypoints
  112-132: 21 right hand keypoints

FIX v2:
  - Aggressive stance now suppressed when person is sitting
  - Eating detection improved: oscillating wrist + chin-level proximity
  - is_sitting() helper used to gate stance / kicking / running detectors
  - Deduplication: classify() accepts last_fired dict and enforces cooldown
"""

import math

# ── Keypoint indices ──────────────────────────────────────────────────────────
NOSE           = 0
LEFT_EYE       = 1;  RIGHT_EYE      = 2
LEFT_EAR       = 3;  RIGHT_EAR      = 4
LEFT_SHOULDER  = 5;  RIGHT_SHOULDER = 6
LEFT_ELBOW     = 7;  RIGHT_ELBOW    = 8
LEFT_WRIST     = 9;  RIGHT_WRIST    = 10
LEFT_HIP       = 11; RIGHT_HIP      = 12
LEFT_KNEE      = 13; RIGHT_KNEE     = 14
LEFT_ANKLE     = 15; RIGHT_ANKLE    = 16

FACE_MOUTH_CENTER = 23 + 62   # = 85  (RTMPose wholebody face landmark 62)
FACE_CHIN         = 23 + 8    # = 31  (chin tip)

CONF_THRESHOLD = 0.25

# Cooldown in seconds — same action for same track won't be re-saved sooner
ACTION_COOLDOWN_SEC = 8.0


# ── Geometry helpers ──────────────────────────────────────────────────────────

def get_kp(keypoints, idx):
    if keypoints is None or idx >= len(keypoints):
        return None
    kp = keypoints[idx]
    if kp[2] < CONF_THRESHOLD:
        return None
    return kp


def dist(a, b):
    if a is None or b is None:
        return float('inf')
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def velocity(kp_prev, kp_curr):
    return dist(kp_prev, kp_curr)


def joint_angle(a, b, c):
    if a is None or b is None or c is None:
        return None
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    dot  = v1[0]*v2[0] + v1[1]*v2[1]
    mag1 = math.sqrt(v1[0]**2 + v1[1]**2)
    mag2 = math.sqrt(v2[0]**2 + v2[1]**2)
    if mag1 < 1e-6 or mag2 < 1e-6:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / (mag1 * mag2)))))


def body_height(kps):
    """Approximate person height in normalised coords."""
    nose  = get_kp(kps, NOSE)
    l_an  = get_kp(kps, LEFT_ANKLE)
    r_an  = get_kp(kps, RIGHT_ANKLE)
    if nose is None:
        return None
    ankle = l_an or r_an
    if ankle is None:
        lh = get_kp(kps, LEFT_HIP)
        rh = get_kp(kps, RIGHT_HIP)
        hip = lh or rh
        return abs(hip[1] - nose[1]) * 2 if hip else None
    return max(abs(ankle[1] - nose[1]), 0.01)


def shoulder_width(kps):
    ls = get_kp(kps, LEFT_SHOULDER)
    rs = get_kp(kps, RIGHT_SHOULDER)
    return dist(ls, rs) if ls and rs else None


def hip_center(kps):
    lh = get_kp(kps, LEFT_HIP)
    rh = get_kp(kps, RIGHT_HIP)
    if lh and rh:
        return [(lh[0]+rh[0])/2, (lh[1]+rh[1])/2, min(lh[2], rh[2])]
    return lh or rh


def is_sitting(kps):
    """
    Returns True if the person appears to be seated.
    Signal: knee angle < 120° OR hip is roughly at same y-level as knee.
    Used to suppress false positives (aggressive stance, kicking, running).
    """
    for hip_i, knee_i, ankle_i in [
        (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
        (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
    ]:
        h = get_kp(kps, hip_i)
        k = get_kp(kps, knee_i)
        a = get_kp(kps, ankle_i)
        if h and k and a:
            angle = joint_angle(h, k, a)
            if angle is not None and angle < 120:
                return True
        # Fallback: if hip and knee are at similar y, person is seated
        if h and k and abs(h[1] - k[1]) < 0.06:
            return True
    return False


def is_moving_fast(frames):
    """
    Returns True if the person is moving fast horizontally or running (high ankle velocity).
    Used to suppress false positives for stationary actions (eating, clapping, falling).
    """
    if len(frames) < 2:
        return False
    
    ankle_vels = []
    hip_dx = []
    for i in range(1, len(frames)):
        for idx in (LEFT_ANKLE, RIGHT_ANKLE):
            a = get_kp(frames[i-1], idx)
            b = get_kp(frames[i],   idx)
            if a and b:
                ankle_vels.append(velocity(a, b))
        
        h1 = hip_center(frames[i-1])
        h2 = hip_center(frames[i])
        if h1 and h2:
            hip_dx.append(abs(h1[0] - h2[0]))
            
    bh = body_height(frames[-1])
    
    if ankle_vels:
        avg_ankle = sum(ankle_vels) / len(ankle_vels)
        run_t = (bh * 0.16) if bh else 0.05
        if avg_ankle > run_t:
            return True
            
    if hip_dx:
        avg_hip = sum(hip_dx) / len(hip_dx)
        fast_t = (bh * 0.10) if bh else 0.03
        if avg_hip > fast_t:
            return True
            
    return False


def face_reference(kps):
    """
    Best available face anchor for eating detection:
    mouth center → chin → nose (in order of preference).
    """
    if len(kps) > FACE_MOUTH_CENTER:
        m = get_kp(kps, FACE_MOUTH_CENTER)
        if m:
            return m
    if len(kps) > FACE_CHIN:
        c = get_kp(kps, FACE_CHIN)
        if c:
            return c
    return get_kp(kps, NOSE)


# ── Action detectors ──────────────────────────────────────────────────────────

def detect_punching(frames):
    """
    Punching / Boxing:
    - Wrist velocity > 20% body height per frame
    - Wrist at or above shoulder
    - Elbow extending (angle > 120°)
    - Person must NOT be sitting
    """
    if len(frames) < 2:
        return None
    # Suppress if person is sitting in majority of frames
    sitting_count = sum(1 for f in frames if is_sitting(f))
    if sitting_count > len(frames) * 0.4:
        return None

    scores = []
    for i in range(1, len(frames)):
        prev_kps = frames[i - 1]
        curr_kps = frames[i]
        bh = body_height(curr_kps)
        vel_thresh = (bh * 0.20) if bh else 0.06

        for wrist_i, elbow_i, shoulder_i in [
            (LEFT_WRIST,  LEFT_ELBOW,  LEFT_SHOULDER),
            (RIGHT_WRIST, RIGHT_ELBOW, RIGHT_SHOULDER),
        ]:
            pw = get_kp(prev_kps, wrist_i)
            cw = get_kp(curr_kps, wrist_i)
            ce = get_kp(curr_kps, elbow_i)
            cs = get_kp(curr_kps, shoulder_i)
            if None in (pw, cw, ce, cs):
                continue
            vel   = velocity(pw, cw)
            above = cw[1] <= cs[1] + (bh * 0.08 if bh else 0.04)
            angle = joint_angle(cs, ce, cw)
            if vel > vel_thresh and above and angle is not None and angle > 120:
                scores.append(min(1.0, vel / (vel_thresh * 1.8)))
    return max(scores) if scores else None


def detect_eating(frames):
    """
    Eating / Drinking — improved v2:
    Signal A: Wrist close to face reference (mouth/chin/nose), sustained ≥ 2 frames.
    Signal B: Wrist oscillates vertically toward face (hand-to-mouth lifting motion).
    Useful even when the person's face keypoints are partially hidden.
    """
    if len(frames) < 2:
        return None
    if is_moving_fast(frames):
        return None

    proximity_hits = []
    wrist_y_toward_face = []   # positive = wrist moving toward face

    for i, kps in enumerate(frames):
        ref = face_reference(kps)
        bh  = body_height(kps)

        # Use a generous 28% body-height proximity (covers chin-to-hand distance while seated)
        prox = (bh * 0.28) if bh else 0.14

        for wrist_i in (LEFT_WRIST, RIGHT_WRIST):
            wrist = get_kp(kps, wrist_i)
            if wrist is None:
                continue

            # Signal A: proximity
            if ref is not None:
                d = dist(wrist, ref)
                if d < prox:
                    proximity_hits.append(1.0 - d / prox)

            # Signal B: wrist oscillation (hand lifts toward face and comes back)
            if i > 0 and ref is not None:
                prev_wrist = get_kp(frames[i-1], wrist_i)
                if prev_wrist:
                    # y decreasing in image coords = moving upward = toward face if face is above
                    moving_toward_face = (prev_wrist[1] - wrist[1]) * (1 if ref[1] < wrist[1] else -1)
                    if moving_toward_face > 0:
                        wrist_y_toward_face.append(moving_toward_face)

    # Require at least 2 proximity hits OR 2 oscillation events
    if len(proximity_hits) >= 2:
        return min(1.0, sum(proximity_hits) / len(proximity_hits) * 1.1)
    if len(wrist_y_toward_face) >= 2 and len(frames) >= 3:
        # Weaker signal — lower score
        return 0.55
    return None


def detect_kicking(frames):
    """
    Kicking: ankle rises fast + knee extends > 140°.
    Suppressed when sitting.
    """
    if len(frames) < 2:
        return None
    sitting_count = sum(1 for f in frames if is_sitting(f))
    if sitting_count > len(frames) * 0.4:
        return None

    scores = []
    for i in range(1, len(frames)):
        prev_kps = frames[i - 1]
        curr_kps = frames[i]
        bh = body_height(curr_kps)
        vel_thresh = (bh * 0.18) if bh else 0.05

        for ankle_i, knee_i, hip_i in [
            (LEFT_ANKLE,  LEFT_KNEE,  LEFT_HIP),
            (RIGHT_ANKLE, RIGHT_KNEE, RIGHT_HIP),
        ]:
            pa = get_kp(prev_kps, ankle_i)
            ca = get_kp(curr_kps, ankle_i)
            ck = get_kp(curr_kps, knee_i)
            ch = get_kp(curr_kps, hip_i)
            if None in (pa, ca, ck, ch):
                continue
            vel      = velocity(pa, ca)
            rising   = ca[1] < pa[1] - (bh * 0.02 if bh else 0.01)
            angle    = joint_angle(ch, ck, ca)
            extended = angle is not None and angle > 140
            if vel > vel_thresh and rising and extended:
                scores.append(min(1.0, vel / (vel_thresh * 2)))
    return max(scores) if scores else None


def detect_falling(frames):
    """
    Falling: hip drops rapidly + body tilts horizontal.
    Uses max body height to prevent collapsing thresholds.
    Requires upper body to tilt toward the hip to filter out camera shake and crouching.
    """
    if len(frames) < 2:
        return None
        
    bhs = [body_height(f) for f in frames if body_height(f) is not None]
    max_bh = max(bhs) if bhs else 0.0
    if max_bh < 0.05:
        return None
        
    scores = []
    for i in range(1, len(frames)):
        ph = hip_center(frames[i-1])
        ch = hip_center(frames[i])
        if ph is None or ch is None:
            continue
            
        drop = ch[1] - ph[1]
        drop_thresh = max_bh * 0.12
        
        if drop > drop_thresh:
            upper = get_kp(frames[i], NOSE) or get_kp(frames[i], LEFT_SHOULDER) or get_kp(frames[i], RIGHT_SHOULDER)
            if not upper:
                continue
                
            ndiff = abs(upper[1] - ch[1])
            if ndiff < max_bh * 0.45:
                tilt = 1.0 - (ndiff / (max_bh * 0.45))
                # Must have BOTH a rapid drop and a horizontal tilt
                scores.append(min(1.0, (drop / (drop_thresh * 2)) * 0.6 + tilt * 0.4))
            
    return max(scores) if scores else None


def detect_walking(frames):
    """
    Walking: alternating ankle movement at moderate speed.
    Suppressed when sitting.
    """
    if len(frames) < 3:
        return None
    sitting_count = sum(1 for f in frames if is_sitting(f))
    if sitting_count > len(frames) * 0.3:
        return None

    valid = [(kps, get_kp(kps, LEFT_ANKLE), get_kp(kps, RIGHT_ANKLE))
             for kps in frames]
    valid = [(k, l, r) for k, l, r in valid if l and r]
    if len(valid) < 3:
        return None

    stride, l_vels, r_vels = False, [], []
    for i in range(1, len(valid)):
        lv = velocity(valid[i-1][1], valid[i][1])
        rv = velocity(valid[i-1][2], valid[i][2])
        l_vels.append(lv)
        r_vels.append(rv)
        bh     = body_height(valid[i][0])
        step_t = (bh * 0.04) if bh else 0.012
        if lv > step_t and rv < lv * 0.75:
            stride = True
        if rv > step_t and lv < rv * 0.75:
            stride = True

    if not stride or not l_vels:
        return None
    avg_vel = (sum(l_vels) + sum(r_vels)) / (2 * len(l_vels))
    bh      = body_height(frames[-1])
    run_t   = (bh * 0.18) if bh else 0.055
    return 0.70 if avg_vel < run_t else None


def detect_running(frames):
    """
    Running: high ankle velocity (> 18% body height/frame).
    Suppressed when sitting.
    """
    if len(frames) < 2:
        return None
    sitting_count = sum(1 for f in frames if is_sitting(f))
    if sitting_count > len(frames) * 0.3:
        return None

    vels = []
    for i in range(1, len(frames)):
        for idx in (LEFT_ANKLE, RIGHT_ANKLE):
            a = get_kp(frames[i-1], idx)
            b = get_kp(frames[i],   idx)
            if a and b:
                vels.append(velocity(a, b))
    if not vels:
        return None
    avg   = sum(vels) / len(vels)
    bh    = body_height(frames[-1])
    run_t = (bh * 0.18) if bh else 0.055
    return min(1.0, avg / (run_t * 2)) if avg > run_t else None


def detect_clapping(frames):
    """
    Clapping: wrists rapidly converge near chest level.
    """
    if len(frames) < 2:
        return None
    if is_moving_fast(frames):
        return None
    scores = []
    for i in range(1, len(frames)):
        prev, curr = frames[i-1], frames[i]
        plw = get_kp(prev, LEFT_WRIST);  prw = get_kp(prev, RIGHT_WRIST)
        clw = get_kp(curr, LEFT_WRIST);  crw = get_kp(curr, RIGHT_WRIST)
        cls_ = get_kp(curr, LEFT_SHOULDER); crs = get_kp(curr, RIGHT_SHOULDER)
        if None in (plw, prw, clw, crw):
            continue
        prev_d = dist(plw, prw)
        curr_d = dist(clw, crw)
        if curr_d < prev_d * 0.65:
            bh = body_height(curr)
            chest_ok = True
            if cls_ and crs:
                chest_y = (cls_[1] + crs[1]) / 2
                tol     = (bh * 0.30) if bh else 0.09
                chest_ok = abs(clw[1] - chest_y) < tol or abs(crw[1] - chest_y) < tol
            if chest_ok or curr_d < 0.06:
                scores.append(min(1.0, 1.0 - curr_d / max(prev_d, 1e-4)))
    return max(scores) if scores else None


def detect_phone_call(frames):
    """
    Phone call: wrist near ear for ≥ 2 frames.
    """
    if len(frames) < 2:
        return None
    hits = 0
    for kps in frames:
        bh   = body_height(kps)
        prox = (bh * 0.14) if bh else 0.06
        for ear_i, wrist_i in [(LEFT_EAR, LEFT_WRIST), (RIGHT_EAR, RIGHT_WRIST)]:
            ear   = get_kp(kps, ear_i)
            wrist = get_kp(kps, wrist_i)
            if ear and wrist and dist(wrist, ear) < prox:
                hits += 1
    return min(1.0, hits / len(frames) + 0.3) if hits >= 2 else None


def detect_sitting(frames):
    """
    Sitting: utilizes the robust is_sitting helper (allowing hip/knee y-proximity fallback).
    """
    if len(frames) < 2:
        return None
    sitting_frames = 0
    for kps in frames:
        if is_sitting(kps):
            sitting_frames += 1
    
    ratio = sitting_frames / len(frames)
    if ratio >= 0.5:
        return min(1.0, ratio * 1.1)
    return None


def detect_jumping(frames):
    """
    Jumping: ankle(s) clearly above hip level.
    """
    if not frames:
        return None
    jump_frames = 0
    for kps in frames:
        hc = hip_center(kps)
        if hc is None:
            continue
        bh   = body_height(kps)
        up_t = (bh * 0.05) if bh else 0.03
        for ankle_i in (LEFT_ANKLE, RIGHT_ANKLE):
            a = get_kp(kps, ankle_i)
            if a and (hc[1] - a[1]) > up_t:
                jump_frames += 1
                break
    return min(1.0, jump_frames / len(frames) + 0.4) if jump_frames >= 1 else None


def detect_aggressive_stance(frames):
    """
    Aggressive stance: feet spread > 1.4× shoulder width AND fists raised.
    *** Suppressed when person is sitting. ***
    *** Requires BOTH wide feet AND raised fists (previously only needed wide feet). ***
    """
    if not frames:
        return None

    # Suppress if the majority of frames show a sitting person
    sitting_count = sum(1 for f in frames if is_sitting(f))
    if sitting_count > len(frames) * 0.3:
        return None

    scores = []
    for kps in frames:
        la = get_kp(kps, LEFT_ANKLE);   ra = get_kp(kps, RIGHT_ANKLE)
        lw = get_kp(kps, LEFT_WRIST);   rw = get_kp(kps, RIGHT_WRIST)
        ls = get_kp(kps, LEFT_SHOULDER); rs = get_kp(kps, RIGHT_SHOULDER)
        if la is None or ra is None:
            continue
        sw = shoulder_width(kps)
        if sw is None or sw < 1e-4:
            continue

        foot_spread = dist(la, ra)
        wide = foot_spread > sw * 1.40

        # REQUIRE fists raised — without this it fires on any wide-legged standing pose
        fists_up = False
        if lw and ls:
            fists_up = lw[1] < ls[1] + 0.02
        if rw and rs:
            fists_up = fists_up or rw[1] < rs[1] + 0.02

        if wide and fists_up:                         # ← both conditions required
            scores.append(min(1.0, foot_spread / (sw * 1.40)))

    return (sum(scores) / len(scores)) if scores else None


def detect_waving(frames):
    """
    Hand waving: wrist above shoulder + lateral direction reversals.
    """
    if len(frames) < 3:
        return None
    for wrist_i, shoulder_i in [(LEFT_WRIST, LEFT_SHOULDER), (RIGHT_WRIST, RIGHT_SHOULDER)]:
        positions = []
        for kps in frames:
            w = get_kp(kps, wrist_i)
            s = get_kp(kps, shoulder_i)
            if w and s and w[1] < s[1]:
                positions.append(w[0])
        if len(positions) >= 3:
            reversals = sum(
                1 for i in range(2, len(positions))
                if (positions[i]-positions[i-1]) * (positions[i-1]-positions[i-2]) < 0
            )
            if reversals >= 1:
                return 0.72
    return None


def detect_hugging(frames):
    """
    Hugging: both wrists cross past body midline toward opposite sides.
    Suppressed when sitting (table-leaning false positives).
    """
    if not frames:
        return None
    sitting_count = sum(1 for f in frames if is_sitting(f))
    if sitting_count > len(frames) * 0.4:
        return None

    scores = []
    for kps in frames:
        lw = get_kp(kps, LEFT_WRIST);  rw = get_kp(kps, RIGHT_WRIST)
        ls = get_kp(kps, LEFT_SHOULDER); rs = get_kp(kps, RIGHT_SHOULDER)
        if None in (lw, rw, ls, rs):
            continue
        mid_x = (ls[0] + rs[0]) / 2
        if lw[0] > mid_x and rw[0] < mid_x:
            scores.append(0.80)
    return (sum(scores) / len(scores)) if scores else None


# ── Registered detectors ──────────────────────────────────────────────────────
DETECTORS = [
    # (label,                    function,                  min_conf)
    ("punching / boxing",        detect_punching,           0.42),
    ("eating / drinking",        detect_eating,             0.42),
    ("kicking",                  detect_kicking,            0.45),
    ("falling",                  detect_falling,            0.48),
    ("running",                  detect_running,            0.50),
    ("walking",                  detect_walking,            0.60),
    ("clapping",                 detect_clapping,           0.45),
    ("phone call",               detect_phone_call,         0.50),
    ("sitting",                  detect_sitting,            0.50),
    ("jumping",                  detect_jumping,            0.55),
    ("aggressive stance",        detect_aggressive_stance,  0.52),
    ("hand waving",              detect_waving,             0.65),
    ("hugging other person",     detect_hugging,            0.68),
]


# ── Public API ────────────────────────────────────────────────────────────────

def calculate_metrics(frames):
    """
    Computes human angle metrics on the latest frames.
    Returns a dict of metric_name -> float value
    """
    if not frames:
        return {}
        
    latest_kps = frames[-1]
    
    # Body Orientation: 0 is upright, 90 is lying down
    # Connect nose to hip center
    nose = get_kp(latest_kps, NOSE)
    hc = hip_center(latest_kps)
    body_orient = 0.0
    if nose and hc:
        dx = abs(nose[0] - hc[0])
        dy = abs(nose[1] - hc[1])
        if dy > 1e-5:
            body_orient = math.degrees(math.atan(dx / dy))
            
    # Torso Vertical: angle of shoulder-to-hip line from vertical
    sc = get_kp(latest_kps, LEFT_SHOULDER) or get_kp(latest_kps, RIGHT_SHOULDER)
    torso_vert = 0.0
    if sc and hc:
        dx = abs(sc[0] - hc[0])
        dy = abs(sc[1] - hc[1])
        if dy > 1e-5:
            torso_vert = math.degrees(math.atan(dx / dy))
            
    # Knee Angle
    lk = get_kp(latest_kps, LEFT_KNEE); l_hip = get_kp(latest_kps, LEFT_HIP); la = get_kp(latest_kps, LEFT_ANKLE)
    rk = get_kp(latest_kps, RIGHT_KNEE); r_hip = get_kp(latest_kps, RIGHT_HIP); ra = get_kp(latest_kps, RIGHT_ANKLE)
    knee_angles = []
    if lk and l_hip and la:
        a = joint_angle(l_hip, lk, la)
        if a is not None: knee_angles.append(a)
    if rk and r_hip and ra:
        a = joint_angle(r_hip, rk, ra)
        if a is not None: knee_angles.append(a)
    avg_knee = sum(knee_angles) / len(knee_angles) if knee_angles else 180.0
    
    # Elbow Angle
    le = get_kp(latest_kps, LEFT_ELBOW); ls = get_kp(latest_kps, LEFT_SHOULDER); lw = get_kp(latest_kps, LEFT_WRIST)
    re = get_kp(latest_kps, RIGHT_ELBOW); rs = get_kp(latest_kps, RIGHT_SHOULDER); rw = get_kp(latest_kps, RIGHT_WRIST)
    elbow_angles = []
    if le and ls and lw:
        a = joint_angle(ls, le, lw)
        if a is not None: elbow_angles.append(a)
    if re and rs and rw:
        a = joint_angle(rs, re, rw)
        if a is not None: elbow_angles.append(a)
    avg_elbow = sum(elbow_angles) / len(elbow_angles) if elbow_angles else 180.0
    
    # Stance Width Ratio
    sw = shoulder_width(latest_kps)
    stance_ratio = 1.0
    if la and ra and sw and sw > 1e-4:
        stance_ratio = dist(la, ra) / sw
        
    # Head Forward Lean (horizontal distance nose to shoulder)
    bh = body_height(latest_kps) or 0.5
    head_lean = 0.0
    if nose and sc:
        head_lean = abs(nose[0] - sc[0]) / bh
        
    # Gaze Alignment: -90 to 90 degrees.
    # Approximate based on nose vertical level relative to eyes/ears.
    gaze = 0.0
    leear = get_kp(latest_kps, LEFT_EAR) or get_kp(latest_kps, RIGHT_EAR)
    if nose and leear:
        dy = (leear[1] - nose[1]) / bh
        gaze = dy * 60.0
        
    # Calculated dynamic equivalents of RTM hardcoded logic
    sitting_val = 1.0 if is_sitting(latest_kps) else 0.0
    moving_fast_val = 1.0 if is_moving_fast(frames) else 0.0
    
    # 1. Wrist Velocity
    wrist_vel = 0.0
    if len(frames) >= 2:
        for idx in (LEFT_WRIST, RIGHT_WRIST):
            p_w = get_kp(frames[-2], idx)
            c_w = get_kp(frames[-1], idx)
            if p_w and c_w:
                wrist_vel = max(wrist_vel, velocity(p_w, c_w))
                
    # 2. Ankle Velocity
    ankle_vel = 0.0
    if len(frames) >= 2:
        vels = []
        for idx in (LEFT_ANKLE, RIGHT_ANKLE):
            p_a = get_kp(frames[-2], idx)
            c_a = get_kp(frames[-1], idx)
            if p_a and c_a:
                vels.append(velocity(p_a, c_a))
        if vels:
            ankle_vel = sum(vels) / len(vels)

    # 3. Hip Drop Speed (positive for downward drop)
    hip_drop = 0.0
    if len(frames) >= 2:
        ph = hip_center(frames[-2])
        ch = hip_center(frames[-1])
        if ph and ch:
            hip_drop = max(0.0, ch[1] - ph[1])

    # 4. Wrist to Face Distance Ratio
    wrist_face_dist = 999.0
    ref_face = face_reference(latest_kps)
    if ref_face:
        for idx in (LEFT_WRIST, RIGHT_WRIST):
            w = get_kp(latest_kps, idx)
            if w:
                d_val = dist(w, ref_face)
                if bh:
                    d_val = d_val / bh
                wrist_face_dist = min(wrist_face_dist, d_val)

    # 5. Wrist to Ear Distance Ratio
    wrist_ear_dist = 999.0
    for ear_idx, wrist_idx in [(LEFT_EAR, LEFT_WRIST), (RIGHT_EAR, RIGHT_WRIST)]:
        ear = get_kp(latest_kps, ear_idx)
        w = get_kp(latest_kps, wrist_idx)
        if ear and w:
            d_val = dist(w, ear)
            if bh:
                d_val = d_val / bh
            wrist_ear_dist = min(wrist_ear_dist, d_val)

    # 6. Wrists Midline Cross
    midline_cross = 0.0
    lw = get_kp(latest_kps, LEFT_WRIST)
    rw = get_kp(latest_kps, RIGHT_WRIST)
    ls = get_kp(latest_kps, LEFT_SHOULDER)
    rs = get_kp(latest_kps, RIGHT_SHOULDER)
    if lw and rw and ls and rs:
        mid_x = (ls[0] + rs[0]) / 2.0
        if lw[0] > mid_x and rw[0] < mid_x:
            midline_cross = 1.0

    # 7. Wrists Convergence Rate (prev_dist / curr_dist)
    convergence_rate = 1.0
    if len(frames) >= 2:
        plw = get_kp(frames[-2], LEFT_WRIST); prw = get_kp(frames[-2], RIGHT_WRIST)
        clw = get_kp(frames[-1], LEFT_WRIST); crw = get_kp(frames[-1], RIGHT_WRIST)
        if plw and prw and clw and crw:
            prev_d = dist(plw, prw)
            curr_d = dist(clw, crw)
            if curr_d > 1e-4:
                convergence_rate = prev_d / curr_d

    # 8. Ankles Above Hip
    ankles_above_hip = 0.0
    hc = hip_center(latest_kps)
    if hc:
        for idx in (LEFT_ANKLE, RIGHT_ANKLE):
            a = get_kp(latest_kps, idx)
            if a and a[1] < hc[1]:
                ankles_above_hip = 1.0

    # 9. Fists Raised
    fists_raised = 0.0
    if lw and ls and lw[1] < ls[1] + 0.02:
        fists_raised = 1.0
    if rw and rs and rw[1] < rs[1] + 0.02:
        fists_raised = 1.0

    # 10. Hand Waving Reversals
    reversals_count = 0.0
    for wrist_idx, shoulder_idx in [(LEFT_WRIST, LEFT_SHOULDER), (RIGHT_WRIST, RIGHT_SHOULDER)]:
        positions = []
        for kps in frames:
            w = get_kp(kps, wrist_idx)
            s = get_kp(kps, shoulder_idx)
            if w and s and w[1] < s[1]:
                positions.append(w[0])
        if len(positions) >= 3:
            revs = sum(
                1 for i in range(2, len(positions))
                if (positions[i]-positions[i-1]) * (positions[i-1]-positions[i-2]) < 0
            )
            reversals_count = max(reversals_count, float(revs))
        
    return {
        "BODY_ORIENTATION_ANGLE": body_orient,
        "TORSO_ANGLE_VERT": torso_vert,
        "KNEE_ANGLE": avg_knee,
        "ELBOW_ANGLE": avg_elbow,
        "STANCE_WIDTH_RATIO": stance_ratio,
        "HEAD_FORWARD_LEAN": head_lean,
        "GAZE_ALIGNMENT": gaze,
        "IS_SITTING": sitting_val,
        "IS_MOVING_FAST": moving_fast_val,
        "WRIST_VELOCITY": wrist_vel,
        "ANKLE_VELOCITY": ankle_vel,
        "HIP_DROP_SPEED": hip_drop,
        "WRIST_TO_FACE_DIST_RATIO": wrist_face_dist,
        "WRIST_TO_EAR_DIST_RATIO": wrist_ear_dist,
        "WRISTS_MIDLINE_CROSS": midline_cross,
        "WRISTS_CONVERGENCE_RATE": convergence_rate,
        "ANKLES_ABOVE_HIP": ankles_above_hip,
        "FISTS_RAISED": fists_raised,
        "HAND_WAVE_REVERSALS": reversals_count
    }

def classify(frames_keypoints, last_fired=None, current_timestamp=0.0):
    """
    Classify actions from a sliding window of RTMPose keypoint frames.
    Note: Hardcoded rules have been fully disabled and migrated to the dynamic rules engine.
    """
    if not frames_keypoints:
        return []
    if last_fired is None:
        last_fired = {}

    results = []

    # 1. Evaluate database-backed custom rules
    custom_rules = []
    try:
        from database import SessionLocal
        import models
        db = SessionLocal()
        try:
            custom_rules = db.query(models.CustomRule).filter(models.CustomRule.is_enabled == True).all()
        finally:
            db.close()
    except Exception:
        pass

    if custom_rules:
        try:
            metrics_val = calculate_metrics(frames_keypoints)
            for rule in custom_rules:
                conds = rule.conditions_json
                if not conds:
                    continue
                
                matches = []
                for c in conds:
                    metric_name = c.get("metric")
                    op = c.get("operator")
                    val = float(c.get("value", 0.0))
                    
                    curr_val = metrics_val.get(metric_name)
                    if curr_val is None:
                        matches.append(False)
                        continue
                    
                    if op == ">":
                        matches.append(curr_val > val)
                    elif op == "<":
                        matches.append(curr_val < val)
                    elif op == ">=":
                        matches.append(curr_val >= val)
                    elif op == "<=":
                        matches.append(curr_val <= val)
                    elif op == "==":
                        matches.append(abs(curr_val - val) < 1e-4)
                    else:
                        matches.append(False)
                
                # Check logic condition
                is_triggered = False
                if rule.logical_operator == "OR":
                    is_triggered = any(matches)
                else:
                    is_triggered = all(matches) if matches else False
                
                if is_triggered:
                    last_t = last_fired.get(rule.name, -999.0)
                    if (current_timestamp - last_t) >= ACTION_COOLDOWN_SEC:
                        last_fired[rule.name] = current_timestamp
                        results.append({
                            "action":     rule.name,
                            "confidence": 0.85,
                            "source":     "custom_rule",
                        })
        except Exception:
            pass

    results.sort(key=lambda x: x["confidence"], reverse=True)
    return results

