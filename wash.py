"""
wash.py: how much thrust a rotor loses because another rotor blows on it (used by opt.py, version 3.7).

The model, step by step (nothing here needs symmetry: every ordered pair of rotors is looked at)
  1. Air speed at a rotor, momentum theory:  v = sqrt(T / (2 rho A)).
  2. The stream behind it is a round jet with a bell-shaped speed profile:
         U(s, d) = G * 2v * (R / b) * exp(-(d / b)^2),     b = R * (B0 + K * max(0, s / R - Z0))
     s = distance behind the propeller, d = distance from its axis.  Widening and slowing go together because a jet
     keeps its momentum.  Reversible rotors blow to the other side when they push the other way.
  3. That speed is averaged over the disc of the other rotor (part of it, all of it or none may be in the stream), and
     the part along the other rotor's axis is kept.  Streams of several rotors add up by momentum: sqrt(sum U^2).
  4. Thrust left at the same rpm:
       air going the same way as the rotor's own flow (rotor behind another one)
         loss = (J / J0)^n   with  J = U / (rev/s * D),  J0 = 0.2289 + 0.8465 p,  n = 0.4878 + 1.686 p,  p = pitch / diameter
         This is a fit to 1140 wind-tunnel runs of the UIUC propeller database, propellers of 4 to 11 inch.
       air blowing into the rotor's own stream (two rotors facing each other)
         loss rises from 0 at U = 0.75 v to 0.30 at 1.25 v and stays there.
  Every rotor gets the WORST loss it can see, with every other rotor at full thrust in its worst direction.  This is on
  the safe side and keeps the hover check exact and fast: only the thrust limits of the rotors change.

Where the numbers come from
  B0, K, Z0, G were tuned to hover tests of two 9.4 x 5 inch propellers, one behind the other (Aerospace 2024, 11, 865,
  doi 10.3390/aerospace11110865): see CALIBRATION, and tests/check_wash.py for how well they are met.
  G = 1.15 covers what a plain jet leaves out (both propellers turned the same way in those tests, so the lower one
  also met swirling air).  Rotors facing each other: 4 to 6 inch propellers descending into their own stream lost 24 to
  33 % (Flow 2023, 3, E7, doi 10.1017/flo.2022.31).
  A second test the model was NOT tuned to, one small quadrotor above another (arXiv 2507.09463), lost less than this
  model says: 30-35 % instead of 45 % at about 3 propeller diameters.  Strength "low" (0.7) matches that test.

What it does not know: tilted and crossing streams (only the along-axis part is used; no test found), ducted fans,
propellers closer than one diameter behind each other, fast flight, ground and walls, blocking by the frame, and the
extra power a rotor needs in moving air.  classify() says which group a rotor pair falls in.
"""
import numpy as np
from numba import njit

JET_B0, JET_K, JET_Z0, JET_G = 0.8825, 0.1454, 6.29, 1.149
FACING_LOSS, FACING_START, FACING_FULL = 0.30, 0.75, 1.25
MAX_LOSS = 0.95
STRENGTH = {"off": 0.0, "low": 0.7, "middle": 1.0, "high": 1.3}
TYPICAL_PITCH_RATIO = 0.70      # used when the propeller's pitch is not known
TYPICAL_CT = 0.15               # used when its thrust coefficient is not known (T = CT rho rev^2 D^4)

# Thrust of the rotor behind / its thrust alone, hover, same rpm: (sideways offset, distance behind) in diameters.
# The paper prints "nearly 45 %" loss for 1 to 3 D, the gain from 0 to 1 D sideways, and 0.85 at 11 D in its text.
CALIBRATION = dict(pitch_ratio=5.0 / 9.4, ct=0.103, thrust_left={(0.0, 1.0): 0.55, (0.0, 3.0): 0.55, (0.0, 11.0): 0.85},
                   sideways_gain={1.0: 1.84, 3.0: 1.77, 5.0: 1.51, 7.5: 1.26})


def _disc_points(n_r=3, n_t=8):
    """Points and weights (sum 1) that average over a unit disc; every second ring is turned by half a step."""
    x, w = np.polynomial.legendre.leggauss(n_r)
    rad, wr = np.sqrt((x + 1.0) / 2.0), w / 2.0           # equal steps in r^2 = equal steps in area
    pts = [(ri * np.cos(a), ri * np.sin(a), wi / n_t) for k, (ri, wi) in enumerate(zip(rad, wr))
           for a in 2.0 * np.pi * (np.arange(n_t) + 0.5 * (k % 2)) / n_t]
    return np.array(pts)


DISC = _disc_points()


@njit(cache=True)
def loss_same_way(w, pitch_ratio, ct):
    """Share of thrust lost at the same rpm with air speed w (in units of the rotor's own hover speed v) along its flow."""
    if w <= 0.0:
        return 0.0
    j = w * np.sqrt(2.0 * ct / np.pi)
    return min(1.0, j / (0.2289 + 0.8465 * pitch_ratio)) ** (0.4878 + 1.686 * pitch_ratio)


@njit(cache=True)
def loss_facing(w):
    """Share of thrust lost with air speed w (same units) blowing into the rotor's own stream."""
    t = min(1.0, max(0.0, (w - FACING_START) / (FACING_FULL - FACING_START)))
    return FACING_LOSS * t * t * (3.0 - 2.0 * t)


@njit(cache=True)
def disc_wash(p, u, R, v_fwd, v_rev, disc):
    """
    W[i, j]: average speed [m/s] of rotor i's stream over the disc of rotor j, along u_j (with sign).
    p, u: N x 3 propeller centres and thrust axes.  v_fwd, v_rev: momentum-theory speed at full forward / reverse
    thrust.  Forward thrust blows along -u, reverse thrust along +u, so each point sees at most one of the two.
    """
    n = p.shape[0]
    W = np.zeros((n, n))
    e1 = np.empty(3)
    e2 = np.empty(3)
    for j in range(n):
        ux, uy, uz = u[j, 0], u[j, 1], u[j, 2]
        if abs(uz) < 0.9:                                  # two directions in the disc of rotor j
            h = np.sqrt(ux * ux + uy * uy)
            e1[0], e1[1], e1[2] = -uy / h, ux / h, 0.0
        else:
            h = np.sqrt(uy * uy + uz * uz)
            e1[0], e1[1], e1[2] = 0.0, -uz / h, uy / h
        e2[0] = uy * e1[2] - uz * e1[1]
        e2[1] = uz * e1[0] - ux * e1[2]
        e2[2] = ux * e1[1] - uy * e1[0]
        for i in range(n):
            if i == j:
                continue
            cosg = u[i, 0] * ux + u[i, 1] * uy + u[i, 2] * uz
            dx, dy, dz = p[j, 0] - p[i, 0], p[j, 1] - p[i, 1], p[j, 2] - p[i, 2]
            along = dx * u[i, 0] + dy * u[i, 1] + dz * u[i, 2]
            off = np.sqrt(max(0.0, dx * dx + dy * dy + dz * dz - along * along))
            b_far = R[i] * (JET_B0 + JET_K * max(0.0, (abs(along) + R[j]) / R[i] - JET_Z0))
            if off - R[j] > 3.0 * b_far:                   # out of the stream: below 0.02 % of its speed
                continue
            total = 0.0
            for k in range(disc.shape[0]):
                a, c = R[j] * disc[k, 0], R[j] * disc[k, 1]
                qx = dx + a * e1[0] + c * e2[0]
                qy = dy + a * e1[1] + c * e2[1]
                qz = dz + a * e1[2] + c * e2[2]
                s = qx * u[i, 0] + qy * u[i, 1] + qz * u[i, 2]
                v = -v_fwd[i] if s < 0.0 else v_rev[i]     # speed along +u_i
                if v == 0.0:
                    continue
                d2 = max(0.0, qx * qx + qy * qy + qz * qz - s * s)
                s = abs(s) / R[i]
                ramp = min(1.0, 2.0 * s)                   # fades in over half a radius, so the search sees no jump
                b = R[i] * (JET_B0 + JET_K * max(0.0, s - JET_Z0))
                total += disc[k, 2] * v * ramp * ramp * (3.0 - 2.0 * ramp) * (R[i] / b) * np.exp(-d2 / (b * b))
            W[i, j] = 2.0 * JET_G * total * cosg
    return W


@njit(cache=True)
def _losses(W, v_fwd, v_rev, pitch_ratio, ct, strength):
    n = W.shape[0]
    out = np.zeros((2, n))
    for j in range(n):
        up = 0.0
        down = 0.0
        for i in range(n):
            if W[i, j] > 0.0:
                up += W[i, j] ** 2
            else:
                down += W[i, j] ** 2
        up, down = np.sqrt(up), np.sqrt(down)
        if v_fwd[j] > 0.0:                                 # pushing forward: its own air goes along -u
            out[0, j] = max(loss_same_way(down / v_fwd[j], pitch_ratio[j], ct[j]), loss_facing(up / v_fwd[j]))
        if v_rev[j] > 0.0:
            out[1, j] = max(loss_same_way(up / v_rev[j], pitch_ratio[j], ct[j]), loss_facing(down / v_rev[j]))
        for k in range(2):
            out[k, j] = min(MAX_LOSS, strength * out[k, j])
    return out


def hover_speed(thrust, radius, air_density):
    """Momentum-theory air speed at the propeller [m/s] for a thrust [N]; 0 for no thrust."""
    return np.sqrt(np.maximum(thrust, 0.0) / (2.0 * air_density * np.pi * np.asarray(radius, float) ** 2))


def thrust_loss(p, u, R, v_fwd, v_rev, pitch_ratio, ct, strength=1.0):
    """(loss of full forward thrust, loss of full reverse thrust, W) per rotor.  p, u are 3 x N as in opt.py."""
    W = disc_wash(np.ascontiguousarray(p.T), np.ascontiguousarray(u.T), R, v_fwd, v_rev, DISC)
    out = _losses(W, v_fwd, v_rev, pitch_ratio, ct, float(strength))
    return out[0], out[1], W


def parse_strength(value):
    """off / low / middle / high or a number (1 = middle); YAML reads a bare off as false."""
    if value is None or value is False:
        return 0.0
    if isinstance(value, str) and value.strip().lower() in STRENGTH:
        return STRENGTH[value.strip().lower()]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 3.0:
        raise ValueError(f"wake.thrust_loss must be off, low, middle, high or a number from 0 to 3, not {value!r}")
    return float(value)


def classify(p, u, R, W, v_fwd, v_rev, ducted=None):
    """
    For the report: which streams matter for each rotor and whether tests cover the case.
    A stream counts from 5 % of the rotor's own hover speed.  Returns one dict per rotor:
      sources  list of (rotor index, distance behind in diameters of the blowing rotor, angle between the axes [deg])
      group    'none', 'tested', 'rough' or 'not covered', and why
    """
    n = len(R)
    ducted = np.zeros(n, bool) if ducted is None else np.asarray(ducted, bool)
    rows = []
    for j in range(n):
        ref = max(v_fwd[j], v_rev[j], 1e-9)
        src = [i for i in np.argsort(-np.abs(W[:, j])) if abs(W[i, j]) >= 0.05 * ref]
        sources, rough, bad = [], [], []
        for i in src:
            dist = abs(float((p[:, j] - p[:, i]) @ u[:, i])) / (2.0 * R[i])
            ang = float(np.degrees(np.arccos(np.clip(abs(float(u[:, i] @ u[:, j])), 0.0, 1.0))))
            sources.append((int(i), dist, ang))
            if dist < 1.0:
                bad.append("closer than 1 diameter behind another rotor")
            if ang > 15.0:
                rough.append("tilted against the stream")
            if dist > 11.0:
                rough.append("more than 11 diameters away")
            if v_rev[i] > 0.0 or v_rev[j] > 0.0:
                rough.append("reversible rotors")
            if ducted[i] or ducted[j]:
                bad.append("ducted fan")
        if len(src) > 1:
            rough.append("several streams on one rotor")
        why = list(dict.fromkeys(bad or rough))
        rows.append(dict(sources=sources, group="none" if not src else "not covered" if bad else "rough" if rough else "tested",
                         why=why))
    return rows
