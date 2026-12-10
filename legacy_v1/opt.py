import os
# Prevent NumPy/OpenBLAS from spawning competing threads inside multiprocessing workers
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from itertools import combinations
from scipy.optimize import differential_evolution, minimize, linprog
from scipy.stats import qmc
import multiprocessing
import time
import argparse
from numba import njit
import json

# =============================================================================
# 1. Hardware Parameters & Constants (Defaults)
# =============================================================================
N = 8
c_tau = 0.02

L_char = 0.25
BOUND = 0.25

D_prop = 0.127
H_prop = 0.01
D_arm = 0.01
D_motor = 0.05
H_motor = 0.04

m_prop = 0.02    # Mass of propeller (20g)
m_motor = 0.08   # Mass of motor (80g)
m_core = 1.0     # Core Mass (1kg battery + logic board)
rho_arm = 0.06   # Linear mass density of arm (10mm carbon tube, kg/m)

d_clearance = 0.01
COM_TOLERANCE = 0.05
CONSTRAINT_TOLERANCE = 1e-3

# Aerodynamic Wake Penalty Tuning & Limits
STREAM_DEADZONE = 0.005      # 5mm deadzone on stream-vs-stream outer boundary grazing
MAX_SINGLE_ROTOR_HIT = 0.10  # Per-contact hard cap on decayed wake hitting a prop/motor/box
AERO_HW_WEIGHT = 1.0         # Weight for wake-on-hardware interference
AERO_STREAM_WEIGHT = 0.4     # Weight for air-on-air wake crossings

# Near-field hard limit (applies to wake contacts with j != i, not the own arm)
NEAR_FIELD_LEN = 0.06        # m, first 6 cm below each prop disc
NEAR_FIELD_TOL = 0.0005      # m, 0.5 mm allowed penetration before hard violation
NF_WEIGHT = 50.0             # penalty weight for near-field violation (infeasible branch)
BOX_HARD_LEN = 0.15          # m, length over which box hits are treated as near-field

SEED_CONFIGS = [
    (0.135, 55.0,  1.0),
    (0.135, 55.0, -1.0),
    (0.125, 50.0,  1.0),
    (0.125, 60.0, -1.0),
    (0.140, 62.0,  1.0),
    (0.140, 48.0, -1.0),
]

# Actuator Thrust Bounds (N)
T_max_fwd = 15.0
T_max_rev = 10.0

# Battery Box dimensions (m)
box_dims = np.array([0.10, 0.06, 0.08])
box_half_extents = box_dims / 2.0

# Aerodynamic Air Column Distances (scaled by bidirectional momentum ratio)
L_exhaust = 0.25                                      # Forward downwash length (-u)
L_intake = L_exhaust * np.sqrt(T_max_rev / T_max_fwd) # Reverse wake / intake length (+u)

# Global tracker for safe Ctrl+C recovery during Differential Evolution
LIVE_BEST_X = None


# =============================================================================
# 2. Numba-Compiled Geometry, SAT & Gradual Wake Helpers (Cached to Disk)
# =============================================================================
@njit(fastmath=True, cache=True)
def dot3(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


@njit(fastmath=True, cache=True)
def cross3(a, b):
    return np.array([
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0]
    ])


@njit(fastmath=True, cache=True)
def proj_radius(u, R, H, v):
    udotv = dot3(u, v)
    c3 = cross3(u, v)
    cross_mag = np.sqrt(c3[0]*c3[0] + c3[1]*c3[1] + c3[2]*c3[2])
    return (H / 2.0) * abs(udotv) + R * cross_mag


@njit(fastmath=True, cache=True)
def box_proj_radius(half_extents, v):
    return (
        half_extents[0] * abs(v[0]) +
        half_extents[1] * abs(v[1]) +
        half_extents[2] * abs(v[2])
    )


@njit(cache=True)
def cylinder_aabb_clearance_SAT(p_cyl, u_cyl, R_cyl, H_cyl, half_extents):
    """
    Conservative lower bound on the clearance between a cylinder (p_cyl, u_cyl, R_cyl, H_cyl)
    and an origin-centered AABB (half_extents) using the 8-axis Separating Axis Theorem (SAT).
    """
    max_sep = -np.inf

    # 1. Box face normals (e_x, e_y, e_z) and 3. Cross products (e_k x u_cyl)
    for k in range(3):
        v = np.zeros(3)
        v[k] = 1.0
        r_c = proj_radius(u_cyl, R_cyl, H_cyl, v)
        r_b = half_extents[k]
        sep = abs(p_cyl[k]) - (r_c + r_b)
        if sep > max_sep:
            max_sep = sep

        c = cross3(v, u_cyl)
        c_norm = np.sqrt(dot3(c, c))
        if c_norm > 1e-8:
            vc = c / c_norm
            r_c_cross = proj_radius(u_cyl, R_cyl, H_cyl, vc)
            r_b_cross = box_proj_radius(half_extents, vc)
            sep_cross = abs(dot3(p_cyl, vc)) - (r_c_cross + r_b_cross)
            if sep_cross > max_sep:
                max_sep = sep_cross

    # 2. Cylinder axis (u_cyl)
    r_b_u = box_proj_radius(half_extents, u_cyl)
    sep_u = abs(dot3(p_cyl, u_cyl)) - ((H_cyl / 2.0) + r_b_u)
    if sep_u > max_sep:
        max_sep = sep_u

    # 4. Vector from closest point on AABB to cylinder center p_cyl
    clamped = np.zeros(3)
    for k in range(3):
        clamped[k] = min(max(p_cyl[k], -half_extents[k]), half_extents[k])
    diff = p_cyl - clamped
    diff_norm = np.sqrt(dot3(diff, diff))
    if diff_norm > 1e-8:
        vd = diff / diff_norm
        r_c_d = proj_radius(u_cyl, R_cyl, H_cyl, vd)
        r_b_d = box_proj_radius(half_extents, vd)
        sep_d = abs(dot3(p_cyl, vd)) - (r_c_d + r_b_d)
        if sep_d > max_sep:
            max_sep = sep_d

    return max_sep


@njit(cache=True)
def cylinder_clearance_SAT(p1, u1, R1, H1, p2, u2, R2, H2):
    """
    Conservative lower bound on the clearance between two arbitrary 3D cylinders
    using the 4-axis Separating Axis Theorem (u1, u2, u1 x u2, closest segment vector).
    """
    w0 = p2 - p1

    # Axis 1: u1
    r1_u1 = proj_radius(u1, R1, H1, u1)
    r2_u1 = proj_radius(u2, R2, H2, u1)
    dist_u1 = abs(dot3(w0, u1)) - (r1_u1 + r2_u1)

    # Axis 2: u2
    r1_u2 = proj_radius(u1, R1, H1, u2)
    r2_u2 = proj_radius(u2, R2, H2, u2)
    dist_u2 = abs(dot3(w0, u2)) - (r1_u2 + r2_u2)

    # Axis 3: Cross product of axes (v_cross = u1 x u2)
    cross_u1_u2 = cross3(u1, u2)
    cross_mag_sq = dot3(cross_u1_u2, cross_u1_u2)

    if cross_mag_sq > 1e-8:
        v_cross = cross_u1_u2 / np.sqrt(cross_mag_sq)
        r1_v_cross = proj_radius(u1, R1, H1, v_cross)
        r2_v_cross = proj_radius(u2, R2, H2, v_cross)
        dist_v_cross = abs(dot3(w0, v_cross)) - (r1_v_cross + r2_v_cross)
    else:
        dist_v_cross = -np.inf

    # Axis 4: Segment-to-segment shortest vector (Lateral)
    w = p1 - p2
    a = dot3(u1, u1)
    b = dot3(u1, u2)
    c = dot3(u2, u2)
    d = dot3(u1, w)
    e = dot3(u2, w)

    D = a*c - b*b

    if D < 1e-8:
        sN, sD = 0.0, 1.0
        tN, tD = e, c
    else:
        sN = (b*e - c*d)
        tN = (a*e - b*d)
        sD = tD = D
        if sN < -sD * (H1/2.0):
            sN = -sD * (H1/2.0)
            tN = e + b * (-H1/2.0)
            tD = c
        elif sN > sD * (H1/2.0):
            sN = sD * (H1/2.0)
            tN = e + b * (H1/2.0)
            tD = c

    if tN < -tD * (H2/2.0):
        tN = -tD * (H2/2.0)
        if -d + b * (-H2/2.0) < -a * (H1/2.0):
            sN = -sD * (H1/2.0)
        elif -d + b * (-H2/2.0) > a * (H1/2.0):
            sN = sD * (H1/2.0)
        else:
            sN = -d + b * (-H2/2.0)
            sD = a
    elif tN > tD * (H2/2.0):
        tN = tD * (H2/2.0)
        if -d + b * (H2/2.0) < -a * (H1/2.0):
            sN = -sD * (H1/2.0)
        elif -d + b * (H2/2.0) > a * (H1/2.0):
            sN = sD * (H1/2.0)
        else:
            sN = -d + b * (H2/2.0)
            sD = a

    sc = sN / sD if sD != 0.0 else 0.0
    tc = tN / tD if tD != 0.0 else 0.0

    sc = min(max(sc, -H1/2.0), H1/2.0)
    tc = min(max(tc, -H2/2.0), H2/2.0)

    closest_p1 = p1 + sc * u1
    closest_p2 = p2 + tc * u2
    dP = closest_p2 - closest_p1

    dP_norm = np.sqrt(dot3(dP, dP))
    if dP_norm > 1e-8:
        v3 = dP / dP_norm
        r1_v3 = proj_radius(u1, R1, H1, v3)
        r2_v3 = proj_radius(u2, R2, H2, v3)
        dist_v3 = abs(dot3(w0, v3)) - (r1_v3 + r2_v3)
    else:
        dist_v3 = -np.inf

    return max(dist_u1, dist_u2, dist_v_cross, dist_v3)


@njit(cache=True)
def ray_intersect_aabb(ro, rd, half_extents):
    """Slab method for Ray-AABB intersection."""
    epsilon = 1e-8
    inv_rd = np.zeros_like(rd)
    for i in range(3):
        if abs(rd[i]) < epsilon:
            inv_rd[i] = 1e10 if rd[i] >= 0 else -1e10
        else:
            inv_rd[i] = 1.0 / rd[i]

    t0 = (-half_extents - ro) * inv_rd
    t1 = (half_extents - ro) * inv_rd

    tmin = np.minimum(t0, t1)
    tmax = np.maximum(t0, t1)

    t_enter = np.max(tmin)
    t_exit = np.min(tmax)

    if t_enter <= t_exit and t_exit > 0:
        t_enter_forward = max(t_enter, 0.0)
        return True, t_enter_forward, t_exit

    return False, 0.0, 0.0


@njit(cache=True)
def closest_pt_on_arm_to_ray(ray_orig, ray_dir, arm_dir, arm_len):
    """Finds the exact closest point on an arm segment [0, arm_len*arm_dir] to a wake axis ray."""
    b = dot3(ray_dir, arm_dir)
    d = dot3(ray_dir, ray_orig)
    e = dot3(arm_dir, ray_orig)
    denom = 1.0 - b * b
    if denom > 1e-8:
        t = (e - b * d) / denom
    else:
        t = e
    t_clamped = min(max(t, 0.0), arm_len)
    return t_clamped * arm_dir


@njit(fastmath=True, cache=True)
def smooth_aero_decay_penalty(margin, prop_orig, wake_dir, target_pt, R_wake, R_target, length):
    """
    Unitless normalized penalty for wake hitting hardware:
    - Full-radius penetration (depth == R_wake) right at the rotor disc (axial_dist == 0) returns 1.0.
    - Quadratic in radial penetration depth and quadratic decay in axial distance.
    """
    if margin >= 0.0:
        return 0.0
    depth = -margin

    diff = target_pt - prop_orig
    axial_dist = max(0.0, dot3(diff, wake_dir) - R_target)
    if axial_dist >= length:
        return 0.0

    axial_weight = (1.0 - (axial_dist / length)) ** 2
    norm_depth = depth / max(R_wake, 1e-4)

    return (norm_depth ** 2) * axial_weight


@njit(fastmath=True, cache=True)
def near_field_violation(margin, prop_orig, wake_dir, target_pt, R_target, near_len, tol):
    """Returns penetration depth beyond tol if the contact lies within near_len of the rotor disc, else 0."""
    if margin >= -tol:
        return 0.0
    depth = -margin
    diff = target_pt - prop_orig
    axial_dist = max(0.0, dot3(diff, wake_dir) - R_target)
    if axial_dist < near_len:
        return depth - tol
    return 0.0


@njit(fastmath=True, cache=True)
def stream_pair_decay_penalty(
    p_A, u_A, R_A, L_A, prop_A, total_L_A,
    p_B, u_B, R_B, L_B, prop_B, total_L_B,
    d_factor, deadzone
):
    """
    Unitless normalized stream-vs-stream penalty with a radial deadzone so minor outer-boundary
    grazing (< deadzone) costs 0.0, while deeper crossings ramp up smoothly from zero.
    """
    margin = cylinder_clearance_SAT(p_A, u_A, R_A, L_A, p_B, u_B, R_B, L_B)
    if margin >= -deadzone:
        return 0.0
    eff_depth = (-margin) - deadzone

    w = p_A - p_B
    b = dot3(u_A, u_B)
    d = dot3(u_A, w)
    e = dot3(u_B, w)
    denom = 1.0 - b * b

    if denom > 1e-8:
        s_c = (b * e - d) / denom
        t_c = (e - b * d) / denom
    else:
        s_c = 0.0
        t_c = e

    s_c = min(max(s_c, -L_A / 2.0), L_A / 2.0)
    t_c = min(max(t_c, -L_B / 2.0), L_B / 2.0)

    pt_A = p_A + s_c * u_A
    pt_B = p_B + t_c * u_B

    s_A = max(0.0, dot3(pt_A - prop_A, u_A))
    s_B = max(0.0, dot3(pt_B - prop_B, u_B))

    if s_A >= total_L_A or s_B >= total_L_B:
        return 0.0

    w_A = (1.0 - (s_A / total_L_A)) ** 2
    w_B = (1.0 - (s_B / total_L_B)) ** 2
    axial_weight = np.sqrt(w_A * w_B)

    R_avg = max(0.5 * (R_A + R_B) - deadzone, 1e-4)
    norm_depth = eff_depth / R_avg

    align_weight = 1.0 - 0.5 * d_factor
    return (norm_depth ** 2) * axial_weight * align_weight


@njit(cache=True)
def check_split_exhaust(
    p_A_near, u_A_near, R_A_near, L_A_near, p_A_far, u_A_far, R_A_far, L_A_far, prop_A, total_L_A,
    p_B_near, u_B_near, R_B_near, L_B_near, p_B_far, u_B_far, R_B_far, L_B_far, prop_B, total_L_B,
    d_factor, deadzone
):
    pen_nn = stream_pair_decay_penalty(
        p_A_near, u_A_near, R_A_near, L_A_near, prop_A, total_L_A,
        p_B_near, u_B_near, R_B_near, L_B_near, prop_B, total_L_B,
        d_factor, deadzone
    )
    pen_nf = 0.0
    if L_B_far > 0.0:
        pen_nf = stream_pair_decay_penalty(
            p_A_near, u_A_near, R_A_near, L_A_near, prop_A, total_L_A,
            p_B_far, u_B_far, R_B_far, L_B_far, prop_B, total_L_B,
            d_factor, deadzone
        )
    pen_fn = 0.0
    if L_A_far > 0.0:
        pen_fn = stream_pair_decay_penalty(
            p_A_far, u_A_far, R_A_far, L_A_far, prop_A, total_L_A,
            p_B_near, u_B_near, R_B_near, L_B_near, prop_B, total_L_B,
            d_factor, deadzone
        )
    pen_ff = 0.0
    if L_A_far > 0.0 and L_B_far > 0.0:
        pen_ff = stream_pair_decay_penalty(
            p_A_far, u_A_far, R_A_far, L_A_far, prop_A, total_L_A,
            p_B_far, u_B_far, R_B_far, L_B_far, prop_B, total_L_B,
            d_factor, deadzone
        )
    return max(pen_nn, pen_nf, pen_fn, pen_ff)


def get_vectors(x):
    reshaped = x.reshape((-1, 5))
    r_mag = reshaped[:, 0]
    theta = reshaped[:, 1]
    phi   = reshaped[:, 2]
    alpha = reshaped[:, 3]
    beta_offset = reshaped[:, 4]

    r = np.array([
        r_mag * np.sin(phi) * np.cos(theta),
        r_mag * np.sin(phi) * np.sin(theta),
        r_mag * np.cos(phi)
    ])

    beta = theta + beta_offset
    u = np.array([
        np.sin(alpha) * np.cos(beta),
        np.sin(alpha) * np.sin(beta),
        np.cos(alpha)
    ])
    return r, u


# =============================================================================
# 3. Single-Pass Compiled Physics Kernel & Model Analysis
# =============================================================================
@njit(cache=True)
def _evaluate_geometry_and_inertia_numba(
    r_T, u_T, com_vector, H_arm, u_arm_T, p_arm_T,
    p_prop_T, p_motor_T,
    p_exh_near_T, u_exh_near_T, L_exh_near, R_exh_near,
    p_exh_far_T, u_exh_far_T, L_exh_far, R_exh_far,
    p_int_near_T, u_int_near_T, L_int_near, R_int_near,
    p_int_far_T, u_int_far_T, L_int_far, R_int_far,
    m_core, m_rotor, m_arm_i, box_dims, box_half_extents,
    D_prop, H_prop, D_motor, H_motor, d_clearance, L_exhaust, L_intake,
    stream_deadzone, near_len, nf_tol, box_hard_len
):
    local_N = r_T.shape[0]
    R_arm = 0.005
    R_hub = 0.05

    # 1. Exact 3D Inertia Tensor about true COM (Parallel Axis Theorem)
    J_total = np.zeros((3, 3))
    J_total[0, 0] = (m_core / 12.0) * (box_dims[1]**2 + box_dims[2]**2)
    J_total[1, 1] = (m_core / 12.0) * (box_dims[0]**2 + box_dims[2]**2)
    J_total[2, 2] = (m_core / 12.0) * (box_dims[0]**2 + box_dims[1]**2)

    com_norm_sq = dot3(com_vector, com_vector)
    for a in range(3):
        J_total[a, a] += m_core * com_norm_sq
        for b in range(3):
            J_total[a, b] -= m_core * com_vector[a] * com_vector[b]

    for i in range(local_N):
        dr = r_T[i] - com_vector
        dr_sq = dot3(dr, dr)
        for a in range(3):
            J_total[a, a] += m_rotor * dr_sq
            for b in range(3):
                J_total[a, b] -= m_rotor * dr[a] * dr[b]

        if H_arm[i] > 1e-8:
            L = H_arm[i]
            mass = m_arm_i[i]
            c_rod = mass * L * L / 12.0
            da = p_arm_T[i] - com_vector
            da_sq = dot3(da, da)
            ua = u_arm_T[i]
            for a in range(3):
                J_total[a, a] += c_rod + mass * da_sq
                for b in range(3):
                    J_total[a, b] -= c_rod * ua[a] * ua[b] + mass * da[a] * da[b]

    # 2. All-Pairs Hardware & Separated Aerodynamic Wake Collisions
    min_clearance = 1e9
    overlap_penalty = 0.0
    aero_hw_penalty = 0.0
    aero_stream_penalty = 0.0
    max_single_rotor_hit = 0.0
    nf_max = 0.0

    for i in range(local_N):
        # Pairwise Rotor-Rotor & Arm-Arm (j > i)
        for j in range(i + 1, local_N):
            raw_pp = cylinder_clearance_SAT(p_prop_T[i], u_T[i], D_prop/2.0, H_prop, p_prop_T[j], u_T[j], D_prop/2.0, H_prop)
            if raw_pp < min_clearance: min_clearance = raw_pp
            if raw_pp < d_clearance: overlap_penalty += (d_clearance - raw_pp)

            raw_pm = cylinder_clearance_SAT(p_prop_T[i], u_T[i], D_prop/2.0, H_prop, p_motor_T[j], u_T[j], D_motor/2.0, H_motor)
            if raw_pm < min_clearance: min_clearance = raw_pm
            if raw_pm < d_clearance: overlap_penalty += (d_clearance - raw_pm)

            raw_mp = cylinder_clearance_SAT(p_motor_T[i], u_T[i], D_motor/2.0, H_motor, p_prop_T[j], u_T[j], D_prop/2.0, H_prop)
            if raw_mp < min_clearance: min_clearance = raw_mp
            if raw_mp < d_clearance: overlap_penalty += (d_clearance - raw_mp)

            raw_mm = cylinder_clearance_SAT(p_motor_T[i], u_T[i], D_motor/2.0, H_motor, p_motor_T[j], u_T[j], D_motor/2.0, H_motor)
            if raw_mm < min_clearance: min_clearance = raw_mm
            if raw_mm < d_clearance: overlap_penalty += (d_clearance - raw_mm)

            if H_arm[i] > R_hub and H_arm[j] > R_hub:
                L_i = H_arm[i] - R_hub
                L_j = H_arm[j] - R_hub
                p_ai = u_arm_T[i] * (R_hub + L_i / 2.0)
                p_aj = u_arm_T[j] * (R_hub + L_j / 2.0)
                raw_aa = cylinder_clearance_SAT(p_ai, u_arm_T[i], R_arm, L_i, p_aj, u_arm_T[j], R_arm, L_j)
                if raw_aa < min_clearance: min_clearance = raw_aa
                if raw_aa < d_clearance: overlap_penalty += (d_clearance - raw_aa)

        # Central Battery Box Hardware Clearance
        raw_pb = cylinder_aabb_clearance_SAT(p_prop_T[i], u_T[i], D_prop/2.0, H_prop, box_half_extents)
        if raw_pb < min_clearance: min_clearance = raw_pb
        if raw_pb < d_clearance: overlap_penalty += (d_clearance - raw_pb)

        raw_mb = cylinder_aabb_clearance_SAT(p_motor_T[i], u_T[i], D_motor/2.0, H_motor, box_half_extents)
        if raw_mb < min_clearance: min_clearance = raw_mb
        if raw_mb < d_clearance: overlap_penalty += (d_clearance - raw_mb)

        hit_arm, _, t_arm_exit = ray_intersect_aabb(np.zeros(3), u_arm_T[i], box_half_extents)
        if hit_arm and H_arm[i] < t_arm_exit:
            overlap_penalty += (t_arm_exit - H_arm[i])

        # Box occlusion: Gradual Exhaust (-u) and Intake/Reverse-Exhaust (+u) + Near-Field Box Check
        r_box_proj = box_proj_radius(box_half_extents, u_T[i])
        m_exh_bn = cylinder_aabb_clearance_SAT(p_exh_near_T[i], u_exh_near_T[i], R_exh_near, L_exh_near, box_half_extents)
        m_exh_bf = cylinder_aabb_clearance_SAT(p_exh_far_T[i], u_exh_far_T[i], R_exh_far, L_exh_far, box_half_extents) if L_exh_far > 0.0 else 0.0
        nf_max = max(nf_max, near_field_violation(m_exh_bn, p_prop_T[i], u_exh_near_T[i], np.zeros(3), r_box_proj, box_hard_len, nf_tol))
        if L_exh_far > 0.0:
            nf_max = max(nf_max, near_field_violation(m_exh_bf, p_prop_T[i], u_exh_far_T[i], np.zeros(3), r_box_proj, box_hard_len, nf_tol))

        hit_box_exh = max(
            smooth_aero_decay_penalty(m_exh_bn, p_prop_T[i], u_exh_near_T[i], np.zeros(3), R_exh_near, r_box_proj, L_exhaust),
            smooth_aero_decay_penalty(m_exh_bf, p_prop_T[i], u_exh_far_T[i], np.zeros(3), R_exh_far, r_box_proj, L_exhaust)
        )
        aero_hw_penalty += hit_box_exh
        if hit_box_exh > max_single_rotor_hit:
            max_single_rotor_hit = hit_box_exh

        m_int_bn = cylinder_aabb_clearance_SAT(p_int_near_T[i], u_int_near_T[i], R_int_near, L_int_near, box_half_extents)
        m_int_bf = cylinder_aabb_clearance_SAT(p_int_far_T[i], u_int_far_T[i], R_int_far, L_int_far, box_half_extents) if L_int_far > 0.0 else 0.0
        nf_max = max(nf_max, near_field_violation(m_int_bn, p_prop_T[i], u_int_near_T[i], np.zeros(3), r_box_proj, box_hard_len, nf_tol))
        if L_int_far > 0.0:
            nf_max = max(nf_max, near_field_violation(m_int_bf, p_prop_T[i], u_int_far_T[i], np.zeros(3), r_box_proj, box_hard_len, nf_tol))

        hit_box_int = max(
            smooth_aero_decay_penalty(m_int_bn, p_prop_T[i], u_int_near_T[i], np.zeros(3), R_int_near, r_box_proj, L_intake),
            smooth_aero_decay_penalty(m_int_bf, p_prop_T[i], u_int_far_T[i], np.zeros(3), R_int_far, r_box_proj, L_intake)
        )
        aero_hw_penalty += hit_box_int
        if hit_box_int > max_single_rotor_hit:
            max_single_rotor_hit = hit_box_int

        # Arm-to-Component & Gradual Wake-to-Component Collisions
        for j in range(local_N):
            if i == j:
                # 2mm structural mount clearance between arm i and its own tilted propeller disc i
                raw_self_ap = cylinder_clearance_SAT(p_arm_T[i], u_arm_T[i], R_arm, H_arm[i], p_prop_T[i], u_T[i], D_prop/2.0, H_prop)
                if raw_self_ap < 0.002:
                    overlap_penalty += (0.002 - raw_self_ap)
                continue

            raw_ap = cylinder_clearance_SAT(p_arm_T[i], u_arm_T[i], R_arm, H_arm[i], p_prop_T[j], u_T[j], D_prop/2.0, H_prop)
            if raw_ap < min_clearance: min_clearance = raw_ap
            if raw_ap < d_clearance: overlap_penalty += (d_clearance - raw_ap)

            raw_am = cylinder_clearance_SAT(p_arm_T[i], u_arm_T[i], R_arm, H_arm[i], p_motor_T[j], u_T[j], D_motor/2.0, H_motor)
            if raw_am < min_clearance: min_clearance = raw_am
            if raw_am < d_clearance: overlap_penalty += (d_clearance - raw_am)

            # Exhaust (-u) hitting j prop & motor (tracked against near-field & per-contact rotor hit cap)
            m_ep_n = cylinder_clearance_SAT(p_exh_near_T[i], u_exh_near_T[i], R_exh_near, L_exh_near, p_prop_T[j], u_T[j], D_prop/2.0, H_prop)
            nf_max = max(nf_max, near_field_violation(m_ep_n, p_prop_T[i], u_exh_near_T[i], p_prop_T[j], D_prop/2.0, near_len, nf_tol))
            m_ep_f = cylinder_clearance_SAT(p_exh_far_T[i], u_exh_far_T[i], R_exh_far, L_exh_far, p_prop_T[j], u_T[j], D_prop/2.0, H_prop) if L_exh_far > 0.0 else 0.0
            hit_ep = max(
                smooth_aero_decay_penalty(m_ep_n, p_prop_T[i], u_exh_near_T[i], p_prop_T[j], R_exh_near, D_prop/2.0, L_exhaust),
                smooth_aero_decay_penalty(m_ep_f, p_prop_T[i], u_exh_far_T[i], p_prop_T[j], R_exh_far, D_prop/2.0, L_exhaust)
            )
            aero_hw_penalty += hit_ep
            if hit_ep > max_single_rotor_hit:
                max_single_rotor_hit = hit_ep

            m_em_n = cylinder_clearance_SAT(p_exh_near_T[i], u_exh_near_T[i], R_exh_near, L_exh_near, p_motor_T[j], u_T[j], D_motor/2.0, H_motor)
            nf_max = max(nf_max, near_field_violation(m_em_n, p_prop_T[i], u_exh_near_T[i], p_motor_T[j], D_motor/2.0, near_len, nf_tol))
            m_em_f = cylinder_clearance_SAT(p_exh_far_T[i], u_exh_far_T[i], R_exh_far, L_exh_far, p_motor_T[j], u_T[j], D_motor/2.0, H_motor) if L_exh_far > 0.0 else 0.0
            hit_em = max(
                smooth_aero_decay_penalty(m_em_n, p_prop_T[i], u_exh_near_T[i], p_motor_T[j], R_exh_near, D_motor/2.0, L_exhaust),
                smooth_aero_decay_penalty(m_em_f, p_prop_T[i], u_exh_far_T[i], p_motor_T[j], R_exh_far, D_motor/2.0, L_exhaust)
            )
            aero_hw_penalty += hit_em
            if hit_em > max_single_rotor_hit:
                max_single_rotor_hit = hit_em

            # Exhaust (-u) hitting j arm (near-field hard check + far-field weighted by thin tube blockage ratio)
            arm_pt_exh = closest_pt_on_arm_to_ray(p_prop_T[i], u_exh_near_T[i], u_arm_T[j], H_arm[j])
            m_ea_n = cylinder_clearance_SAT(p_exh_near_T[i], u_exh_near_T[i], R_exh_near, L_exh_near, p_arm_T[j], u_arm_T[j], R_arm, H_arm[j])
            nf_max = max(nf_max, near_field_violation(m_ea_n, p_prop_T[i], u_exh_near_T[i], arm_pt_exh, R_arm, near_len, nf_tol))
            m_ea_f = cylinder_clearance_SAT(p_exh_far_T[i], u_exh_far_T[i], R_exh_far, L_exh_far, p_arm_T[j], u_arm_T[j], R_arm, H_arm[j]) if L_exh_far > 0.0 else 0.0
            aero_hw_penalty += 0.25 * max(
                smooth_aero_decay_penalty(m_ea_n, p_prop_T[i], u_exh_near_T[i], arm_pt_exh, R_exh_near, R_arm, L_exhaust),
                smooth_aero_decay_penalty(m_ea_f, p_prop_T[i], u_exh_far_T[i], arm_pt_exh, R_exh_far, R_arm, L_exhaust)
            )

            # Intake / Reverse-Exhaust (+u) hitting j prop & motor (with Vena Contracta)
            m_ip_n = cylinder_clearance_SAT(p_int_near_T[i], u_int_near_T[i], R_int_near, L_int_near, p_prop_T[j], u_T[j], D_prop/2.0, H_prop)
            nf_max = max(nf_max, near_field_violation(m_ip_n, p_prop_T[i], u_int_near_T[i], p_prop_T[j], D_prop/2.0, near_len, nf_tol))
            m_ip_f = cylinder_clearance_SAT(p_int_far_T[i], u_int_far_T[i], R_int_far, L_int_far, p_prop_T[j], u_T[j], D_prop/2.0, H_prop) if L_int_far > 0.0 else 0.0
            hit_ip = max(
                smooth_aero_decay_penalty(m_ip_n, p_prop_T[i], u_int_near_T[i], p_prop_T[j], R_int_near, D_prop/2.0, L_intake),
                smooth_aero_decay_penalty(m_ip_f, p_prop_T[i], u_int_far_T[i], p_prop_T[j], R_int_far, D_prop/2.0, L_intake)
            )
            aero_hw_penalty += hit_ip
            if hit_ip > max_single_rotor_hit:
                max_single_rotor_hit = hit_ip

            m_im_n = cylinder_clearance_SAT(p_int_near_T[i], u_int_near_T[i], R_int_near, L_int_near, p_motor_T[j], u_T[j], D_motor/2.0, H_motor)
            nf_max = max(nf_max, near_field_violation(m_im_n, p_prop_T[i], u_int_near_T[i], p_motor_T[j], D_motor/2.0, near_len, nf_tol))
            m_im_f = cylinder_clearance_SAT(p_int_far_T[i], u_int_far_T[i], R_int_far, L_int_far, p_motor_T[j], u_T[j], D_motor/2.0, H_motor) if L_int_far > 0.0 else 0.0
            hit_im = max(
                smooth_aero_decay_penalty(m_im_n, p_prop_T[i], u_int_near_T[i], p_motor_T[j], R_int_near, D_motor/2.0, L_intake),
                smooth_aero_decay_penalty(m_im_f, p_prop_T[i], u_int_far_T[i], p_motor_T[j], R_int_far, D_motor/2.0, L_intake)
            )
            aero_hw_penalty += hit_im
            if hit_im > max_single_rotor_hit:
                max_single_rotor_hit = hit_im

            arm_pt_int = closest_pt_on_arm_to_ray(p_prop_T[i], u_int_near_T[i], u_arm_T[j], H_arm[j])
            m_ia_n = cylinder_clearance_SAT(p_int_near_T[i], u_int_near_T[i], R_int_near, L_int_near, p_arm_T[j], u_arm_T[j], R_arm, H_arm[j])
            nf_max = max(nf_max, near_field_violation(m_ia_n, p_prop_T[i], u_int_near_T[i], arm_pt_int, R_arm, near_len, nf_tol))
            m_ia_f = cylinder_clearance_SAT(p_int_far_T[i], u_int_far_T[i], R_int_far, L_int_far, p_arm_T[j], u_arm_T[j], R_arm, H_arm[j]) if L_int_far > 0.0 else 0.0
            aero_hw_penalty += 0.25 * max(
                smooth_aero_decay_penalty(m_ia_n, p_prop_T[i], u_int_near_T[i], arm_pt_int, R_int_near, R_arm, L_intake),
                smooth_aero_decay_penalty(m_ia_f, p_prop_T[i], u_int_far_T[i], arm_pt_int, R_int_far, R_arm, L_intake)
            )

            # Gradual Stream-vs-Stream Interference with Deadzone (evaluated once per pair: j > i)
            if j > i:
                d_align = dot3(u_T[i], u_T[j])
                d_cross = -d_align

                # Exhaust vs Exhaust
                aero_stream_penalty += check_split_exhaust(
                    p_exh_near_T[i], u_exh_near_T[i], R_exh_near, L_exh_near, p_exh_far_T[i], u_exh_far_T[i], R_exh_far, L_exh_far, p_prop_T[i], L_exhaust,
                    p_exh_near_T[j], u_exh_near_T[j], R_exh_near, L_exh_near, p_exh_far_T[j], u_exh_far_T[j], R_exh_far, L_exh_far, p_prop_T[j], L_exhaust,
                    d_align, stream_deadzone
                )
                # Intake vs Intake
                aero_stream_penalty += check_split_exhaust(
                    p_int_near_T[i], u_int_near_T[i], R_int_near, L_int_near, p_int_far_T[i], u_int_far_T[i], R_int_far, L_int_far, p_prop_T[i], L_intake,
                    p_int_near_T[j], u_int_near_T[j], R_int_near, L_int_near, p_int_far_T[j], u_int_far_T[j], R_int_far, L_int_far, p_prop_T[j], L_intake,
                    d_align, stream_deadzone
                )
                # Exhaust i vs Intake j
                aero_stream_penalty += check_split_exhaust(
                    p_exh_near_T[i], u_exh_near_T[i], R_exh_near, L_exh_near, p_exh_far_T[i], u_exh_far_T[i], R_exh_far, L_exh_far, p_prop_T[i], L_exhaust,
                    p_int_near_T[j], u_int_near_T[j], R_int_near, L_int_near, p_int_far_T[j], u_int_far_T[j], R_int_far, L_int_far, p_prop_T[j], L_intake,
                    d_cross, stream_deadzone
                )
                # Exhaust j vs Intake i
                aero_stream_penalty += check_split_exhaust(
                    p_exh_near_T[j], u_exh_near_T[j], R_exh_near, L_exh_near, p_exh_far_T[j], u_exh_far_T[j], R_exh_far, L_exh_far, p_prop_T[j], L_exhaust,
                    p_int_near_T[i], u_int_near_T[i], R_int_near, L_int_near, p_int_far_T[i], u_int_far_T[i], R_int_far, L_int_far, p_prop_T[i], L_intake,
                    d_cross, stream_deadzone
                )

    return J_total, min_clearance, overlap_penalty, aero_hw_penalty, aero_stream_penalty, max_single_rotor_hit, nf_max


def analyze_configuration(x, spin):
    local_N = len(x) // 5
    r, u = get_vectors(x)

    D_centers = (H_prop / 2.0) + (H_motor / 2.0)
    offset_prop = (m_motor / (m_prop + m_motor)) * D_centers
    offset_motor = (m_prop / (m_prop + m_motor)) * D_centers

    p_prop = r + offset_prop * u
    p_motor = r - offset_motor * u

    p_arm = p_motor / 2.0
    H_arm = np.linalg.norm(p_motor, axis=0)
    u_arm = np.divide(p_motor, H_arm, out=np.zeros_like(p_motor), where=H_arm > 1e-8)

    m_rotor = m_prop + m_motor
    m_arm_i = rho_arm * H_arm
    total_mass = m_core + local_N * m_rotor + np.sum(m_arm_i)

    com_vector = (np.sum(r * m_rotor, axis=1) + np.sum(p_arm * m_arm_i, axis=1)) / total_mass
    com_penalty = max(0.0, float(np.linalg.norm(com_vector)) - COM_TOLERANCE)

    # Forward Exhaust (-u) Vena Contracta
    L_exh_near = min(D_prop, L_exhaust)
    R_exh_near = D_prop / 2.0
    p_exh_near = p_prop - ((H_prop / 2.0) + (L_exh_near / 2.0)) * u
    u_exh_near = -u

    L_exh_far = max(0.0, L_exhaust - L_exh_near)
    R_exh_far = D_prop / (2.0 * np.sqrt(2.0))
    p_exh_far = p_prop - ((H_prop / 2.0) + L_exh_near + (L_exh_far / 2.0)) * u
    u_exh_far = -u

    # Reverse-Thrust / Intake (+u) Vena Contracta
    L_int_near = min(D_prop, L_intake)
    R_int_near = D_prop / 2.0
    p_int_near = p_prop + ((H_prop / 2.0) + (L_int_near / 2.0)) * u
    u_int_near = u

    L_int_far = max(0.0, L_intake - L_int_near)
    R_int_far = D_prop / (2.0 * np.sqrt(2.0))
    p_int_far = p_prop + ((H_prop / 2.0) + L_int_near + (L_int_far / 2.0)) * u
    u_int_far = u

    (
        J_total, min_clearance, overlap_penalty,
        aero_hw_penalty, aero_stream_penalty, max_single_rotor_hit, nf_max
    ) = _evaluate_geometry_and_inertia_numba(
        np.ascontiguousarray(r.T), np.ascontiguousarray(u.T), com_vector,
        H_arm, np.ascontiguousarray(u_arm.T), np.ascontiguousarray(p_arm.T),
        np.ascontiguousarray(p_prop.T), np.ascontiguousarray(p_motor.T),
        np.ascontiguousarray(p_exh_near.T), np.ascontiguousarray(u_exh_near.T), L_exh_near, R_exh_near,
        np.ascontiguousarray(p_exh_far.T), np.ascontiguousarray(u_exh_far.T), L_exh_far, R_exh_far,
        np.ascontiguousarray(p_int_near.T), np.ascontiguousarray(u_int_near.T), L_int_near, R_int_near,
        np.ascontiguousarray(p_int_far.T), np.ascontiguousarray(u_int_far.T), L_int_far, R_int_far,
        m_core, m_rotor, m_arm_i, box_dims, box_half_extents,
        D_prop, H_prop, D_motor, H_motor, d_clearance, L_exhaust, L_intake,
        STREAM_DEADZONE, NEAR_FIELD_LEN, NEAR_FIELD_TOL, BOX_HARD_LEN
    )

    aero_total_weighted = (AERO_HW_WEIGHT * aero_hw_penalty) + (AERO_STREAM_WEIGHT * aero_stream_penalty)
    rotor_hit_violation = max(0.0, max_single_rotor_hit - MAX_SINGLE_ROTOR_HIT)
    nf_violation = max(0.0, nf_max)

    J_inv = np.linalg.inv(J_total)
    L_inertia = 0.05

    A_F = u
    r_rel = r - com_vector[:, np.newaxis]
    A_M = np.cross(r_rel, A_F, axis=0) - (spin * c_tau * A_F)

    A_F_scaled = A_F / total_mass
    A_M_scaled = L_inertia * (J_inv @ A_M)
    A_W = np.vstack((A_F_scaled, A_M_scaled))

    try:
        s_F = np.linalg.svd(A_F_scaled, compute_uv=False)
        s_M = np.linalg.svd(A_M_scaled, compute_uv=False)
        s_W = np.linalg.svd(A_W, compute_uv=False)
        sigma_max_W = float(s_W[0])
        sigma_min_W = float(s_W[-1])
        sigma_min_F = float(s_F[-1])
        sigma_min_M = float(s_M[-1])
    except np.linalg.LinAlgError:
        s_F = np.zeros(3)
        s_M = np.zeros(3)
        s_W = np.zeros(6)
        sigma_max_W = sigma_min_W = sigma_min_F = sigma_min_M = 0.0

    # Composite omni-directional score (rewards overall wrench + translational & rotational isotropy)
    composite_score = sigma_min_W + 0.25 * sigma_min_F + 0.25 * sigma_min_M

    kappa_max = 20.0
    if sigma_min_W > 1e-6:
        kappa = sigma_max_W / sigma_min_W
        rank_violation = max(0.0, kappa - kappa_max)
    else:
        rank_violation = 1000.0

    # 42-State 6-DOF Omnidirectional Hover + Attitude Control Torque Check (Smooth Evaluation)
    g = 9.81
    hover_forces = g * np.vstack((np.eye(3), -np.eye(3)))
    unit_torques = np.vstack((np.eye(3), -np.eye(3)))
    norm_torques = (L_inertia * (J_inv @ unit_torques.T)).T

    W_tests_list = []
    for f_vec in hover_forces:
        W_tests_list.append(np.concatenate((f_vec, np.zeros(3))))
        for m_vec in norm_torques:
            W_tests_list.append(np.concatenate((f_vec, m_vec)))
    W_tests = np.array(W_tests_list)  # Shape: (42, 6)

    hover_penalty = 0.0
    W_max_pos = np.sum(np.maximum(A_W * T_max_fwd, -A_W * T_max_rev), axis=1)
    W_max_neg = np.sum(np.minimum(A_W * T_max_fwd, -A_W * T_max_rev), axis=1)
    A_W_pinv = np.linalg.pinv(A_W)

    T_pinv_all = A_W_pinv @ W_tests.T
    res_err_all = np.max(np.abs(A_W @ T_pinv_all - W_tests.T), axis=0)

    # Only invoke expensive HiGHS LP solver when geometry/rank/near-field are feasible;
    # otherwise use the exact same smooth pseudoinverse bound-excess formula directly.
    run_exact_lp = (
        (overlap_penalty <= CONSTRAINT_TOLERANCE) and
        (com_penalty <= CONSTRAINT_TOLERANCE) and
        (rank_violation <= CONSTRAINT_TOLERANCE) and
        (rotor_hit_violation <= CONSTRAINT_TOLERANCE) and
        (nf_violation <= 1e-9)
    )

    c = np.zeros(local_N)
    for k in range(len(W_tests)):
        w_req = W_tests[k]
        pos_excess = np.maximum(0.0, w_req - W_max_pos)
        neg_excess = np.maximum(0.0, W_max_neg - w_req)
        if np.any(pos_excess > 1e-6) or np.any(neg_excess > 1e-6):
            hover_penalty += float(np.sum(pos_excess + neg_excess))
            continue

        T_pinv = T_pinv_all[:, k]
        if res_err_all[k] <= 1e-5 and np.all((T_pinv >= -T_max_rev - 1e-6) & (T_pinv <= T_max_fwd + 1e-6)):
            continue

        if run_exact_lp:
            res = linprog(c, A_eq=A_W, b_eq=w_req, bounds=(-T_max_rev, T_max_fwd), method='highs')
            if not res.success:
                over_fwd = np.maximum(0.0, T_pinv - T_max_fwd)
                over_rev = np.maximum(0.0, -T_max_rev - T_pinv)
                hover_penalty += 0.1 * float(np.sum(over_fwd + over_rev))
        else:
            over_fwd = np.maximum(0.0, T_pinv - T_max_fwd)
            over_rev = np.maximum(0.0, -T_max_rev - T_pinv)
            hover_penalty += 0.1 * float(np.sum(over_fwd + over_rev))

    net_score = composite_score - aero_total_weighted

    return {
        "sigma_min_W": sigma_min_W,
        "sigma_min_F": sigma_min_F,
        "sigma_min_M": sigma_min_M,
        "composite_score": composite_score,
        "net_score": net_score,
        "s_W": s_W,
        "s_F": s_F,
        "s_M": s_M,
        "min_clearance": min_clearance,
        "overlap_penalty": overlap_penalty,
        "aero_hw_penalty": aero_hw_penalty,
        "aero_stream_penalty": aero_stream_penalty,
        "aero_penalty": aero_total_weighted,
        "max_single_rotor_hit": max_single_rotor_hit,
        "rotor_hit_violation": rotor_hit_violation,
        "com_penalty": com_penalty,
        "rank_violation": rank_violation,
        "hover_penalty": hover_penalty,
        "nf_max": nf_violation,
        "nf_violation": nf_violation,
        "is_feasible": (
            (overlap_penalty <= CONSTRAINT_TOLERANCE) and
            (com_penalty <= CONSTRAINT_TOLERANCE) and
            (rank_violation <= CONSTRAINT_TOLERANCE) and
            (hover_penalty <= CONSTRAINT_TOLERANCE) and
            (rotor_hit_violation <= CONSTRAINT_TOLERANCE) and
            (nf_violation <= 1e-9)  # NEAR_FIELD_TOL (0.5mm) is already subtracted inside near_field_violation
        )
    }


# =============================================================================
# 4. Population Seeding & Objective Function
# =============================================================================
def generate_cube_guess(spin, pos_mag=0.135, tilt_deg=55.0, swirl_sign=1.0):
    """
    Generates a full-rank 8-rotor octant starting guess with configurable radius,
    tilt angle, and swirl parity so the initial population spans diverse symmetries.
    """
    local_N = len(spin)
    guess = np.zeros(local_N * 5)

    signs = [
        ( 1,  1,  1), (-1,  1,  1), (-1, -1,  1), ( 1, -1,  1),  # Top 4
        ( 1,  1, -1), (-1,  1, -1), (-1, -1, -1), ( 1, -1, -1)   # Bottom 4
    ]

    for i in range(min(local_N, 8)):
        idx = i * 5
        x, y, z = signs[i][0]*pos_mag, signs[i][1]*pos_mag, signs[i][2]*pos_mag

        r_mag = min(np.linalg.norm([x, y, z]), BOUND - 1e-3)
        theta = np.arctan2(y, x)
        phi = np.arccos(z / np.linalg.norm([x, y, z]))

        guess[idx]   = r_mag
        guess[idx+1] = theta
        guess[idx+2] = phi
        guess[idx+3] = np.deg2rad(tilt_deg) if z > 0 else np.deg2rad(180.0 - tilt_deg)

        z_sign = 1.0 if z > 0 else -1.0
        alt_sign = 1.0 if (i % 2 == 0) else -1.0
        guess[idx+4] = swirl_sign * z_sign * alt_sign * (np.pi / 2.0)

    return guess


def objective_function(x, spin):
    analysis = analyze_configuration(x, spin)

    if not analysis["is_feasible"]:
        hard_penalty = (
            analysis["overlap_penalty"] * 50.0 +
            analysis["com_penalty"] * 20.0 +
            analysis["rank_violation"] * 1.0 +
            analysis["hover_penalty"] * 2.0 +
            analysis["rotor_hit_violation"] * 25.0 +
            analysis["nf_violation"] * NF_WEIGHT
        )
        return 100.0 + hard_penalty + analysis["aero_penalty"] - (0.2 * analysis["composite_score"])

    # Once physically valid and hover-capable, maximize wrench score while minimizing gradual wake overlap
    return -analysis["composite_score"] + analysis["aero_penalty"]


def de_callback(xk, convergence=0.0):
    global LIVE_BEST_X
    LIVE_BEST_X = np.copy(xk)


# =============================================================================
# 5. Visualization
# =============================================================================
def plot_configuration(r, u, spin, score, filepath):
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("\n[WARNING] Plotly is not installed. Skipping 3D visualization.")
        print("To generate 3D plots, please run: pip install plotly")
        return

    local_N = len(spin)
    fig = go.Figure()

    # 1. Center of Mass
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0],
        mode='markers',
        marker=dict(size=8, color='black', symbol='cross'),
        name='Center of Mass'
    ))

    # 2. Central Battery Box (Wireframe / Mesh)
    hx, hy, hz = box_half_extents
    fig.add_trace(go.Mesh3d(
        x=[-hx, -hx, hx, hx, -hx, -hx, hx, hx],
        y=[-hy, hy, hy, -hy, -hy, hy, hy, -hy],
        z=[-hz, -hz, -hz, -hz, hz, hz, hz, hz],
        i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
        j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
        k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
        opacity=0.25,
        color='orange',
        name='Battery Box',
        showlegend=True
    ))

    added_cw_legend = False
    added_ccw_legend = False

    for i in range(local_N):
        is_cw = spin[i] > 0
        color = 'blue' if is_cw else 'red'
        name = 'CW Rotor' if is_cw else 'CCW Rotor'

        showlegend = False
        if is_cw and not added_cw_legend:
            showlegend = True
            added_cw_legend = True
        elif not is_cw and not added_ccw_legend:
            showlegend = True
            added_ccw_legend = True

        fig.add_trace(go.Scatter3d(
            x=[0, r[0, i]], y=[0, r[1, i]], z=[0, r[2, i]],
            mode='lines',
            line=dict(color='gray', width=4),
            showlegend=False,
            hoverinfo='skip'
        ))

        fig.add_trace(go.Scatter3d(
            x=[r[0, i]], y=[r[1, i]], z=[r[2, i]],
            mode='markers',
            marker=dict(size=10, color=color),
            name=name,
            showlegend=showlegend
        ))

    vec_length = 0.08
    fig.add_trace(go.Cone(
        x=r[0, :] + u[0, :] * vec_length,
        y=r[1, :] + u[1, :] * vec_length,
        z=r[2, :] + u[2, :] * vec_length,
        u=u[0, :],
        v=u[1, :],
        w=u[2, :],
        sizemode="absolute",
        sizeref=vec_length * 0.6,
        showscale=False,
        colorscale=[[0, 'green'], [1, 'green']],
        name='Thrust Vector',
        showlegend=True,
        hoverinfo='skip'
    ))

    title_spin = ",".join(["+1" if s > 0 else "-1" for s in spin])

    fig.update_layout(
        title=f"Spin Pattern: [{title_spin}]<br>Wrench Score (sigma_min_W): {score:.4f}",
        scene=dict(
            xaxis_title='X [m]',
            yaxis_title='Y [m]',
            zaxis_title='Z [m]',
            aspectmode='data'
        ),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )

    fig.write_html(filepath)


# =============================================================================
# 6. Validation & Reporting
# =============================================================================
def validate_and_report(res_x, spin, f=None):
    analysis = analyze_configuration(res_x, spin)
    r, u = get_vectors(res_x)

    def output(msg):
        print(msg)
        if f:
            f.write(msg + "\n")

    output("\n--- INDEPENDENT VALIDATION ---")
    r_max = np.max(np.linalg.norm(r, axis=0))
    bounds_ok = r_max <= BOUND + 1e-5
    output(f"Rotor positions within radial bound (<={BOUND} m): {bounds_ok} (Max: {r_max:.4f} m)")

    u_norms = np.linalg.norm(u, axis=0)
    u_ok = np.allclose(u_norms, 1.0)
    output(f"Thrust vectors are unit vectors: {u_ok}")

    rank_F = int(np.sum(analysis["s_F"] > 1e-4))
    rank_W = int(np.sum(analysis["s_W"] > 1e-4))
    output(f"Force Matrix Rank: {rank_F} (Expected: 3)")
    output(f"Wrench Matrix Rank: {rank_W} (Expected: 6)")

    output(f"Force Singular Values (m/s^2/N): {np.round(analysis['s_F'], 4)}")
    output(f"Scaled Torque Singular Values:   {np.round(analysis['s_M'], 4)}")
    output(f"Combined Wrench Singular Values: {np.round(analysis['s_W'], 4)}")
    output(f"Composite Optimization Score:    {analysis['composite_score']:.4f}")
    output(
        f"Aero Wake Penalties -> Hardware: {analysis['aero_hw_penalty']:.4f}, "
        f"Stream-vs-Stream: {analysis['aero_stream_penalty']:.4f}, "
        f"Max Single Rotor Hit: {analysis['max_single_rotor_hit']:.4f} (Limit <= {MAX_SINGLE_ROTOR_HIT}), "
        f"Near-Field Excess: {analysis['nf_violation']:.6f} m"
    )
    output(f"Net Score (Composite - Aero):    {analysis['net_score']:.4f}")

    output(
        f"Minimum Physical Clearance: {analysis['min_clearance']:.6f} m "
        f"(Required: >= {d_clearance} m) -> OK: "
        f"{analysis['min_clearance'] >= d_clearance - 1e-5 or analysis['overlap_penalty'] < 1e-8}"
    )
    output(f"Strict 42-State Hardware & Hover Feasibility: {analysis['is_feasible']}")
    output("------------------------------\n")


class _SimpleResult:
    """Lightweight container to preserve the best in-progress solution on Ctrl+C."""
    def __init__(self, x):
        self.x = np.copy(x)
        self.fun = float('inf')
        self.success = False
        self.message = "Interrupted mid-run (recovered from generation callback)"


def _worker_init(n_rotors):
    """Initializes each worker process by loading cached Numba code before DE starts."""
    dummy_x = np.full(n_rotors * 5, 0.15)
    dummy_spin = np.ones(n_rotors)
    _ = objective_function(dummy_x, dummy_spin)


def preflight_seed_check(spin):
    print("\nPre-flight seed check:")
    any_feasible = False
    for pos_m, tilt_d, sw_s in SEED_CONFIGS:
        g = generate_cube_guess(spin, pos_mag=pos_m, tilt_deg=tilt_d, swirl_sign=sw_s)
        a = analyze_configuration(g, spin)
        any_feasible |= a["is_feasible"]
        print(
            f"  pos={pos_m:.3f} tilt={tilt_d:5.1f} swirl={sw_s:+.0f} | "
            f"nf={a['nf_violation']:.5f} overlap={a['overlap_penalty']:.2e} "
            f"aero_hw={a['aero_hw_penalty']:.3f} hover={a['hover_penalty']:.2f} "
            f"feasible={a['is_feasible']}"
        )
    if not any_feasible:
        print("  WARNING: no seed is feasible. DE will start with no feasible points.")
    return any_feasible


# =============================================================================
# 7. Main Execution Loop
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--maxiter', type=int, default=1000)
    parser.add_argument('--popsize', type=int, default=30)
    parser.add_argument('--fast', action='store_true', help='Force 1 run, maxiter=100, popsize=15 for fast testing')
    parser.add_argument('--workers', type=int, default=-1, help='Number of parallel workers (-1 uses all CPU cores)')
    parser.add_argument('--runs', type=int, default=10, help='Number of independent optimization runs to avoid local optima')
    parser.add_argument('--N', type=int, default=8, help='Number of rotors (if spin-pattern is not provided)')
    parser.add_argument('--spin-pattern', type=str, default=None, help='Comma separated spin pattern (e.g. 1,1,1,1,-1,-1,-1,-1). Overrides N.')
    parser.add_argument('--test-all-spins', action='store_true', help='Test all possible balanced spin combinations.')
    parser.add_argument('--num-spins', type=int, default=1, help='Number of top probable spin configurations to test. Default is 1.')
    parser.add_argument('--plot', action='store_true', help='Generate and save 3D plots of the finalized configurations.')
    parser.add_argument('--no-polish', action='store_true', help='Skip post-DE local Powell refinement.')
    args = parser.parse_args()

    if args.spin_pattern:
        spins_list = [float(x.strip()) for x in args.spin_pattern.split(',')]
        N = len(spins_list)
        combs = [np.array(spins_list)]
    else:
        N = args.N
        all_combs = []
        for pos_indices in combinations(range(N), N // 2):
            spin = np.full(N, -1.0)
            spin[list(pos_indices)] = 1.0
            all_combs.append(spin)

        if N == 8:
            curated = [
                np.array([ 1., -1.,  1., -1.,  1., -1.,  1., -1.]),  # Alternating
                np.array([ 1.,  1., -1., -1.,  1.,  1., -1., -1.]),  # Pairs
                np.array([ 1.,  1.,  1.,  1., -1., -1., -1., -1.]),  # Halves
                np.array([ 1., -1., -1.,  1.,  1., -1., -1.,  1.]),  # Mirrored
                np.array([ 1., -1.,  1.,  1., -1.,  1., -1., -1.]),  # Offset Alternating 1
                np.array([-1.,  1., -1., -1.,  1., -1.,  1.,  1.]),  # Offset Alternating 2
                np.array([ 1.,  1., -1.,  1., -1., -1.,  1., -1.]),  # Custom Symmetrical 1
                np.array([-1., -1.,  1., -1.,  1.,  1., -1.,  1.])   # Custom Symmetrical 2
            ]

            combs = []
            for c in curated:
                for idx, ac in enumerate(all_combs):
                    if np.array_equal(c, ac):
                        combs.append(ac)
                        all_combs.pop(idx)
                        break
            combs.extend(all_combs)
        else:
            combs = all_combs

        if not args.test_all_spins:
            num_to_test = max(1, min(args.num_spins, len(combs)))
            combs = combs[:num_to_test]

    if args.fast:
        num_runs = 1
        args.maxiter = min(args.maxiter, 100)
        args.popsize = min(args.popsize, 15)
    else:
        num_runs = args.runs

    # 1. Pre-compile and write Numba cache to disk in the main process first
    print("Warming up and caching Numba JIT compilation in main process...")
    dummy_x = np.full(N * 5, 0.15)
    dummy_spin = np.ones(N)
    _ = objective_function(dummy_x, dummy_spin)
    print("Numba JIT cache ready.")

    # 2. Create ONE persistent multiprocessing Pool across all runs so workers never respawn mid-run
    n_procs = None if args.workers == -1 else args.workers
    pool = None
    if args.workers != 1:
        cpu_count = os.cpu_count() if n_procs is None else n_procs
        print(f"Starting persistent multiprocessing Pool with {cpu_count} workers...")
        pool = multiprocessing.Pool(processes=n_procs, initializer=_worker_init, initargs=(N,))

    print(f"Testing {len(combs)} spin configuration(s).")

    overall_best_net = float('-inf')
    overall_best_spin = None
    overall_best_res = None

    results_per_spin = []
    start_time = time.time()

    spin = None
    spin_best_res = None
    least_bad_res = None

    try:
        for c_idx, spin in enumerate(combs):
            if len(combs) > 1:
                print(f"\n=== Testing Spin Combination {c_idx+1}/{len(combs)}: {spin} ===")
            else:
                print(f"Testing canonical spin combination: {spin}")
            preflight_seed_check(spin)
            print(f"Performing {num_runs} independent optimization run(s) for this spin...")

            spin_best_net = float('-inf')
            spin_best_composite = float('-inf')
            spin_best_score = float('-inf')
            spin_best_res = None

            least_bad_penalty = float('inf')
            least_bad_res = None
            least_bad_score = float('-inf')
            least_bad_composite = float('-inf')

            bounds = []
            for _ in range(N):
                bounds.extend([
                    (0.08, BOUND), (-np.pi, np.pi), (0.0, np.pi),
                    (0.0, np.pi), (-np.pi, np.pi)
                ])

            for i in range(num_runs):
                print(f"--- Optimization Run {i+1} / {num_runs} ---")
                LIVE_BEST_X = None

                def solve_wrapper():
                    if N == 8:
                        dim = N * 5
                        num_pop = args.popsize * dim
                        rng = np.random.default_rng()

                        sampler = qmc.LatinHypercube(d=dim, seed=rng)
                        sample = sampler.random(n=num_pop)

                        b_min = np.array([b[0] for b in bounds])
                        b_max = np.array([b[1] for b in bounds])
                        init_pop = b_min + sample * (b_max - b_min)

                        def random_seed_config():
                            # Keep pos_mag <= 0.144 so sqrt(3)*pos_mag stays within BOUND (0.25m)
                            return (
                                rng.uniform(0.118, 0.144),
                                rng.uniform(45.0, 65.0),
                                rng.choice([-1.0, 1.0])
                            )

                        # Build a fresh pool of 24 strictly feasible random seeds per run
                        seeds = []
                        max_attempts = 200
                        attempts = 0
                        while len(seeds) < 24 and attempts < max_attempts:
                            attempts += 1
                            candidate = generate_cube_guess(spin, *random_seed_config())
                            if analyze_configuration(candidate, spin)["is_feasible"]:
                                seeds.append(candidate)

                        # Fallback to SEED_CONFIGS only if random sampling didn't find enough
                        if not seeds:
                            seeds = [generate_cube_guess(spin, pm, td, sw) for pm, td, sw in SEED_CONFIGS]

                        # Scale noise properly: 5mm for r_mag, ~4-8 deg for angles (in radians)
                        noise_sigma = np.tile([0.005, 0.07, 0.07, 0.12, 0.15], N)

                        # Fill 60% of init_pop with noisy variants of our feasible seeds
                        # so DE difference vectors (x_r1 - x_r2) don't stall for 600 iterations
                        num_seeded_slots = int(0.60 * num_pop)
                        for slot in range(num_seeded_slots):
                            base_seed = seeds[slot % len(seeds)]
                            if slot < len(seeds):
                                # Small jitter on the base seeds so no two runs ever share an identical point
                                jitter = rng.normal(0.0, noise_sigma * 0.2)
                                init_pop[slot] = np.clip(base_seed + jitter, b_min, b_max)
                            else:
                                noise = rng.normal(0.0, noise_sigma)
                                init_pop[slot] = np.clip(base_seed + noise, b_min, b_max)

                        init_param = init_pop
                    else:
                        init_param = 'latinhypercube'

                    return differential_evolution(
                        objective_function,
                        bounds,
                        args=(spin,),
                        maxiter=args.maxiter,
                        popsize=args.popsize,
                        mutation=(0.3, 0.9),      # Tighter step scale to stay inside feasible corridor
                        recombination=0.5,        # Perturb ~20/40 vars per trial instead of 32/40
                        init=init_param,
                        callback=de_callback,
                        disp=True,
                        polish=False,
                        updating='deferred' if pool is not None else 'immediate',
                        workers=pool.map if pool is not None else 1
                    )

                res = solve_wrapper()

                # Local Derivative-Free Powell Refinement
                if not args.no_polish:
                    print("  Running local Powell refinement pass...")
                    polished = minimize(
                        objective_function,
                        res.x,
                        args=(spin,),
                        method='Powell',
                        bounds=bounds,
                        options={'maxiter': 1500 if not args.fast else 300, 'ftol': 1e-5}
                    )
                    if polished.fun < res.fun:
                        res.x = np.copy(polished.x)
                        res.fun = float(polished.fun)

                analysis = analyze_configuration(res.x, spin)

                print(f"  Optimizer Success: {res.success} ({res.message})")
                print(
                    f"  Wrench: {analysis['sigma_min_W']:.4f} | "
                    f"Composite: {analysis['composite_score']:.4f} | "
                    f"Aero (HW: {analysis['aero_hw_penalty']:.4f}, Stream: {analysis['aero_stream_penalty']:.4f}, "
                    f"MaxHit: {analysis['max_single_rotor_hit']:.4f}, NF: {analysis['nf_violation']:.5f}) | "
                    f"Feasible: {analysis['is_feasible']}"
                )
                if not analysis['is_feasible']:
                    print(
                        f"    Hard Violations -> Overlap: {analysis['overlap_penalty']:.2e}, "
                        f"COM: {analysis['com_penalty']:.2e}, "
                        f"Rank: {analysis['rank_violation']:.2f}, Hover: {analysis['hover_penalty']:.2f}, "
                        f"RotorHit: {analysis['rotor_hit_violation']:.4f}, NF: {analysis['nf_violation']:.5f}"
                    )

                if analysis['is_feasible'] and analysis['net_score'] > spin_best_net:
                    spin_best_net = analysis['net_score']
                    spin_best_composite = analysis['composite_score']
                    spin_best_score = analysis['sigma_min_W']
                    spin_best_res = res

                if analysis['is_feasible'] and analysis['net_score'] > overall_best_net:
                    overall_best_net = analysis['net_score']
                    overall_best_spin = spin
                    overall_best_res = res

                if not analysis['is_feasible']:
                    total_penalty = (
                        analysis['overlap_penalty'] * 50.0 +
                        analysis['com_penalty'] * 20.0 +
                        analysis['rank_violation'] * 1.0 +
                        analysis['hover_penalty'] * 2.0 +
                        analysis['rotor_hit_violation'] * 25.0 +
                        analysis['nf_violation'] * NF_WEIGHT +
                        analysis['aero_penalty']
                    )
                    if total_penalty < least_bad_penalty:
                        least_bad_penalty = total_penalty
                        least_bad_res = res
                        least_bad_score = analysis['sigma_min_W']
                        least_bad_composite = analysis['composite_score']

            if spin_best_res is not None:
                results_per_spin.append({
                    'spin': spin,
                    'score': spin_best_score,
                    'composite_score': spin_best_composite,
                    'res': spin_best_res,
                    'feasible': True
                })
            elif least_bad_res is not None:
                results_per_spin.append({
                    'spin': spin,
                    'score': least_bad_score,
                    'composite_score': least_bad_composite,
                    'res': least_bad_res,
                    'feasible': False
                })

        print(f"\nOptimization finished normally in {time.time() - start_time:.2f} seconds.")
    except KeyboardInterrupt:
        print(f"\n\nOptimization INTERRUPTED by user after {time.time() - start_time:.2f} seconds.")
        print("Saving partial results completed up to this point...")
        if spin_best_res is None and least_bad_res is None and LIVE_BEST_X is not None and spin is not None:
            recovered_res = _SimpleResult(LIVE_BEST_X)
            recovered_analysis = analyze_configuration(LIVE_BEST_X, spin)
            if recovered_analysis['is_feasible']:
                spin_best_res = recovered_res
                spin_best_score = recovered_analysis['sigma_min_W']
                spin_best_composite = recovered_analysis['composite_score']
                if recovered_analysis['net_score'] > overall_best_net:
                    overall_best_net = recovered_analysis['net_score']
                    overall_best_spin = spin
                    overall_best_res = recovered_res
            else:
                least_bad_res = recovered_res
                least_bad_score = recovered_analysis['sigma_min_W']
                least_bad_composite = recovered_analysis['composite_score']

        if spin_best_res is not None:
            if not any(np.array_equal(r['spin'], spin) for r in results_per_spin):
                results_per_spin.append({
                    'spin': spin,
                    'score': spin_best_score,
                    'composite_score': spin_best_composite,
                    'res': spin_best_res,
                    'feasible': True
                })
        elif least_bad_res is not None:
            if not any(np.array_equal(r['spin'], spin) for r in results_per_spin):
                results_per_spin.append({
                    'spin': spin,
                    'score': least_bad_score,
                    'composite_score': least_bad_composite,
                    'res': least_bad_res,
                    'feasible': False
                })
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    # --- EXPORT RESULTS ---
    json_results = []
    with open('drone_opt_results.txt', 'w') as f:
        if results_per_spin:
            header = "\n" + "=" * 50 + "\nFINAL RESULTS FOR ALL TESTED SPINS\n" + "=" * 50
            print(header)
            f.write(header + "\n")

            for idx, result in enumerate(results_per_spin):
                is_best = (
                    overall_best_spin is not None and
                    np.array_equal(result['spin'], overall_best_spin)
                )
                msg = f"\n--- Result {idx+1}/{len(results_per_spin)} ---"
                if not result.get('feasible', True):
                    msg += " [INFEASIBLE]"
                print(msg)
                f.write(msg + "\n")

                for line in [
                    f"Spin Array: {result['spin']}",
                    f"Wrench Score (sigma_min_W): {result['score']:.4f}",
                    f"Composite Score: {result.get('composite_score', result['score']):.4f}"
                ]:
                    print(line)
                    f.write(line + "\n")

                if is_best and result.get('feasible', True):
                    msg = ">>> THIS IS THE OVERALL BEST CONFIGURATION <<<"
                    print(msg)
                    f.write(msg + "\n")

                r, u = get_vectors(result['res'].x)
                for label, arr in [("Positions (r):", r), ("Orientations (u):", u)]:
                    print(f"\n{label}\n{np.round(arr, 4)}")
                    f.write(f"\n{label}\n{np.round(arr, 4)}\n")

                validate_and_report(result['res'].x, result['spin'], f)

                json_results.append({
                    "is_overall_best": bool(is_best),
                    "feasible": bool(result.get('feasible', True)),
                    "spin": result['spin'].tolist(),
                    "wrench_score": float(result['score']),
                    "composite_score": float(result.get('composite_score', result['score'])),
                    "positions": r.tolist(),
                    "orientations": u.tolist(),
                    "raw_x": result['res'].x.tolist()
                })

                if args.plot:
                    spin_str = "_".join(["1" if s > 0 else "0" for s in result['spin']])
                    filepath = f"drone_opt_spin_{spin_str}.html"
                    plot_configuration(r, u, result['spin'], result['score'], filepath)
                    print(f"Saved interactive 3D plot to {filepath}")
        else:
            msg = "\nNo valid configuration found that strictly satisfied all physical constraints."
            print(msg)
            f.write(msg + "\n")

    if json_results:
        with open('drone_opt_results.json', 'w') as jf:
            json.dump(json_results, jf, indent=4)
        print("\nResults successfully exported to 'drone_opt_results.txt' and 'drone_opt_results.json'.")