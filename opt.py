# drone-optimizatio

import numpy as np   
from itertools import combinations   
from scipy.optimize import differential_evolution, NonlinearConstraint, linprog 
import time   
import argparse   
from numba import njit 
import sys   
import json  
import os  
   
# =============================================================================   
# 1. Hardware Parameters & Constants (Defaults)   
# =============================================================================   
N = 8   
c_tau = 0.02   
   
L_char = 0.25    
BOUND = 0.25   
   
D_prop = 0.127   
H_prop = 0.01   
D_motor = 0.05   
H_motor = 0.04   
   
m_prop = 0.02   # Mass of propeller (e.g. 20g)   
m_motor = 0.08  # Mass of motor (e.g. 80g)   
m_core = 1.0    # Core Mass (e.g. 1kg battery + logic board) 
rho_arm = 0.06  # Linear mass density of arm (e.g. 10mm carbon tube, kg/m)
   
d_clearance = 0.01   
COM_TOLERANCE = 0.05   
CONSTRAINT_TOLERANCE = 1e-3 
  
# Battery Box dimensions  
box_dims = np.array([0.10, 0.06, 0.08])
box_half_extents = box_dims / 2.0  
  
# Aerodynamic Air Column Distances  
L_exhaust = 0.25 # Downwash column length in meters (-u)  
L_intake = 0.25  # Intake suction column length in meters (+u). Now symmetric for reverse thrust.
   
# =============================================================================   
# 2. Geometry & Math Helpers   
# =============================================================================   
@njit(fastmath=True)
def dot3(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

@njit(fastmath=True)
def cross3(a, b):
    return np.array([
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0]
    ])

@njit 
def proj_radius(u, R, H, v):   
    udotv = dot3(u, v)   
    c3 = cross3(u, v)
    cross_mag = np.sqrt(c3[0]*c3[0] + c3[1]*c3[1] + c3[2]*c3[2])   
    return (H / 2.0) * abs(udotv) + R * cross_mag   
 
@njit 
def cylinder_clearance_SAT(p1, u1, R1, H1, p2, u2, R2, H2):   
    """   
    Returns a conservative lower bound on the clearance (distance) between two cylinders.   
    If the returned clearance > 0, they are definitely separated.   
    Uses Separating Axis Theorem (SAT) on 3 candidate axes:    
    u1, u2, and the vector between the closest points on their segment axes.   
    This safely handles flat-ended cylinders (like thin propellers).   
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
        dist_v_cross = -float('inf')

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
        if sN < -sD * (H1/2):   
            sN = -sD * (H1/2)   
            tN = e + b * (-H1/2)   
            tD = c   
        elif sN > sD * (H1/2):   
            sN = sD * (H1/2)   
            tN = e + b * (H1/2)   
            tD = c   
               
    if tN < -tD * (H2/2):   
        tN = -tD * (H2/2)   
        if -d + b * (-H2/2) < -a * (H1/2): sN = -sD * (H1/2)   
        elif -d + b * (-H2/2) > a * (H1/2): sN = sD * (H1/2)   
        else: sN = -d + b * (-H2/2); sD = a   
    elif tN > tD * (H2/2):   
        tN = tD * (H2/2)   
        if -d + b * (H2/2) < -a * (H1/2): sN = -sD * (H1/2)   
        elif -d + b * (H2/2) > a * (H1/2): sN = sD * (H1/2)   
        else: sN = -d + b * (H2/2); sD = a   
           
    sc = sN / sD if sD != 0 else 0.0   
    tc = tN / tD if tD != 0 else 0.0   
       
    sc = min(max(sc, -H1/2), H1/2) 
    tc = min(max(tc, -H2/2), H2/2) 
       
    closest_p1 = p1 + sc * u1   
    closest_p2 = p2 + tc * u2   
    dP = closest_p2 - closest_p1   
       
    dP_norm = np.linalg.norm(dP)   
    if dP_norm > 1e-8:   
        v3 = dP / dP_norm   
        r1_v3 = proj_radius(u1, R1, H1, v3)   
        r2_v3 = proj_radius(u2, R2, H2, v3)   
        dist_v3 = abs(dot3(w0, v3)) - (r1_v3 + r2_v3)   
    else:   
        dist_v3 = -float('inf')   
           
    return max(dist_u1, dist_u2, dist_v_cross, dist_v3)   
  
@njit 
def dist_point_to_aabb(p, half_extents):  
    """  
    Returns the exact Euclidean distance from point `p` to the surface   
    of an AABB centered at the origin with given `half_extents`.  
    If `p` is inside the AABB, returns a negative value indicating depth.  
    """  
    # Vector from center to point, mirrored to positive quadrant  
    d = np.abs(p) - half_extents  
      
    # If strictly inside, return distance to the closest surface (max negative value)  
    if np.all(d < 0):  
        return np.max(d)  
          
    # Otherwise, return distance to the outside corner/edge  
    return np.linalg.norm(np.maximum(d, 0.0))  
 
@njit 
def segment_aabb_distance(p0, p1, half_extents): 
    """ 
    Computes the shortest distance between a line segment (p0 to p1) and an AABB. 
    Returns negative distance if the segment intersects the AABB. 
    We do this by sampling the segment. (A true analytic segment-AABB is complex,  
    but for our optimizer 10 points along the segment is extremely fast and accurate enough). 
    """ 
    min_dist = float('inf') 
    num_samples = 10 
     
    # Check 10 points along the line segment 
    for i in range(num_samples): 
        t = i / (num_samples - 1.0) 
        pt = p0 + t * (p1 - p0) 
        d = dist_point_to_aabb(pt, half_extents) 
        if d < min_dist: 
            min_dist = d 
             
    return min_dist 
  
@njit 
def ray_intersect_aabb(ro, rd, half_extents):  
    """  
    Slab method for Ray-AABB intersection.  
    Returns (hit, t_min, t_max) where t is the distance along the ray.  
    """  
    epsilon = 1e-8  
      
    # Calculate inverse directions safely  
    inv_rd = np.zeros_like(rd)  
    for i in range(3):  
        if abs(rd[i]) < epsilon:  
            # We use 1e10 instead of float('inf') to prevent 0.0 * inf = NaN  
            # if the ray origin is exactly flush with the AABB boundary  
            inv_rd[i] = 1e10 if rd[i] >= 0 else -1e10  
        else:  
            inv_rd[i] = 1.0 / rd[i]  
              
    t0 = (-half_extents - ro) * inv_rd  
    t1 = (half_extents - ro) * inv_rd  
      
    tmin = np.minimum(t0, t1)  
    tmax = np.maximum(t0, t1)  
      
    t_enter = np.max(tmin)  
    t_exit = np.min(tmax)  
      
    # Check if a valid intersection occurs, and make sure it's in front of the ray origin  
    if t_enter <= t_exit and t_exit > 0:  
        # If the origin is inside the box, t_enter is negative, so we clamp it to 0  
        t_enter_forward = max(t_enter, 0.0)  
        return True, t_enter_forward, t_exit  
          
    return False, 0.0, 0.0  
  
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
     
    # Calculate arm angle (azimuth in the xy plane) 
    # This matches the angle `theta` exactly when phi is not perfectly 0 or pi 
    # But just in case, we can just use theta directly for the arm angle in xy plane. 
    arm_angle = theta 
              
    # Beta is now the arm angle plus the offset  
    beta = arm_angle + beta_offset  
       
    u = np.array([   
        np.sin(alpha) * np.cos(beta),   
        np.sin(alpha) * np.sin(beta),   
        np.cos(alpha)   
    ])    
       
    return r, u   
   
# =============================================================================   
# 3. Model Analysis (Geometry, Wrench, Constraints)   
# =============================================================================   

_CACHE = {
    "x": None,
    "spin": None,
    "result": None
}

def analyze_configuration(x, spin):
    global _CACHE
    if _CACHE["x"] is not None and _CACHE["spin"] is not None:
        if np.array_equal(x, _CACHE["x"]) and np.array_equal(spin, _CACHE["spin"]):
            return _CACHE["result"]
            
    local_N = len(x) // 5

    r, u = get_vectors(x)   
       
    # Pre-calculate Arm geometry (needed for mass and collisions)
    # An arm connects (0,0,0) to r[:, i]. We represent it as a cylinder.
    # Center of the arm cylinder is r/2.
    # Axis u_arm is r normalized.
    # Height H_arm is norm(r).
    # Radius is 0.01 (10mm).
    R_arm = 0.01
    p_arm = r / 2.0
    H_arm = np.linalg.norm(r, axis=0)
    u_arm = np.zeros_like(r)
    for i in range(local_N):
        if H_arm[i] > 1e-8:
            u_arm[:, i] = r[:, i] / H_arm[i]

    # True COM check 
    # m_core is located at (0,0,0) 
    # rotors (m_prop + m_motor) are located at r[:, i] 
    # arms (m_arm_i) are located at r[:, i] / 2
    m_rotor = m_prop + m_motor 
    m_arm_i = rho_arm * H_arm
    total_mass = m_core + local_N * m_rotor + np.sum(m_arm_i)
     
    # Vectorized COM calculation 
    r_sum_rotor = np.sum(r * m_rotor, axis=1) 
    r_sum_arm = np.sum((r / 2.0) * m_arm_i, axis=1)
    com_vector = (r_sum_rotor + r_sum_arm) / total_mass 
    com_dist = np.linalg.norm(com_vector) 
     
    com_penalty = 0.0 
    if com_dist > COM_TOLERANCE: 
        com_penalty = com_dist - COM_TOLERANCE 
 
    A_F = u    
     
    # Vectorized torque calculation about the true COM 
    r_rel = r - com_vector[:, np.newaxis] 
    A_M = np.cross(r_rel, u, axis=0) - (spin * c_tau * u) 
           
    A_M_scaled = A_M / L_char   
    A_W = np.vstack((A_F, A_M_scaled))    
       
    try:   
        s_F = np.linalg.svd(A_F, compute_uv=False)   
        s_W = np.linalg.svd(A_W, compute_uv=False)   
        sigma_max_W = s_W[0] 
        sigma_min_W = s_W[-1]   
        sigma_min_F = s_F[-1]   
    except:   
        s_F = np.zeros(3)   
        s_W = np.zeros(6)   
        sigma_max_W = 0.0 
        sigma_min_W = 0.0   
        sigma_min_F = 0.0   
       
    min_clearance = float('inf')   
    overlap_penalty = 0.0   
    aero_penalty = 0.0  
       
    # r represents the Center of Gravity (CG) of the combined motor-propeller assembly   
    # We calculate offsets from the CG to the centers of the propeller and motor cylinders   
    D_centers = (H_prop/2) + (H_motor/2)   
    offset_prop = (m_motor / (m_prop + m_motor)) * D_centers   
    offset_motor = (m_prop / (m_prop + m_motor)) * D_centers   
       
    p_prop = r + offset_prop * u   
    p_motor = r - offset_motor * u   
              
    # Pre-calculate Aerodynamic Cylinders  
    # Intake cylinder travels from propeller disc outwards in +u direction  
    p_int = p_prop + (L_intake / 2.0) * u  
    u_int = u  

    # Exhaust is modeled as two stacked cylinders to represent Vena Contracta (downwash contraction)
    # 1) Near-field cylinder: from disc to 1 diameter below, full width
    L_exh_near = min(D_prop, L_exhaust)
    R_exh_near = D_prop / 2.0
    p_exh_near = p_prop - (L_exh_near / 2.0) * u
    u_exh_near = -u

    # 2) Far-field cylinder: from end of near-field to L_exhaust, narrowed width
    L_exh_far = max(0.0, L_exhaust - L_exh_near)
    R_exh_far = D_prop / (2.0 * np.sqrt(2))
    p_exh_far = p_prop - L_exh_near * u - (L_exh_far / 2.0) * u
    u_exh_far = -u
       
    for i in range(local_N):   
        for j in range(i+1, local_N):   
            # Prop-Prop   
            margin_pp = cylinder_clearance_SAT(p_prop[:, i], u[:, i], D_prop/2, H_prop, p_prop[:, j], u[:, j], D_prop/2, H_prop) - d_clearance   
            min_clearance = min(min_clearance, margin_pp + d_clearance)   
            if margin_pp < 0: overlap_penalty += -margin_pp   
               
            # Prop-Motor   
            margin_pm = cylinder_clearance_SAT(p_prop[:, i], u[:, i], D_prop/2, H_prop, p_motor[:, j], u[:, j], D_motor/2, H_motor) - d_clearance   
            min_clearance = min(min_clearance, margin_pm + d_clearance)   
            if margin_pm < 0: overlap_penalty += -margin_pm   
               
            # Motor-Prop   
            margin_mp = cylinder_clearance_SAT(p_motor[:, i], u[:, i], D_motor/2, H_motor, p_prop[:, j], u[:, j], D_prop/2, H_prop) - d_clearance   
            min_clearance = min(min_clearance, margin_mp + d_clearance)   
            if margin_mp < 0: overlap_penalty += -margin_mp   
               
            # Motor-Motor   
            margin_mm = cylinder_clearance_SAT(p_motor[:, i], u[:, i], D_motor/2, H_motor, p_motor[:, j], u[:, j], D_motor/2, H_motor) - d_clearance   
            min_clearance = min(min_clearance, margin_mm + d_clearance)   
            if margin_mm < 0: overlap_penalty += -margin_mm   
              
            # Arm-Arm collisions outside of the central hub 
            # Since all arms start at origin, they overlap at the center.  
            # We test the arm segments that lie outside a central hub radius. 
            R_hub = 0.05 
            if H_arm[i] > R_hub and H_arm[j] > R_hub: 
                L_i = H_arm[i] - R_hub 
                L_j = H_arm[j] - R_hub 
                 
                # The center of the new shortened cylinder segment 
                p_arm_i_exposed = u_arm[:, i] * (R_hub + L_i/2.0) 
                p_arm_j_exposed = u_arm[:, j] * (R_hub + L_j/2.0) 
                 
                margin_aa = cylinder_clearance_SAT(p_arm_i_exposed, u_arm[:, i], R_arm, L_i, p_arm_j_exposed, u_arm[:, j], R_arm, L_j) - d_clearance 
                min_clearance = min(min_clearance, margin_aa + d_clearance) 
                if margin_aa < 0: overlap_penalty += -margin_aa 
               
        # Check collision with Central Battery Body using segment-AABB distances 
        # Propeller cylinder vs Battery Box 
        prop_p0 = p_prop[:, i] - (H_prop / 2.0) * u[:, i] 
        prop_p1 = p_prop[:, i] + (H_prop / 2.0) * u[:, i] 
        dist_prop_box = segment_aabb_distance(prop_p0, prop_p1, box_half_extents) 
        margin_pb = dist_prop_box - (D_prop / 2.0) - d_clearance  
        min_clearance = min(min_clearance, margin_pb + d_clearance)  
        if margin_pb < 0: overlap_penalty += -margin_pb  
          
        # Motor cylinder vs Battery Box 
        motor_p0 = p_motor[:, i] - (H_motor / 2.0) * u[:, i] 
        motor_p1 = p_motor[:, i] + (H_motor / 2.0) * u[:, i] 
        dist_motor_box = segment_aabb_distance(motor_p0, motor_p1, box_half_extents) 
        margin_mb = dist_motor_box - (D_motor / 2.0) - d_clearance  
        min_clearance = min(min_clearance, margin_mb + d_clearance)  
        if margin_mb < 0: overlap_penalty += -margin_mb  
          
        # Structural Arm vs Battery Box  
        # The arm originates at (0,0,0) inside the box and must exit it.  
        # Since the box is convex, a straight arm originating from the center cannot exit and re-enter. 
        # The AABB check on the motor ensures the endpoint is outside. 
        # Sampling points outside the box causes false penalties because the arm connects to the box. 
        # We can just verify the motor is far enough out. 
        hit_arm, t_arm_enter, t_arm_exit = ray_intersect_aabb(np.zeros(3), u_arm[:, i], box_half_extents)  
        if hit_arm and H_arm[i] < t_arm_exit: 
            # Arm doesn't even exit the box, this is a major overlap. 
            overlap_penalty += (t_arm_exit - H_arm[i]) 
          
        # Thrust Occlusion (Exhaust -u) 
        # Checking cylinder against AABB using continuous ray intersection
        # The ray starts at propeller, goes in -u direction.
        hit_exh, t_exh_enter, t_exh_exit = ray_intersect_aabb(p_prop[:, i], -u[:, i], box_half_extents + (D_prop / 2.0))
        if hit_exh and t_exh_enter < L_exhaust:
            aero_penalty += (L_exhaust - t_exh_enter) * 10.0 
              
        # Thrust Occlusion (Intake +u)  
        hit_int, t_int_enter, t_int_exit = ray_intersect_aabb(p_prop[:, i], u[:, i], box_half_extents + (D_prop / 2.0))
        if hit_int and t_int_enter < L_intake:
            aero_penalty += (L_intake - t_int_enter) * 10.0 
               
        # Arm intra-drone component collisions  
        for j in range(local_N):  
            # A rotor/motor can't hit its OWN arm (SAT handles it, but mathematically they are attached).  
            # We skip self-arm checks to avoid false positive penalties at the attachment point.  
            if i == j: continue  
              
            # Arm-Prop  
            margin_ap = cylinder_clearance_SAT(p_arm[:, i], u_arm[:, i], R_arm, H_arm[i], p_prop[:, j], u[:, j], D_prop/2, H_prop) - d_clearance  
            min_clearance = min(min_clearance, margin_ap + d_clearance)  
            if margin_ap < 0: overlap_penalty += -margin_ap  
              
            # Arm-Motor  
            margin_am = cylinder_clearance_SAT(p_arm[:, i], u_arm[:, i], R_arm, H_arm[i], p_motor[:, j], u[:, j], D_motor/2, H_motor) - d_clearance  
            min_clearance = min(min_clearance, margin_am + d_clearance)  
            if margin_am < 0: overlap_penalty += -margin_am  
              
        # Aerodynamic intra-drone component collisions  
        # We test the air columns of rotor i against the hardware of rotor j  
        for j in range(local_N):  
            if i == j: continue # Exclude self  
              
            # Helper to calculate quadratic distance decay penalty  
            def dist_decay_penalty(margin, origin, target, length):  
                if margin >= 0: return 0.0  
                dist_to_hit = np.linalg.norm(target - origin)  
                decay_factor = max(0.0, 1.0 - (dist_to_hit / length))**2 
                return (-margin) * decay_factor  
  
            # Exhaust hitting j hardware (check both near and far, take max penalty)
            # Prop
            margin_exh_prop_near = cylinder_clearance_SAT(p_exh_near[:, i], u_exh_near[:, i], R_exh_near, L_exh_near, p_prop[:, j], u[:, j], D_prop/2, H_prop)
            margin_exh_prop_far = cylinder_clearance_SAT(p_exh_far[:, i], u_exh_far[:, i], R_exh_far, L_exh_far, p_prop[:, j], u[:, j], D_prop/2, H_prop) if L_exh_far > 0 else 0.0
            pen_prop = max(dist_decay_penalty(margin_exh_prop_near, p_prop[:, i], p_prop[:, j], L_exhaust),
                           dist_decay_penalty(margin_exh_prop_far, p_prop[:, i], p_prop[:, j], L_exhaust))
            aero_penalty += pen_prop

            # Motor
            margin_exh_mot_near = cylinder_clearance_SAT(p_exh_near[:, i], u_exh_near[:, i], R_exh_near, L_exh_near, p_motor[:, j], u[:, j], D_motor/2, H_motor)
            margin_exh_mot_far = cylinder_clearance_SAT(p_exh_far[:, i], u_exh_far[:, i], R_exh_far, L_exh_far, p_motor[:, j], u[:, j], D_motor/2, H_motor) if L_exh_far > 0 else 0.0
            pen_mot = max(dist_decay_penalty(margin_exh_mot_near, p_prop[:, i], p_motor[:, j], L_exhaust),
                          dist_decay_penalty(margin_exh_mot_far, p_prop[:, i], p_motor[:, j], L_exhaust))
            aero_penalty += pen_mot
              
            # To get accurate distance to the arm, use point-to-line segment shortest distance
            # Arm j connects origin (0,0,0) to motor j (r[:, j])
            # For exhaust, use p_prop to find the closest point along the arm to the exhaust origin
            t_exh = np.dot(p_prop[:, i], u_arm[:, j])
            t_exh = max(0.0, min(t_exh, H_arm[j]))
            closest_arm_pt_exh = t_exh * u_arm[:, j]
            
            # Arm
            margin_exh_arm_near = cylinder_clearance_SAT(p_exh_near[:, i], u_exh_near[:, i], R_exh_near, L_exh_near, p_arm[:, j], u_arm[:, j], R_arm, H_arm[j])
            margin_exh_arm_far = cylinder_clearance_SAT(p_exh_far[:, i], u_exh_far[:, i], R_exh_far, L_exh_far, p_arm[:, j], u_arm[:, j], R_arm, H_arm[j]) if L_exh_far > 0 else 0.0
            pen_arm = max(dist_decay_penalty(margin_exh_arm_near, p_prop[:, i], closest_arm_pt_exh, L_exhaust),
                          dist_decay_penalty(margin_exh_arm_far, p_prop[:, i], closest_arm_pt_exh, L_exhaust))
            aero_penalty += pen_arm
              
            # Intake hitting j hardware  
            margin_int_prop = cylinder_clearance_SAT(p_int[:, i], u_int[:, i], D_prop/2, L_intake, p_prop[:, j], u[:, j], D_prop/2, H_prop)  
            aero_penalty += dist_decay_penalty(margin_int_prop, p_prop[:, i], p_prop[:, j], L_intake)  
              
            margin_int_mot = cylinder_clearance_SAT(p_int[:, i], u_int[:, i], D_prop/2, L_intake, p_motor[:, j], u[:, j], D_motor/2, H_motor)  
            aero_penalty += dist_decay_penalty(margin_int_mot, p_prop[:, i], p_motor[:, j], L_intake)  
              
            t_int = np.dot(p_prop[:, i], u_arm[:, j])
            t_int = max(0.0, min(t_int, H_arm[j]))
            closest_arm_pt_int = t_int * u_arm[:, j]
            
            margin_int_arm = cylinder_clearance_SAT(p_int[:, i], u_int[:, i], D_prop/2, L_intake, p_arm[:, j], u_arm[:, j], R_arm, H_arm[j])  
            aero_penalty += dist_decay_penalty(margin_int_arm, p_prop[:, i], closest_arm_pt_int, L_intake)  
 
            aero_buffer = 0.035

            # Helper to calculate aerodynamic stream vs stream penalty
            def aero_stream_penalty(margin, d):
                penetration = -margin - aero_buffer
                if penetration > 0:
                    return (penetration**2) * (1.0 - 0.5 * d)
                return 0.0

            # Helper to check two exhausts (which are now split into near/far) against each other
            def check_split_exhaust(p_A_near, u_A_near, R_A_near, L_A_near, p_A_far, u_A_far, R_A_far, L_A_far,
                                    p_B_near, u_B_near, R_B_near, L_B_near, p_B_far, u_B_far, R_B_far, L_B_far, d_factor):
                penalties = []
                # near vs near
                penalties.append(aero_stream_penalty(cylinder_clearance_SAT(p_A_near, u_A_near, R_A_near, L_A_near, p_B_near, u_B_near, R_B_near, L_B_near), d_factor))
                # near vs far
                if L_B_far > 0:
                    penalties.append(aero_stream_penalty(cylinder_clearance_SAT(p_A_near, u_A_near, R_A_near, L_A_near, p_B_far, u_B_far, R_B_far, L_B_far), d_factor))
                # far vs near
                if L_A_far > 0:
                    penalties.append(aero_stream_penalty(cylinder_clearance_SAT(p_A_far, u_A_far, R_A_far, L_A_far, p_B_near, u_B_near, R_B_near, L_B_near), d_factor))
                # far vs far
                if L_A_far > 0 and L_B_far > 0:
                    penalties.append(aero_stream_penalty(cylinder_clearance_SAT(p_A_far, u_A_far, R_A_far, L_A_far, p_B_far, u_B_far, R_B_far, L_B_far), d_factor))
                return max(penalties) if penalties else 0.0

            # Helper to check a split exhaust against a single intake
            def check_split_vs_single(p_exh_n, u_exh_n, R_exh_n, L_exh_n, p_exh_f, u_exh_f, R_exh_f, L_exh_f,
                                      p_intake, u_intake, R_intake, L_intake, d_factor):
                pen1 = aero_stream_penalty(cylinder_clearance_SAT(p_exh_n, u_exh_n, R_exh_n, L_exh_n, p_intake, u_intake, R_intake, L_intake), d_factor)
                pen2 = aero_stream_penalty(cylinder_clearance_SAT(p_exh_f, u_exh_f, R_exh_f, L_exh_f, p_intake, u_intake, R_intake, L_intake), d_factor) if L_exh_f > 0 else 0.0
                return max(pen1, pen2)

            # Exhaust vs Exhaust 
            d_align = dot3(u[:, i], u[:, j])
            aero_penalty += check_split_exhaust(
                p_exh_near[:, i], u_exh_near[:, i], R_exh_near, L_exh_near, p_exh_far[:, i], u_exh_far[:, i], R_exh_far, L_exh_far,
                p_exh_near[:, j], u_exh_near[:, j], R_exh_near, L_exh_near, p_exh_far[:, j], u_exh_far[:, j], R_exh_far, L_exh_far,
                d_align
            )
                 
            # Intake vs Intake 
            margin_int_int = cylinder_clearance_SAT(p_int[:, i], u_int[:, i], D_prop/2, L_intake, p_int[:, j], u_int[:, j], D_prop/2, L_intake) 
            aero_penalty += aero_stream_penalty(margin_int_int, d_align)
                 
            # Exhaust vs Intake 
            d_cross = -dot3(u[:, i], u[:, j])
            aero_penalty += check_split_vs_single(
                p_exh_near[:, i], u_exh_near[:, i], R_exh_near, L_exh_near, p_exh_far[:, i], u_exh_far[:, i], R_exh_far, L_exh_far,
                p_int[:, j], u_int[:, j], D_prop/2, L_intake, d_cross
            )
             
            # Intake vs Exhaust (j's exhaust vs i's intake) 
            aero_penalty += check_split_vs_single(
                p_exh_near[:, j], u_exh_near[:, j], R_exh_near, L_exh_near, p_exh_far[:, j], u_exh_far[:, j], R_exh_far, L_exh_far,
                p_int[:, i], u_int[:, i], D_prop/2, L_intake, d_cross
            )
  
    kappa_max = 100.0 
    if sigma_min_W > 1e-6: 
        kappa = sigma_max_W / sigma_min_W 
        rank_violation = max(0.0, kappa - kappa_max) 
    else: 
        # If singular value is basically 0, condition number is infinite 
        rank_violation = 1000.0
               
    # 6-DOF Flight Authority Check 
    # Can the rotors produce basic flight maneuvers (omnidirectional hover + directional torques) 
    # within realistic thrust bounds? We solve: A_W * T = W_req, -T_rev <= T <= T_fwd
    hover_penalty = 0.0
    
    T_max_fwd = 15.0
    T_max_rev = 10.0
    
    g = 9.81 
    mg = total_mass * g
    
    hover_req = np.array([0, 0, mg, 0, 0, 0]) 
    inverted_hover_req = np.array([0, 0, -mg, 0, 0, 0])
     
    # Test hover plus basic pitch/roll/yaw torques (scaled by 1/L_char since A_W is scaled) 
    torque_mag = 1.0 / L_char 
    W_tests = [ 
        hover_req, 
        hover_req + np.array([0, 0, 0, torque_mag, 0, 0]),  # +x torque 
        hover_req + np.array([0, 0, 0, -torque_mag, 0, 0]), # -x torque 
        hover_req + np.array([0, 0, 0, 0, torque_mag, 0]),  # +y torque 
        hover_req + np.array([0, 0, 0, 0, -torque_mag, 0]), # -y torque 
        hover_req + np.array([0, 0, 0, 0, 0, torque_mag]),  # +z torque 
        hover_req + np.array([0, 0, 0, 0, 0, -torque_mag]), # -z torque 
        inverted_hover_req # 8th test: Inverted Hover for asymmetric T_rev bound
    ] 
    
    # If violations are severe (> 15mm), assign scaled penalty; otherwise solve the LPs
    max_geom_viol = max(overlap_penalty, aero_penalty, com_penalty)
    if max_geom_viol > 0.015:
        hover_penalty = 1.0 + (max_geom_viol * 100.0)
    else:
        c = np.zeros(local_N) 
        for w_req in W_tests: 
            res = linprog(c, A_eq=A_W, b_eq=w_req, bounds=(-T_max_rev, T_max_fwd), method='highs') 
            if not res.success: 
                hover_penalty += 1.0  
         
    res_dict = {   
        "sigma_min_W": sigma_min_W,   
        "sigma_min_F": sigma_min_F,   
        "s_W": s_W,   
        "s_F": s_F,   
        "min_clearance": min_clearance,   
        "overlap_penalty": overlap_penalty,   
        "aero_penalty": aero_penalty,  
        "com_penalty": com_penalty, 
        "rank_violation": rank_violation,   
        "hover_penalty": hover_penalty, 
        "is_feasible": (overlap_penalty <= CONSTRAINT_TOLERANCE) and \
                       (aero_penalty <= CONSTRAINT_TOLERANCE) and \
                       (com_penalty <= CONSTRAINT_TOLERANCE) and \
                       (rank_violation <= CONSTRAINT_TOLERANCE) and \
                       (hover_penalty <= CONSTRAINT_TOLERANCE) 
    }
    
    _CACHE["x"] = np.copy(x)
    _CACHE["spin"] = np.copy(spin)
    _CACHE["result"] = res_dict
    
    return res_dict
   
def generate_cube_guess(spin):   
    """   
    Generates a mathematically perfect starting guess: an 8-rotor cube.   
    Positions: +/- 0.115m in X, Y, Z. (Diagonal norm ~0.20m, safely within BOUND=0.25m) 
    Orientations:    
      - Top 4 tilted up by 45 deg (pi/4), bottom 4 tilted down by 45 deg (3pi/4).   
      - Beta (yaw) alternates tangentially based on the spin to balance the yaw torque.   
    """   
    guess = np.zeros(N * 5)   
       
    # 8 corners of a cube   
    signs = [   
        ( 1,  1,  1), (-1,  1,  1), (-1, -1,  1), ( 1, -1,  1), # Top 4   
        ( 1,  1, -1), (-1,  1, -1), (-1, -1, -1), ( 1, -1, -1)  # Bottom 4   
    ]   
       
    pos_mag = 0.13   
       
    for i in range(8):   
        idx = i * 5   
        x, y, z = signs[i][0]*pos_mag, signs[i][1]*pos_mag, signs[i][2]*pos_mag   
         
        # Convert initial cartesian cube to spherical for the guess 
        r_mag = np.linalg.norm([x, y, z]) 
        theta = np.arctan2(y, x) 
        phi = np.arccos(z / r_mag) if r_mag > 1e-8 else 0.0 
 
        guess[idx]   = r_mag   
        guess[idx+1] = theta   
        guess[idx+2] = phi   
           
        # Alpha: pi/4 for top (z>0), 3pi/4 for bottom (z<0)   
        guess[idx+3] = np.pi/4 if z > 0 else 3*np.pi/4   
           
        # Beta offset: tangential swirl, direction dependent on physical spin to balance torque   
        # We store the offset relative to the arm_angle, constrained between -pi/2 and pi/2  
        # +1 spin -> +pi/2, -1 spin -> -pi/2  
        # The z_sign is crucial: rotors pointing downwards (-z) invert the reaction torque.
        z_sign = 1.0 if z > 0 else -1.0
        beta_offset = z_sign * ((np.pi / 2.0) if spin[i] > 0 else (-np.pi / 2.0))
        guess[idx+4] = beta_offset  
           
    return guess   
   
def objective_function(x, spin):   
    analysis = analyze_configuration(x, spin)   

    # If the drone violates any physical constraints, return a massive penalty.
    # We are trying to MINIMIZE, so a large positive number means "bad design".
    if not analysis["is_feasible"]:
        total_penalty = (
            analysis["overlap_penalty"] +
            analysis["aero_penalty"] +
            analysis["com_penalty"] +
            analysis["rank_violation"] +
            analysis["hover_penalty"]
        )
        return 1000.0 + (total_penalty * 1000.0)

    # We want to MAXIMIZE sigma_min_W, which means MINIMIZING -sigma_min_W 
    return -analysis["sigma_min_W"] 
   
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
      
    fig = go.Figure()  
      
    # 1. Center of Mass  
    fig.add_trace(go.Scatter3d(  
        x=[0], y=[0], z=[0],  
        mode='markers',  
        marker=dict(size=8, color='black', symbol='cross'),  
        name='Center of Mass'  
    ))  
      
    added_cw_legend = False  
    added_ccw_legend = False  
      
    # Add rotors and arms  
    for i in range(N):  
        # Determine spin characteristics  
        is_cw = spin[i] > 0  
        color = 'blue' if is_cw else 'red'  
        name = 'CW Rotor' if is_cw else 'CCW Rotor'  
          
        # Manage legend deduplication  
        showlegend = False  
        if is_cw and not added_cw_legend:  
            showlegend = True  
            added_cw_legend = True  
        elif not is_cw and not added_ccw_legend:  
            showlegend = True  
            added_ccw_legend = True  
          
        # Draw arm (line from origin to rotor)  
        fig.add_trace(go.Scatter3d(  
            x=[0, r[0, i]], y=[0, r[1, i]], z=[0, r[2, i]],  
            mode='lines',  
            line=dict(color='gray', width=4),  
            showlegend=False,  
            hoverinfo='skip'  
        ))  
          
        # Draw rotor position  
        fig.add_trace(go.Scatter3d(  
            x=[r[0, i]], y=[r[1, i]], z=[r[2, i]],  
            mode='markers',  
            marker=dict(size=10, color=color),  
            name=name,  
            showlegend=showlegend  
        ))  
          
    # Draw thrust vectors using Cone  
    # To represent arrows pointing away from the rotor, the cone tip is offset by the vector magnitude.  
    vec_length = 0.08  
    fig.add_trace(go.Cone(  
        x=r[0, :] + u[0, :] * vec_length,  
        y=r[1, :] + u[1, :] * vec_length,  
        z=r[2, :] + u[2, :] * vec_length,  
        u=u[0, :],  
        v=u[1, :],  
        w=u[2, :],  
        sizemode="absolute",  
        sizeref=vec_length*0.6,  
        showscale=False,  
        colorscale=[[0, 'green'], [1, 'green']],  
        name='Thrust Vector',  
        showlegend=True,  
        hoverinfo='skip'  
    ))  
      
    title_spin = ",".join(["+1" if s>0 else "-1" for s in spin])  
      
    fig.update_layout(  
        title=f"Spin Pattern: [{title_spin}]<br>Wrench Score: {score:.4f}",  
        scene=dict(  
            xaxis_title='X [m]',  
            yaxis_title='Y [m]',  
            zaxis_title='Z [m]',  
            aspectmode='data' # Keeps the 3D scale exactly 1:1:1  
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
    r_max = np.max(np.abs(r))   
    bounds_ok = r_max <= BOUND + 1e-5   
    output(f"Rotor positions within bounds (+-{BOUND}): {bounds_ok} (Max: {r_max:.4f})")   
       
    u_norms = np.linalg.norm(u, axis=0)   
    u_ok = np.allclose(u_norms, 1.0)   
    output(f"Thrust vectors are unit vectors: {u_ok}")   
       
    rank_F = np.sum(analysis["s_F"] > 1e-4)   
    rank_W = np.sum(analysis["s_W"] > 1e-4)   
    output(f"Force Matrix Rank: {rank_F} (Expected: 3)")   
    output(f"Wrench Matrix Rank: {rank_W} (Expected: 6)")   
       
    output(f"Force Singular Values: {np.round(analysis['s_F'], 4)}")   
    output(f"Scaled Wrench Singular Values: {np.round(analysis['s_W'], 4)}")   
       
    output(f"Minimum Physical Clearance: {analysis['min_clearance']:.6f} m (Required: >= {d_clearance} m) -> OK: {analysis['min_clearance'] >= d_clearance - 1e-5 or analysis['overlap_penalty'] < 1e-8}")   
    output(f"Strict Feasibility Verified: {analysis['is_feasible']}")   
    output("------------------------------\n")   
   
if __name__ == "__main__":   
    parser = argparse.ArgumentParser()   
    parser.add_argument('--maxiter', type=int, default=1000)   
    parser.add_argument('--popsize', type=int, default=15)   
    parser.add_argument('--fast', action='store_true', help='Force 1 run, maxiter=100, popsize=15 for fast testing')   
    parser.add_argument('--workers', type=int, default=-1)    
    parser.add_argument('--runs', type=int, default=3, help='Number of independent optimization runs to avoid local optima')   
    parser.add_argument('--N', type=int, default=8, help='Number of rotors (if spin-pattern is not provided)')   
    parser.add_argument('--spin-pattern', type=str, default=None, help='Comma separated spin pattern (e.g. 1,1,1,1,-1,-1,-1,-1). Overrides N.')   
    parser.add_argument('--test-all-spins', action='store_true', help='Test all possible balanced spin combinations.')   
    parser.add_argument('--num-spins', type=int, default=1, help='Number of top probable spin configurations to test. (1, 4, 8, etc). Default is 1. Overridden by --test-all-spins.')   
    parser.add_argument('--plot', action='store_true', help='Generate and save 3D plots of the finalized configurations.')  
    args = parser.parse_args()   
   
    # Update global N based on args   
    if args.spin_pattern:   
        spins_list = [float(x.strip()) for x in args.spin_pattern.split(',')]   
        N = len(spins_list)   
        combs = [np.array(spins_list)]   
    else:   
        N = args.N   
        # Generate ALL possible mathematically balanced combinations  
        all_combs = []   
        for pos_indices in combinations(range(N), N//2):   
            spin = np.full(N, -1.0)   
            spin[list(pos_indices)] = 1.0   
            all_combs.append(spin)   
              
        if N == 8:  
            # For 8 rotors, define the top highly probable/symmetrical patterns  
            curated = [  
                np.array([ 1., -1.,  1., -1.,  1., -1.,  1., -1.]), # Alternating  
                np.array([ 1.,  1., -1., -1.,  1.,  1., -1., -1.]), # Pairs  
                np.array([ 1.,  1.,  1.,  1., -1., -1., -1., -1.]), # Halves  
                np.array([ 1., -1., -1.,  1.,  1., -1., -1.,  1.]), # Mirrored  
                np.array([ 1., -1.,  1.,  1., -1.,  1., -1., -1.]), # Offset Alternating 1  
                np.array([-1.,  1., -1., -1.,  1., -1.,  1.,  1.]), # Offset Alternating 2  
                np.array([ 1.,  1., -1.,  1., -1., -1.,  1., -1.]), # Custom Symmetrical 1  
                np.array([-1., -1.,  1., -1.,  1.,  1., -1.,  1.])  # Custom Symmetrical 2  
            ]  
              
            # Build the final list: Curated first, then the rest of the 70 combinations  
            combs = []  
              
            # Add curated list (make sure they are in the all_combs list to prevent invalid shapes)  
            for c in curated:  
                # Find it in all_combs to ensure consistency, then remove it so we don't duplicate  
                for idx, ac in enumerate(all_combs):  
                    if np.array_equal(c, ac):  
                        combs.append(ac)  
                        all_combs.pop(idx)  
                        break  
              
            # Add remaining combinations  
            combs.extend(all_combs)  
        else:  
            combs = all_combs  
              
        if not args.test_all_spins:  
            # If not testing all spins, slice the list to the requested number (default 1)  
            num_to_test = max(1, min(args.num_spins, len(combs)))  
            combs = combs[:num_to_test]  
               
    if args.fast:  
        num_runs = 1  
        args.maxiter = min(args.maxiter, 100)  
        args.popsize = min(args.popsize, 15)  
    else:  
        num_runs = args.runs   
   
    print(f"Testing {len(combs)} spin configuration(s).")   
       
    overall_best_score = float('-inf')   
    overall_best_spin = None   
    overall_best_res = None   
      
    results_per_spin = []  
       
    start_time = time.time()   
    
    # Initialize variables for the exception block in case Ctrl+C is hit early
    spin = None
    spin_best_res = None
    least_bad_res = None
       
    try:  
        for c_idx, spin in enumerate(combs):   
            if len(combs) > 1:   
                print(f"\n=== Testing Spin Combination {c_idx+1}/{len(combs)}: {spin} ===")   
            else:   
                print(f"Testing canonical spin combination: {spin}")   
                   
            print(f"Performing {num_runs} independent optimization run(s) for this spin...")   
              
            spin_best_score = float('-inf')  
            spin_best_res = None  
              
            # Track the "least bad" result in case no feasible solution is found  
            least_bad_penalty = float('inf')  
            least_bad_res = None  
            least_bad_score = float('-inf')  
               
            for i in range(num_runs):   
                print(f"--- Optimization Run {i+1} / {num_runs} ---")   
                   
                def solve_wrapper():   
                    bounds = []   
                    for _ in range(N):   
                        bounds.extend([   
                            (0.01, BOUND), (-np.pi, np.pi), (0, np.pi),   
                            (0, np.pi), (-np.pi/2, np.pi/2)   
                        ])   
                           
                    # Build custom initial population seeded with the perfect cube   
                    if N == 8:   
                        dim = N * 5   
                        num_pop = args.popsize * dim   
                           
                        # Generate random population within bounds (Latin Hypercube style)   
                        from scipy.stats import qmc   
                        sampler = qmc.LatinHypercube(d=dim)   
                        sample = sampler.random(n=num_pop)   
                           
                        init_pop = np.zeros((num_pop, dim))   
                        for d in range(dim):   
                            b_min, b_max = bounds[d]   
                            init_pop[:, d] = b_min + sample[:, d] * (b_max - b_min)   
                               
                        # Inject the perfect cube guess into the first slot   
                        cube_guess = generate_cube_guess(spin)   
                        init_pop[0] = cube_guess   
                           
                        # Inject a few slightly mutated versions of the cube   
                        for k in range(1, 10):   
                            if k < num_pop:   
                                noise = np.random.normal(0, 0.01, dim)   
                                init_pop[k] = np.clip(cube_guess + noise, [b[0] for b in bounds], [b[1] for b in bounds])   
                                   
                        init_param = init_pop   
                    else:   
                        init_param = 'latinhypercube' # Fallback if N != 8   

                    return differential_evolution(   
                        objective_function,   
                        bounds,   
                        args=(spin,), maxiter=args.maxiter, popsize=args.popsize,   
                        init=init_param,   
                        disp=True, polish=False, workers=args.workers
                    )   
                       
                res = solve_wrapper()   
                   
                analysis = analyze_configuration(res.x, spin)   
                  
                print(f"  Optimizer Success: {res.success} ({res.message})")  
                print(f"  Score (sigma_min_W): {analysis['sigma_min_W']:.4f}, Feasible: {analysis['is_feasible']}")   
                if not analysis['is_feasible']:   
                    print(f"    Violations -> Overlap Pen: {analysis['overlap_penalty']:.2e}, "   
                          f"Rank Pen: {analysis['rank_violation']:.4f}")   
                   
                if analysis['sigma_min_W'] > spin_best_score and analysis['is_feasible']:   
                    spin_best_score = analysis['sigma_min_W']   
                    spin_best_res = res  
                      
                if analysis['sigma_min_W'] > overall_best_score and analysis['is_feasible']:   
                    overall_best_score = analysis['sigma_min_W']   
                    overall_best_spin = spin   
                    overall_best_res = res   
                      
                # Track least bad  
                # We factor in rank_violation to ensure we don't save a completely unflyable   
                # drone over a drone that is flyable but has a tiny 1mm collision.  
                if not analysis['is_feasible']:  
                    total_penalty = analysis['overlap_penalty'] + analysis['aero_penalty'] + analysis['rank_violation']  
                    if total_penalty < least_bad_penalty:  
                        least_bad_penalty = total_penalty  
                        least_bad_res = res  
                        least_bad_score = analysis['sigma_min_W']  
              
            if spin_best_res is not None:  
                results_per_spin.append({  
                    'spin': spin,  
                    'score': spin_best_score,  
                    'res': spin_best_res,  
                    'feasible': True  
                })  
            elif least_bad_res is not None:  
                results_per_spin.append({  
                    'spin': spin,  
                    'score': least_bad_score,  
                    'res': least_bad_res,  
                    'feasible': False  
                })  
                   
        print(f"\nOptimization finished normally in {time.time() - start_time:.2f} seconds.")   
    except KeyboardInterrupt:  
        print(f"\n\nOptimization INTERRUPTED by user after {time.time() - start_time:.2f} seconds.")  
        print("Saving partial results completed up to this point...")  
        # Make sure if we interrupted mid-spin but have a valid best configuration for the *current* spin, we save it  
        if spin_best_res is not None:  
            already_appended = any(np.array_equal(r['spin'], spin) for r in results_per_spin)  
            if not already_appended:  
                results_per_spin.append({  
                    'spin': spin,  
                    'score': spin_best_score,  
                    'res': spin_best_res,  
                    'feasible': True  
                })  
        elif least_bad_res is not None:  
            already_appended = any(np.array_equal(r['spin'], spin) for r in results_per_spin)  
            if not already_appended:  
                results_per_spin.append({  
                    'spin': spin,  
                    'score': least_bad_score,  
                    'res': least_bad_res,  
                    'feasible': False  
                })  
      
    # --- EXPORT RESULTS ---  
    json_results = []  
      
    with open('drone_opt_results.txt', 'w') as f:  
        if results_per_spin:  
            header = "\n" + "="*50 + "\nFINAL RESULTS FOR ALL TESTED SPINS\n" + "="*50  
            print(header)  
            f.write(header + "\n")  
              
            for idx, result in enumerate(results_per_spin):  
                is_best = np.array_equal(result['spin'], overall_best_spin)  
                  
                msg = f"\n--- Result {idx+1}/{len(results_per_spin)} ---"  
                if not result.get('feasible', True):  
                    msg += " [INFEASIBLE]"  
                print(msg)  
                f.write(msg + "\n")  
                  
                msg = f"Spin Array: {result['spin']}"  
                print(msg)  
                f.write(msg + "\n")  
                  
                msg = f"Wrench Score: {result['score']:.4f}"  
                print(msg)  
                f.write(msg + "\n")  
                  
                if is_best and result.get('feasible', True):  
                    msg = ">>> THIS IS THE OVERALL BEST CONFIGURATION <<<"  
                    print(msg)  
                    f.write(msg + "\n")  
                  
                r, u = get_vectors(result['res'].x)   
                  
                msg = "\nPositions (r):"  
                print(msg)  
                f.write(msg + "\n")  
                  
                msg = str(np.round(r, 4))  
                print(msg)  
                f.write(msg + "\n")  
                  
                msg = "\nOrientations (u):"  
                print(msg)  
                f.write(msg + "\n")  
                  
                msg = str(np.round(u, 4))  
                print(msg)  
                f.write(msg + "\n")  
                   
                validate_and_report(result['res'].x, result['spin'], f)   
                  
                # Append to JSON payload  
                json_results.append({  
                    "is_overall_best": bool(is_best),  
                    "spin": result['spin'].tolist(),  
                    "wrench_score": float(result['score']),  
                    "positions": r.tolist(),  
                    "orientations": u.tolist(),  
                    "raw_x": result['res'].x.tolist()  
                })  
                  
                if args.plot:  
                    spin_str = "_".join(["1" if s>0 else "0" for s in result['spin']])  
                    filepath = f"drone_opt_spin_{spin_str}.html"  
                    plot_configuration(r, u, result['spin'], result['score'], filepath)  
                    print(f"Saved interactive 3D plot to {filepath}")  
        else:   
            msg = "\nNo valid configuration found that strictly satisfied all physical constraints."  
            print(msg)  
            f.write(msg + "\n")  
              
    # Write structured data  
    if json_results:  
        with open('drone_opt_results.json', 'w') as jf:  
            json.dump(json_results, jf, indent=4)  
        print("\nResults successfully exported to 'drone_opt_results.txt' and 'drone_opt_results.json'.")