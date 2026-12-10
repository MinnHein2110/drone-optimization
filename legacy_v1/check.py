import json
import argparse
import sys
import os
import numpy as np
from scipy.optimize import minimize, linprog

# Constants matching opt.py and specifications
D_prop = 0.127
H_prop = 0.01
D_motor = 0.05
H_motor = 0.04

m_prop = 0.02
m_motor = 0.08
m_rotor = m_prop + m_motor
m_core = 1.0

# Initial constants
m_arm_const = 0.05
c_tau_old = 0.02
L_char = 0.25

# Realistic Constants
rho_arm = 0.20  # kg/m
box_dims = np.array([0.10, 0.06, 0.08])
rho_air = 1.225
A_disk = np.pi * (D_prop / 2.0)**2
tau_motor = 0.030
I_prop_spin = 5e-5
sigma_yield = 600e6
R_arm = 0.01
t_wall = 0.001
V_nom = 14.8
R_internal = 0.05
KV = 2300

# For 5-inch props (e.g. 5x3)
CT = 0.065
CQ = 0.0035
c_tau_new = CQ * D_prop / CT

T_max_fwd = 15.0
T_max_rev = 10.0
g = 9.81

def main():
    parser = argparse.ArgumentParser(description="Run realism checks on drone optimization results.")
    parser.add_argument('--input', type=str, default='drone_opt_results.json', help='Input JSON file containing optimization results.')

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--best', action='store_true', help='Check the overall best design only.')
    group.add_argument('--all', action='store_true', help='Check all designs in the file.')
    group.add_argument('--min-score', type=float, help='Check designs with a wrench score >= MIN_SCORE.')
    group.add_argument('--index', type=int, help='Check a specific design index.')

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' not found.")
        sys.exit(1)

    with open(args.input, 'r') as f:
        try:
            results = json.load(f)
        except json.JSONDecodeError:
            print(f"Error: Invalid JSON file '{args.input}'.")
            sys.exit(1)

    print(f"Loaded {len(results)} results from {args.input}")

    filtered_results = []

    if args.best:
        filtered_results = [r for r in results if r.get('is_overall_best', False)]
        if not filtered_results and results:
            best_res = max(results, key=lambda x: x.get('wrench_score', -float('inf')))
            filtered_results = [best_res]
    elif args.all:
        filtered_results = results
    elif args.min_score is not None:
        filtered_results = [r for r in results if r.get('wrench_score', -float('inf')) >= args.min_score]
    elif args.index is not None:
        if 0 <= args.index < len(results):
            filtered_results = [results[args.index]]
        else:
            print(f"Error: Index {args.index} out of range.")
            sys.exit(1)

    print(f"Running realism checks for {len(filtered_results)} design(s)...\n")

    for i, res in enumerate(filtered_results):
        print(f"===========================================================")
        print(f"Evaluating Design {i+1}/{len(filtered_results)}")
        print(f"Spin Pattern: {res.get('spin')}")
        print(f"Wrench Score: {res.get('wrench_score'):.4f}")
        print(f"===========================================================")
        run_checks(res)

def get_wrench_matrix(r, u, spin, com_vector, c_tau):
    N = r.shape[1]
    A_F = u
    r_rel = r - com_vector[:, np.newaxis]
    A_M = np.cross(r_rel, u, axis=0) - (spin * c_tau * u)
    A_M_scaled = A_M / L_char
    A_W = np.vstack((A_F, A_M_scaled))
    return A_W

def cylinder_clearance_SAT(p1, u1, R1, H1, p2, u2, R2, H2):
    # Ported from opt.py
    def dot3(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
    def cross3(a, b): return np.array([a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]])
    def proj_radius(u, R, H, v):
        c3 = cross3(u, v)
        cross_mag = np.sqrt(c3[0]*c3[0] + c3[1]*c3[1] + c3[2]*c3[2])
        return (H/2.0)*abs(dot3(u, v)) + R*cross_mag
    
    w0 = p2 - p1
    
    r1_u1 = proj_radius(u1, R1, H1, u1)
    r2_u1 = proj_radius(u2, R2, H2, u1)
    dist_u1 = abs(dot3(w0, u1)) - (r1_u1 + r2_u1)
    
    r1_u2 = proj_radius(u1, R1, H1, u2)
    r2_u2 = proj_radius(u2, R2, H2, u2)
    dist_u2 = abs(dot3(w0, u2)) - (r1_u2 + r2_u2)
    
    cross_u1_u2 = cross3(u1, u2)
    cross_mag_sq = dot3(cross_u1_u2, cross_u1_u2)
    
    if cross_mag_sq > 1e-8:
        v_cross = cross_u1_u2 / np.sqrt(cross_mag_sq)
        r1_v_cross = proj_radius(u1, R1, H1, v_cross)
        r2_v_cross = proj_radius(u2, R2, H2, v_cross)
        dist_v_cross = abs(dot3(w0, v_cross)) - (r1_v_cross + r2_v_cross)
    else:
        dist_v_cross = -float('inf')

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
        if sN < -sD*(H1/2):
            sN = -sD*(H1/2)
            tN = e + b*(-H1/2)
            tD = c
        elif sN > sD*(H1/2):
            sN = sD*(H1/2)
            tN = e + b*(H1/2)
            tD = c
    if tN < -tD*(H2/2):
        tN = -tD*(H2/2)
        if -d + b*(-H2/2) < -a*(H1/2): sN = -sD*(H1/2)
        elif -d + b*(-H2/2) > a*(H1/2): sN = sD*(H1/2)
        else: sN = -d + b*(-H2/2); sD = a
    elif tN > tD*(H2/2):
        tN = tD*(H2/2)
        if -d + b*(H2/2) < -a*(H1/2): sN = -sD*(H1/2)
        elif -d + b*(H2/2) > a*(H1/2): sN = sD*(H1/2)
        else: sN = -d + b*(H2/2); sD = a
    
    sc = sN/sD if sD != 0 else 0.0
    tc = tN/tD if tD != 0 else 0.0
    sc = min(max(sc, -H1/2), H1/2)
    tc = min(max(tc, -H2/2), H2/2)
    
    closest_p1 = p1 + sc*u1
    closest_p2 = p2 + tc*u2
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

def run_checks(res):
    r = np.array(res['positions'])
    u = np.array(res['orientations'])
    spin = np.array(res['spin'])
    N = r.shape[1]
    
    H_arm = np.linalg.norm(r, axis=0)

    print("\n--- 1. Arm Mass Scaling ---")
    old_total_mass = m_core + N * m_rotor + N * m_arm_const
    old_r_sum_rotor = np.sum(r * m_rotor, axis=1)
    old_r_sum_arm = np.sum((r / 2.0) * m_arm_const, axis=1)
    old_com = (old_r_sum_rotor + old_r_sum_arm) / old_total_mass
    
    m_arm_new = rho_arm * H_arm
    new_total_mass = m_core + N * m_rotor + np.sum(m_arm_new)
    new_r_sum_arm = np.sum((r / 2.0) * m_arm_new, axis=1)
    new_com = (old_r_sum_rotor + new_r_sum_arm) / new_total_mass
    
    print(f"Current Model: Total Mass = {old_total_mass:.3f} kg, COM = {old_com}, Arm Mass = {m_arm_const*N:.3f} kg")
    print(f"New Model    : Total Mass = {new_total_mass:.3f} kg, COM = {new_com}, Arm Mass = {np.sum(m_arm_new):.3f} kg")
    
    mg = new_total_mass * g
    hover_req = np.array([0, 0, mg, 0, 0, 0])

    print("\n--- 2. Full Inertia Tensor & Agility ---")
    J = np.zeros((3, 3))
    J[0,0] += m_core * (box_dims[1]**2 + box_dims[2]**2) / 12.0
    J[1,1] += m_core * (box_dims[0]**2 + box_dims[2]**2) / 12.0
    J[2,2] += m_core * (box_dims[0]**2 + box_dims[1]**2) / 12.0
    
    for i in range(N):
        r_i = r[:, i] - new_com
        J += m_rotor * (np.dot(r_i, r_i) * np.eye(3) - np.outer(r_i, r_i))
        
        m_a = m_arm_new[i]
        r_arm_com = r[:, i] / 2.0 - new_com
        # I_rod_local = (m_a * H_arm[i]**2) / 12.0 # (Simplified, ignoring local axis orientation)
        J += m_a * (np.dot(r_arm_com, r_arm_com) * np.eye(3) - np.outer(r_arm_com, r_arm_com))
    
    print(f"Inertia Tensor (J) diagonals: [{J[0,0]:.4f}, {J[1,1]:.4f}, {J[2,2]:.4f}] kg*m^2")
    
    A_W_new = get_wrench_matrix(r, u, spin, new_com, c_tau_new)
    
    # Max torque authority from the LP (approximate)
    c_torque = np.zeros(N)
    max_torques = []
    
    # Actually need to solve LPs to find max torque, or simpler approximation: sum of max torques each rotor can provide
    for idx, axis in enumerate(['x', 'y', 'z']):
        # We can run an LP to maximize torque around the axis while hovering
        w_req = np.array([0, 0, mg, 0, 0, 0])
        # We want to maximize W[3+idx], which means minimizing -W[3+idx]
        c_obj = -A_W_new[3+idx, :]
        # Subject to hover
        A_eq = A_W_new[:3, :]
        b_eq = np.array([0, 0, mg])
        res_torque = linprog(c_obj, A_eq=A_eq, b_eq=b_eq, bounds=(-T_max_rev, T_max_fwd), method='highs')
        
        if res_torque.success:
            max_t = -res_torque.fun * L_char
        else:
            max_t = 0
        max_torques.append(max_t)
        
    print(f"Max Torques [x, y, z]: {np.round(max_torques, 3)} N*m")
    
    max_angular_accel = np.array([
        max_torques[0] / J[0,0] if J[0,0] > 0 else 0,
        max_torques[1] / J[1,1] if J[1,1] > 0 else 0,
        max_torques[2] / J[2,2] if J[2,2] > 0 else 0
    ])
    min_angular_accel = np.min(max_angular_accel)
    agility_satisfied = min_angular_accel > 20.0
    print(f"Max Angular Accel: {np.round(max_angular_accel, 2)} rad/s^2")
    print(f"Minimum Agility: {min_angular_accel:.2f} rad/s^2 (Target > 20) -> {'PASS' if agility_satisfied else 'FAIL'}")

    print("\n--- 3. Thrust-Squared Power Model ---")
    def hover_power(T):
        return np.sum(np.abs(T)**1.5) / np.sqrt(2 * rho_air * A_disk)
    
    # Need to find hover T first
    res_power = minimize(hover_power, x0=np.ones(N) * mg / N,
                     constraints={'type': 'eq', 'fun': lambda T: A_W_new @ T - hover_req},
                     bounds=[(-T_max_rev, T_max_fwd)] * N)
    
    if res_power.success:
        hover_power_watts = hover_power(res_power.x)
        ideal_power = N * (mg / N)**1.5 / np.sqrt(2 * rho_air * A_disk)
        power_efficiency = ideal_power / hover_power_watts
        print(f"Hover Power: {hover_power_watts:.2f} W (Ideal: {ideal_power:.2f} W)")
        print(f"Power Efficiency: {power_efficiency:.3f} (Target > 0.85) -> {'PASS' if power_efficiency > 0.85 else 'FAIL'}")
    else:
        print("Hover Power Optimization FAILED.")
        res_power = None

    print("\n--- 4. Motor + ESC Dynamics ---")
    max_thrust_rate = T_max_fwd / tau_motor
    A_W_pinv = np.linalg.pinv(A_W_new)
    W_step = np.array([0, 0, 0, 1.0/L_char, 0, 0])
    dT = A_W_pinv @ W_step
    max_required_rate = np.max(np.abs(dT)) / tau_motor
    bandwidth_ok = max_required_rate < max_thrust_rate
    print(f"Max Required Thrust Rate: {max_required_rate:.2f} N/s (Limit: {max_thrust_rate:.2f} N/s)")
    print(f"Bandwidth OK: {'PASS' if bandwidth_ok else 'FAIL'}")

    print("\n--- 5. Gyroscopic Precession ---")
    if res_power and res_power.success:
        T_hover = res_power.x
        omega_hover = np.sqrt(np.abs(T_hover) / (CT * rho_air * D_prop**4))
        h_gyro = np.zeros(3)
        for j in range(N):
            h_gyro += spin[j] * I_prop_spin * omega_hover[j] * u[:, j]
        gyro_magnitude = np.linalg.norm(h_gyro)
        print(f"Net Gyroscopic Angular Momentum: {gyro_magnitude:.6f} kg*m^2/s (Ideally 0.0)")
    else:
        print("Skipped Gyro check due to hover failure.")

    print("\n--- 6. Propeller Downwash Contraction ---")
    L_exhaust = 0.25
    overlap = False
    
    # We'll use D_prop/2 for near, D_prop/(2*sqrt(2)) for far.
    # To simplify, we check exhaust cylinder with D_prop/(2*sqrt(2)) at a distance.
    R_exhaust_far = D_prop / (2.0 * np.sqrt(2))
    
    for j in range(N):
        p_prop_j = r[:, j] + (m_motor / (m_prop + m_motor)) * ((H_prop/2) + (H_motor/2)) * u[:, j]
        p_exh_j = p_prop_j - (L_exhaust / 2.0) * u[:, j]
        u_exh_j = -u[:, j]
        
        for k in range(N):
            if j == k: continue
            p_prop_k = r[:, k] + (m_motor / (m_prop + m_motor)) * ((H_prop/2) + (H_motor/2)) * u[:, k]
            
            # Check near field
            margin_near = cylinder_clearance_SAT(p_exh_j, u_exh_j, D_prop/2.0, L_exhaust/2.0, p_prop_k, u[:, k], D_prop/2.0, H_prop)
            # Check far field
            p_exh_far_j = p_prop_j - (L_exhaust * 0.75) * u[:, j]
            margin_far = cylinder_clearance_SAT(p_exh_far_j, u_exh_j, R_exhaust_far, L_exhaust/2.0, p_prop_k, u[:, k], D_prop/2.0, H_prop)
            
            if margin_near < 0 or margin_far < 0:
                overlap = True
                
    print(f"Downwash clearance with tapered cone: {'FAIL (Overlap detected)' if overlap else 'PASS'}")

    print("\n--- 7. Single-Rotor-Failure Tolerance ---")
    failures_ok = 0
    for k in range(N):
        A_W_reduced = np.delete(A_W_new, k, axis=1)
        s_reduced = np.linalg.svd(A_W_reduced, compute_uv=False)
        rank_ok = s_reduced[-1] > 1e-4
        
        if rank_ok:
            c_red = np.zeros(N - 1)
            res_fail = linprog(c_red, A_eq=A_W_reduced, b_eq=hover_req, bounds=(-T_max_rev, T_max_fwd), method='highs')
            if res_fail.success:
                failures_ok += 1
                
    print(f"Can hover and maintain 6-DOF control with ANY single rotor failure: {failures_ok}/{N} rotors tolerant")
    print(f"Failure Tolerance: {'PASS' if failures_ok == N else 'FAIL'}")

    print("\n--- 8. Realistic Thrust Coefficient ---")
    A_W_old = get_wrench_matrix(r, u, spin, old_com, c_tau_old)
    s_W_old = np.linalg.svd(A_W_old, compute_uv=False)
    s_W_new = np.linalg.svd(A_W_new, compute_uv=False)
    
    print(f"Old c_tau ({c_tau_old}): Wrench Rank={np.sum(s_W_old > 1e-4)}, min_sigma={s_W_old[-1]:.4f}")
    print(f"New c_tau ({c_tau_new:.5f}): Wrench Rank={np.sum(s_W_new > 1e-4)}, min_sigma={s_W_new[-1]:.4f}")
    
    print("\n--- 9. Structural Stress Check ---")
    I_beam = (np.pi / 4) * (R_arm**4 - (R_arm - t_wall)**4)
    min_sf = float('inf')
    for j in range(N):
        M_root = T_max_fwd * H_arm[j]
        sigma_max = M_root * R_arm / I_beam
        if sigma_max > 0:
            sf = sigma_yield / sigma_max
            if sf < min_sf: min_sf = sf
            
    print(f"Minimum Structural Safety Factor: {min_sf:.2f} (Target > 2.0) -> {'PASS' if min_sf > 2.0 else 'FAIL'}")

    print("\n--- 10. Battery Voltage Sag ---")
    T_total_max = 0.85 * N * T_max_fwd
    A_ub = np.ones((1, N))
    b_ub = np.array([T_total_max])
    c_sag = np.zeros(N)
    res_sag = linprog(c_sag, A_eq=A_W_new, b_eq=hover_req, A_ub=A_ub, b_ub=b_ub, bounds=(-T_max_rev, T_max_fwd), method='highs')
    
    print(f"Hover feasible under {T_total_max:.1f}N total thrust limit: {'PASS' if res_sag.success else 'FAIL'}")
    print("\n")

if __name__ == '__main__':
    main()
