import json
import argparse
import sys
import os

def main():
    parser = argparse.ArgumentParser(description="Generate 3D STL models from drone optimization results.")
    parser.add_argument('--input', type=str, default='drone_opt_results.json', help='Input JSON file containing optimization results.')

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--best', action='store_true', help='Generate STL for the overall best design only.')
    group.add_argument('--all', action='store_true', help='Generate STLs for all designs in the file.')
    group.add_argument('--min-score', type=float, help='Generate STLs for designs with a wrench score >= MIN_SCORE.')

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
        if not filtered_results:
            print("Warning: No result marked as 'is_overall_best' found.")
            # Fallback to highest score if flag is missing but best is requested
            if results:
                best_res = max(results, key=lambda x: x.get('wrench_score', -float('inf')))
                filtered_results = [best_res]
    elif args.all:
        filtered_results = results
    elif args.min_score is not None:
        filtered_results = [r for r in results if r.get('wrench_score', -float('inf')) >= args.min_score]

    print(f"Generating STL for {len(filtered_results)} design(s)...")

    for i, res in enumerate(filtered_results):
        generate_mesh(res, i)

def create_cylinder(radius, height, center, axis):
    import trimesh
    import numpy as np

    # Create standard cylinder along Z axis
    cyl = trimesh.creation.cylinder(radius=radius, height=height)

    # Normalize axis
    axis = np.array(axis, dtype=np.float64)
    axis_norm = np.linalg.norm(axis)
    if axis_norm > 1e-8:
        axis = axis / axis_norm

    # Find rotation matrix to align Z axis with target axis
    z_axis = np.array([0, 0, 1.0])

    # Compute cross product and dot product
    v = np.cross(z_axis, axis)
    c = np.dot(z_axis, axis)

    transform = np.eye(4)

    # Use trimesh's built-in align_vectors function for safe, correct rotations
    if np.linalg.norm(v) > 1e-8 or c < -0.99:
        rot_matrix = trimesh.geometry.align_vectors(z_axis, axis)
        transform[:3, :3] = rot_matrix[:3, :3]

    # Set translation
    transform[:3, 3] = center

    cyl.apply_transform(transform)
    return cyl

def generate_mesh(res, index):
    import trimesh
    import numpy as np

    r = np.array(res['positions'])
    u = np.array(res['orientations'])
    spin = res.get('spin', [])
    score = res.get('wrench_score', 0.0)

    N = r.shape[1]

    # Constants matching opt.py
    D_prop = 0.127
    H_prop = 0.01
    D_motor = 0.05
    H_motor = 0.04

    m_prop = 0.02
    m_motor = 0.08

    box_dims = np.array([0.10, 0.06, 0.08])
    R_arm = 0.01

    meshes = []

    # Central Core
    core = trimesh.creation.box(extents=box_dims)
    meshes.append(core)

    for i in range(N):
        r_i = r[:, i]
        u_i = u[:, i]

        # Arm geometry (origin to r_i)
        H_arm = np.linalg.norm(r_i)
        if H_arm > 1e-8:
            u_arm = r_i / H_arm
            p_arm = r_i / 2.0
            arm = create_cylinder(radius=R_arm, height=H_arm, center=p_arm, axis=u_arm)
            meshes.append(arm)

        # CG Offsets
        D_centers = (H_prop/2) + (H_motor/2)
        offset_prop = (m_motor / (m_prop + m_motor)) * D_centers
        offset_motor = (m_prop / (m_prop + m_motor)) * D_centers

        p_prop = r_i + offset_prop * u_i
        p_motor = r_i - offset_motor * u_i

        # Propeller geometry
        prop = create_cylinder(radius=D_prop/2, height=H_prop, center=p_prop, axis=u_i)
        meshes.append(prop)

        # Motor geometry
        motor = create_cylinder(radius=D_motor/2, height=H_motor, center=p_motor, axis=u_i)
        meshes.append(motor)

    # Combine all meshes
    combined = trimesh.util.concatenate(meshes)

    spin_str = "_".join(["1" if s>0 else "0" for s in spin])
    filename = f"drone_spin_{spin_str}_score_{score:.4f}.stl"

    combined.export(filename)
    print(f"Exported {filename}")

if __name__ == '__main__':
    main()
