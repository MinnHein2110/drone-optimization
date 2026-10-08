import numpy as np
import plotly.graph_objects as go
import webbrowser
import os

# =============================================================================
# 1. Optimal Configuration Data (From Optimizer Output)
# =============================================================================
spin = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
wrench_score = 0.5989

r = np.array([
    [ 7.380e-02,  2.150e-02, -1.789e-01,  1.020e-01,  1.811e-01, -2.233e-01,  6.000e-04, -3.940e-02],
    [ 1.820e-01, -1.836e-01,  9.800e-02, -1.169e-01,  6.620e-02, -5.890e-02, -2.000e-04, -8.600e-03],
    [-2.250e-02,  1.594e-01,  1.299e-01, -1.165e-01,  1.363e-01,  6.380e-02, -2.482e-01,  2.074e-01]
])

u = np.array([
    [-0.3806, -0.3012,  0.0166,  0.9993,  0.6387, -0.3161,  0.0161, -0.9344],
    [ 0.2027, -0.3815,  0.1536,  0.0044,  0.7428,  0.7642, -0.9988, -0.2966],
    [ 0.9023,  0.8739,  0.9880,  0.0374, -0.2009, -0.5622, -0.0472, -0.1974]
])

# Hardware Dimensions
N = 8
D_prop = 0.127
H_prop = 0.01
D_motor = 0.05
H_motor = 0.04
m_prop = 0.02
m_motor = 0.08
box_dims = np.array([0.10, 0.06, 0.08])
L_exhaust = 0.20  # Length of downwash column
L_intake = 0.08   # Length of suction intake column
BOUND = 0.25

# Centers of mass offsets
D_centers = (H_prop / 2.0) + (H_motor / 2.0)
offset_prop = (m_motor / (m_prop + m_motor)) * D_centers
offset_motor = (m_prop / (m_prop + m_motor)) * D_centers

p_prop = r + offset_prop * u
p_motor = r - offset_motor * u

# =============================================================================
# 2. Geometric Mesh Helper Functions
# =============================================================================
def get_cylinder_mesh(center, axis, radius, height, n_angles=24):
    """Generates 3D mesh vertices and triangle indices for a cylinder."""
    axis = axis / np.linalg.norm(axis)
    ref = np.array([0, 0, 1]) if abs(axis[2]) < 0.9 else np.array([1, 0, 0])
    v1 = np.cross(axis, ref)
    v1 /= np.linalg.norm(v1)
    v2 = np.cross(axis, v1)
    
    angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    circle_x = np.cos(angles)
    circle_y = np.sin(angles)
    
    p_bot = center - (height / 2.0) * axis
    p_top = center + (height / 2.0) * axis
    
    bot_ring = p_bot[:, None] + radius * (v1[:, None] * circle_x + v2[:, None] * circle_y)
    top_ring = p_top[:, None] + radius * (v1[:, None] * circle_x + v2[:, None] * circle_y)
    
    verts = np.hstack([bot_ring, top_ring]).T
    
    faces_i, faces_j, faces_k = [], [], []
    for idx in range(n_angles):
        next_idx = (idx + 1) % n_angles
        b1, b2 = idx, next_idx
        t1, t2 = idx + n_angles, next_idx + n_angles
        faces_i.extend([b1, b1])
        faces_j.extend([b2, t2])
        faces_k.extend([t2, t1])
        
    return verts[:, 0], verts[:, 1], verts[:, 2], faces_i, faces_j, faces_k

def get_box_mesh(center, dims):
    """Generates 3D mesh vertices and triangle indices for an aligned box."""
    hx, hy, hz = dims / 2.0
    x_c, y_c, z_c = center
    x = [x_c - hx, x_c + hx, x_c + hx, x_c - hx, x_c - hx, x_c + hx, x_c + hx, x_c - hx]
    y = [y_c - hy, y_c - hy, y_c + hy, y_c + hy, y_c - hy, y_c - hy, y_c + hy, y_c + hy]
    z = [z_c - hz, z_c - hz, z_c - hz, z_c - hz, z_c + hz, z_c + hz, z_c + hz, z_c + hz]
    i = [7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2]
    j = [3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3]
    k = [0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6]
    return x, y, z, i, j, k

# =============================================================================
# 3. Assemble 3D Scene
# =============================================================================
fig = go.Figure()

# 1. Central Avionics/Battery Box
bx, by, bz, bi, bj, bk = get_box_mesh(np.zeros(3), box_dims)
fig.add_trace(go.Mesh3d(
    x=bx, y=by, z=bz, i=bi, j=bj, k=bk,
    color='goldenrod', opacity=0.85, name='Chassis (Battery/FC)',
    legendgroup='chassis', showlegend=True
))

# 2. Structural Arms (Chassis to Rotor Hubs)
for k in range(N):
    fig.add_trace(go.Scatter3d(
        x=[0, r[0, k]], y=[0, r[1, k]], z=[0, r[2, k]],
        mode='lines', line=dict(color='dimgray', width=7),
        name='Carbon Arms', legendgroup='arms',
        showlegend=(k == 0), hoverinfo='skip'
    ))

# 3. Propeller Discs, Motors, and Aerodynamic Streams
added_cw_legend = False
added_ccw_legend = False

for k in range(N):
    is_cw = spin[k] > 0
    prop_color = '#1f77b4' if is_cw else '#d62728'
    prop_label = 'CW Propeller' if is_cw else 'CCW Propeller'
    
    show_prop = False
    if is_cw and not added_cw_legend:
        show_prop = True
        added_cw_legend = True
    elif not is_cw and not added_ccw_legend:
        show_prop = True
        added_ccw_legend = True

    # Propeller Disc Mesh
    px, py, pz, pi, pj, pk = get_cylinder_mesh(p_prop[:, k], u[:, k], D_prop / 2.0, H_prop)
    fig.add_trace(go.Mesh3d(
        x=px, y=py, z=pz, i=pi, j=pj, k=pk,
        color=prop_color, opacity=0.9, name=prop_label,
        legendgroup=prop_label, showlegend=show_prop
    ))
    
    # Motor Can Mesh
    mx, my, mz, mi, mj, mk = get_cylinder_mesh(p_motor[:, k], u[:, k], D_motor / 2.0, H_motor)
    fig.add_trace(go.Mesh3d(
        x=mx, y=my, z=mz, i=mi, j=mj, k=mk,
        color='#2ca02c', opacity=0.95, name='Motor Stator',
        legendgroup='motors', showlegend=(k == 0)
    ))

    # Downwash Exhaust Column (-u direction)
    exh_center = p_prop[:, k] - (L_exhaust / 2.0) * u[:, k]
    ex, ey, ez, ei, ej, ek = get_cylinder_mesh(exh_center, u[:, k], D_prop / 2.0, L_exhaust)
    fig.add_trace(go.Mesh3d(
        x=ex, y=ey, z=ez, i=ei, j=ej, k=ek,
        color='#ff7f0e', opacity=0.18, name='Exhaust Downwash (-u)',
        legendgroup='exhaust', showlegend=(k == 0)
    ))

    # Intake Inflow Column (+u direction)
    int_center = p_prop[:, k] + (L_intake / 2.0) * u[:, k]
    ix, iy, iz, ii, ij, ik = get_cylinder_mesh(int_center, u[:, k], D_prop / 2.0, L_intake)
    fig.add_trace(go.Mesh3d(
        x=ix, y=iy, z=iz, i=ii, j=ij, k=ik,
        color='#17becf', opacity=0.15, name='Intake Inflow (+u)',
        legendgroup='intake', showlegend=(k == 0)
    ))

# 4. Thrust Vectors (Cones pointing along +u)
arrow_len = 0.07
fig.add_trace(go.Cone(
    x=p_prop[0, :] + u[0, :] * arrow_len,
    y=p_prop[1, :] + u[1, :] * arrow_len,
    z=p_prop[2, :] + u[2, :] * arrow_len,
    u=u[0, :], v=u[1, :], w=u[2, :],
    sizemode='absolute', sizeref=arrow_len * 0.7,
    colorscale=[[0, '#00ff00'], [1, '#00ff00']],
    showscale=False, name='Thrust Vector (+u)',
    legendgroup='thrust', showlegend=True
))

# 5. Bounding Sphere Boundary Wireframe (R = 0.25 m)
phi = np.linspace(0, np.pi, 30)
theta = np.linspace(0, 2 * np.pi, 60)
sphere_x = BOUND * np.outer(np.sin(phi), np.cos(theta))
sphere_y = BOUND * np.outer(np.sin(phi), np.sin(theta))
sphere_z = BOUND * np.outer(np.cos(phi), np.ones_like(theta))

fig.add_trace(go.Surface(
    x=sphere_x, y=sphere_y, z=sphere_z,
    opacity=0.07, colorscale=[[0, 'gray'], [1, 'gray']],
    showscale=False, name='250mm Bounding Limit',
    legendgroup='boundary', showlegend=True
))

# =============================================================================
# 4. Camera & Scene Formatting
# =============================================================================
fig.update_layout(
    title=dict(
        text=f"<b>Omnidirectional 8-Rotor Drone Layout</b><br>Wrench Score: {wrench_score:.4f} | Minimum Clearance: 17.9 mm",
        x=0.05, y=0.95
    ),
    scene=dict(
        xaxis=dict(title='X [m]', range=[-0.28, 0.28], backgroundcolor='#f7f7f7'),
        yaxis=dict(title='Y [m]', range=[-0.28, 0.28], backgroundcolor='#f7f7f7'),
        zaxis=dict(title='Z [m]', range=[-0.28, 0.28], backgroundcolor='#ffffff'),
        aspectmode='cube'
    ),
    legend=dict(
        x=0.82, y=0.95,
        bgcolor='rgba(255, 255, 255, 0.85)',
        bordercolor='#ccc', borderwidth=1
    ),
    margin=dict(l=0, r=0, b=0, t=60)
)

output_filename = "drone_full_3d_inspection.html"
fig.write_html(output_filename)
webbrowser.open('file://' + os.path.realpath(output_filename))
print(f"Visualization generated successfully. Opened {output_filename} in browser.")
