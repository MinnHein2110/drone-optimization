import argparse
import os
import webbrowser

import numpy as np

# =============================================================================
# 1. Optimizer Results (paste new results here)
# =============================================================================
spin = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
wrench_score = 0.7712        # sigma_min_W
composite_score = 1.1661
min_clearance_mm = 19.495

r = np.array([
    [ 0.1377, -0.0542, -0.1863,  0.0320,  0.1030, -0.0251, -0.1107, -0.0161],
    [ 0.0268,  0.0683, -0.0426, -0.1003, -0.0109,  0.1091, -0.0259, -0.1751],
    [ 0.0710,  0.1855,  0.0411,  0.0902, -0.1227, -0.0495, -0.1326, -0.0675],
])

u = np.array([
    [-0.2795,  0.7907,  0.2419, -0.4829,  0.8350, -0.0468, -0.3629,  0.9137],
    [ 0.9564,  0.6092, -0.5159,  0.2188, -0.0026, -0.1136,  0.8964,  0.1671],
    [-0.0842, -0.0602,  0.8218,  0.8479,  0.5503, -0.9924,  0.2546, -0.3706],
])
# The printed values are rounded to 4 decimals, so re-normalise the directions.
u = u / np.linalg.norm(u, axis=0)

# =============================================================================
# 2. Hardware Parameters (must match opt.py)
# =============================================================================
N = r.shape[1]
BOUND = 0.25

D_prop, H_prop = 0.127, 0.01
D_motor, H_motor = 0.05, 0.04
m_prop, m_motor, m_core = 0.02, 0.08, 1.0
rho_arm = 0.06
R_arm = 0.01   # arm radius used for collisions in opt.py (-> 20 mm diameter tube)
box_dims = np.array([0.10, 0.06, 0.08])

T_max_fwd, T_max_rev = 15.0, 10.0
L_exhaust = 0.25
L_intake = L_exhaust * np.sqrt(T_max_rev / T_max_fwd)

# Prop / motor centres (same offsets as analyze_configuration)
D_centers = H_prop / 2.0 + H_motor / 2.0
offset_prop = (m_motor / (m_prop + m_motor)) * D_centers
offset_motor = (m_prop / (m_prop + m_motor)) * D_centers
p_prop = r + offset_prop * u
p_motor = r - offset_motor * u

# Arms run from the box centre to the motor centre (as in the optimizer)
p_arm = p_motor / 2.0
H_arm = np.linalg.norm(p_motor, axis=0)
m_arm = rho_arm * H_arm

# Centre of mass (core + rotors + arms)
m_rotor = m_prop + m_motor
total_mass = m_core + N * m_rotor + m_arm.sum()
com = (np.sum(r * m_rotor, axis=1) + np.sum(p_arm * m_arm, axis=1)) / total_mass

# Two-stage wake columns: a full-radius near field and a contracted far field
def wake_stages(L_total):
    L_near = min(D_prop, L_total)
    L_far = max(0.0, L_total - L_near)
    return L_near, L_far

R_near = D_prop / 2.0
R_far = D_prop / (2.0 * np.sqrt(2.0))
L_exh_near, L_exh_far = wake_stages(L_exhaust)
L_int_near, L_int_far = wake_stages(L_intake)


# =============================================================================
# 3. Mesh Helpers
# =============================================================================
def get_cylinder_mesh(center, axis, radius, height, n_angles=28, caps=True):
    """Vertices + triangles for a cylinder centred on `center` along `axis`."""
    axis = axis / np.linalg.norm(axis)
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    v1 = np.cross(axis, ref)
    v1 /= np.linalg.norm(v1)
    v2 = np.cross(axis, v1)

    ang = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    ring = radius * (np.outer(np.cos(ang), v1) + np.outer(np.sin(ang), v2))
    bot_c = center - (height / 2.0) * axis
    top_c = center + (height / 2.0) * axis
    verts = np.vstack([bot_c + ring, top_c + ring])      # 0..n-1 bottom, n..2n-1 top

    I, J, K = [], [], []
    for a in range(n_angles):
        b = (a + 1) % n_angles
        I += [a, a]
        J += [b, n_angles + b]
        K += [n_angles + b, n_angles + a]

    if caps:
        verts = np.vstack([verts, bot_c, top_c])
        c_bot, c_top = 2 * n_angles, 2 * n_angles + 1
        for a in range(n_angles):
            b = (a + 1) % n_angles
            I += [c_bot, c_top]
            J += [b, n_angles + a]
            K += [a, n_angles + b]

    return verts[:, 0], verts[:, 1], verts[:, 2], I, J, K


def get_box_mesh(dims):
    """Axis-aligned box centred at the origin."""
    hx, hy, hz = np.asarray(dims) / 2.0
    x = [-hx,  hx,  hx, -hx, -hx,  hx,  hx, -hx]
    y = [-hy, -hy,  hy,  hy, -hy, -hy,  hy,  hy]
    z = [-hz, -hz, -hz, -hz,  hz,  hz,  hz,  hz]
    tris = [
        (0, 1, 2), (0, 2, 3),   # bottom
        (4, 5, 6), (4, 6, 7),   # top
        (0, 1, 5), (0, 5, 4),   # -y
        (1, 2, 6), (1, 6, 5),   # +x
        (2, 3, 7), (2, 7, 6),   # +y
        (3, 0, 4), (3, 4, 7),   # -x
    ]
    i, j, k = zip(*tris)
    return x, y, z, list(i), list(j), list(k)


# =============================================================================
# 4. Scene
# =============================================================================
def build_figure():
    import plotly.graph_objects as go

    fig = go.Figure()

    # Battery box
    bx, by, bz, bi, bj, bk = get_box_mesh(box_dims)
    fig.add_trace(go.Mesh3d(
        x=bx, y=by, z=bz, i=bi, j=bj, k=bk,
        color='goldenrod', opacity=0.85, flatshading=True,
        name='Battery / FC box', legendgroup='box', showlegend=True,
        hoverinfo='name',
    ))

    # Centre of mass and box centre
    fig.add_trace(go.Scatter3d(
        x=[com[0]], y=[com[1]], z=[com[2]], mode='markers',
        marker=dict(size=7, color='black', symbol='diamond'),
        name=f'COM ({np.linalg.norm(com) * 1000:.1f} mm off centre)',
    ))
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0], mode='markers',
        marker=dict(size=4, color='white', line=dict(color='black', width=2)),
        name='Box centre', hoverinfo='skip',
    ))

    # Arms: box centre -> motor centre, drawn at the real collision radius
    for k in range(N):
        ax, ay, az, ai, aj, ak = get_cylinder_mesh(p_arm[:, k], p_motor[:, k] / H_arm[k], R_arm, H_arm[k], n_angles=16)
        fig.add_trace(go.Mesh3d(
            x=ax, y=ay, z=az, i=ai, j=aj, k=ak, color='dimgray', opacity=1.0,
            name=f'Carbon arms (r = {R_arm * 1000:.0f} mm)', legendgroup='arms',
            showlegend=(k == 0), hoverinfo='skip',
        ))

    shown = {'CW': False, 'CCW': False}
    for k in range(N):
        uk = u[:, k]
        is_cw = spin[k] > 0
        tag = 'CW' if is_cw else 'CCW'
        color = '#1f77b4' if is_cw else '#d62728'

        # Propeller disc
        px, py, pz, pi, pj, pk = get_cylinder_mesh(p_prop[:, k], uk, D_prop / 2.0, H_prop)
        fig.add_trace(go.Mesh3d(
            x=px, y=py, z=pz, i=pi, j=pj, k=pk, color=color, opacity=0.9,
            name=f'{tag} propeller', legendgroup=f'prop_{tag}',
            showlegend=not shown[tag], hovertext=f'Rotor {k + 1} ({tag})', hoverinfo='text',
        ))
        shown[tag] = True

        # Motor can
        mx, my, mz, mi, mj, mk = get_cylinder_mesh(p_motor[:, k], uk, D_motor / 2.0, H_motor)
        fig.add_trace(go.Mesh3d(
            x=mx, y=my, z=mz, i=mi, j=mj, k=mk, color='#2ca02c', opacity=0.95,
            name='Motors', legendgroup='motors', showlegend=(k == 0), hoverinfo='skip',
        ))

        # Rotor label
        fig.add_trace(go.Scatter3d(
            x=[p_prop[0, k]], y=[p_prop[1, k]], z=[p_prop[2, k]],
            mode='text', text=[str(k + 1)], textfont=dict(size=14, color='black'),
            showlegend=False, hoverinfo='skip',
        ))

        # Wake columns (exhaust = -u, intake = +u); near field then contracted far field
        def wake(sign, L_near, L_far, name, color_w, opacity, group):
            start = H_prop / 2.0
            c_near = p_prop[:, k] + sign * (start + L_near / 2.0) * uk
            x, y, z, i, j, kk = get_cylinder_mesh(c_near, uk, R_near, L_near, caps=False)
            fig.add_trace(go.Mesh3d(
                x=x, y=y, z=z, i=i, j=j, k=kk, color=color_w, opacity=opacity,
                name=name, legendgroup=group, showlegend=(k == 0), hoverinfo='skip',
            ))
            if L_far > 0.0:
                c_far = p_prop[:, k] + sign * (start + L_near + L_far / 2.0) * uk
                x, y, z, i, j, kk = get_cylinder_mesh(c_far, uk, R_far, L_far, caps=False)
                fig.add_trace(go.Mesh3d(
                    x=x, y=y, z=z, i=i, j=j, k=kk, color=color_w, opacity=opacity * 0.7,
                    name=name, legendgroup=group, showlegend=False, hoverinfo='skip',
                ))

        wake(-1.0, L_exh_near, L_exh_far, 'Exhaust wake (-u)', '#ff7f0e', 0.16, 'exhaust')
        wake(+1.0, L_int_near, L_int_far, 'Intake / reverse wake (+u)', '#17becf', 0.14, 'intake')

    # Thrust vectors
    arrow = 0.07
    fig.add_trace(go.Cone(
        x=p_prop[0] + u[0] * arrow, y=p_prop[1] + u[1] * arrow, z=p_prop[2] + u[2] * arrow,
        u=u[0], v=u[1], w=u[2], sizemode='absolute', sizeref=arrow * 0.7,
        colorscale=[[0, '#00c800'], [1, '#00c800']], showscale=False,
        name='Thrust vector (+u)', hoverinfo='skip',
    ))

    # Radial bound sphere
    phi = np.linspace(0, np.pi, 30)
    th = np.linspace(0, 2 * np.pi, 60)
    fig.add_trace(go.Surface(
        x=BOUND * np.outer(np.sin(phi), np.cos(th)),
        y=BOUND * np.outer(np.sin(phi), np.sin(th)),
        z=BOUND * np.outer(np.cos(phi), np.ones_like(th)),
        opacity=0.06, colorscale=[[0, 'gray'], [1, 'gray']], showscale=False,
        name=f'{int(BOUND * 1000)} mm bound', hoverinfo='skip', showlegend=True,
    ))

    spin_txt = ",".join("+1" if s > 0 else "-1" for s in spin)
    fig.update_layout(
        title=dict(
            text=(f"<b>Omnidirectional {N}-Rotor Layout</b><br>"
                  f"Spin [{spin_txt}] | σ_min,W = {wrench_score:.4f} | "
                  f"Composite = {composite_score:.4f} | Min clearance = {min_clearance_mm:.2f} mm"),
            x=0.02, y=0.96,
        ),
        scene=dict(
            xaxis=dict(title='X [m]', range=[-0.28, 0.28]),
            yaxis=dict(title='Y [m]', range=[-0.28, 0.28]),
            zaxis=dict(title='Z [m]', range=[-0.28, 0.28]),
            aspectmode='cube',
        ),
        legend=dict(x=0.84, y=0.95, bgcolor='rgba(255,255,255,0.85)',
                    bordercolor='#ccc', borderwidth=1),
        margin=dict(l=0, r=0, b=0, t=70),
    )
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='drone_full_3d_inspection.html')
    parser.add_argument('--no-open', action='store_true', help="Don't open the browser")
    args = parser.parse_args()

    print(f"Total mass {total_mass:.3f} kg | COM offset {np.linalg.norm(com) * 1000:.1f} mm | "
          f"max |r| {np.linalg.norm(r, axis=0).max():.4f} m (bound {BOUND} m)")

    try:
        fig = build_figure()
    except ImportError:
        raise SystemExit("Plotly is not installed. Run: pip install plotly")

    fig.write_html(args.out)
    path = os.path.realpath(args.out)
    print(f"Saved {path}")
    if not args.no_open:
        webbrowser.open('file://' + path)


if __name__ == "__main__":
    main()