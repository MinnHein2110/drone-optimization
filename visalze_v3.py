import argparse
import json
import os
import webbrowser

import numpy as np

# =============================================================================
# 1. Embedded Fallback Data (All 8 Configurations from drone_opt_results.json)
#    If 'drone_opt_results.json' exists in the folder, it loads automatically.
# =============================================================================
DEFAULT_CONFIGS = [
    {
        "is_overall_best": False,
        "feasible": True,
        "spin": [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
        "wrench_score": 0.8642543373137942,
        "composite_score": 1.2980621389804687,
        "positions": [
            [0.09748279526779588, -0.05243261434599718, -0.1391665059044738, 0.020594844084856272, 0.07151025623193516, -0.09008683246984538, -0.056455513967762105, 0.1557203592951956],
            [0.07242737955437951, 0.05190636445727414, -0.0688802528023047, -0.09828863989569779, 0.07484871702495473, 0.11495770316341572, -0.08256636871148773, -0.07707467350410986],
            [0.05284898707595515, 0.155950278838077, 0.044380907676201224, 0.09908194729347744, -0.12592788215346695, -0.04299133226486448, -0.0999718198916716, -0.028882907021513245]
        ],
        "orientations": [
            [0.7006293791310887, -0.8482488776340187, 0.3909542032475117, 0.04931233064649082, -0.47345589560274526, 0.30410580578653623, 0.9692272304753464, 0.1700472314390489],
            [-0.6832272101745287, -0.5279461726055578, -0.8637948429291505, 0.5496302133969513, -0.6531905499987775, -0.015079598008445563, -0.07630518796472407, 0.6517983610878909],
            [0.20571595070756055, -0.041793305968422054, 0.31782586473115676, 0.8339513910099514, -0.5909159164477606, -0.9525189051199063, -0.23404293194787543, -0.7390824281249377]
        ],
    },
    {
        "is_overall_best": False,
        "feasible": True,
        "spin": [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0],
        "wrench_score": 0.8706950020508681,
        "composite_score": 1.3071600465653639,
        "positions": [
            [0.0206813222794766, -0.12270880946163151, -0.040716203527842616, 0.12428972680640003, 0.10347483409917281, -0.09129271661443555, -0.0793771409361242, 0.09094185320594245],
            [0.13838612356853283, 0.027589239670243165, -0.13609975439000654, -0.009528993707873986, 0.07339991511762597, 0.12490379586292895, -0.0594856161239362, -0.12362427657720834],
            [0.09838460656726904, 0.0689070597997857, 0.0732168020896309, 0.0910494603486572, -0.06556034418083895, -0.06028603572254594, -0.09729498053010309, -0.0629452592369191]
        ],
        "orientations": [
            [0.6638743082394561, 0.3289658472674387, -0.7922343471105491, -0.4981799853440582, 0.19129398795378416, 0.8440511026484888, 0.037921551351749044, -0.7015016367961034],
            [-0.46977944181376985, 0.6152456467440682, 0.4403702880399953, -0.7495823312812907, -0.7782308056901132, 0.16808309343313324, 0.8191482152298538, -0.0879009496088382],
            [0.581874710662636, 0.7164176613499205, 0.42242010921580614, 0.4358245413391717, -0.598133282176853, -0.509240424377149, -0.5723269672388517, -0.7072261849155843]
        ],
    },
    {
        "is_overall_best": True,
        "feasible": True,
        "spin": [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0],
        "wrench_score": 0.8714704873705327,
        "composite_score": 1.3104977778710194,
        "positions": [
            [0.04799646586186637, -0.11114976564865714, -0.05421468265254515, 0.10666494363009046, 0.11786613298829215, -0.04797890113761102, -0.11879674736582008, 0.04524744798169585],
            [0.10169849255164141, 0.04837681426806729, -0.12690407861428832, -0.06709234709587758, 0.07018686330905537, 0.11991775244285265, -0.032508157664984105, -0.10041705936049894],
            [0.10307994018853266, 0.08389590074896575, 0.07016195362495178, 0.0770555168621442, -0.08750189011632938, -0.08312166459613002, -0.09282558121187699, -0.10389260345997314]
        ],
        "orientations": [
            [-0.8118613480904604, -0.14024974041215263, 0.791578006862693, 0.12468380751533464, -0.45834077789584615, -0.6710436978466618, 0.4506260898109925, 0.6943235984351992],
            [0.04848767079935386, -0.8613984620101164, -0.23636837334434016, 0.7019397663943571, 0.7534325088084628, -0.39474249772942716, -0.6034277917987401, 0.5350360210624328],
            [0.5818333930406486, 0.4881830598873027, 0.5635017756261617, 0.7012378430302476, -0.47144796742420714, -0.6275975749368469, -0.657883749051876, -0.4813015653638332]
        ],
    },
    {
        "is_overall_best": False,
        "feasible": True,
        "spin": [1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
        "wrench_score": 0.8704796050037852,
        "composite_score": 1.3059139813545104,
        "positions": [
            [0.06326184015688414, -0.1188317905166789, -0.06722790030845138, 0.11201990782412914, 0.12230330234979185, -0.057850356464899624, -0.10599575812684114, 0.05128074071328556],
            [0.11956367621087031, 0.0638782015887758, -0.11767771927189136, -0.05529069026824723, 0.05397079661580546, 0.1404765304474989, -0.04258203055158427, -0.13610559619702575],
            [0.08904851970723711, 0.0683934111175672, 0.09181711028302829, 0.10088152555881867, -0.06943246740491223, -0.07535091459320993, -0.08480030599006953, -0.05689283019021234]
        ],
        "orientations": [
            [0.5031939736402019, 0.5503532891816978, -0.6247500359404988, -0.674353284707397, -0.10438002643784577, 0.8151760558501129, 0.1469955917308343, -0.7546657898736044],
            [-0.5883032828129094, 0.6186939078659781, 0.6748512414649204, -0.47786477723731774, -0.8294604089307196, -0.14449085195481695, 0.7373737496817757, 0.03126488484512547],
            [0.6330047964460755, 0.5606506090752164, 0.39276353507626083, 0.5629324134212499, -0.5487260155098517, -0.5609014099376332, -0.6592967839235527, -0.6553640610912912]
        ],
    },
    {
        "is_overall_best": False,
        "feasible": True,
        "spin": [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0],
        "wrench_score": 0.8690664291950869,
        "composite_score": 1.3062830725442882,
        "positions": [
            [0.1279534329983433, -0.03606356391637985, -0.14222921809946495, 0.017902176011736385, 0.06624772861859643, -0.11331758613437724, -0.0822724162477302, 0.10872821969484825],
            [0.029621535494697388, 0.11019328585852249, -0.040450770394049596, -0.12860182896116149, 0.10466199325055688, 0.057848459322763106, -0.10371122529715607, -0.08635381597126643],
            [0.08594156810441175, 0.09612947452406703, 0.0815446923567903, 0.0835511154444944, -0.07823082603380781, -0.08666582282555815, -0.08477409011671225, -0.06988177324301686]
        ],
        "orientations": [
            [-0.3648596835317679, -0.7168056757211021, 0.3952315852310266, 0.7384987051399651, -0.791877383304422, -0.07865577845611768, 0.8120866128693058, 0.16718138552683767],
            [0.7446987257044209, -0.4631696326763521, -0.7421833743518819, 0.4075918497265737, 0.19217660616426577, -0.6785708048216903, -0.13307127578199984, 0.8168133654615753],
            [0.5588391711998273, 0.5212135019552613, 0.541253944901489, 0.5371112980966469, -0.5796536568107944, -0.7303115303479095, -0.568161393232776, -0.5521470006589384]
        ],
    },
    {
        "is_overall_best": False,
        "feasible": True,
        "spin": [-1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0],
        "wrench_score": 0.8699172718005543,
        "composite_score": 1.307090125501962,
        "positions": [
            [0.10851256157130967, -0.04543886835230457, -0.12037778788525347, 0.03982446094336368, 0.06249833582556717, -0.11024685312544068, -0.048953926497377405, 0.11468999194589802],
            [0.062068702502477424, 0.12504248877528737, -0.05702704306235172, -0.1310060290178671, 0.12096138159943912, 0.053934045006600956, -0.12186512502590177, -0.057220967251762504],
            [0.08151189082610794, 0.07756749377492804, 0.07001471564046631, 0.08960193699548825, -0.08693626997499947, -0.10095082281519062, -0.08615574355637934, -0.08680762543748367]
        ],
        "orientations": [
            [-0.0498656701743038, 0.6746467942746471, -0.05105035844725685, -0.8678955194708646, 0.6396140383399812, 0.6352072103261677, -0.6044709486953237, -0.521804713644457],
            [-0.8214666760382096, -0.038343618687908275, 0.8365404643606104, -0.01365638848252184, -0.562207686764057, 0.558090307993273, 0.5181686722415444, -0.6333581715776658],
            [0.5680721037833163, 0.7371441310088945, 0.5455216882853888, 0.4965590300618974, -0.5242293380781251, -0.5338979378810349, -0.6050752839860591, -0.5714693931561184]
        ],
    },
    {
        "is_overall_best": False,
        "feasible": True,
        "spin": [1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
        "wrench_score": 0.8672082346126364,
        "composite_score": 1.302549632235263,
        "positions": [
            [0.11321417961157837, -0.057369327850808616, -0.12098819891069224, 0.04165886101939397, 0.06617997630416338, -0.11297668012667311, -0.026985256359185278, 0.12975797411479442],
            [0.0494933405679161, 0.10261399104550045, -0.06781002589530308, -0.11949255149135225, 0.10998732732084003, 0.06180335027512238, -0.11687321754058755, -0.08268339941088668],
            [0.10192785101234657, 0.08400171288934122, 0.08736456692694097, 0.08714086521420884, -0.07367839634397508, -0.07606515805580628, -0.09701285042320934, -0.05511871860760323]
        ],
        "orientations": [
            [-0.6104315648354153, -0.6916650418966663, 0.5378237108251577, 0.5163790644216999, -0.7778430291027056, -0.023312733884285522, 0.8020283557653464, 0.07191107621843622],
            [0.6267836558192024, -0.5045509335631729, -0.5887979516242285, 0.5402699442364318, 0.06557987611811535, -0.8221801175256178, 0.05316281625455191, 0.8281502713087177],
            [0.48426805949856105, 0.5167473514771155, 0.6033760255739118, 0.6644253526030841, -0.6250276009302791, -0.5687498314587898, -0.5949153145752929, -0.5558740192241435]
        ],
    },
    {
        "is_overall_best": False,
        "feasible": True,
        "spin": [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0],
        "wrench_score": 0.8700715695039345,
        "composite_score": 1.3094553330932706,
        "positions": [
            [0.04638734416454696, -0.11408155072351472, -0.029657948435111638, 0.13686308714120032, 0.11868834119262653, -0.0650239051916472, -0.12994426699965655, 0.04954089864794572],
            [0.1148399826983981, 0.054605062550140505, -0.11887699227619189, -0.057148800431154625, 0.05757249669146088, 0.10169008211159739, -0.05614900100897384, -0.11324143650378635],
            [0.07186824229819648, 0.0987517691975556, 0.09478081998585214, 0.07239155859565172, -0.08912541319381277, -0.08140654817943234, -0.06298690704390345, -0.08696032615429675]
        ],
        "orientations": [
            [0.7324387378343619, 0.5763127278874784, -0.5499650960127275, -0.39831743617527865, 0.056834010080310464, 0.751023518279724, -0.06515709781200364, -0.8782268316017869],
            [-0.47782211862753704, 0.6591957143555517, 0.579077782941853, -0.7009764659902618, -0.8192700740463937, 0.04454104004566405, 0.7037817247418158, -0.08345346024174995],
            [0.4849943486989295, 0.48303690319701986, 0.6018366177550678, 0.5915870300864923, -0.5705842979527281, -0.6587714100827354, -0.7074219649715099, -0.47090673410810896]
        ],
    },
]

SYMMETRY_LABELS = [
    "Alternating",
    "Pairs",
    "Halves (Overall Best)",
    "Mirrored",
    "Custom Sym 1",
    "Custom Sym 2 (Inv of #5)",
    "Custom Sym 3",
    "Custom Sym 4 (Inv of #7)",
]

# =============================================================================
# 2. Hardware Parameters (must match opt.py)
# =============================================================================
N = 8
BOUND = 0.25

D_prop, H_prop = 0.127, 0.01
D_motor, H_motor = 0.05, 0.04
m_prop, m_motor, m_core = 0.02, 0.08, 1.0
rho_arm = 0.06
R_arm = 0.01   # Default 0.01 m (can be overridden with --arm-radius 0.005)
box_dims = np.array([0.10, 0.06, 0.08])

T_max_fwd, T_max_rev = 15.0, 10.0
L_exhaust = 0.25
L_intake = L_exhaust * np.sqrt(T_max_rev / T_max_fwd)

D_centers = H_prop / 2.0 + H_motor / 2.0
offset_prop = (m_motor / (m_prop + m_motor)) * D_centers
offset_motor = (m_prop / (m_prop + m_motor)) * D_centers
m_rotor = m_prop + m_motor


def wake_stages(L_total):
    L_near = min(D_prop, L_total)
    L_far = max(0.0, L_total - L_near)
    return L_near, L_far


R_near = D_prop / 2.0
R_far = D_prop / (2.0 * np.sqrt(2.0))
L_exh_near, L_exh_far = wake_stages(L_exhaust)
L_int_near, L_int_far = wake_stages(L_intake)


# =============================================================================
# 3. Mesh & Kinematics Helpers
# =============================================================================
def compute_derived_state(cfg, arm_radius=R_arm):
    """Computes prop/motor centers, arm lengths, total mass, and CoM for a config."""
    r = np.asarray(cfg["positions"], dtype=float)
    u = np.asarray(cfg["orientations"], dtype=float)
    u = u / np.linalg.norm(u, axis=0)
    spin = np.asarray(cfg["spin"], dtype=float)

    p_prop = r + offset_prop * u
    p_motor = r - offset_motor * u
    p_arm = p_motor / 2.0
    H_arm = np.linalg.norm(p_motor, axis=0)
    m_arm = rho_arm * H_arm

    total_mass = m_core + N * m_rotor + m_arm.sum()
    com = (np.sum(r * m_rotor, axis=1) + np.sum(p_arm * m_arm, axis=1)) / total_mass
    r_mag = np.linalg.norm(r, axis=0)

    return {
        "r": r,
        "u": u,
        "spin": spin,
        "p_prop": p_prop,
        "p_motor": p_motor,
        "p_arm": p_arm,
        "H_arm": H_arm,
        "m_arm": m_arm,
        "total_mass": total_mass,
        "com": com,
        "com_mm": float(np.linalg.norm(com) * 1000.0),
        "r_mag": r_mag,
        "r_mean_mm": float(np.mean(r_mag) * 1000.0),
        "r_std_mm": float(np.std(r_mag) * 1000.0),
        "wrench_score": float(cfg.get("wrench_score", 0.0)),
        "composite_score": float(cfg.get("composite_score", 0.0)),
        "is_overall_best": bool(cfg.get("is_overall_best", False)),
        "feasible": bool(cfg.get("feasible", True)),
        "arm_radius": arm_radius,
    }


def get_cylinder_mesh(center, axis, radius, height, n_angles=24, caps=True):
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
    verts = np.vstack([bot_c + ring, top_c + ring])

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
        (0, 1, 2), (0, 2, 3),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6),
        (3, 0, 4), (3, 4, 7),
    ]
    i, j, k = zip(*tris)
    return x, y, z, list(i), list(j), list(k)


# =============================================================================
# 3b. Per-rotor data (shared by 3D hover text and the HTML tables)
# =============================================================================
def rotor_details(state):
    """Every number we know about each rotor, in mm / degrees / grams."""
    r, u, spin = state["r"], state["u"], state["spin"]
    out = []
    for k in range(N):
        rx, ry, rz = (r[:, k] * 1000.0).tolist()
        ux, uy, uz = u[:, k].tolist()
        out.append({
            "id": k + 1,
            "spin": int(spin[k]),
            "tag": "CW" if spin[k] > 0 else "CCW",
            "x": rx, "y": ry, "z": rz,
            "rmag": float(state["r_mag"][k] * 1000.0),
            "ux": ux, "uy": uy, "uz": uz,
            "tilt": float(np.degrees(np.arccos(np.clip(uz, -1.0, 1.0)))),
            "octant": f"({'+' if rx >= 0 else '-'},{'+' if ry >= 0 else '-'},{'+' if rz >= 0 else '-'})",
            "arm_len": float(state["H_arm"][k] * 1000.0),
            "arm_mass_g": float(state["m_arm"][k] * 1000.0),
            "prop": (state["p_prop"][:, k] * 1000.0).tolist(),
            "motor": (state["p_motor"][:, k] * 1000.0).tolist(),
        })
    return out


def rotor_hover_text(d):
    return (
        f"<b>Rotor {d['id']} ({d['tag']}, spin {d['spin']:+d})</b><br>"
        f"Attachment point r = ({d['x']:+.2f}, {d['y']:+.2f}, {d['z']:+.2f}) mm<br>"
        f"|r| = {d['rmag']:.2f} mm &nbsp; octant {d['octant']}<br>"
        f"Thrust u = ({d['ux']:+.4f}, {d['uy']:+.4f}, {d['uz']:+.4f})<br>"
        f"Polar tilt = {d['tilt']:.1f}&deg;<br>"
        f"Prop centre = ({d['prop'][0]:+.1f}, {d['prop'][1]:+.1f}, {d['prop'][2]:+.1f}) mm<br>"
        f"Motor centre = ({d['motor'][0]:+.1f}, {d['motor'][1]:+.1f}, {d['motor'][2]:+.1f}) mm<br>"
        f"Arm: {d['arm_len']:.1f} mm long, {d['arm_mass_g']:.1f} g"
    )


# =============================================================================
# 4. Trace Builders for Grid View (All 8) & Detailed View (Single Config)
# =============================================================================
def build_config_traces(state, include_wakes=True, include_bound=True, n_angles=24, scene_name="scene"):
    """Builds the list of Plotly 3D traces for one drone configuration."""
    import plotly.graph_objects as go

    traces = []
    r = state["r"]
    u = state["u"]
    spin = state["spin"]
    p_prop = state["p_prop"]
    p_motor = state["p_motor"]
    p_arm = state["p_arm"]
    H_arm = state["H_arm"]
    com = state["com"]
    arm_r = state["arm_radius"]
    details = rotor_details(state)
    hover_txt = [rotor_hover_text(d) for d in details]

    # 1. Battery / FC box
    bx, by, bz, bi, bj, bk = get_box_mesh(box_dims)
    traces.append(go.Mesh3d(
        x=bx, y=by, z=bz, i=bi, j=bj, k=bk,
        color="goldenrod", opacity=0.85, flatshading=True,
        name="Battery / FC box", legendgroup="box", showlegend=True,
        hoverinfo="name", scene=scene_name,
    ))

    # 2. Centre of Mass & Origin
    traces.append(go.Scatter3d(
        x=[com[0]], y=[com[1]], z=[com[2]], mode="markers",
        marker=dict(size=6, color="black", symbol="diamond"),
        name=f"COM ({state['com_mm']:.1f} mm off centre)",
        legendgroup="com", showlegend=True, scene=scene_name,
    ))

    # 3. Carbon support arms
    for k in range(N):
        ax, ay, az, ai, aj, ak = get_cylinder_mesh(
            p_arm[:, k], p_motor[:, k] / H_arm[k], arm_r, H_arm[k], n_angles=max(12, n_angles // 2)
        )
        traces.append(go.Mesh3d(
            x=ax, y=ay, z=az, i=ai, j=aj, k=ak, color="dimgray", opacity=1.0,
            name=f"Carbon arms (r = {arm_r * 1000:.0f} mm)", legendgroup="arms",
            showlegend=(k == 0), scene=scene_name,
            hovertext=(f"<b>Arm {k + 1}</b><br>length {details[k]['arm_len']:.1f} mm<br>"
                       f"mass {details[k]['arm_mass_g']:.1f} g"),
            hoverinfo="text",
        ))

    # 4. Propellers, Motors, Labels, and Optional Wakes
    shown = {"CW": False, "CCW": False}
    for k in range(N):
        uk = u[:, k]
        is_cw = spin[k] > 0
        tag = "CW" if is_cw else "CCW"
        color = "#1f77b4" if is_cw else "#d62728"

        # Propeller disc
        px, py, pz, pi, pj, pk = get_cylinder_mesh(p_prop[:, k], uk, D_prop / 2.0, H_prop, n_angles=n_angles)
        traces.append(go.Mesh3d(
            x=px, y=py, z=pz, i=pi, j=pj, k=pk, color=color, opacity=0.92,
            name=f"{tag} propeller", legendgroup=f"prop_{tag}",
            showlegend=not shown[tag],
            hovertext=hover_txt[k],
            hoverinfo="text", scene=scene_name,
        ))
        shown[tag] = True

        # Motor can
        mx, my, mz, mi, mj, mk = get_cylinder_mesh(
            p_motor[:, k], uk, D_motor / 2.0, H_motor, n_angles=max(14, n_angles - 6)
        )
        traces.append(go.Mesh3d(
            x=mx, y=my, z=mz, i=mi, j=mj, k=mk, color="#2ca02c", opacity=0.95,
            name="Motors", legendgroup="motors", showlegend=(k == 0),
            hovertext=(f"<b>Motor {k + 1}</b><br>centre = ({details[k]['motor'][0]:+.1f}, "
                       f"{details[k]['motor'][1]:+.1f}, {details[k]['motor'][2]:+.1f}) mm"),
            hoverinfo="text", scene=scene_name,
        ))

        # Rotor number label
        traces.append(go.Scatter3d(
            x=[p_prop[0, k]], y=[p_prop[1, k]], z=[p_prop[2, k]],
            mode="text", text=[str(k + 1)], textfont=dict(size=13, color="black"),
            showlegend=False, hoverinfo="skip", scene=scene_name,
        ))

        if include_wakes:
            def add_wake(sign, L_near, L_far, name, color_w, opacity, group):
                start = H_prop / 2.0
                c_near = p_prop[:, k] + sign * (start + L_near / 2.0) * uk
                wx, wy, wz, wi, wj, wk = get_cylinder_mesh(
                    c_near, uk, R_near, L_near, n_angles=18, caps=False
                )
                traces.append(go.Mesh3d(
                    x=wx, y=wy, z=wz, i=wi, j=wj, k=wk, color=color_w, opacity=opacity,
                    name=name, legendgroup=group, showlegend=(k == 0),
                    hoverinfo="skip", scene=scene_name,
                ))
                if L_far > 0.0:
                    c_far = p_prop[:, k] + sign * (start + L_near + L_far / 2.0) * uk
                    wx, wy, wz, wi, wj, wk = get_cylinder_mesh(
                        c_far, uk, R_far, L_far, n_angles=18, caps=False
                    )
                    traces.append(go.Mesh3d(
                        x=wx, y=wy, z=wz, i=wi, j=wj, k=wk, color=color_w, opacity=opacity * 0.7,
                        name=name, legendgroup=group, showlegend=False,
                        hoverinfo="skip", scene=scene_name,
                    ))

            add_wake(-1.0, L_exh_near, L_exh_far, "Exhaust wake (-u)", "#ff7f0e", 0.16, "exhaust")
            add_wake(+1.0, L_int_near, L_int_far, "Intake / reverse wake (+u)", "#17becf", 0.14, "intake")

    # 4b. Hoverable rotor coordinates (one marker per rotor, full data on hover)
    traces.append(go.Scatter3d(
        x=r[0], y=r[1], z=r[2], mode="markers",
        marker=dict(
            size=4,
            color=["#1f77b4" if s > 0 else "#d62728" for s in spin],
            line=dict(color="black", width=1),
        ),
        text=hover_txt, hoverinfo="text",
        name="Rotor coordinates (hover)", legendgroup="coords", showlegend=True,
        scene=scene_name,
    ))

    # 5. Thrust direction cones (+u)
    arrow = 0.07
    traces.append(go.Cone(
        x=p_prop[0] + u[0] * arrow,
        y=p_prop[1] + u[1] * arrow,
        z=p_prop[2] + u[2] * arrow,
        u=u[0], v=u[1], w=u[2],
        sizemode="absolute", sizeref=arrow * 0.7,
        colorscale=[[0, "#00c800"], [1, "#00c800"]], showscale=False,
        name="Thrust vector (+u)", legendgroup="thrust", showlegend=True,
        hoverinfo="skip", scene=scene_name,
    ))

    # 6. Radial bound sphere (250 mm)
    if include_bound:
        phi = np.linspace(0, np.pi, 24)
        th = np.linspace(0, 2 * np.pi, 48)
        traces.append(go.Surface(
            x=BOUND * np.outer(np.sin(phi), np.cos(th)),
            y=BOUND * np.outer(np.sin(phi), np.sin(th)),
            z=BOUND * np.outer(np.cos(phi), np.ones_like(th)),
            opacity=0.06, colorscale=[[0, "gray"], [1, "gray"]], showscale=False,
            name=f"{int(BOUND * 1000)} mm bound", legendgroup="bound",
            hoverinfo="skip", showlegend=True, scene=scene_name,
        ))

    return traces


def build_side_by_side_figure(states):
    """Builds a 2x4 3D subplot figure displaying all 8 configurations side by side."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    subplot_titles = []
    for idx, st in enumerate(states):
        spin_txt = ",".join("+1" if s > 0 else "-1" for s in st["spin"])
        star = "★ BEST — " if st["is_overall_best"] else ""
        sym = SYMMETRY_LABELS[idx] if idx < len(SYMMETRY_LABELS) else f"Pattern {idx + 1}"
        subplot_titles.append(
            f"<b>{star}Config #{idx + 1}: {sym}</b><br>"
            f"<span style='font-size:11px'>[{spin_txt}] | Wrench: {st['wrench_score']:.4f} | "
            f"Comp: {st['composite_score']:.4f}</span>"
        )

    fig = make_subplots(
        rows=2, cols=4,
        specs=[[{"type": "scene"}] * 4, [{"type": "scene"}] * 4],
        subplot_titles=subplot_titles,
        horizontal_spacing=0.02,
        vertical_spacing=0.08,
    )

    for idx, st in enumerate(states):
        row = (idx // 4) + 1
        col = (idx % 4) + 1
        traces = build_config_traces(
            st, include_wakes=False, include_bound=False, n_angles=16
        )
        for tr in traces:
            if idx > 0:
                tr.showlegend = False
            fig.add_trace(tr, row=row, col=col)

    axis_cfg = dict(
        range=[-0.24, 0.24],
        showticklabels=False,
        title="",
        backgroundcolor="rgb(248, 250, 252)",
        gridcolor="rgb(226, 232, 240)",
        zerolinecolor="rgb(148, 163, 184)",
    )
    scene_updates = {}
    for idx in range(len(states)):
        s_key = "scene" if idx == 0 else f"scene{idx + 1}"
        scene_updates[s_key] = dict(
            xaxis=axis_cfg,
            yaxis=axis_cfg,
            zaxis=axis_cfg,
            aspectmode="cube",
            camera=dict(eye=dict(x=1.45, y=1.45, z=1.15)),
        )

    fig.update_layout(
        height=820,
        margin=dict(l=10, r=10, b=10, t=55),
        paper_bgcolor="white",
        legend=dict(
            orientation="h", x=0.5, xanchor="center", y=1.04,
            bgcolor="rgba(255,255,255,0.9)", bordercolor="#cbd5e1", borderwidth=1
        ),
        **scene_updates,
    )
    return fig


def build_detail_payload(states):
    """
    Builds the full-detail 3D traces for every configuration ONCE.
    Returns (data_per_config, layout) as plain JSON-able structures. The browser
    re-uses the same traces for the single inspector AND for both panes of the
    "Compare Any Two" view, so the HTML file does not get duplicated data.
    """
    import plotly.graph_objects as go

    fig = go.Figure()
    ranges = []
    for st in states:
        start_t = len(fig.data)
        for tr in build_config_traces(st, include_wakes=True, include_bound=True, n_angles=28):
            fig.add_trace(tr)
        ranges.append((start_t, len(fig.data)))

    fig.update_layout(
        scene=dict(
            xaxis=dict(title="X [m]", range=[-0.28, 0.28]),
            yaxis=dict(title="Y [m]", range=[-0.28, 0.28]),
            zaxis=dict(title="Z [m]", range=[-0.28, 0.28]),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.45, y=1.45, z=1.15)),
        ),
        margin=dict(l=0, r=0, b=0, t=60),
        uirevision="keep",
    )
    fj = json.loads(fig.to_json())
    data_per_config = [fj["data"][s:e] for s, e in ranges]
    return data_per_config, fj["layout"]


# =============================================================================
# 5. Complete Interactive HTML Dashboard (Grid + Inspector + Compare Any Two)
# =============================================================================
DASHBOARD_TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>8-Rotor Omnidirectional UAV — Grid, Inspector & Compare-Any-Two</title>
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { margin: 0; padding: 0; background: #f1f5f9; color: #0f172a; }
  .topbar {
    background: #0f172a; color: white; padding: 14px 24px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; position: sticky; top: 0; z-index: 1000; box-shadow: 0 2px 10px rgba(0,0,0,0.2);
  }
  .topbar h1 { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: 0.2px; }
  .topbar .sub { font-size: 12px; color: #94a3b8; margin-top: 2px; max-width: 760px; }
  .mode-btns { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .btn {
    padding: 8px 15px; border-radius: 6px; border: 1px solid #334155;
    background: #1e293b; color: #e2e8f0; cursor: pointer; font-size: 13px; font-weight: 600;
    transition: all 0.15s ease;
  }
  .btn:hover { background: #334155; color: white; }
  .btn.active { background: #2563eb; border-color: #3b82f6; color: white; }
  .container { max-width: 1760px; margin: 0 auto; padding: 16px 20px 40px; }
  .cards-grid { display: grid; grid-template-columns: repeat(8, 1fr); gap: 8px; margin-bottom: 14px; }
  @media (max-width: 1200px) { .cards-grid { grid-template-columns: repeat(4, 1fr); } }
  .cfg-card {
    background: white; border: 2px solid #e2e8f0; border-radius: 8px; padding: 10px;
    cursor: pointer; transition: all 0.15s ease; position: relative;
  }
  .cfg-card:hover { border-color: #60a5fa; transform: translateY(-1px); box-shadow: 0 4px 8px rgba(0,0,0,0.06); }
  .cfg-card.selected { border-color: #2563eb; background: #eff6ff; }
  .cfg-card.best-card { border-color: #f59e0b; }
  .cfg-card.best-card.selected { border-color: #d97706; background: #fffbeb; }
  .cfg-card.sel-a { border-color: #2563eb; background: #eff6ff; }
  .cfg-card.sel-b { border-color: #ea580c; background: #fff7ed; }
  .cfg-card.sel-a.sel-b { background: linear-gradient(90deg, #eff6ff 50%, #fff7ed 50%); }
  .badge-best {
    display: inline-block; background: #f59e0b; color: white; font-size: 10px;
    font-weight: 700; padding: 1px 6px; border-radius: 4px; margin-left: 4px;
  }
  .card-title { font-size: 13px; font-weight: 700; color: #0f172a; margin-bottom: 2px; }
  .card-sym { font-size: 11px; color: #64748b; margin-bottom: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .card-metric { font-size: 11px; line-height: 1.45; color: #334155; }
  .card-metric b { color: #0f172a; }
  .card-foot { margin-top: 6px; display: flex; align-items: center; gap: 4px; }
  .card-action { margin-left: auto; font-size: 11px; font-weight: 600; color: #2563eb; }
  .chip {
    display: inline-block; width: 22px; height: 22px; line-height: 20px; text-align: center;
    border-radius: 50%; font-size: 11px; font-weight: 800; border: 2px solid; cursor: pointer;
    background: white; user-select: none;
  }
  .chip-a { color: #2563eb; border-color: #2563eb; }
  .chip-b { color: #ea580c; border-color: #ea580c; }
  .chip-a.on { background: #2563eb; color: white; }
  .chip-b.on { background: #ea580c; color: white; }
  .panel {
    background: white; border-radius: 10px; border: 1px solid #cbd5e1;
    box-shadow: 0 2px 6px rgba(0,0,0,0.04); padding: 12px; margin-bottom: 18px;
  }
  .hidden { display: none !important; }
  .spec-table-wrap { overflow-x: auto; }
  table.spec-table, table.cmp-table {
    width: 100%; border-collapse: collapse; font-size: 12.5px; text-align: right;
  }
  table.spec-table th, table.spec-table td, table.cmp-table th, table.cmp-table td {
    padding: 7px 9px; border-bottom: 1px solid #e2e8f0; white-space: nowrap;
  }
  table.spec-table th, table.cmp-table th {
    background: #f8fafc; color: #334155; font-weight: 700; text-transform: uppercase; font-size: 11px;
  }
  table.spec-table td:first-child, table.spec-table th:first-child,
  table.spec-table td:nth-child(2), table.spec-table th:nth-child(2),
  table.spec-table td:nth-child(3), table.spec-table th:nth-child(3) { text-align: left; }
  table.cmp-table td.l, table.cmp-table th.l { text-align: left; }
  .cw-pill { color: #1d4ed8; background: #dbeafe; padding: 2px 6px; border-radius: 4px; font-weight: 600; }
  .ccw-pill { color: #b91c1c; background: #fee2e2; padding: 2px 6px; border-radius: 4px; font-weight: 600; }

  /* ---------- Compare Any Two ---------- */
  .compare-controls { display: flex; flex-wrap: wrap; gap: 16px; align-items: center; }
  .compare-controls label { font-size: 13px; font-weight: 700; display: flex; align-items: center; gap: 6px; }
  .sel { padding: 7px 10px; border-radius: 6px; border: 1px solid #94a3b8; font-size: 13px; background: #fff; min-width: 280px; }
  .tool-btn { padding: 7px 14px; border-radius: 6px; border: 1px solid #94a3b8; background: #f8fafc; cursor: pointer; font-weight: 600; font-size: 13px; }
  .tool-btn:hover { background: #e2e8f0; }
  .hint { font-size: 12px; color: #64748b; }
  .slot-tag {
    display: inline-block; width: 22px; height: 22px; line-height: 22px; text-align: center;
    border-radius: 50%; color: #fff; font-weight: 800; font-size: 12px; margin-right: 6px;
  }
  .slot-a { background: #2563eb; }
  .slot-b { background: #ea580c; }
  .compare-panes { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 18px; }
  @media (max-width: 1000px) { .compare-panes { grid-template-columns: 1fr; } }
  .pane { background: #fff; border: 2px solid #cbd5e1; border-radius: 10px; padding: 10px; min-width: 0; }
  .pane-a { border-color: #2563eb; }
  .pane-b { border-color: #ea580c; }
  .pane-head { font-size: 15px; margin-bottom: 4px; }
  .pane-stats { font-size: 12px; color: #475569; margin-top: 3px; line-height: 1.5; }
  .pane-plot { width: 100%; height: 620px; }
  .win { background: #dcfce7; color: #166534; font-weight: 700; }
  .diff-bad { color: #b91c1c; font-weight: 700; }
  .zero { color: #94a3b8; }
  tr.row-a td:first-child, tr.row-a td:nth-child(2) { border-left: 4px solid #2563eb; }
  tr.row-b td:first-child, tr.row-b td:nth-child(2) { border-left: 4px solid #ea580c; }
  tr.row-d td { background: #f1f5f9; font-weight: 600; border-bottom: 2px solid #94a3b8; }
  .summary-line { font-size: 13px; line-height: 1.6; margin: 4px 0 10px; color: #334155; }
  .section-title { font-size: 15px; font-weight: 700; margin-bottom: 8px; }
</style>
</head>
<body>

<div class="topbar">
  <div>
    <h1>Omnidirectional 8-Rotor UAV — Compare, Inspect &amp; Browse Configurations</h1>
    <div class="sub">Use <b>Compare Any Two</b> to pick any two configurations (dropdowns, or the <b>A</b>/<b>B</b> buttons on the cards) and see them side by side with every coordinate, thrust vector and metric. Hover any rotor in a 3D view for its full data.</div>
  </div>
  <div class="mode-btns">
    <button id="btn-mode-compare" class="btn" onclick="setViewMode('compare')">⇄ Compare Any Two</button>
    <button id="btn-mode-grid" class="btn" onclick="setViewMode('grid')">⊞ All 8 (2×4 Grid)</button>
    <button id="btn-mode-detail" class="btn" onclick="setViewMode('detail')">🔍 Single Inspector</button>
    <select id="quick-select" class="btn" style="background:#0f172a;" onchange="selectConfigAndDetail(parseInt(this.value))"></select>
  </div>
</div>

<div class="container">
  <!-- 8 summary cards: click = inspect (or assign next slot in compare mode); A / B chips assign directly -->
  <div id="cards-container" class="cards-grid"></div>

  <!-- VIEW 1: ALL 8 SIDE-BY-SIDE (2x4 3D GRID) -->
  <div id="panel-grid" class="panel">
    __GRID_HTML__
  </div>

  <!-- VIEW 2: SINGLE-CONFIG 3D INSPECTOR -->
  <div id="panel-detail" class="panel hidden">
    <div id="plotly-detail-div" style="width:100%;height:760px;"></div>
  </div>

  <!-- VIEW 3: COMPARE ANY TWO -->
  <div id="panel-compare" class="hidden">
    <div class="panel compare-controls">
      <label><span class="slot-tag slot-a">A</span><select id="sel-a" class="sel" onchange="onSelectChanged()"></select></label>
      <button class="tool-btn" onclick="swapSlots()" title="Swap A and B">⇄ Swap</button>
      <label><span class="slot-tag slot-b">B</span><select id="sel-b" class="sel" onchange="onSelectChanged()"></select></label>
      <label style="font-weight:600;"><input type="checkbox" id="sync-cam" checked onchange="onSyncToggled()"> Sync cameras</label>
      <span class="hint">Tip: in this view, clicking a card fills A then B alternately.</span>
    </div>

    <div class="compare-panes">
      <div class="pane pane-a">
        <div class="pane-head" id="head-a"></div>
        <div id="plot-a" class="pane-plot"></div>
      </div>
      <div class="pane pane-b">
        <div class="pane-head" id="head-b"></div>
        <div id="plot-b" class="pane-plot"></div>
      </div>
    </div>

    <div class="panel">
      <div class="section-title">Configuration metrics — A vs B <span class="hint">(green = better value; Δ = B − A)</span></div>
      <div class="spec-table-wrap">
        <table class="cmp-table">
          <thead><tr>
            <th class="l">Metric</th>
            <th><span class="slot-tag slot-a">A</span><span id="mh-a"></span></th>
            <th><span class="slot-tag slot-b">B</span><span id="mh-b"></span></th>
            <th>Δ (B − A)</th>
          </tr></thead>
          <tbody id="cmp-metrics-body"></tbody>
        </table>
      </div>
    </div>

    <div class="panel">
      <div class="section-title">Rotor-by-rotor coordinates &amp; thrust vectors — A vs B</div>
      <div class="summary-line" id="cmp-summary"></div>
      <div class="spec-table-wrap">
        <table class="cmp-table">
          <thead><tr>
            <th class="l">Rotor</th><th class="l">Cfg</th><th class="l">Spin</th><th class="l">Octant</th>
            <th>x [mm]</th><th>y [mm]</th><th>z [mm]</th><th>|r| [mm]</th>
            <th>u_x</th><th>u_y</th><th>u_z</th><th>Tilt α [°]</th><th>Arm len [mm]</th>
            <th>|Δr| [mm]</th><th>Thrust angle A↔B [°]</th>
          </tr></thead>
          <tbody id="cmp-rotor-body"></tbody>
        </table>
      </div>
      <div class="hint" style="margin-top:8px;">Rotors are matched by index (rotor k in A vs rotor k in B). Two configurations can be geometrically equivalent under a rotor relabelling or rotation, so large index-matched differences do not always mean different geometry.</div>
    </div>
  </div>

  <!-- Single-config rotor table (grid + inspector modes) -->
  <div class="panel" id="panel-single-table">
    <div id="table-header" style="font-size:15px; font-weight:700; margin-bottom:10px; color:#0f172a;"></div>
    <div class="spec-table-wrap">
      <table class="spec-table">
        <thead>
          <tr>
            <th>Rotor</th><th>Spin Parity</th><th>Octant</th>
            <th>x [mm]</th><th>y [mm]</th><th>z [mm]</th><th>Radius |r| [mm]</th>
            <th>Thrust u_x</th><th>Thrust u_y</th><th>Thrust u_z</th><th>Polar Tilt α</th>
            <th>Arm length [mm]</th>
          </tr>
        </thead>
        <tbody id="rotor-table-body"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const CONFIG_META = __META_JSON__;
const DETAIL_DATA = __DETAIL_DATA_JSON__;
const DETAIL_LAYOUT = __DETAIL_LAYOUT_JSON__;
const PLOT_CONFIG = { responsive: true, displaylogo: false };

let currentConfigIdx = __INIT_IDX__;
let slotA = __INIT_A__;
let slotB = __INIT_B__;
let nextSlot = "A";
let currentMode = "__INIT_MODE__";
let syncing = false;

// ------------------------------------------------------------------ helpers
const cloneJSON = (x) => JSON.parse(JSON.stringify(x));
const f = (v, d) => Number(v).toFixed(d);
function sgn(v, d) {
  const s = Number(v).toFixed(d);
  if (Number(s) === 0) return (0).toFixed(d);
  return (v > 0 ? "+" : "") + s;
}
const cfgTitle = (cfg) => `${cfg.is_best ? "★ " : ""}Config #${cfg.num} (${cfg.sym})`;
const spinPill = (spin) => spin > 0
  ? '<span class="cw-pill">+1 (CW)</span>'
  : '<span class="ccw-pill">-1 (CCW)</span>';

// -------------------------------------------------------------- 3D plotting
function renderPlot(divId, idx, kind) {
  const el = document.getElementById(divId);
  if (typeof Plotly === "undefined") {
    el.textContent = "Plotly failed to load (the page needs internet access for the Plotly CDN, or re-run with --offline).";
    return Promise.resolve();
  }
  const cfg = CONFIG_META[idx];
  const data = cloneJSON(DETAIL_DATA[idx]);
  const layout = cloneJSON(DETAIL_LAYOUT);
  if (kind === "detail") {
    layout.uirevision = "detail";
    layout.height = 760;
    layout.margin = { l: 0, r: 0, b: 0, t: 95 };
    layout.title = {
      text: `<b>${cfgTitle(cfg)} — Full 3D Inspection</b><br>` +
            `Spin [${cfg.spin_short}] | σ_min,W = ${cfg.wrench} | Composite = ${cfg.composite} | ` +
            `Mean |r| = ${cfg.rmean} | COM Offset = ${cfg.com}`,
      x: 0.02, y: 0.96,
    };
    layout.legend = { x: 0.82, y: 0.95, bgcolor: "rgba(255,255,255,0.88)", bordercolor: "#cbd5e1", borderwidth: 1 };
  } else {
    layout.uirevision = "cmp";
    layout.height = 620;
    layout.margin = { l: 0, r: 0, b: 0, t: 5 };
    layout.legend = {
      orientation: "h", x: 0.5, xanchor: "center", y: 0, yanchor: "bottom",
      bgcolor: "rgba(255,255,255,0.88)", bordercolor: "#cbd5e1", borderwidth: 1, font: { size: 10 },
    };
  }
  return Plotly.react(el, data, layout, PLOT_CONFIG);
}

function attachCameraSync() {
  ["plot-a", "plot-b"].forEach((id) => {
    const el = document.getElementById(id);
    if (!el || el._syncBound || typeof el.on !== "function") return;
    el._syncBound = true;
    el.on("plotly_relayout", (ev) => {
      if (syncing || !document.getElementById("sync-cam").checked) return;
      const cam = ev && ev["scene.camera"];
      if (!cam) return;
      syncing = true;
      const other = id === "plot-a" ? "plot-b" : "plot-a";
      Plotly.relayout(other, { "scene.camera": cam }).then(() => { syncing = false; }, () => { syncing = false; });
    });
  });
}

function onSyncToggled() {
  if (!document.getElementById("sync-cam").checked || typeof Plotly === "undefined") return;
  const a = document.getElementById("plot-a");
  if (a && a.layout && a.layout.scene && a.layout.scene.camera) {
    syncing = true;
    Plotly.relayout("plot-b", { "scene.camera": a.layout.scene.camera }).then(() => { syncing = false; }, () => { syncing = false; });
  }
}

// -------------------------------------------------------------- cards / selects
function renderCards() {
  const cardsDiv = document.getElementById("cards-container");
  cardsDiv.innerHTML = "";
  CONFIG_META.forEach((cfg, idx) => {
    const card = document.createElement("div");
    let cls = "cfg-card" + (cfg.is_best ? " best-card" : "");
    if (currentMode === "compare") {
      if (idx === slotA) cls += " sel-a";
      if (idx === slotB) cls += " sel-b";
    } else if (idx === currentConfigIdx) {
      cls += " selected";
    }
    card.className = cls;
    card.onclick = () => cardClicked(idx);
    const actionTxt = currentMode === "compare" ? `Set ${nextSlot} →` : "Inspect 3D Detail →";
    card.innerHTML = `
      <div class="card-title">Config #${cfg.num} ${cfg.is_best ? '<span class="badge-best">★ BEST</span>' : ""}</div>
      <div class="card-sym" title="${cfg.sym}">${cfg.sym}</div>
      <div class="card-metric">
        <div>Wrench: <b>${cfg.wrench}</b></div>
        <div>Composite: <b>${cfg.composite}</b></div>
        <div>Mean |r|: <b>${cfg.rmean}</b></div>
        <div>Spin: <span style="font-family:monospace;font-size:10px">[${cfg.spin_short}]</span></div>
      </div>
      <div class="card-foot">
        <span class="chip chip-a ${idx === slotA ? "on" : ""}" data-slot="A" title="Show in slot A">A</span>
        <span class="chip chip-b ${idx === slotB ? "on" : ""}" data-slot="B" title="Show in slot B">B</span>
        <span class="card-action">${actionTxt}</span>
      </div>`;
    card.querySelectorAll(".chip").forEach((ch) => {
      ch.onclick = (ev) => { ev.stopPropagation(); setSlot(ch.dataset.slot, idx); };
    });
    cardsDiv.appendChild(card);
  });
}

function populateSelects() {
  ["sel-a", "sel-b", "quick-select"].forEach((id) => {
    const el = document.getElementById(id);
    el.innerHTML = "";
    CONFIG_META.forEach((cfg, idx) => {
      const o = document.createElement("option");
      o.value = idx;
      o.textContent = `${cfg.is_best ? "★ " : ""}Config #${cfg.num} (${cfg.sym}) — W: ${cfg.wrench} | C: ${cfg.composite}`;
      el.appendChild(o);
    });
  });
  syncSelects();
}

function syncSelects() {
  document.getElementById("sel-a").value = slotA;
  document.getElementById("sel-b").value = slotB;
  document.getElementById("quick-select").value = currentConfigIdx;
}

function cardClicked(idx) {
  if (currentMode === "compare") setSlot(nextSlot, idx);
  else selectConfigAndDetail(idx);
}

function setSlot(slot, idx) {
  if (slot === "A") slotA = idx; else slotB = idx;
  nextSlot = slot === "A" ? "B" : "A";
  syncSelects();
  if (currentMode !== "compare") setViewMode("compare");
  else { renderCards(); renderCompare(); }
}

function onSelectChanged() {
  slotA = parseInt(document.getElementById("sel-a").value);
  slotB = parseInt(document.getElementById("sel-b").value);
  renderCards();
  renderCompare();
}

function swapSlots() {
  const t = slotA; slotA = slotB; slotB = t;
  syncSelects();
  renderCards();
  renderCompare();
}

// ------------------------------------------------------------ single-config table
function updateRotorTable(idx) {
  const cfg = CONFIG_META[idx];
  document.getElementById("table-header").innerHTML =
    `${cfg.is_best ? "★ " : ""}Config #${cfg.num} (${cfg.sym}) — Rotor Coordinates, Arm Radii & Unit Thrust Vectors &nbsp;|&nbsp; ` +
    `<span style="font-weight:500;font-size:13px;color:#475569;">Mass: ${cfg.mass} &nbsp;•&nbsp; COM Offset: ${cfg.com} &nbsp;•&nbsp; Mean Arm Radius: ${cfg.rmean}</span>`;
  document.getElementById("rotor-table-body").innerHTML = cfg.rotors.map((r) => `<tr>
      <td><b>Rotor ${r.id}</b></td>
      <td>${spinPill(r.spin)}</td>
      <td style="font-family:monospace;font-weight:600;">${r.octant}</td>
      <td>${sgn(r.x, 1)}</td><td>${sgn(r.y, 1)}</td><td>${sgn(r.z, 1)}</td>
      <td><b>${f(r.rmag, 1)}</b></td>
      <td>${sgn(r.ux, 3)}</td><td>${sgn(r.uy, 3)}</td><td>${sgn(r.uz, 3)}</td>
      <td>${f(r.tilt, 1)}°</td>
      <td>${f(r.arm_len, 1)}</td>
    </tr>`).join("");
}

// ---------------------------------------------------------------- compare view
function paneHeadHTML(cfg, tag) {
  return `<span class="slot-tag slot-${tag.toLowerCase()}">${tag}</span><b>${cfgTitle(cfg)}</b>` +
    `<div class="pane-stats">Spin [${cfg.spin_short}] &nbsp;•&nbsp; σ_min,W <b>${cfg.wrench}</b> &nbsp;•&nbsp; Composite <b>${cfg.composite}</b><br>` +
    `Mean |r| ${cfg.rmean} &nbsp;•&nbsp; COM offset ${cfg.com} &nbsp;•&nbsp; Mass ${cfg.mass}</div>`;
}

function numRow(label, a, b, d, unit, better) {
  const delta = b - a;
  let ca = "", cb = "";
  if (better && Math.abs(delta) > 1e-12) {
    const bWins = better === "high" ? delta > 0 : delta < 0;
    if (bWins) cb = "win"; else ca = "win";
  }
  const dc = Math.abs(delta) < 1e-12 ? "zero" : "";
  return `<tr><td class="l">${label}</td><td class="${ca}">${f(a, d)}${unit}</td>` +
         `<td class="${cb}">${f(b, d)}${unit}</td><td class="${dc}">${sgn(delta, d)}${unit}</td></tr>`;
}

function textRow(label, a, b) {
  const same = String(a) === String(b);
  return `<tr><td class="l">${label}</td><td>${a}</td><td>${b}</td><td class="${same ? "zero" : ""}">${same ? "same" : "differs"}</td></tr>`;
}

function renderMetrics(A, B) {
  document.getElementById("mh-a").textContent = `Config #${A.num}`;
  document.getElementById("mh-b").textContent = `Config #${B.num}`;
  const rows = [];
  rows.push(textRow("Symmetry pattern", A.sym, B.sym));
  rows.push(textRow("Spin pattern (rotors 1–8)", `[${A.spin_short}]`, `[${B.spin_short}]`));
  rows.push(textRow("Feasible", A.feasible ? "Yes" : "No", B.feasible ? "Yes" : "No"));
  rows.push(textRow("Overall best?", A.is_best ? "★ Yes" : "No", B.is_best ? "★ Yes" : "No"));
  rows.push(numRow("Wrench score σ_min,W", A.wrench_v, B.wrench_v, 4, "", "high"));
  rows.push(numRow("Composite score", A.composite_v, B.composite_v, 4, "", "high"));
  rows.push(numRow("Mean arm radius |r|", A.rmean_v, B.rmean_v, 2, " mm"));
  rows.push(numRow("Std-dev of |r|", A.rstd_v, B.rstd_v, 2, " mm"));
  rows.push(numRow("Min |r|", A.rmin_v, B.rmin_v, 2, " mm"));
  rows.push(numRow("Max |r|", A.rmax_v, B.rmax_v, 2, " mm"));
  rows.push(numRow("Closest rotor pair distance", A.min_pair_mm, B.min_pair_mm, 2, " mm"));
  rows.push(numRow("Centre-of-mass offset", A.com_v, B.com_v, 3, " mm", "low"));
  rows.push(numRow("COM x", A.com_vec[0], B.com_vec[0], 3, " mm"));
  rows.push(numRow("COM y", A.com_vec[1], B.com_vec[1], 3, " mm"));
  rows.push(numRow("COM z", A.com_vec[2], B.com_vec[2], 3, " mm"));
  rows.push(numRow("Total mass", A.mass_v, B.mass_v, 4, " kg"));
  rows.push(numRow("Total arm length", A.arm_len_total, B.arm_len_total, 1, " mm"));
  rows.push(numRow("Total arm mass", A.arm_mass_total, B.arm_mass_total, 1, " g"));
  rows.push(textRow("CW / CCW rotors", `${A.n_cw} / ${A.n_ccw}`, `${B.n_cw} / ${B.n_ccw}`));
  rows.push(numRow("Mean polar tilt α", A.tilt_mean, B.tilt_mean, 1, "°"));
  document.getElementById("cmp-metrics-body").innerHTML = rows.join("");
}

function renderRotorCompare(A, B) {
  let html = "";
  let sumD = 0, sumAng = 0, maxD = -1, maxDid = 0, maxAng = -1, maxAngId = 0, flips = 0;
  const n = Math.min(A.rotors.length, B.rotors.length);
  const rowCells = (r, cls, tag) => `<tr class="${cls}">
      <td class="l"><b>Rotor ${r.id}</b></td>
      <td class="l"><span class="slot-tag slot-${tag.toLowerCase()}" style="margin:0">${tag}</span></td>
      <td class="l">${spinPill(r.spin)}</td>
      <td class="l" style="font-family:monospace;font-weight:600;">${r.octant}</td>
      <td>${sgn(r.x, 2)}</td><td>${sgn(r.y, 2)}</td><td>${sgn(r.z, 2)}</td><td><b>${f(r.rmag, 2)}</b></td>
      <td>${sgn(r.ux, 4)}</td><td>${sgn(r.uy, 4)}</td><td>${sgn(r.uz, 4)}</td>
      <td>${f(r.tilt, 1)}</td><td>${f(r.arm_len, 1)}</td><td></td><td></td></tr>`;
  for (let k = 0; k < n; k++) {
    const a = A.rotors[k], b = B.rotors[k];
    const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
    const dist = Math.hypot(dx, dy, dz);
    const dot = a.ux * b.ux + a.uy * b.uy + a.uz * b.uz;
    const ang = Math.acos(Math.max(-1, Math.min(1, dot))) * 180 / Math.PI;
    const flipped = a.spin !== b.spin;
    if (flipped) flips++;
    sumD += dist; sumAng += ang;
    if (dist > maxD) { maxD = dist; maxDid = a.id; }
    if (ang > maxAng) { maxAng = ang; maxAngId = a.id; }
    const z = (v, d) => (Math.abs(v) < 0.5 * Math.pow(10, -d) ? "zero" : "");
    html += rowCells(a, "row-a", "A");
    html += rowCells(b, "row-b", "B");
    html += `<tr class="row-d">
      <td class="l">Rotor ${a.id}</td><td class="l">Δ</td>
      <td class="l ${flipped ? "diff-bad" : "zero"}">${flipped ? "flipped" : "same"}</td>
      <td class="l ${a.octant === b.octant ? "zero" : "diff-bad"}">${a.octant === b.octant ? "same" : "moved"}</td>
      <td class="${z(dx, 2)}">${sgn(dx, 2)}</td><td class="${z(dy, 2)}">${sgn(dy, 2)}</td><td class="${z(dz, 2)}">${sgn(dz, 2)}</td>
      <td class="${z(b.rmag - a.rmag, 2)}">${sgn(b.rmag - a.rmag, 2)}</td>
      <td class="${z(b.ux - a.ux, 4)}">${sgn(b.ux - a.ux, 4)}</td><td class="${z(b.uy - a.uy, 4)}">${sgn(b.uy - a.uy, 4)}</td><td class="${z(b.uz - a.uz, 4)}">${sgn(b.uz - a.uz, 4)}</td>
      <td class="${z(b.tilt - a.tilt, 1)}">${sgn(b.tilt - a.tilt, 1)}</td>
      <td class="${z(b.arm_len - a.arm_len, 1)}">${sgn(b.arm_len - a.arm_len, 1)}</td>
      <td><b>${f(dist, 2)}</b></td><td><b>${f(ang, 1)}</b></td></tr>`;
  }
  document.getElementById("cmp-rotor-body").innerHTML = html;
  document.getElementById("cmp-summary").innerHTML =
    `Mean rotor displacement <b>${f(sumD / n, 2)} mm</b> (largest: rotor ${maxDid}, ${f(maxD, 2)} mm) &nbsp;•&nbsp; ` +
    `Mean thrust-direction change <b>${f(sumAng / n, 1)}°</b> (largest: rotor ${maxAngId}, ${f(maxAng, 1)}°) &nbsp;•&nbsp; ` +
    `Spin direction differs on <b>${flips}</b> of ${n} rotors`;
}

function renderCompare() {
  const A = CONFIG_META[slotA], B = CONFIG_META[slotB];
  document.getElementById("head-a").innerHTML = paneHeadHTML(A, "A");
  document.getElementById("head-b").innerHTML = paneHeadHTML(B, "B");
  renderMetrics(A, B);
  renderRotorCompare(A, B);
  Promise.all([renderPlot("plot-a", slotA, "cmp"), renderPlot("plot-b", slotB, "cmp")]).then(() => {
    attachCameraSync();
    window.dispatchEvent(new Event("resize"));
  });
}

// ------------------------------------------------------------------ modes
function renderDetail() {
  updateRotorTable(currentConfigIdx);
  renderPlot("plotly-detail-div", currentConfigIdx, "detail").then(() => window.dispatchEvent(new Event("resize")));
}

function setViewMode(mode) {
  currentMode = mode;
  const show = (id, on) => document.getElementById(id).classList.toggle("hidden", !on);
  show("panel-grid", mode === "grid");
  show("panel-detail", mode === "detail");
  show("panel-compare", mode === "compare");
  show("panel-single-table", mode !== "compare");
  show("quick-select", mode !== "compare");
  ["grid", "detail", "compare"].forEach((m) =>
    document.getElementById("btn-mode-" + m).classList.toggle("active", m === mode));
  syncSelects();
  renderCards();
  if (mode === "detail") renderDetail();
  else if (mode === "compare") renderCompare();
  else {
    updateRotorTable(currentConfigIdx);
    window.dispatchEvent(new Event("resize"));
  }
}

function selectConfigAndDetail(idx) {
  currentConfigIdx = idx;
  setViewMode("detail");
}

window.addEventListener("DOMContentLoaded", () => {
  populateSelects();
  setViewMode(currentMode);
});
</script>
</body>
</html>
'''


def _json_for_script(obj):
    """JSON that is safe to inline inside a <script> tag."""
    return json.dumps(obj).replace("</", "<\\/")


def build_combined_dashboard_html(states, initial_idx=2, init_a=None, init_b=None,
                                  init_mode="compare", offline=False):
    """
    Generates a single self-contained HTML dashboard with three views:
      1. 'Compare Any Two'  - pick any two configurations (A / B) and see them side by
                              side in 3D, with a metrics table and a rotor-by-rotor
                              coordinate / thrust-vector table including differences.
      2. 'All 8 (2x4 Grid)' - every configuration at once.
      3. 'Single Inspector' - one configuration in full detail.
    """
    fig_grid = build_side_by_side_figure(states)
    detail_data, detail_layout = build_detail_payload(states)
    grid_html = fig_grid.to_html(
        full_html=False, include_plotlyjs=True if offline else "cdn", div_id="plotly-grid-div"
    )

    n_cfg = len(states)
    if init_a is None:
        init_a = initial_idx
    if init_b is None:
        best = [i for i, s in enumerate(states) if s["is_overall_best"] and i != init_a]
        others = [i for i in range(n_cfg) if i != init_a]
        init_b = best[0] if best else (others[0] if others else init_a)

    meta_list = []
    for idx, st in enumerate(states):
        details = rotor_details(st)
        spin_short = ",".join("+1" if s > 0 else "-1" for s in st["spin"])
        sym = SYMMETRY_LABELS[idx] if idx < len(SYMMETRY_LABELS) else f"Pattern {idx + 1}"

        rr = st["r"].T
        dmat = np.linalg.norm(rr[:, None, :] - rr[None, :, :], axis=2)
        min_pair_mm = float(dmat[np.triu_indices(N, 1)].min() * 1000.0)
        r_mag_mm = st["r_mag"] * 1000.0

        rotors = []
        for d in details:
            rotors.append({
                "id": d["id"], "spin": d["spin"], "octant": d["octant"],
                "x": round(d["x"], 6), "y": round(d["y"], 6), "z": round(d["z"], 6),
                "rmag": round(d["rmag"], 6),
                "ux": round(d["ux"], 8), "uy": round(d["uy"], 8), "uz": round(d["uz"], 8),
                "tilt": round(d["tilt"], 6),
                "arm_len": round(d["arm_len"], 6), "arm_mass_g": round(d["arm_mass_g"], 6),
            })

        meta_list.append({
            "index": idx,
            "num": idx + 1,
            "sym": sym,
            "is_best": st["is_overall_best"],
            "feasible": st["feasible"],
            "spin_short": spin_short,
            "wrench": f"{st['wrench_score']:.4f}",
            "composite": f"{st['composite_score']:.4f}",
            "rmean": f"{st['r_mean_mm']:.1f} ± {st['r_std_mm']:.1f} mm",
            "com": f"{st['com_mm']:.1f} mm",
            "mass": f"{st['total_mass']:.3f} kg",
            # raw numbers for the comparison tables
            "wrench_v": st["wrench_score"],
            "composite_v": st["composite_score"],
            "rmean_v": st["r_mean_mm"],
            "rstd_v": st["r_std_mm"],
            "rmin_v": float(r_mag_mm.min()),
            "rmax_v": float(r_mag_mm.max()),
            "min_pair_mm": min_pair_mm,
            "com_v": st["com_mm"],
            "com_vec": [float(c * 1000.0) for c in st["com"]],
            "mass_v": float(st["total_mass"]),
            "arm_len_total": float(st["H_arm"].sum() * 1000.0),
            "arm_mass_total": float(st["m_arm"].sum() * 1000.0),
            "n_cw": int(np.sum(st["spin"] > 0)),
            "n_ccw": int(np.sum(st["spin"] < 0)),
            "tilt_mean": float(np.mean([d["tilt"] for d in details])),
            "rotors": rotors,
        })

    html = DASHBOARD_TEMPLATE
    replacements = {
        "__META_JSON__": _json_for_script(meta_list),
        "__DETAIL_DATA_JSON__": _json_for_script(detail_data),
        "__DETAIL_LAYOUT_JSON__": _json_for_script(detail_layout),
        "__INIT_IDX__": str(int(initial_idx)),
        "__INIT_A__": str(int(init_a)),
        "__INIT_B__": str(int(init_b)),
        "__INIT_MODE__": init_mode,
        "__GRID_HTML__": grid_html,   # last, so its content is never scanned for placeholders
    }
    for key, val in replacements.items():
        html = html.replace(key, val)
    return html


def load_configs(json_path):
    if json_path and os.path.isfile(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"Loaded {len(data)} configurations from {json_path}")
        return data
    print(f"Using {len(DEFAULT_CONFIGS)} embedded configurations from drone_opt_results.json")
    return DEFAULT_CONFIGS


def main():
    parser = argparse.ArgumentParser(
        description="Visualize the 8 omnidirectional UAV configurations: compare any two side by side, "
                    "view all 8 in a grid, or inspect one in full 3D detail."
    )
    parser.add_argument("--json", default="drone_opt_results.json", help="Path to drone_opt_results.json")
    parser.add_argument("--mode", choices=["compare", "grid", "detail"], default="compare",
                        help="View to open first (default: compare)")
    parser.add_argument("--a", type=int, default=None, help="Config number (1..8) for slot A in compare view")
    parser.add_argument("--b", type=int, default=None, help="Config number (1..8) for slot B in compare view")
    parser.add_argument("--config", type=int, default=3,
                        help="Initial configuration number (1..8) for the single inspector (default: 3 = Overall Best)")
    parser.add_argument("--arm-radius", type=float, default=R_arm, help="Carbon arm radius in meters (default: 0.01; use 0.005 for 10mm OD tube)")
    parser.add_argument("--out", default="drone_all_8_inspection.html", help="Output HTML file path")
    parser.add_argument("--offline", action="store_true", help="Embed plotly.js in the HTML (bigger file, no internet needed)")
    parser.add_argument("--no-open", action="store_true", help="Don't open the browser automatically")
    args = parser.parse_args()

    raw_configs = load_configs(args.json)
    states = [compute_derived_state(cfg, arm_radius=args.arm_radius) for cfg in raw_configs]

    clamp = lambda v: max(0, min(len(states) - 1, v - 1))
    init_idx = clamp(args.config)
    init_a = clamp(args.a) if args.a is not None else None
    init_b = clamp(args.b) if args.b is not None else None

    print("=" * 86)
    print(f"{'Cfg #':<6} | {'Symmetry':<24} | {'Wrench':<8} | {'Composite':<9} | {'Mean |r| (mm)':<15} | {'COM (mm)':<8}")
    print("-" * 86)
    for idx, st in enumerate(states):
        star = "★" if st["is_overall_best"] else " "
        sym = SYMMETRY_LABELS[idx] if idx < len(SYMMETRY_LABELS) else f"Pattern {idx + 1}"
        print(
            f"{star} #{idx + 1:<3} | {sym:<24} | {st['wrench_score']:<8.4f} | "
            f"{st['composite_score']:<9.4f} | {st['r_mean_mm']:>5.1f} ± {st['r_std_mm']:<5.1f}  | {st['com_mm']:<8.1f}"
        )
    print("=" * 86)

    try:
        html_content = build_combined_dashboard_html(
            states, initial_idx=init_idx, init_a=init_a, init_b=init_b,
            init_mode=args.mode, offline=args.offline,
        )
    except ImportError:
        raise SystemExit("Plotly is not installed. Run: pip install plotly")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html_content)

    path = os.path.realpath(args.out)
    print(f"Saved interactive dashboard to: {path}")
    if not args.no_open:
        webbrowser.open("file://" + path)


if __name__ == "__main__":
    main()
