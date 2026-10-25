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
            showlegend=(k == 0), hoverinfo="skip", scene=scene_name,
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
            hovertext=(
                f"<b>Rotor {k + 1} ({tag})</b><br>"
                f"r = [{r[0,k]*1000:.1f}, {r[1,k]*1000:.1f}, {r[2,k]*1000:.1f}] mm<br>"
                f"|r| = {state['r_mag'][k]*1000:.1f} mm<br>"
                f"u = [{uk[0]:.3f}, {uk[1]:.3f}, {uk[2]:.3f}]"
            ),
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
            hoverinfo="skip", scene=scene_name,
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


def build_detail_switcher_figure(states, initial_idx=2):
    """
    Builds a full-detail 3D figure Containing all 8 configurations with an interactive
    dropdown & quick-select buttons to inspect any 1 configuration in full detail.
    """
    import plotly.graph_objects as go

    fig = go.Figure()
    trace_ranges = []

    for idx, st in enumerate(states):
        start_t = len(fig.data)
        traces = build_config_traces(
            st, include_wakes=True, include_bound=True, n_angles=28
        )
        is_vis = (idx == initial_idx)
        for tr in traces:
            tr.visible = is_vis
            fig.add_trace(tr)
        end_t = len(fig.data)
        trace_ranges.append((start_t, end_t))

    total_traces = len(fig.data)
    buttons = []
    for idx, st in enumerate(states):
        vis_mask = [False] * total_traces
        s_i, e_i = trace_ranges[idx]
        for t_i in range(s_i, e_i):
            vis_mask[t_i] = True

        spin_txt = ",".join("+1" if s > 0 else "-1" for s in st["spin"])
        star = "★ " if st["is_overall_best"] else ""
        sym = SYMMETRY_LABELS[idx] if idx < len(SYMMETRY_LABELS) else f"Pattern {idx + 1}"
        title_html = (
            f"<b>{star}Config #{idx + 1} ({sym}) — Full 3D Multiphysics Inspection</b><br>"
            f"Spin [{spin_txt}] | σ_min,W = {st['wrench_score']:.4f} | "
            f"Composite = {st['composite_score']:.4f} | "
            f"Mean |r| = {st['r_mean_mm']:.1f} ± {st['r_std_mm']:.1f} mm | "
            f"COM Offset = {st['com_mm']:.1f} mm"
        )
        buttons.append(dict(
            label=f"{star}Config #{idx + 1}: W={st['wrench_score']:.4f} | C={st['composite_score']:.4f}",
            method="update",
            args=[
                {"visible": vis_mask},
                {"title.text": title_html},
            ],
        ))

    init_st = states[initial_idx]
    init_spin_txt = ",".join("+1" if s > 0 else "-1" for s in init_st["spin"])
    init_star = "★ " if init_st["is_overall_best"] else ""
    init_sym = SYMMETRY_LABELS[initial_idx] if initial_idx < len(SYMMETRY_LABELS) else f"Pattern {initial_idx + 1}"

    fig.update_layout(
        height=760,
        title=dict(
            text=(
                f"<b>{init_star}Config #{initial_idx + 1} ({init_sym}) — Full 3D Multiphysics Inspection</b><br>"
                f"Spin [{init_spin_txt}] | σ_min,W = {init_st['wrench_score']:.4f} | "
                f"Composite = {init_st['composite_score']:.4f} | "
                f"Mean |r| = {init_st['r_mean_mm']:.1f} ± {init_st['r_std_mm']:.1f} mm | "
                f"COM Offset = {init_st['com_mm']:.1f} mm"
            ),
            x=0.02, y=0.96,
        ),
        updatemenus=[
            dict(
                type="dropdown",
                direction="down",
                active=initial_idx,
                x=0.02, y=1.08,
                xanchor="left", yanchor="top",
                bgcolor="#f8fafc",
                bordercolor="#94a3b8",
                borderwidth=1,
                font=dict(size=13, color="#0f172a"),
                buttons=buttons,
            )
        ],
        scene=dict(
            xaxis=dict(title="X [m]", range=[-0.28, 0.28]),
            yaxis=dict(title="Y [m]", range=[-0.28, 0.28]),
            zaxis=dict(title="Z [m]", range=[-0.28, 0.28]),
            aspectmode="cube",
        ),
        legend=dict(
            x=0.82, y=0.95, bgcolor="rgba(255,255,255,0.88)",
            bordercolor="#cbd5e1", borderwidth=1
        ),
        margin=dict(l=0, r=0, b=0, t=95),
    )
    return fig, trace_ranges


# =============================================================================
# 5. Complete Interactive HTML Dashboard Builder (Grid + Detail + Rotor Table)
# =============================================================================
def build_combined_dashboard_html(states, initial_idx=2):
    """
    Generates a single self-contained HTML dashboard with:
      1. Top selector bar to switch between 'All 8 Side-by-Side (2x4 Grid)'
         and 'Detailed Single-Config Inspector (Config #1..#8)'.
      2. Clickable summary cards for all 8 configurations (clicking any card
         opens that configuration in the Detailed 3D Inspector).
      3. Full rotor-by-rotor geometry & thrust specification table for the
         currently selected configuration.
    """
    fig_grid = build_side_by_side_figure(states)
    fig_detail, trace_ranges = build_detail_switcher_figure(states, initial_idx=initial_idx)

    grid_html = fig_grid.to_html(full_html=False, include_plotlyjs="cdn", div_id="plotly-grid-div")
    detail_html = fig_detail.to_html(full_html=False, include_plotlyjs=False, div_id="plotly-detail-div")

    # Prepare metadata JSON for client-side card & table updates
    meta_list = []
    for idx, st in enumerate(states):
        spin_txt = ["+1 (CW)" if s > 0 else "-1 (CCW)" for s in st["spin"]]
        spin_short = ",".join("+1" if s > 0 else "-1" for s in st["spin"])
        sym = SYMMETRY_LABELS[idx] if idx < len(SYMMETRY_LABELS) else f"Pattern {idx + 1}"
        rotors = []
        for k in range(N):
            rx, ry, rz = st["r"][:, k] * 1000.0
            ux, uy, uz = st["u"][:, k]
            rmag = st["r_mag"][k] * 1000.0
            tilt_deg = float(np.degrees(np.arccos(np.clip(uz, -1.0, 1.0))))
            octant = f"({'+' if rx >= 0 else '-'},{'+' if ry >= 0 else '-'},{'+' if rz >= 0 else '-'})"
            rotors.append({
                "id": k + 1,
                "spin": spin_txt[k],
                "octant": octant,
                "x": f"{rx:+.1f}",
                "y": f"{ry:+.1f}",
                "z": f"{rz:+.1f}",
                "rmag": f"{rmag:.1f}",
                "ux": f"{ux:+.3f}",
                "uy": f"{uy:+.3f}",
                "uz": f"{uz:+.3f}",
                "tilt": f"{tilt_deg:.1f}°",
            })
        meta_list.append({
            "index": idx,
            "num": idx + 1,
            "sym": sym,
            "is_best": st["is_overall_best"],
            "spin_short": spin_short,
            "wrench": f"{st['wrench_score']:.4f}",
            "composite": f"{st['composite_score']:.4f}",
            "rmean": f"{st['r_mean_mm']:.1f} ± {st['r_std_mm']:.1f} mm",
            "com": f"{st['com_mm']:.1f} mm",
            "mass": f"{st['total_mass']:.3f} kg",
            "trace_range": trace_ranges[idx],
            "rotors": rotors,
        })

    total_traces = sum(e - s for s, e in trace_ranges)
    meta_json = json.dumps(meta_list)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>8-Rotor Omnidirectional UAV — All 8 Spin Configurations & Detailed 3D Inspector</title>
<style>
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ margin: 0; padding: 0; background: #f1f5f9; color: #0f172a; }}
  .topbar {{
    background: #0f172a; color: white; padding: 14px 24px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; position: sticky; top: 0; z-index: 1000; box-shadow: 0 2px 10px rgba(0,0,0,0.2);
  }}
  .topbar h1 {{ margin: 0; font-size: 18px; font-weight: 700; letter-spacing: 0.2px; }}
  .topbar .sub {{ font-size: 12px; color: #94a3b8; margin-top: 2px; }}
  .mode-btns {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
  .btn {{
    padding: 8px 15px; border-radius: 6px; border: 1px solid #334155;
    background: #1e293b; color: #e2e8f0; cursor: pointer; font-size: 13px; font-weight: 600;
    transition: all 0.15s ease;
  }}
  .btn:hover {{ background: #334155; color: white; }}
  .btn.active {{ background: #2563eb; border-color: #3b82f6; color: white; }}
  .container {{ max-width: 1680px; margin: 0 auto; padding: 16px 20px 40px; }}
  .cards-grid {{
    display: grid; grid-template-columns: repeat(8, 1fr); gap: 8px; margin-bottom: 14px;
  }}
  @media (max-width: 1200px) {{ .cards-grid {{ grid-template-columns: repeat(4, 1fr); }} }}
  .cfg-card {{
    background: white; border: 2px solid #e2e8f0; border-radius: 8px; padding: 10px;
    cursor: pointer; transition: all 0.15s ease; position: relative;
  }}
  .cfg-card:hover {{ border-color: #60a5fa; transform: translateY(-1px); box-shadow: 0 4px 8px rgba(0,0,0,0.06); }}
  .cfg-card.selected {{ border-color: #2563eb; background: #eff6ff; }}
  .cfg-card.best-card {{ border-color: #f59e0b; }}
  .cfg-card.best-card.selected {{ border-color: #d97706; background: #fffbeb; }}
  .badge-best {{
    display: inline-block; background: #f59e0b; color: white; font-size: 10px;
    font-weight: 700; padding: 1px 6px; border-radius: 4px; margin-left: 4px;
  }}
  .card-title {{ font-size: 13px; font-weight: 700; color: #0f172a; margin-bottom: 2px; }}
  .card-sym {{ font-size: 11px; color: #64748b; margin-bottom: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .card-metric {{ font-size: 11px; line-height: 1.45; color: #334155; }}
  .card-metric b {{ color: #0f172a; }}
  .card-action {{
    margin-top: 6px; font-size: 11px; font-weight: 600; color: #2563eb;
    text-align: right;
  }}
  .panel {{
    background: white; border-radius: 10px; border: 1px solid #cbd5e1;
    box-shadow: 0 2px 6px rgba(0,0,0,0.04); padding: 12px; margin-bottom: 18px;
  }}
  .hidden {{ display: none !important; }}
  .spec-table-wrap {{ overflow-x: auto; }}
  table.spec-table {{
    width: 100%; border-collapse: collapse; font-size: 12.5px; text-align: right;
  }}
  table.spec-table th, table.spec-table td {{
    padding: 8px 10px; border-bottom: 1px solid #e2e8f0;
  }}
  table.spec-table th {{
    background: #f8fafc; color: #334155; font-weight: 700; text-transform: uppercase; font-size: 11px;
  }}
  table.spec-table td:first-child, table.spec-table th:first-child,
  table.spec-table td:nth-child(2), table.spec-table th:nth-child(2),
  table.spec-table td:nth-child(3), table.spec-table th:nth-child(3) {{
    text-align: left;
  }}
  .cw-pill {{ color: #1d4ed8; background: #dbeafe; padding: 2px 6px; border-radius: 4px; font-weight: 600; }}
  .ccw-pill {{ color: #b91c1c; background: #fee2e2; padding: 2px 6px; border-radius: 4px; font-weight: 600; }}
</style>
</head>
<body>

<div class="topbar">
  <div>
    <h1>Omnidirectional 8-Rotor UAV — Multi-Configuration 3D Comparison & Inspector</h1>
    <div class="sub">Click any configuration card below to inspect it in full 3D detail (with Vena Contracta wakes, motors, arms & rotor table), or view all 8 side-by-side.</div>
  </div>
  <div class="mode-btns">
    <button id="btn-mode-grid" class="btn active" onclick="setViewMode('grid')">⊞ All 8 Side-by-Side (2×4 Grid)</button>
    <button id="btn-mode-detail" class="btn" onclick="setViewMode('detail')">🔍 Detailed 1-of-8 Inspector</button>
    <select id="quick-select" class="btn" style="background:#0f172a;" onchange="selectConfigAndDetail(parseInt(this.value))">
    </select>
  </div>
</div>

<div class="container">
  <!-- 8 Interactive Summary Cards -->
  <div id="cards-container" class="cards-grid"></div>

  <!-- VIEW 1: ALL 8 SIDE-BY-SIDE (2x4 3D GRID) -->
  <div id="panel-grid" class="panel">
    {grid_html}
  </div>

  <!-- VIEW 2: DETAILED SINGLE-CONFIG 3D INSPECTOR + ROTOR TABLE -->
  <div id="panel-detail" class="panel hidden">
    {detail_html}
  </div>

  <!-- Rotor-by-Rotor Coordinates & Orientation Table for Selected Configuration -->
  <div class="panel">
    <div id="table-header" style="font-size:15px; font-weight:700; margin-bottom:10px; color:#0f172a;"></div>
    <div class="spec-table-wrap">
      <table class="spec-table">
        <thead>
          <tr>
            <th>Rotor</th>
            <th>Spin Parity</th>
            <th>Octant</th>
            <th>x [mm]</th>
            <th>y [mm]</th>
            <th>z [mm]</th>
            <th>Radius |r| [mm]</th>
            <th>Thrust u_x</th>
            <th>Thrust u_y</th>
            <th>Thrust u_z</th>
            <th>Polar Tilt α</th>
          </tr>
        </thead>
        <tbody id="rotor-table-body"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const CONFIG_META = {meta_json};
const TOTAL_DETAIL_TRACES = {total_traces};
let currentConfigIdx = {initial_idx};
let currentMode = "grid";

function renderCardsAndDropdown() {{
  const cardsDiv = document.getElementById("cards-container");
  const selectEl = document.getElementById("quick-select");
  cardsDiv.innerHTML = "";
  selectEl.innerHTML = "";

  CONFIG_META.forEach((cfg, idx) => {{
    // Dropdown option
    const opt = document.createElement("option");
    opt.value = idx;
    opt.textContent = (cfg.is_best ? "★ " : "") + `Config #${{cfg.num}} (${{cfg.sym}}) — W: ${{cfg.wrench}}`;
    if (idx === currentConfigIdx) opt.selected = true;
    selectEl.appendChild(opt);

    // Card
    const card = document.createElement("div");
    card.className = "cfg-card" + (cfg.is_best ? " best-card" : "") + (idx === currentConfigIdx ? " selected" : "");
    card.onclick = () => selectConfigAndDetail(idx);
    card.innerHTML = `
      <div class="card-title">
        Config #${{cfg.num}} ${{cfg.is_best ? '<span class="badge-best">★ BEST</span>' : ''}}
      </div>
      <div class="card-sym" title="${{cfg.sym}}">${{cfg.sym}}</div>
      <div class="card-metric">
        <div>Wrench: <b>${{cfg.wrench}}</b></div>
        <div>Composite: <b>${{cfg.composite}}</b></div>
        <div>Mean |r|: <b>${{cfg.rmean}}</b></div>
        <div>Spin: <span style="font-family:monospace;font-size:10px">[${{cfg.spin_short}}]</span></div>
      </div>
      <div class="card-action">Inspect 3D Detail →</div>
    `;
    cardsDiv.appendChild(card);
  }});
}}

function updateRotorTable(idx) {{
  const cfg = CONFIG_META[idx];
  const header = document.getElementById("table-header");
  header.innerHTML = `${{cfg.is_best ? '★ ' : ''}}Config #${{cfg.num}} (${{cfg.sym}}) — Rotor Coordinates, Arm Radii & Unit Thrust Vectors &nbsp;|&nbsp; <span style="font-weight:500;font-size:13px;color:#475569;">Mass: ${{cfg.mass}} &nbsp;•&nbsp; COM Offset: ${{cfg.com}} &nbsp;•&nbsp; Mean Arm Radius: ${{cfg.rmean}}</span>`;

  const tbody = document.getElementById("rotor-table-body");
  tbody.innerHTML = cfg.rotors.map(r => {{
    const pillClass = r.spin.includes("+1") ? "cw-pill" : "ccw-pill";
    return `<tr>
      <td><b>Rotor ${{r.id}}</b></td>
      <td><span class="${{pillClass}}">${{r.spin}}</span></td>
      <td style="font-family:monospace;font-weight:600;">${{r.octant}}</td>
      <td>${{r.x}}</td>
      <td>${{r.y}}</td>
      <td>${{r.z}}</td>
      <td><b>${{r.rmag}}</b></td>
      <td>${{r.ux}}</td>
      <td>${{r.uy}}</td>
      <td>${{r.uz}}</td>
      <td>${{r.tilt}}</td>
    </tr>`;
  }}).join("");
}}

function switchDetailPlotly(idx) {{
  const cfg = CONFIG_META[idx];
  const detailDiv = document.getElementById("plotly-detail-div");
  if (!detailDiv || typeof Plotly === "undefined") return;

  const visMask = new Array(TOTAL_DETAIL_TRACES).fill(false);
  const [startT, endT] = cfg.trace_range;
  for (let i = startT; i < endT; i++) visMask[i] = true;

  const star = cfg.is_best ? "★ " : "";
  const titleHtml = `<b>${{star}}Config #${{cfg.num}} (${{cfg.sym}}) — Full 3D Multiphysics Inspection</b><br>` +
    `Spin [${{cfg.spin_short}}] | σ_min,W = ${{cfg.wrench}} | Composite = ${{cfg.composite}} | ` +
    `Mean |r| = ${{cfg.rmean}} | COM Offset = ${{cfg.com}}`;

  Plotly.update(detailDiv, {{"visible": visMask}}, {{
    "title.text": titleHtml,
    "updatemenus[0].active": idx
  }});
}}

function setViewMode(mode) {{
  currentMode = mode;
  const gridPanel = document.getElementById("panel-grid");
  const detailPanel = document.getElementById("panel-detail");
  const btnGrid = document.getElementById("btn-mode-grid");
  const btnDetail = document.getElementById("btn-mode-detail");

  if (mode === "grid") {{
    gridPanel.classList.remove("hidden");
    detailPanel.classList.add("hidden");
    btnGrid.classList.add("active");
    btnDetail.classList.remove("active");
    window.dispatchEvent(new Event("resize"));
  }} else {{
    gridPanel.classList.add("hidden");
    detailPanel.classList.remove("hidden");
    btnGrid.classList.remove("active");
    btnDetail.classList.add("active");
    window.dispatchEvent(new Event("resize"));
    switchDetailPlotly(currentConfigIdx);
  }}
}}

function selectConfigAndDetail(idx) {{
  currentConfigIdx = idx;
  renderCardsAndDropdown();
  updateRotorTable(idx);
  setViewMode("detail");
}}

window.addEventListener("DOMContentLoaded", () => {{
  renderCardsAndDropdown();
  updateRotorTable(currentConfigIdx);
}});
</script>
</body>
</html>
"""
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
        description="Visualize all 8 omnidirectional UAV configurations side-by-side and inspect any 1 in full 3D detail."
    )
    parser.add_argument("--json", default="drone_opt_results.json", help="Path to drone_opt_results.json")
    parser.add_argument("--config", type=int, default=3, help="Initial configuration number (1..8) to focus in detail view (default: 3 = Overall Best)")
    parser.add_argument("--arm-radius", type=float, default=R_arm, help="Carbon arm radius in meters (default: 0.01; use 0.005 for 10mm OD tube)")
    parser.add_argument("--out", default="drone_all_8_inspection.html", help="Output HTML file path")
    parser.add_argument("--no-open", action="store_true", help="Don't open the browser automatically")
    args = parser.parse_args()

    raw_configs = load_configs(args.json)
    states = [compute_derived_state(cfg, arm_radius=args.arm_radius) for cfg in raw_configs]

    # Pick initial config (1-based index from CLI, clamped to valid range)
    init_idx = max(0, min(len(states) - 1, args.config - 1))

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
        html_content = build_combined_dashboard_html(states, initial_idx=init_idx)
    except ImportError:
        raise SystemExit("Plotly is not installed. Run: pip install plotly")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html_content)

    path = os.path.realpath(args.out)
    print(f"Saved interactive 8-config dashboard to: {path}")
    if not args.no_open:
        webbrowser.open("file://" + path)


if __name__ == "__main__":
    main()
