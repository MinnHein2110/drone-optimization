"""
Checks of the thrust lost in other rotors' air streams (version 3.7, wash.py and wake.thrust_loss): against wind-tunnel
numbers, symmetry, averaging error, smoothness, one-way and mixed rotors, the settings, and how opt.py uses it.
"""
import copy
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.argv = ["opt.py"]
os.environ["DRONE_OPT_CONFIG"] = os.path.join(ROOT, "drone_config.yaml")
import numpy as np
import opt
import wash

fails = 0
rng = np.random.default_rng(5)


def check(name, cond, detail=""):
    global fails
    fails += (not cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name} {detail}")


def pair(side, behind, strength=1.0, R=(0.1194, 0.1194), v=(6.0, 6.0), v_rev=(0.0, 0.0), flip=1.0, p=None, ct=None):
    """Loss (forward, reverse) of rotor 2, `behind` diameters of rotor 1 downstream of it and `side` diameters off its axis."""
    D = 2.0 * R[0]
    pos = np.array([[0.0, side * D], [0.0, 0.0], [0.0, -behind * D]])
    u = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, flip]])
    p = wash.CALIBRATION["pitch_ratio"] if p is None else p
    ct = wash.CALIBRATION["ct"] if ct is None else ct
    f, r, _ = wash.thrust_loss(pos, u, np.array(R), np.array(v), np.array(v_rev), np.full(2, p), np.full(2, ct), strength)
    return float(f[1]), float(r[1])


print("== thrust lost in other rotors' streams")
# 1. the tests it was tuned to (Aerospace 2024, 11, 865)
left = {k: 1.0 - pair(*k)[0] for k in wash.CALIBRATION["thrust_left"]}
err = max(abs(left[k] - v) for k, v in wash.CALIBRATION["thrust_left"].items())
check("one propeller behind another: thrust left within 0.03 of the wind-tunnel test", err < 0.03,
      str({f"{k[1]:g} D": (round(left[k], 2), v) for k, v in wash.CALIBRATION["thrust_left"].items()}))
gain = {z: (1.0 - pair(1.0, z)[0]) / (1.0 - pair(0.0, z)[0]) for z in wash.CALIBRATION["sideways_gain"]}
err = max(abs(gain[z] / v - 1.0) for z, v in wash.CALIBRATION["sideways_gain"].items())
check("moved one diameter sideways: gain within 6% of the test", err < 0.06,
      str({f"{z:g} D": (round(gain[z], 2), v) for z, v in wash.CALIBRATION["sideways_gain"].items()}))
# 2. a test it was not tuned to (arXiv 2507.09463): 0.65-0.70 left at 2.9 D, 0.95-0.98 beyond 13.6 D
mid, low = [[1.0 - pair(0.0, z, k)[0] for z in (2.9, 13.6)] for k in (1.0, wash.STRENGTH["low"])]
check("another test (stacked quadrotors): 'middle' is on the safe side, 'low' within 0.05",
      mid[0] < 0.65 and mid[1] < 0.95 and 0.60 < low[0] < 0.75 and 0.90 < low[1] < 1.0,
      f"(left at 2.9 / 13.6 D: middle {mid[0]:.2f} / {mid[1]:.2f}, low {low[0]:.2f} / {low[1]:.2f}, test 0.65-0.70 / 0.95-0.98)")

# 3. the numbers do not depend on how the drone is turned, moved or numbered
N = 8


def layout():
    """Random places and directions, with the 1 cm between propellers that every valid design keeps (geometry.clearance)."""
    while True:
        q, u = rng.normal(size=(3, N)), rng.normal(size=(3, N))
        q, u = q / np.linalg.norm(q, axis=0) * rng.uniform(0.15, 0.40, N), u / np.linalg.norm(u, axis=0)
        if all(opt.hw_clearance(q[:, i], u[:, i], R[i], 0.01, q[:, j], u[:, j], R[j], 0.01, 1.0, 1e9, opt.REFINE_STEPS) >= 0.01
               for i in range(N) for j in range(i)):
            return q, u


R = rng.uniform(0.05, 0.09, N)
vf, vr = rng.uniform(12.0, 20.0, N), rng.uniform(0.0, 14.0, N) * (np.arange(N) > 1)
pr, ct = rng.uniform(0.4, 1.0, N), rng.uniform(0.08, 0.18, N)
designs = [layout() for _ in range(300)]
fine = wash._disc_points(24, 64)
e_turn = e_avg = 0.0
hit = 0
for p, u in designs:
    a = np.array(wash.thrust_loss(p, u, R, vf, vr, pr, ct)[:2])
    hit += np.max(a) > 0.02
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    k = rng.permutation(N)
    b = np.array(wash.thrust_loss((q @ p + rng.normal(size=(3, 1)))[:, k], (q @ u)[:, k], R[k], vf[k], vr[k], pr[k], ct[k])[:2])
    e_turn = max(e_turn, np.max(np.abs(a[:, k] - b)))
    W = wash.disc_wash(np.ascontiguousarray(p.T), np.ascontiguousarray(u.T), R, vf, vr, fine)
    e_avg = max(e_avg, np.max(np.abs(a - wash._losses(W, vf, vr, pr, ct, 1.0))))
check("turning, moving and renumbering a layout changes a loss by less than 0.005", e_turn < 0.005,
      f"(largest change {e_turn:.4f}; {hit} of {len(designs)} random layouts have losses above 2%)")
check("average over 24 points of the disc = average over 1536 points, within 0.005", e_avg < 0.005, f"(largest error {e_avg:.4f})")

# 4. no jumps: a rotor carried through a stream, in all three directions; half the step = about half the change
worst = 0.0
for path in (lambda s: (3.0 * s - 1.5, 2.0), lambda s: (0.3, 6.0 * s - 3.0), lambda s: (4.0 * s - 2.0, 0.05)):
    for flip in (1.0, -1.0):
        big = [np.max(np.abs(np.diff([pair(*path(s), v_rev=(5.0, 5.0), flip=flip) for s in np.linspace(0, 1, n)], axis=0)))
               for n in (2001, 4001)]
        worst = max(worst, big[1] / max(big[0], 1e-12))
check("no jumps when a rotor moves through a stream, between rotors or past a propeller plane", worst < 0.75,
      f"(half the step gives at most {worst:.2f} x the change)")

# 5. one-way rotors blow to one side only; reversible ones to both; size matters
check("a one-way rotor does nothing to a rotor on its intake side", pair(0.0, -2.0) == (0.0, 0.0))
check("a reversible one does", pair(0.0, -2.0, v_rev=(5.0, 5.0))[1] > 0.3)
check("rotors facing each other lose thrust too, up to 30%", 0.2 < pair(0.0, 2.0, flip=-1.0)[0] <= 0.30 + 1e-9,
      f"({pair(0.0, 2.0, flip=-1.0)[0]:.2f})")
small, large = pair(0.0, 1.0, R=(0.12, 0.05))[0], pair(0.0, 2.0, R=(0.05, 0.12))[0]
check("a small rotor in a big rotor's stream loses more than the other way round", small > large + 0.1, f"({small:.2f} / {large:.2f})")
check("a flat propeller loses more than a steep one", pair(0.0, 2.0, p=0.5)[0] > pair(0.0, 2.0, p=0.9)[0] + 0.05)

# 6. which cases the tests cover
def group(side, behind, tilt=0.0, vr2=0.0, duct=False):
    D = 0.2388
    pos = np.array([[0.0, side * D], [0.0, 0.0], [0.0, -behind * D]])
    u = np.array([[0.0, np.sin(tilt)], [0.0, 0.0], [1.0, np.cos(tilt)]])
    rr, v, vrr = np.full(2, D / 2), np.full(2, 6.0), np.array([0.0, vr2])
    W = wash.thrust_loss(pos, u, rr, v, vrr, np.full(2, 0.53), np.full(2, 0.1))[2]
    return wash.classify(pos, u, rr, W, v, vrr, [duct, False])[1]["group"]


got = [group(0.2, 3.0), group(0.0, 3.0, tilt=0.6), group(0.0, 3.0, vr2=4.0), group(0.0, 0.5), group(0.0, 3.0, duct=True), group(4.0, 3.0)]
check("the report says what tests cover", got == ["tested", "rough", "rough", "not covered", "not covered", "none"], str(got))

# 7. settings: strength, pitch
print("== settings and use in opt.py")
vals = [wash.parse_strength(v) for v in (False, None, "off", "low", "Middle", "high", 0, 0.5, 2)]
check("wake.thrust_loss: off, low, middle, high or a number", vals == [0.0, 0.0, 0.0, 0.7, 1.0, 1.3, 0.0, 0.5, 2.0], str(vals))


def types(extra):
    cfg = opt._deep_merge(opt.DEFAULT_CONFIG, extra)
    opt._check_config(cfg, extra)
    keep = opt._apply_propulsion
    opt._apply_propulsion = lambda *a: None                 # the names only: no propeller data needed here
    try:
        t = opt.resolve_rotor_types(cfg, ROOT)
    finally:
        opt._apply_propulsion = keep
    return {k: round(v["pitch_ratio"], 3) for k, v in t.items()}


PACK = {"battery": {"voltage": 22.2}}
got = [types({})["base"], types({"propeller": {"pitch": 0.109}})["base"], types({"propulsion": {"prop": "APC 13x6.5E", "motor_kv": 440}, **PACK})["base"]]
check("pitch: typical, typed, or from the propeller's name", got == [0.7, 0.858, 0.5], str(got))
two = {**PACK, "rotors": {"layout": ["base"] * 4 + ["big"] * 4}, "propeller": {"pitch": 0.0635}}
got = [types({**two, "rotor_types": {"big": t}})["big"] for t in (
    {"propeller": {"diameter": 0.254}}, {"propeller": {"diameter": 0.254, "pitch": 0.0635}}, {"propulsion": {"prop": "APC 10x7E", "motor_kv": 700}})]
check("pitch of a second rotor type: same shape, its own number, its own name", got == [0.5, 0.25, 0.7], str(got))
bad = 0
for extra in ({"wake": {"thrust_loss": "strong"}}, {"wake": {"thrust_loss": -1}}, {"wake": {"thrust_loss": True}},
              {"propeller": {"pitch": 4.3}}, {"propeller": {"pitch": "4.3 inch"}}):
    try:
        types(extra)
    except (ValueError, TypeError):
        bad += 1
check("wrong values are refused", bad == 5, f"({bad} of 5)")

# 8. opt.py: off = the plain limits; on = the lowered ones everywhere
spin = np.array([1.0, -1.0] * 4)
sig = np.tile([0.008, 0.12, 0.12, 0.2, 0.25], 8)
b = np.array(opt.design_bounds(8))
tab = opt.rotor_table(8)
n = lower = same = higher = 0
worst = None
for _ in range(400):
    x = np.clip(opt.seed_guess(spin, rng.uniform(0.12, 0.14), rng.uniform(48, 62), rng.choice([-1.0, 1.0])) + rng.normal(0, sig),
                b[:, 0], b[:, 1])
    keep, opt.THRUST_LOSS = opt.THRUST_LOSS, 0.0
    a0 = opt.analyze_configuration(x, spin)
    opt.THRUST_LOSS = keep
    a1 = opt.analyze_configuration(x, spin)
    lim = a1["limits"]
    loss = max(np.max(lim.loss_fwd), np.max(lim.loss_rev))
    n += loss > 0.02
    higher += a1["hover_safety_factor"] > a0["hover_safety_factor"] + 1e-9
    same += a0["limits"] is tab
    if a0["hover_safety_factor"] > 0.3 and (worst is None or loss > worst[0]):
        worst = (loss, x, a0)
check("wake.thrust_loss: off uses the plain limits; on never makes a drone stronger", same == 400 and higher == 0,
      f"({n} of 400 designs with a loss above 2%)")
loss, x, a0 = worst
a = opt.analyze_configuration(x, spin, detail=True)
lim = a["limits"]
G = a["wrench_matrix"]
cap = opt.hover_capability(G[:3], G[3:], a["total_mass"], lim.t_fwd, lim.t_rev_eff)
check("the hover job uses the lowered limits", abs(cap["min_force"] - a["hover_min_force"]) < 1e-9
      and a["hover_min_force"] < a0["hover_min_force"], f"(loss {loss:.0%}: {a0['hover_min_force']:.2f} N without, {a['hover_min_force']:.2f} N with)")
check("the report also gives the safety factor without the loss", abs(a["hover_safety_factor_no_loss"] - a0["hover_safety_factor"]) < 1e-9)
if a["power"] is not None:
    T = np.array(a["power"]["thrusts"])
    check("hover thrusts stay inside the lowered limits", np.all(T <= lim.t_fwd + 1e-6) and np.all(T >= lim.t_lo - 1e-6))
text = "\n".join(opt.wash_text(opt.wash_report(x, lim), a))
check("report lines name the rotors, whose stream it is, and that it is rough", "from rotor" in text and "ROUGH" in text)
rows = opt.rotor_rows(x, spin)
check("mount table: thrust limits alone and in the streams", all(abs(r["thrust_max_in_stream_N"] - v) < 1e-9 and r["thrust_max_N"] == 15.0
                                                                 for r, v in zip(rows, lim.t_fwd)))
sys.exit(1 if fails else 0)
