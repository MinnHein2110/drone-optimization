"""
Checks of the propulsion coupling (propulsion.py + opt.py, version 3.4; 3.5: propeller by name, battery by label),
on examples/pythrust_hex13.yaml.

Each number opt.py takes from PyThrust is compared with an independent computation:
  1. fitted power curve  = PyThrust operating points at thrusts that were NOT used for the fit (within 3 %)
  2. full throttle       : no motor, ESC or pack current above its limit; the bus voltage = OCV - R x pack current
  3. c_tau               = shaft torque / thrust of PyThrust operating points (within 5 % from 30 to 90 % thrust:
                           opt.py's drag torque is linear in thrust, the real one drifts a few percent)
  4. time constant       = 63 % rise time of a simulated small voltage step of the motor + propeller (within 10 %)
  5. flight-time table   = direct battery integration at powers between the table points (within 1 %)
  6. reference power     = a general constrained solver (thrusts sharing the weight, curved power law)
  7. flight-limited payload: the drone still meets min_flight_time_min with that payload, and not with 2 % more
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CFG = os.path.join(ROOT, "examples", "pythrust_hex13.yaml")
sys.path.insert(0, ROOT)
sys.argv = ["opt.py", "--config", CFG]
os.environ.pop("DRONE_OPT_PROPULSION", None)
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import minimize

import opt                     # noqa: E402
import propulsion as pr        # noqa: E402

fails = 0


def check(name, cond, detail=""):
    global fails
    fails += (not cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name} {detail}")


cfg = opt.CFG
spec = opt.ROTOR_TYPES["base"]
d = spec["derived"]
base_dir = os.path.dirname(CFG)
p = spec["propulsion"]
prop = pr.find_propeller(p, spec["D_prop"], base_dir)[0]
motor = pr.load_motor(p, base_dir)
unit = pr.Unit("base", opt.N, prop, motor, p, spec["m_prop"], spec["m_motor"], spec["D_motor"], spec["D_prop"])
pack = pr.Pack(cfg["battery"], cfg["power"], base_dir)
rho = opt.AIR_DENSITY
print(f"== {os.path.basename(CFG)}: {opt.N} rotors, max thrust {d['T_fwd']:.2f} N, pack {pack.name}")

# 1. power curve at thrusts between the fit points
v_nom = pack.ocv(0.5)
errs = []
for frac in np.linspace(0.12, 0.97, 9) + 0.013:
    op, _ = unit.at_thrust(frac * d["T_fwd"], v_nom, rho)
    fit = d["c0_pow"] + d["k_pow"] * op.thrust_n ** d["p_pow"]
    errs.append(abs(fit / op.battery_power_w - 1.0))
check("fitted power curve = PyThrust between the fit points (within 3%)", max(errs) < 0.03, f"(max {max(errs):.2%})")

# 2. full throttle: limits and sag
v, pts, th, i_pack, limit = pr.full_throttle([unit], pack, rho, pack.max_thrust_charge)
op = pts["base"]
ocv, r_int = pack.thevenin(pack.max_thrust_charge)
ok = (op.motor_current_a <= unit.i_limit * (1 + 1e-5) and i_pack <= pack.max_current * (1 + 1e-5)
      and abs(v - (ocv - r_int * i_pack)) < 1e-4 * ocv and abs(op.thrust_n - d["T_fwd"]) < 1e-9 * d["T_fwd"])
check("full throttle within the motor/ESC/pack current limits, bus voltage = OCV - R I", ok,
      f"({op.motor_current_a:.1f} A of {unit.i_limit:.0f} A, pack {i_pack:.1f} of {pack.max_current:.0f} A, {limit['base']})")

# 3. c_tau
ratios = []
for frac in (0.3, 0.5, 0.7, 0.9):
    op, _ = unit.at_thrust(frac * d["T_fwd"], v_nom, rho)
    ratios.append(op.torque_nm / op.thrust_n)
err = max(abs(r / d["c_tau"] - 1.0) for r in ratios)
check("torque / thrust of PyThrust points stays within 5% of c_tau (30-90% thrust)", err < 0.05, f"(max {err:.2%})")

# 4. time constant from a simulated voltage step (first-order motor model, as the solver uses with these settings)
hov = d["hover_ref"]
kv_rad = motor.kv_rpm_per_v * np.pi / 30.0
kt = 1.0 / (kv_rad * motor.torque_constant_kv_ratio)
R = motor.resistance_ohm + unit.system.resistance_ohm


def domega(w, V):
    I = (V - w / kv_rad) / R
    Q = prop.thrust_torque(rho, 0.0, w * 30.0 / np.pi)[1]
    return (kt * (I - motor.get_no_load_current(w * 30.0 / np.pi)) - Q) / unit.inertia


w0 = hov["rpm"] * np.pi / 30.0
# the voltage that holds w0 steady, then a 1 % step
V0 = w0 / kv_rad + R * (prop.thrust_torque(rho, 0.0, hov["rpm"])[1] / kt + motor.get_no_load_current(hov["rpm"]))
V1 = 1.01 * V0
w, t, dt = w0, 0.0, 1e-5
traj = []
while t < 1.5:
    k1 = domega(w, V1); k2 = domega(w + 0.5 * dt * k1, V1); k3 = domega(w + 0.5 * dt * k2, V1); k4 = domega(w + dt * k3, V1)
    w += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    t += dt
    traj.append((t, w))
w_end = traj[-1][1]
t63 = next(tt for tt, ww in traj if ww - w0 >= 0.632 * (w_end - w0))
err = abs(t63 / d["time_constant"] - 1.0)
check("time constant = 63% rise time of a simulated 1% voltage step (within 10%)", err < 0.10,
      f"({1000 * d['time_constant']:.1f} ms vs {1000 * t63:.1f} ms simulated)")

# 5. flight-time table
ft = d and opt.FLIGHT_TABLE
errs = []
for P in np.concatenate((np.geomspace(60.0, 1500.0, 7), np.linspace(1500.0, 1900.0, 5))) * 1.037:
    direct = pack.flight_minutes(P)
    if direct > 0.5:
        errs.append(abs(pr.flight_minutes_from_table(ft, P) / direct - 1.0))
check("flight-time table = direct battery integration between its points (within 1%)", max(errs) < 0.01,
      f"(max {max(errs):.2%})")

# 6. reference power with curved power laws
tab = opt.rotor_table(opt.N)
mass = opt.BOX_MASS_TOTAL + float(np.sum(tab.m_rotor))
W = mass * opt.GRAVITY
k = tab.k_fwd * np.linspace(0.9, 1.1, opt.N)          # make the rotors differ so the split is not trivial
tab2 = type("T", (), dict(k_fwd=k, p_pow=tab.p_pow, power_offset=tab.power_offset))
ref = opt.reference_power(tab2, mass)
res = minimize(lambda T: float(np.sum(k * np.abs(T) ** tab.p_pow)), np.full(opt.N, W / opt.N),
               constraints=[{"type": "eq", "fun": lambda T: np.sum(T) - W}], bounds=[(0, None)] * opt.N,
               method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
err = abs(ref - (res.fun + tab.power_offset)) / ref
check("reference power = general solver (curved power law, unequal rotors)", err < 1e-6, f"(rel. error {err:.1e})")

# 7. flight-limited payload on a valid design: search briefly for one
rng = np.random.default_rng(3)
spin = np.array([1.0, -1.0] * (opt.N // 2))
found = None
for _ in range(400):
    x = opt.seed_guess(spin, rng.uniform(0.118, 0.144) * opt._SEED_SCALE, rng.uniform(45, 65), rng.choice([-1.0, 1.0]),
                       twist=rng.uniform(0, 6.28))
    a = opt.analyze_configuration(x, spin, detail=True)
    if a["hover_ok"] and a["power"] is not None:
        found = (x, a)
        break
if found is None:
    check("flight-limited payload (found a test design)", False)
else:
    x, a = found
    G = a["wrench_matrix"]
    lever = opt.PAYLOAD_POS - a["com_vector"]
    req = 35.0                                     # a requirement that binds for this design
    old = opt.REQ_FLIGHT_MIN
    opt.REQ_FLIGHT_MIN = req
    upper = 3.0
    mp = opt.payload_for_flight(G, a["total_mass"], tab, lever, upper)
    f_at = opt.hover_power(G, a["total_mass"], tab, mp, lever)["flight_time_min"]
    pw_more = opt.hover_power(G, a["total_mass"], tab, mp * 1.02 + 1e-3, lever)
    f_more = None if pw_more is None else pw_more["flight_time_min"]
    opt.REQ_FLIGHT_MIN = old
    ok = (mp == 0.0 and (f_at is None or f_at < req)) or (f_at >= req and (f_more is None or f_more < req or mp >= upper))
    check("flight-limited payload: meets the hover time with it, not with 2% more", ok,
          f"({mp:.3f} kg: {f_at:.1f} min, +2%: {f_more if f_more is None else round(f_more, 1)} min, required {req})")

# 8. version 3.6: full throttle keeps the pack above its cutoff voltage, at the end of the flight
racing = dict(p, motor_kv=700, motor_resistance=0.05, motor_max_current=200, esc_max_current=None)
unit8 = pr.Unit("base", 8, prop, pr.load_motor(racing, base_dir), racing, 0.03, 0.12, 0.045, spec["D_prop"])
small = pr.Pack(dict(pack="6S 3000mAh 100C"), dict(usable_fraction=0.8, battery_wh=0.0), base_dir)
v, pts, th, i_pack, limit = pr.full_throttle([unit8], small, rho, small.max_thrust_charge)
check("small pack, strong motors: held at the cutoff voltage, 20% charge",
      abs(v - small.cutoff_v) < 1e-3 * v and limit["base"] == "battery cutoff voltage" and abs(small.max_thrust_charge - 0.2) < 1e-9,
      f"({v / 6:.3f} V per cell, throttle {th['base']:.2f})")
check("2% more throttle would go below it",
      pr.solve_bus([unit8], {"base": 1.02 * th["base"]}, small, small.max_thrust_charge, rho)[0] < small.cutoff_v)
v2, pts2, *_ = pr.full_throttle([unit8], small, rho, small.max_thrust_charge, 300.0)
check("rotors without data load the pack too: less thrust is left", pts2["base"].thrust_n < pts["base"].thrust_n - 1e-3)
fixed = pr.Pack(dict(voltage=22.2, max_current=30.0), dict(usable_fraction=0.8, battery_wh=100.0), base_dir)
check("fixed-voltage pack: no flight time above its current limit",
      fixed.flight_minutes(22.2 * 29.0) > 0.0 and fixed.flight_minutes(22.2 * 31.0) == 0.0)

# 9. version 3.6: reverse thrust follows the parts; a type with its own typed prop or thrust keeps its numbers
over = {"propulsion": {k: v_ for k, v_ in cfg["propulsion"].items()}, "battery": {"pack": cfg["battery"]["pack"]},
        "motor": {"max_thrust_reverse": 10.0},
        "rotor_types": {"steer": {"count": 2, "propeller": {"diameter": 0.127}, "motor": {"max_thrust_forward": 9.0, "max_thrust_reverse": 6.0}},
                        "lift": {"count": 6}}}
os.environ.pop("DRONE_OPT_PROPULSION", None)
c9 = opt._deep_merge(opt.DEFAULT_CONFIG, over)
opt._check_config(c9, over)
types = opt.resolve_rotor_types(c9, base_dir)
check("reversible rotor with propeller data: reverse = 0.73 x the computed forward thrust",
      types["lift"]["derived"] is not None and abs(types["lift"]["T_rev"] - 0.73 * types["lift"]["T_fwd"]) < 1e-9,
      f"({types['lift']['T_fwd']:.1f} / {types['lift']['T_rev']:.1f} N)")
check("a type with typed prop and thrust keeps them", types["steer"]["derived"] is None and types["steer"]["T_fwd"] == 9.0
      and types["steer"]["D_prop"] == 0.127 and types["steer"]["T_rev"] == 6.0)

print("ALL PROPULSION CHECKS PASSED" if fails == 0 else f"{fails} PROPULSION CHECK(S) FAILED")
sys.exit(1 if fails else 0)
