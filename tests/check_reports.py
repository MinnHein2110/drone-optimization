"""
Report consistency for the config in DRONE_OPT_CONFIG: a design that fails its hover job must never be reported
with a payload capacity above 0, a side force, angular acceleration or contact force above 0, a tilt range that
reaches the attitude cap (and a design that passes must reach it), or a safety factor of 1 or more; and a stopped-motor case
that fails must never show a factor of 1 or more.  (Version 3.0 broke these in some one-way-motor cases.)
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.argv = ["opt.py"]
import numpy as np
import opt

rng = np.random.default_rng(4)
N = opt.N
b = np.array(opt.design_bounds(N))
spin = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(N)])
bad = dict(payload=0, side_force=0, safety_factor=0, motor_out=0, agility=0, contact_force=0, tilt_range=0)
n = n_fail = 0
for k in range(400):
    x = opt.seed_guess(spin, rng.uniform(0.118, 0.144) * opt._SEED_SCALE, rng.uniform(45, 65), rng.choice([-1.0, 1.0]),
                       twist=rng.uniform(0, 6.28), order=rng.permutation(N))
    x = np.clip(x + rng.normal(0, np.tile([0.02, 0.3, 0.3, 0.5, 0.6], N) * rng.uniform(0, 1.5)), b[:, 0], b[:, 1])
    a = opt.analyze_configuration(x, spin, detail=True)
    if a["payload_kg"] is None:
        continue
    n += 1
    if not a["hover_ok"]:
        n_fail += 1
        bad["payload"] += a["payload_kg"] > 1e-9
        bad["side_force"] += a["side_force_n"] > 1e-9
        bad["safety_factor"] += a["hover_safety_factor"] >= 1.0
        bad["agility"] += a["agility_rad_s2"] > 1e-9
        bad["contact_force"] += a["contact_force_n"] > 1e-9
        if a["tilt_range_rad"] is not None:
            bad["tilt_range"] += a["tilt_range_rad"] > 0.0 and a["tilt_range_rad"] >= opt.ATT_CAP   # 0 = not even upright
    elif a["tilt_range_rad"] is not None:      # a design that does its job reaches at least the required tilt
        bad["tilt_range"] += a["tilt_range_rad"] < opt.ATT_CAP * (1 - 1e-6)
    mf = a["motor_failure"]
    if mf is not None and not mf["ok"] and min(mf["safety_factors"]) >= 1.0:
        bad["motor_out"] += 1
ok = sum(bad.values()) == 0
name = os.path.basename(os.environ.get("DRONE_OPT_CONFIG", "defaults"))
print(f"  {'PASS' if ok else 'FAIL'}  reports consistent on {name}: {n} designs, {n_fail} fail the job"
      + ("" if ok else f"; inconsistent: {bad}"))
sys.exit(0 if ok else 1)
