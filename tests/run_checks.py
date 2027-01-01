"""
All checks of opt.py in one command.

    python tests/run_checks.py                         # everything that needs no earlier version (about 5 minutes on 4 cores)
    python tests/run_checks.py --same v3_7_opt.py      # also: same numbers as version 3.8, 3.7 or 3.6; or 3.3 to 3.5, except the fixes of 3.6
    python tests/run_checks.py --old old_opt.py        # also: same scores as version 2 or 3.0

1. Engine checks (check_engine.py, one run per file in tests/cases/): the exact capability numbers are compared with
   brute-force LP solves (hover job, weakest-direction force, payload, side force, one motor out, minimum weight), the
   hover power with a general solver, and the fast routines with the ones they replaced.
   Propulsion checks (check_propulsion.py: PyThrust numbers against independent computations), lookup checks
   (check_lookup.py: propeller names, data sources, battery labels, motor estimates), checks of the thrust lost in other
   rotors' streams (check_wash.py: against wind-tunnel numbers, symmetry, smoothness, the off switch), checks of the automatic battery and hub
   (check_autosize.py: against hand calculations, the maker's table and opt.py's own numbers), of the thrust table from part names
   (check_thrust.py: the estimate against every real test it did not see, and the ESC size) and search checks (check_search.py:
   a short search, the final refinement, --evaluate, saved settings, refused settings, spin directions) and selection checks
   (check_selection.py: an exact starting layout can win, ties, designs outside the bounds).
2. Report consistency (check_reports.py, on tests/cases/ and tests/cases_reports/): a design that fails its job is
   never reported with a payload, a side force or a safety factor that says otherwise.
3. Same numbers (only with --same): the same designs scored by the earlier file and by this one with
   the case's own settings and tests/legacy_v38.yaml (3.7, 3.8) or tests/legacy_v36.yaml (3.6; every number the same) or, for older files, tests/legacy_v35.yaml.  There only the numbers
   that version 3.6 corrected may differ, and only in the right direction.
4. Reproduction (only with --old): the same against version 2 or 3.0, with tests/legacy_v30.yaml.

The parts run side by side, one per CPU core.
"""
import argparse
import concurrent.futures
import copy
import glob
import json
import os
import pickle
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.join(os.path.dirname(HERE), "opt.py")

LEGACY_CASES = {
    "defaults (8 rotors, every attitude)": {},
    "original 42 axis tests": {"hover_check": {"method": "axis_tests"}},
    "one-way motors, 1.2 margin, uneven reserve": {
        "motor": {"max_thrust_reverse": 0.0, "max_thrust_forward": 25.0},
        "hover_check": {"weight_margin": 1.2, "torque_reserve": [0.5, 1.0, 2.0]}},
    "one-way motors, 42 axis tests": {
        "motor": {"max_thrust_reverse": 0.0, "max_thrust_forward": 25.0}, "hover_check": {"method": "axis_tests"}},
    "6 rotors, 8-inch props, bigger frame": {
        "rotors": {"count": 6}, "propeller": {"diameter": 0.2, "mass": 0.03, "drag_torque_coeff": 0.03},
        "motor": {"max_thrust_forward": 30.0, "max_thrust_reverse": 18.0, "mass": 0.12},
        "geometry": {"radius_max": 0.4, "radius_min": 0.12}, "hub": {"mass": 2.0, "size": [0.14, 0.1, 0.08]},
        "wake": {"length": 0.4}},
    "10 rotors": {"rotors": {"count": 10}, "geometry": {"radius_max": 0.3}},
}
# cases that only exist from version 3.0 on (skipped automatically when the old file is version 2)
V3_CASES = {
    "mixed rotors, upright, payload goal": "../examples/mixed_lift_steer.yaml",
    "off-centre camera and keep-out box, margin goal": "../examples/omni_offset_camera.yaml",
}


# Numbers that version 3.6 corrected on purpose; the legacy settings do not switch these off (see CHANGELOG.md).
FIXED_36 = {
    "arm_frequency_hz", "arm_deflection_m", "arm_tilt_rad", "arm_shortfall",      # arms clamped where they leave the hub box
    "min_clearance", "overlap_penalty", "objective",                              # finer gaps to the hub and other boxes
    "side_force_n",                                                               # side force at a right angle to the weight
}
SIDE_KEYS = {"hover_ok", "hover_penalty", "hover_safety_factor", "hover_min_force", "hover_min_weight", "payload_kg",
             "agility_rad_s2", "contact_force_n", "tilt_range_rad", "goal_value", "goal_score", "net_score", "guide_score",
             "is_feasible"}                                                        # when the job has a side-force reserve
FLIGHT_KEYS = {"extra_penalty", "flight_shortfall", "payload_kg", "goal_value", "goal_score", "net_score",
               "guide_score"}                                                      # with a minimum flight time


def allowed_changes(cfg):
    out = set(FIXED_36)
    if float((cfg.get("hover_check") or {}).get("side_force_reserve", 0.0)) > 0:
        out |= SIDE_KEYS
    if float((cfg.get("requirements") or {}).get("min_flight_time_min", 0.0)) > 0:
        out |= FLIGHT_KEYS
    return out


def wrong_direction(old_rows, new_rows):
    """The corrected numbers may only move one way: up to 3.5 gaps and capabilities were understated, never overstated."""
    bad = set()
    for ro, rn in zip(old_rows, new_rows):
        for key, sign in (("min_clearance", 1), ("overlap_penalty", -1), ("side_force_n", 1), ("hover_safety_factor", 1),
                          ("hover_ok", 1), ("is_feasible", 1), ("flight_shortfall", 1)):
            vo, vn = ro.get(key), rn.get(key)
            if vo is None or vn is None or not np.isfinite(float(vo)):
                continue
            if key in ("side_force_n", "hover_safety_factor") and vo <= 0.0:      # the job is hopeless: how much is no matter
                continue
            if sign * (float(vn) - float(vo)) < -1e-9 * max(1.0, abs(float(vo))):
                bad.add(key)
    return bad


def merge(base, extra):
    out = copy.deepcopy(base)
    for k, v in extra.items():
        out[k] = merge(out.get(k, {}), v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def run(job):
    """One check script in its own process; prints its output in one piece."""
    script, case = job
    env = {k: v for k, v in os.environ.items() if k not in ("DRONE_OPT_CONFIG", "DRONE_OPT_PROPULSION", "DRONE_OPT_AUTO")}
    env.setdefault("OMP_NUM_THREADS", "1")               # the parts already use one core each
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    if case:
        env["DRONE_OPT_CONFIG"] = case
    res = subprocess.run([sys.executable, os.path.join(HERE, script)], env=env, cwd=HERE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    print(res.stdout, end="", flush=True)
    if res.returncode:
        print(f"  ^ {script} {os.path.basename(case or '')} FAILED")
    return res.returncode == 0


def in_parallel(func, jobs):
    """All jobs, one per core.  The first one runs alone when it has to fill numba's compile cache."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        return all(list(pool.map(func, jobs)))


def engine_checks():
    warm = subprocess.run([sys.executable, "-c", "import sys; sys.argv = ['opt.py']; import opt; opt._worker_init(8)"],
                          cwd=os.path.dirname(NEW))      # compile once, not once per part
    cases = sorted(glob.glob(os.path.join(HERE, "cases", "*.json")), key=lambda c: "10rotors" not in c)   # longest first
    jobs = [("check_search.py", None), ("check_selection.py", None)] + [("check_engine.py", c) for c in cases]
    return warm.returncode == 0 and in_parallel(run, jobs + [("check_propulsion.py", None), ("check_lookup.py", None), ("check_wash.py", None),
                                          ("check_autosize.py", None), ("check_thrust.py", None)])


def report_checks():
    return in_parallel(run, [("check_reports.py", c) for c in sorted(glob.glob(os.path.join(HERE, "cases", "*.json"))
                                                                    + glob.glob(os.path.join(HERE, "cases_reports", "*.json")))])


def compare(old_rows, new_rows, tol=1e-9):
    worst, mismatched, decisions = 0.0, set(), 0
    for ro, rn in zip(old_rows, new_rows):
        for key, vo in ro.items():
            vn = rn.get(key)
            if vo is None or isinstance(vo, (dict, SimpleNamespace)) or key in ("wrench_matrix",):
                continue
            if isinstance(vo, (bool, np.bool_)):
                if bool(vo) != bool(vn):
                    decisions += 1
                    mismatched.add(key)
                continue
            a, b = np.asarray(vo, float), np.asarray(vn, float)
            if a.shape != b.shape:
                mismatched.add(key)
                continue
            both_inf = ~np.isfinite(a) & ~np.isfinite(b) & (a == b)
            d = np.where(both_inf, 0.0, np.abs(a - b) / np.maximum(1.0, np.abs(a)))
            d = float(np.max(d)) if d.size else 0.0
            if not np.isfinite(d) or d > tol:
                mismatched.add(key)
            worst = max(worst, d if np.isfinite(d) else np.inf)
    return worst, mismatched, decisions


def score_both(job):
    """The same designs scored by the old file (settings of the case) and by this one (case + legacy settings)."""
    name, cfg, new_cfg, old, n, detail, allowed, tol = job
    outs = []
    with tempfile.TemporaryDirectory() as tmp:
        for tag, mod, c in (("old", old, cfg), ("new", NEW, new_cfg)):
            path, out = os.path.join(tmp, f"cfg_{tag}.json"), os.path.join(tmp, tag + ".pkl")
            with open(path, "w") as fh:
                json.dump(c, fh)
            env = dict(os.environ, DRONE_OPT_CONFIG=path, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            env.pop("DRONE_OPT_PROPULSION", None)
            env.pop("DRONE_OPT_AUTO", None)
            subprocess.run([sys.executable, os.path.join(HERE, "dump_designs.py"), mod, out, str(n)] + (["detail"] if detail else []),
                           check=True, env=env, cwd=tmp, stdout=subprocess.DEVNULL)
            with open(out, "rb") as fh:
                outs.append(pickle.load(fh))
    worst, mismatched, decisions = compare(*outs, tol=tol)
    wrong = wrong_direction(*outs)
    ok = not (mismatched - allowed) and not wrong
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: {len(outs[0])} designs ({sum(bool(r['is_feasible']) for r in outs[0])} valid before, "
          f"{sum(bool(r['is_feasible']) for r in outs[1])} now), {decisions} different pass/fail decisions"
          + (f"; changed as intended: {sorted(mismatched & allowed)}" if mismatched & allowed else "")
          + (f"; NOT INTENDED: {sorted(mismatched - allowed)}" if mismatched - allowed else "")
          + (f"; WRONG DIRECTION: {sorted(wrong)}" if wrong else ""), flush=True)
    return ok


def with_legacy(cfg, legacy):
    """legacy settings for whatever the case does not set itself"""
    return merge(legacy, cfg)


def load_yaml(rel):
    import yaml
    with open(os.path.join(HERE, rel)) as fh:
        return yaml.safe_load(fh)


def reproduction(old, n):
    legacy = load_yaml("legacy_v30.yaml")
    cases = dict(LEGACY_CASES)
    with open(old) as fh:
        old_is_v3 = "rotor_types" in fh.read()
    if old_is_v3:
        cases.update({name: load_yaml(rel) for name, rel in V3_CASES.items()})
    # the numbers of 3.0 come from an SVD route, the compiled one differs in the last digits (about 1e-13)
    return in_parallel(score_both, [(name, cfg, with_legacy(cfg, legacy), old, n, False, allowed_changes(cfg), 1e-9)
                                    for name, cfg in cases.items()])


def same_as(old, n):
    """Against version 3.3 to 3.8 (cases that need settings the old file does not know are left out)."""
    with open(old) as fh:
        text = fh.read()
    is_37 = 'VERSION = "3.7"' in text or 'VERSION = "3.8' in text
    is_36 = is_37 or 'VERSION = "3.6"' in text                # every number the same
    legacy = load_yaml("legacy_v38.yaml") if is_37 else load_yaml("legacy_v36.yaml" if is_36 else "legacy_v35.yaml")
    cases = {os.path.basename(c): load_yaml(c) for c in sorted(glob.glob(os.path.join(HERE, "cases", "*.json")))}
    cases.update({name: load_yaml(rel) for name, rel in V3_CASES.items()})
    cases = {name: c for name, c in cases.items()
             if ("prop_source" in text or not ("propulsion" in c or "battery" in c))
             and "auto" not in (c.get("battery") or {})
             and (is_37 or "thrust_loss" not in (c.get("wake") or {}))}
    return in_parallel(score_both, [(name, cfg, with_legacy(cfg, legacy), old, n, True, set() if is_36 else allowed_changes(cfg), 1e-12 if is_36 else 1e-9)
                                    for name, cfg in cases.items()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", help="earlier opt.py to reproduce (version 2 or 3.0)")
    ap.add_argument("--same", help="opt.py of version 3.3 to 3.8 (in its own folder) to compare with")
    ap.add_argument("--designs", type=int, default=150, help="random + seeded designs per case, each (default 150)")
    ap.add_argument("--skip-engine", action="store_true")
    args = ap.parse_args()
    good = True
    if not args.skip_engine:
        print("Engine checks against brute-force LPs and the original routines")
        good &= engine_checks()
        print("\nReport consistency")
        good &= report_checks()
    if args.old:
        print("\nReproduction of the earlier version (with tests/legacy_v30.yaml)")
        good &= reproduction(os.path.abspath(args.old), args.designs)
    if args.same:
        print("\nSame numbers as the earlier version (the fixes of 3.6 excepted for versions before it)")
        good &= same_as(os.path.abspath(args.same), args.designs)
    print("\nALL CHECKS PASSED" if good else "\nSOME CHECKS FAILED")
    sys.exit(0 if good else 1)
