"""
All checks of opt.py in one command.

    python tests/run_checks.py                         # engine checks + report consistency (about 6 minutes)
    python tests/run_checks.py --old old_opt.py        # also: same scores as an earlier version (v2 or v3.0)
    python tests/run_checks.py --same v3_3_opt.py      # also: identical numbers to version 3.3 without propulsion data
    python tests/run_checks.py --same34 v3_4_opt.py    # also: propeller by name = version 3.4 with the same data file

1. Engine checks (check_engine.py, one run per file in tests/cases/; J_pythrust_hex13 uses PyThrust curves) and the
   propulsion checks (check_propulsion.py: PyThrust numbers against independent computations) and the lookup checks
   (check_lookup.py: propeller names, data sources, battery labels, motor estimates): the exact capability numbers are compared
   with brute-force LP solves (hover job, weakest-direction force, payload, side force, one motor out, minimum
   weight), the hover power with a general solver, and the version 3.1 fast routines with the routines they
   replace (face directions, power split, refined clearance).
2. Report consistency (check_reports.py, on tests/cases/ and tests/cases_reports/): a design that fails its job is
   never reported with a payload, a side force or a safety factor that says otherwise.
4. Same numbers as version 3.3 (only with --same): every case file and example, scored by version 3.3 and by this
   file with the same settings (no propulsion or battery data), including the report-only numbers; every number
   must agree to 1e-12 and every pass/fail decision must be identical.
5. Same numbers as version 3.4 (only with --same34): every case that names its propeller (propulsion.prop) is also
   scored by version 3.4 with prop_file set to the data file the lookup picks; every number must agree to 1e-12.
3. Reproduction (only with --old): the same designs are scored by the old file (with the case settings) and by
   this file (case settings + tests/legacy_v30.yaml).  Pass/fail decisions must be identical and every number must
   agree to 1e-9 (the compiled face routine differs from the old SVD in the last digits, about 1e-13).
"""
import argparse
import copy
import glob
import json
import os
import pickle
import subprocess
import sys
import tempfile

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


# Intended scoring changes of version 3.2 that legacy_v30.yaml does not switch off.  Only these keys may differ, and
# the pass/fail decisions must still be identical.  The camera sits next to the hub, so arms are now checked against
# it from where they leave the hub box instead of from arm.hub_radius (fix from the December 2026 review).
EXPECTED_CHANGES = {
    "off-centre camera and keep-out box, margin goal": {"objective", "overlap_penalty"},
}


def merge(base, extra):
    out = copy.deepcopy(base)
    for k, v in extra.items():
        out[k] = merge(out.get(k, {}), v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def run(script, env):
    return subprocess.run([sys.executable, os.path.join(HERE, script)], env=env, cwd=HERE).returncode == 0


def engine_checks():
    ok = True
    for case in sorted(glob.glob(os.path.join(HERE, "cases", "*.json"))):
        ok &= run("check_engine.py", dict(os.environ, DRONE_OPT_CONFIG=case))
    ok &= run("check_propulsion.py", {k: v for k, v in os.environ.items() if k != "DRONE_OPT_CONFIG"})
    ok &= run("check_lookup.py", {k: v for k, v in os.environ.items() if k != "DRONE_OPT_CONFIG"})
    return ok


def report_checks():
    ok = True
    for case in sorted(glob.glob(os.path.join(HERE, "cases", "*.json")) + glob.glob(os.path.join(HERE, "cases_reports", "*.json"))):
        ok &= run("check_reports.py", dict(os.environ, DRONE_OPT_CONFIG=case))
    return ok


def compare(old_rows, new_rows, tol=1e-9):
    worst, mismatched, decisions = 0.0, set(), 0
    for ro, rn in zip(old_rows, new_rows):
        for key, vo in ro.items():
            vn = rn.get(key)
            if vo is None or isinstance(vo, dict) or key in ("wrench_matrix",):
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


def reproduction(old, n):
    import yaml
    with open(os.path.join(HERE, "legacy_v30.yaml")) as fh:
        legacy = yaml.safe_load(fh)
    cases = dict(LEGACY_CASES)
    with open(old) as fh:
        old_is_v3 = "rotor_types" in fh.read()
    if old_is_v3:
        for name, rel in V3_CASES.items():
            with open(os.path.join(HERE, rel)) as fh:
                cases[name] = yaml.safe_load(fh)
    all_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, cfg in cases.items():
            paths = {}
            for tag, c in (("old", cfg), ("new", merge(cfg, legacy))):
                paths[tag] = os.path.join(tmp, f"cfg_{tag}.json")
                with open(paths[tag], "w") as fh:
                    json.dump(c, fh)
            outs = []
            for tag, mod in (("old", old), ("new", NEW)):
                env = dict(os.environ, DRONE_OPT_CONFIG=paths[tag], NUMBA_CACHE_DIR=os.path.join(tmp, "cache_" + tag))
                out = os.path.join(tmp, tag + ".pkl")
                for count in (1, n):                       # first call only fills the compile cache
                    subprocess.run([sys.executable, os.path.join(HERE, "dump_designs.py"), mod, out, str(count)],
                                   check=True, env=env, cwd=tmp, stdout=subprocess.DEVNULL)
                with open(out, "rb") as fh:
                    outs.append(pickle.load(fh))
            worst, mismatched, decisions = compare(*outs)
            feasible = sum(bool(r["is_feasible"]) for r in outs[0])
            allowed = EXPECTED_CHANGES.get(name, set())
            ok = not (mismatched - allowed) and decisions == 0
            all_ok &= ok
            print(f"  {'PASS' if ok else 'FAIL'}  {name}: {len(outs[0])} designs ({feasible} feasible), "
                  f"{decisions} different pass/fail decisions, largest relative difference {worst:.1e}"
                  + ("" if not mismatched else f" in {sorted(mismatched)}")
                  + (" (expected: v3.2 arm-vs-component check)" if ok and mismatched else ""))
    return all_ok


def same_as(old, n):
    import yaml
    cases = {}
    for case in sorted(glob.glob(os.path.join(HERE, "cases", "*.json"))):
        with open(case) as fh:
            c = json.load(fh)
        if "propulsion" not in c and "battery" not in c:      # version 3.4 settings: nothing to compare with
            cases[os.path.basename(case)] = c
    for name, rel in V3_CASES.items():
        with open(os.path.join(HERE, rel)) as fh:
            cases[name] = yaml.safe_load(fh)
    all_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, cfg in cases.items():
            path = os.path.join(tmp, "cfg.json")
            with open(path, "w") as fh:
                json.dump(cfg, fh)
            outs = []
            for tag, mod in (("old", old), ("new", NEW)):
                env = dict(os.environ, DRONE_OPT_CONFIG=path, NUMBA_CACHE_DIR=os.path.join(tmp, "cache_" + tag))
                out = os.path.join(tmp, tag + ".pkl")
                for count in (1, n):
                    subprocess.run([sys.executable, os.path.join(HERE, "dump_designs.py"), mod, out, str(count), "detail"],
                                   check=True, env=env, cwd=tmp, stdout=subprocess.DEVNULL)
                with open(out, "rb") as fh:
                    outs.append(pickle.load(fh))
            worst, mismatched, decisions = compare(*outs, tol=1e-12)
            feasible = sum(bool(r["is_feasible"]) for r in outs[0])
            ok = not mismatched and decisions == 0
            all_ok &= ok
            print(f"  {'PASS' if ok else 'FAIL'}  {name}: {len(outs[0])} designs ({feasible} feasible), "
                  f"{decisions} different pass/fail decisions, largest relative difference {worst:.1e}"
                  + ("" if not mismatched else f" in {sorted(mismatched)}"))
    return all_ok


def same_as_34(old, n):
    """Cases that name their propeller, against version 3.4 given the data file the lookup picks."""
    sys.path.insert(0, os.path.dirname(HERE))
    import lookup
    all_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for case in sorted(glob.glob(os.path.join(HERE, "cases", "*.json"))):
            with open(case) as fh:
                new_cfg = json.load(fh)
            pu = new_cfg.get("propulsion") or {}
            if not pu.get("prop") or (new_cfg.get("battery") or {}).get("pack") or new_cfg.get("rotor_types"):
                continue
            _, info = lookup.find_prop(pu["prop"], pu.get("prop_source", "auto"))
            ch = info["chosen"]
            src = lookup.ApcSource() if ch["source"] == "apc" else lookup.UiucSource()
            entry = next(e for e in src.entries() if e["id"] == ch["id"])
            old_cfg = copy.deepcopy(new_cfg)
            for k in ("prop", "prop_source", "prop_strict", "prop_data_dir"):
                old_cfg["propulsion"].pop(k, None)
            old_cfg["propulsion"]["prop_file"] = src.file(entry)
            old_cfg.setdefault("propeller", {})["diameter"] = info["diameter_m"]
            outs = []
            for tag, mod, cfg in (("old", old, old_cfg), ("new", NEW, new_cfg)):
                path = os.path.join(tmp, f"cfg_{tag}.json")
                with open(path, "w") as fh:
                    json.dump(cfg, fh)
                env = dict(os.environ, DRONE_OPT_CONFIG=path, NUMBA_CACHE_DIR=os.path.join(tmp, "cache_" + tag))
                env.pop("DRONE_OPT_PROPULSION", None)
                out = os.path.join(tmp, tag + ".pkl")
                for count in (1, n):
                    subprocess.run([sys.executable, os.path.join(HERE, "dump_designs.py"), mod, out, str(count), "detail"],
                                   check=True, env=env, cwd=tmp, stdout=subprocess.DEVNULL)
                with open(out, "rb") as fh:
                    outs.append(pickle.load(fh))
            worst, mismatched, decisions = compare(*outs, tol=1e-12)
            feasible = sum(bool(r["is_feasible"]) for r in outs[0])
            ok = not mismatched and decisions == 0
            all_ok &= ok
            print(f"  {'PASS' if ok else 'FAIL'}  {os.path.basename(case)} ('{pu['prop']}' = {ch['id']}): "
                  f"{len(outs[0])} designs ({feasible} feasible), {decisions} different pass/fail decisions, "
                  f"largest relative difference {worst:.1e}" + ("" if not mismatched else f" in {sorted(mismatched)}"))
    return all_ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", help="earlier opt.py to reproduce (version 2 or 3.0)")
    ap.add_argument("--same", help="version 3.3 opt.py whose numbers must be reproduced exactly")
    ap.add_argument("--same34", help="version 3.4 opt.py: propeller by name must equal its data file")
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
        print("\nSame numbers as version 3.3 (no propulsion data)")
        good &= same_as(os.path.abspath(args.same), args.designs)
    if args.same34:
        print("\nSame numbers as version 3.4 (propeller by name = the data file)")
        good &= same_as_34(os.path.abspath(args.same34), args.designs)
    print("\nALL CHECKS PASSED" if good else "\nSOME CHECKS FAILED")
    sys.exit(0 if good else 1)
