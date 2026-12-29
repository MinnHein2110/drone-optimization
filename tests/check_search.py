"""
Checks of the parts around the scoring (version 3.6): a short search with its final refinement, repeatability, the saved
settings, --evaluate and the tables, settings that must be refused, spin patterns and the CW / CCW labels, the minimum
flight time rule, and wake lengths.  The searches are tiny (well under a minute each).
"""
import concurrent.futures
import copy
import csv
import json
import os
import subprocess
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.argv = ["opt.py"]
os.environ["DRONE_OPT_CONFIG"] = os.path.join(ROOT, "drone_config.yaml")
import numpy as np
import opt

fails = 0


def check(name, cond, detail=""):
    global fails
    fails += (not cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name} {detail}")


def run_opt(folder, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("DRONE_OPT_CONFIG", "DRONE_OPT_PROPULSION")}
    os.makedirs(folder, exist_ok=True)
    res = subprocess.run([sys.executable, os.path.join(ROOT, "opt.py"), *args], cwd=folder, env=env, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return res.returncode, res.stdout


def results(folder, name="drone_opt_results.json"):
    with open(os.path.join(folder, name)) as fh:
        return json.load(fh)


print("== search, refinement, saved results")
default = os.path.join(ROOT, "drone_config.yaml")
# numba's very first compilation can round the last digit differently from the cached code used afterwards, and a search
# amplifies that; so fill the cache first
subprocess.run([sys.executable, "-c", "import sys; sys.argv = ['opt.py']; import opt; opt._worker_init(8)"], cwd=ROOT)
with tempfile.TemporaryDirectory() as tmp:
    a, b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
    code, log = run_opt(a, "--config", default, "--maxiter", "8", "--popsize", "3", "--runs", "1", "--seed", "3",
                        "--workers", "1", "--polish", "smooth")
    check("short search runs", code == 0, "" if code == 0 else log[-800:])
    ra = results(a)[0]
    check("it ends with a valid design of net score 0.95 or more", ra["feasible"] and ra["net_score"] >= 0.95,
          f"({ra['net_score']:.4f})")
    used = os.path.join(a, "drone_opt_config_used.yaml")
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        again = pool.submit(run_opt, b, "--config", used, "--workers", "2")
        scored = pool.submit(run_opt, a, "--config", used, "--evaluate", os.path.join(a, "drone_opt_results.json"))
        again, scored = again.result(), scored.result()
    rb = results(b)[0]
    check("the saved settings alone repeat the search, also with another number of workers",
          again[0] == 0 and rb["raw_x"] == ra["raw_x"], f"({ra['net_score']:.6f} / {rb['net_score']:.6f})")
    re = results(a, "drone_opt_eval_results.json")[0]
    check("--evaluate gives the same score and verdict", scored[0] == 0 and re["feasible"] and re["is_overall_best"]
          and abs(re["net_score"] - ra["net_score"]) < 1e-9)
    with open(os.path.join(a, "drone_opt_eval_mounts.csv")) as fh:
        rows = list(csv.DictReader(fh))
    check("mount table: +1 = CCW, -1 = CW, and a 'valid' column",
          all(r["spin"] == ("CCW" if s > 0 else "CW") and r["valid"] == "True" for r, s in zip(rows, ra["spin"])))
    # a layout outside the allowed radius is not valid, whatever the search would say
    moved = copy.deepcopy(ra)
    moved["raw_x"][0] = opt.BOUND + 0.05
    with open(os.path.join(a, "moved.json"), "w") as fh:
        json.dump([moved, ra], fh)
    run_opt(a, "--config", used, "--evaluate", "moved.json")
    rm = results(a, "drone_opt_eval_results.json")
    check("--evaluate: a rotor outside radius_max is not valid; the best design is the best valid one",
          not rm[0]["feasible"] and not rm[0]["is_overall_best"] and rm[1]["is_overall_best"])

    # refinement: the smooth step clearly beats COBYLA alone from the same start
    spin = np.array(ra["spin"])
    x0 = opt.seed_guess(spin, 0.135, 55.0, -1.0)
    bounds = opt.design_bounds(opt.N)
    start = -opt.objective_function(x0, spin)
    xs, fs = opt.smooth_polish(x0, spin, bounds, maxiter=20)
    xc, fc = opt.cobyla_polish(x0, spin, bounds, maxiter=800)
    check("smooth refinement: valid, better than its start and than COBYLA",
          opt.analyze_configuration(xs, spin)["is_feasible"] and -fs > start + 0.05 and -fs > -fc,
          f"(start {start:.3f}, COBYLA {-fc:.3f}, smooth {-fs:.3f})")
    check("the score it returns is the real score", abs(opt.objective_function(xs, spin) - fs) < 1e-9)

print("== spin directions")
x = opt.seed_guess(spin, 0.135, 55.0, 1.0)
r, u = opt.get_vectors(x)
an = opt.analyze_configuration(x, spin)
drag = an["wrench_matrix"][3:] - np.cross(r - an["com_vector"][:, None], u, axis=0)
along = np.sum(drag * u, axis=0)          # torque of the drag on the frame, about the thrust axis
# a propeller that turns CCW (positive about its thrust axis) is braked by the air and turns the frame the other way
check("a rotor called CCW pushes the frame CW (PX4: positive KM = CCW)",
      all((opt.turn_name(s) == "CCW") == (t < 0) for s, t in zip(spin, along)))
combs = opt.build_spin_list(8, "curated", 8, False)
counts = [int(np.sum(c > 0)) for c in combs]
check("identical rotors: one pattern per number of CCW rotors, half and half first",
      counts[0] == 4 and len(set(counts)) == len(counts), str(counts))
odd = [int(np.sum(c > 0)) for c in opt.build_spin_list(7, "all", 8, True)]
check("the same with 7 rotors", odd[0] == 4 and len(set(odd)) == len(odd), str(odd))

print("== settings that must be refused")
BAD = [("penalties.overlap", -1), ("penalties.baseline", 0), ("penalties.constraint_tolerance", 0.5), ("search.recombination", 1.5),
       ("search.mutation", [0.9, 0.3]), ("geometry.radius_max", 25), ("propeller.diameter", 12.7), ("hub.mass", float("nan")),
       ("hover_check.weight_margin", "a lot"), ("output.plot", "yes please"), ("arm.hub_radius", 0.3), ("wake.max_single_hit", -0.1),
       ("search.polish", "magic"), ("propulsion.reverse_thrust_ratio", 1.4), ("wake.reference_diameter", "big"),
       ("rotors.colour", 1), ("power.hover_attitude", "sideways")]


def refused(path, value):
    sec, key = path.split(".")
    try:
        opt._check_config(opt._deep_merge(opt.DEFAULT_CONFIG, {sec: {key: value}}), {sec: {key: value}})
    except (ValueError, KeyError) as e:
        return key in str(e)
    return False


missed = [p for p, v in BAD if not refused(p, v)]
check(f"{len(BAD)} bad settings are refused by name", not missed, str(missed or ""))
opt._check_config(opt._deep_merge(opt.DEFAULT_CONFIG, {}), {})
check("the defaults are accepted", True)

print("== rules and sizes")
opt.REQ_FLIGHT_MIN, opt.BATTERY_WH = 60.0, 60.0          # far more than this drone can do
rng = np.random.default_rng(5)
n = broken = 0
for k in range(60):
    y = np.clip(x + rng.normal(0, np.tile([0.01, 0.1, 0.1, 0.15, 0.2], 8)), np.array(bounds)[:, 0], np.array(bounds)[:, 1])
    a_ = opt.analyze_configuration(y, spin)
    n += 1
    broken += a_["is_feasible"] or a_["flight_shortfall"] <= 0.0
opt.REQ_FLIGHT_MIN, opt.BATTERY_WH = 0.0, 0.0
check("minimum flight time: every design that misses it pays for it, also when it breaks another rule", broken == 0, f"({n} designs)")


def types_for(over):
    cfg = opt._deep_merge(opt.DEFAULT_CONFIG, over)
    opt._check_config(cfg, over)
    return opt.resolve_rotor_types(cfg)


big = {"propeller": {"diameter": 0.254}, "geometry": {"radius_max": 0.5}}
check("wake lengths left at the default grow with the main propeller",
      abs(types_for(big)["base"]["L_wake"] - 0.5) < 1e-12 and abs(types_for({})["base"]["L_wake"] - 0.25) < 1e-12)
check("typed ones are taken as they are, and 'main' keeps the old behaviour",
      types_for({**big, "wake": {"length": 0.4}})["base"]["L_wake"] == 0.4
      and types_for({**big, "wake": {"reference_diameter": "main"}})["base"]["L_wake"] == 0.25)
print("ALL SEARCH CHECKS PASSED" if not fails else f"{fails} SEARCH CHECK(S) FAILED")
sys.exit(1 if fails else 0)
