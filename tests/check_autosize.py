"""
Checks of the automatic battery and hub (autosize.py, version 3.8) against independent computations:
the maker's test table gives its own watts back; packs and electronics fit in the hub without touching; the heaviest weight
against linear programs; max thrust under load against Ohm's law; flight time against the pack's energy; the choice against a
plain list; and mass, power, strength and minutes against opt.py's own full scoring of the same layout.
"""
import concurrent.futures
import contextlib
import csv
import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np                      # noqa: E402
import yaml                             # noqa: E402
from scipy.optimize import linprog      # noqa: E402
import autosize as au                   # noqa: E402

TMP = tempfile.mkdtemp()
TABLE = os.path.join(ROOT, "examples", "motor_tables", "tmotor_v2207v3_1750kv_p49436.csv")
fails = 0


def check(name, cond, detail=""):
    global fails
    fails += not cond
    print(f"  {'PASS' if cond else 'FAIL'}  automatic battery: {name}" + (f" ({detail})" if detail else ""))


# --- a short pack list (fast) and a layout -------------------------------------------------------------------------------
with open(au.DATABASE, encoding="utf-8") as fh:
    lines = [ln for ln in fh if not ln.startswith("#")]
some = [ln for ln in lines[1:] if any(ln.startswith(k + ",") for k in (
    "Tattu R-Line V5 6S 850", "Tattu R-Line V5 6S 1400", "Tattu R-Line V6 ST 6S 1700", "Tattu R-Line V5 6S 2200",
    "Tattu 6S 4500 25C", "Tattu 6S 7000 25C", "Tattu HV 6S 11000", "Tattu semi-solid 6S 12000"))]
DB = os.path.join(TMP, "packs.csv")
with open(DB, "w", encoding="utf-8") as fh:
    fh.writelines([lines[0]] + some)

lay = au.typical_layout(8, 0.17, False)
theta = np.arctan2(lay.r[1], lay.r[0])
raw = np.column_stack((np.linalg.norm(lay.r, axis=0), theta, np.arccos(lay.r[2] / 0.17), np.arccos(lay.u[2]),
                       (np.arctan2(lay.u[1], lay.u[0]) - theta + np.pi) % (2 * np.pi) - np.pi)).ravel()
LAYOUT = os.path.join(TMP, "layout.json")
with open(LAYOUT, "w") as fh:
    json.dump([dict(is_overall_best=True, spin=lay.spin.tolist(), raw_x=raw.tolist(), rotors=[
        dict(type="base", arm_length_m=0.17, **{f"prop_{a}_m": float(lay.r[k, i]) for k, a in enumerate("xyz")},
             **{f"axis_{a}": float(lay.u[k, i]) for k, a in enumerate("xyz")}) for i in range(8)])], fh)

with open(os.path.join(ROOT, "examples", "auto_battery_5inch.yaml")) as fh:
    BASE = yaml.safe_load(fh)
BASE["propulsion"]["thrust_table"] = TABLE
BASE["battery"]["auto"] = {"flight_time_min": 10, "database": DB, "layout_from": LAYOUT}
BASE["output"] = {"prefix": os.path.join(TMP, "out")}


def config(name, change=None):
    c = json.loads(json.dumps(BASE))
    if change:
        change(c)
    path = os.path.join(TMP, name + ".yaml")
    with open(path, "w") as fh:
        yaml.safe_dump(c, fh)
    return path


def load(path):
    """What opt.py makes of a config, in a fresh process."""
    code = ("import sys, json; sys.argv = ['opt.py', '--config', sys.argv[1]]; import opt; "
            "print('@@' + json.dumps(dict(cfg={k: opt.CFG[k] for k in ('battery', 'hub', 'components', 'requirements')}, auto=opt.AUTO, "
            "t=opt.ROTOR_TYPES['base']['T_fwd'], full=opt.CFG), default=str))")
    env = {k: v for k, v in os.environ.items() if not k.startswith("DRONE_OPT_")}
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", code, path], cwd=ROOT, env=env, capture_output=True, text=True)
    return (json.loads(r.stdout.split("@@", 1)[1]) if "@@" in r.stdout else None), r.stdout + r.stderr


main_cfg = config("main")
sys.argv = ["opt.py", "--config", main_cfg]
for k in ("DRONE_OPT_CONFIG", "DRONE_OPT_PROPULSION", "DRONE_OPT_AUTO"):
    os.environ.pop(k, None)
import opt                              # noqa: E402
import propulsion as pr                 # noqa: E402

# --- 1. the maker's table ------------------------------------------------------------------------------------------------
t = opt.ROTOR_TYPES["base"]
sizer = au.Sizer(opt.CFG, opt.ROTOR_TYPES, {"base": 8}, TMP, au.saved_layout(LAYOUT))
pack = pr.Pack(opt.CFG["battery"], opt.CFG["power"], TMP)
unit = sizer.units(pack)[0]
with open(TABLE) as fh:
    rows = [[float(v) for v in r] for r in csv.reader(ln for ln in fh if not ln.startswith("#") and not ln.startswith("throttle"))]
off = []
for _, volt, amp, rpm, gram, watt in rows:
    op = unit.at_thrust(gram * 9.80665e-3 * (1 - 1e-9), volt, 1.225)
    off.append((op[0].battery_power_w / watt - 1, op[0].rpm / rpm - 1))
off = np.abs(off).max(axis=0)
check("the solver gives the maker's watts and rpm back at every row", off[0] < 0.01 and off[1] < 0.01,
      f"largest errors {100 * off[0]:.2f}% and {100 * off[1]:.2f}%")

# --- 2. hub ---------------------------------------------------------------------------------------------------------------
packs, bad, contents = au.load_packs(), 0, opt.CFG["hub"]["contents"]
gap, wall, elec = contents["gap"], contents["wall"], sorted(contents["electronics_size"])
for p in packs:
    for n in (1, 2, 3):
        h = au.fit_hub(p["size"], n, p["mass"], contents)
        boxes = [(c, h["pack_size"]) for c in h["packs"]]
        es = min(({tuple(s) for s in itertools.permutations(elec)}),
                 key=lambda s: max(0.0, float(np.max(np.abs(h["electronics"]) + np.array(s) / 2 + gap + wall - h["size"] / 2)))
                 + sum(max(0.0, gap - float(np.max(np.abs(h["electronics"] - c) - (np.array(s) + b) / 2))) for c, b in boxes))
        boxes.append((h["electronics"], np.array(es)))
        inside = all(np.all(np.abs(c) + b / 2 + gap + wall <= h["size"] / 2 + 1e-6) for c, b in boxes)
        apart = all(np.max(np.abs(boxes[i][0] - boxes[j][0]) - (boxes[i][1] + boxes[j][1]) / 2) >= gap - 1e-6
                    for i in range(len(boxes)) for j in range(i))
        bad += not (inside and apart and len(h["packs"]) == n and sorted(np.round(h["pack_size"], 6)) == sorted(np.round(p["size"], 6)))
check(f"{len(packs)} real packs, 1 to 3 of each: everything inside the walls with its gap, nothing touches", bad == 0, f"{bad} bad")
h = au.fit_hub((0.076, 0.040, 0.038), 2, 0.224, contents, hub_size=[0.10, 0.06, 0.08])
measured = [p for p in packs if p["steady"]]
check("resistances: race packs near the bench's range, measured values where there are some, others left to opt.py",
      all(p["cell_resistance"] is not None for p in packs if p["chemistry"] in ("lipo", "lihv") and (p["c_rating"] or 0) >= au.RACE_C)
      and all(5.0 <= 1000 * p["cell_resistance"] * p["capacity_ah"] / p["parallel"] <= (13.0 if p["chemistry"] != "liion" else 60.0)
              for p in packs if p["cell_resistance"]))
check("measured packs: resistance and steady current, never above the label's", len(measured) >= 15
      and all(p["cell_resistance"] and (not p["c_rating"] or p["steady"] <= p["c_rating"] * p["capacity_ah"]) for p in measured), f"{len(measured)} packs")
check("a typed hub that is too small is refused", h is None)
wh = np.array([p["series"] * 3.7 * p["capacity_ah"] / p["mass"] for p in packs])
rho = np.array([p["mass"] / np.prod(p["size"]) for p in packs])
names = [p["name"] for p in packs]
with open(os.path.join(ROOT, "data", "battery_packs_to_check.csv"), encoding="utf-8") as fh:
    doubtful = list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))
check("pack list: every pack has its own name and a source page", len(packs) >= 300 and len(set(names)) == len(names)
      and all(p["source"].startswith("https://") for p in packs), f"{len(packs)} packs")
check("packs with doubtful numbers stay out of the list, each with the reason", doubtful and all(r["why"] for r in doubtful)
      and not {r["name"] for r in doubtful} & set(names), f"{len(doubtful)} packs")
check("pack list: energy per kg and density are physical", wh.min() > 80 and wh.max() < 350 and rho.min() > 1200 and rho.max() < 3500,
      f"{wh.min():.0f} to {wh.max():.0f} Wh/kg, {rho.min():.0f} to {rho.max():.0f} kg/m3")

# --- 3. strength ---------------------------------------------------------------------------------------------------------
rng = np.random.default_rng(1)       # never above what a linear program finds, and close to it
for n, cap in ((8, np.pi), (6, np.deg2rad(10.0)), (8, np.deg2rad(20.0))):
    L = au.typical_layout(n, 0.3, cap < 1.5, cant_deg=35)
    G, hi, lo = L.wrench(np.full(n, 0.0143)), np.full(n, 10.0), np.full(n, -7.0 if cap > 3 else 0.2)
    job = dict(torque=np.array([0.3, 0.3, 0.1]), shared=True, side=0.0, up=np.array([0.0, 0.0, 1.0]), cap=cap)
    w = au.heaviest_weight(au.faces(G), hi, lo, job)
    lp = np.inf
    for _ in range(250):                       # the most weight in one direction with one corner of the torque budget
        z = rng.uniform(np.cos(cap), 1.0) if cap > 3 or rng.random() < 0.4 else np.cos(cap)
        a = rng.uniform(0, 2 * np.pi)
        d = np.array([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z])
        k = rng.integers(3)
        tq = np.eye(3)[k] * job["torque"][k] * rng.choice([-1, 1])
        r = linprog([0] * n + [-1], A_eq=np.column_stack((G, -np.concatenate((d, np.zeros(3))))),
                    b_eq=np.concatenate((np.zeros(3), tq)), bounds=[(l, u) for l, u in zip(lo, hi)] + [(0, None)])
        lp = min(lp, r.x[-1] if r.status == 0 else 0.0)
    check(f"weight held at the worst angle, {n} rotors, up to {np.rad2deg(cap):.0f} deg", 0 < w <= lp * (1 + 1e-6) and w > 0.9 * lp,
          f"{w:.2f} N, best of 250 linear programs {lp:.2f} N")

# --- 4. max thrust under load ---------------------------------------------------------------------------------------------
P = float(opt.CFG["battery"]["max_thrust_load"])
v, _, _, amps, _ = pr.loaded_throttle([unit], pack, 1.225, pack.max_thrust_charge, P)
ocv, r_int = pack.thevenin(pack.max_thrust_charge)
check("the loaded pack follows Ohm's law and stays above its cutoff",
      abs(v * amps - P) < 1e-6 * P and abs(v - (ocv - r_int * amps)) < 1e-9 * v and v >= pack.cutoff_v, f"{v:.2f} V, {amps:.1f} A")
try:
    pr.loaded_throttle([unit], pack, 1.225, pack.max_thrust_charge, 1.01 * pr.most_power(pack, pack.max_thrust_charge))
    check("a pack that cannot feed the job is refused", False)
except ValueError:
    check("a pack that cannot feed the job is refused", True)

# --- 5. the same layout scored by opt.py ----------------------------------------------------------------------------------
best = opt.AUTO["best"]
a = opt.analyze_configuration(raw, lay.spin, detail=True)
own = dict(mass=a["total_mass"], power=a["power"]["used"], minutes=a["power"]["flight_time_min"],
           strength=a["hover_min_force"] / (a["total_mass"] * 9.81))
est = dict(mass=best["mass"], power=best["power"], minutes=best["minutes"], strength=best["reach"])
off = {k: est[k] / own[k] - 1 for k in own}
check("mass, hover watts, minutes and strength agree with opt.py's full scoring", all(abs(v) < 0.02 for v in off.values()),
      ", ".join(f"{k} {est[k]:.3g} / {own[k]:.3g}" for k in own))
check("the battery box sits where the choice put it, and the weight is balanced", len(opt.CFG["battery"]["positions"]) == best["count"]
      and np.linalg.norm(a["com_vector"]) < 0.003, f"centre of mass {1000 * np.linalg.norm(a['com_vector']):.1f} mm off")
ideal = 60 * best["energy_wh"] * 0.8 / best["power"]
check("minutes = usable energy / power, a little less for the sag", 0.85 * ideal < best["minutes"] < ideal, f"{best['minutes']:.2f} of {ideal:.2f}")

one = next(p for p in au.load_packs(DB) if p["name"] == best["name"])
hot = sizer.evaluate(dict(one, steady=0.5 * best["hover_current"] / best["count"]), best["count"])
check("a measured steady current decides about overheating, not the label", any("would overheat" in q for q in hot["problems"])
      and not any("would overheat" in q for q in sizer.evaluate(dict(one, steady=None), best["count"])["problems"]))
told = au.report({**opt.AUTO, "best": dict(best, price=78000.0, currency="KRW", stock="in stock")})
check("the report gives the price and the stock", any("78,000 KRW each, in stock" in ln for ln in told))

check("the choice handed to worker processes fits in a Windows environment variable", len(os.environ["DRONE_OPT_AUTO"]) < 32000,
      f"{len(os.environ['DRONE_OPT_AUTO'])} characters")

# --- 6. the choice ---------------------------------------------------------------------------------------------------------
found = opt.AUTO
good = [r for r in found["rows"] if not r["problems"]]
longest = max(r["minutes"] for r in good)
check("10 min is out of reach here: said so, not enforced, and the longest is taken",
      not found["reached"] and best["minutes"] >= 0.97 * longest and opt.CFG["requirements"]["min_flight_time_min"] == 0
      and any("NO PACK REACHES 10 MIN" in ln for ln in au.report(found)), f"longest {longest:.1f} min")
check("the best possible time with any amount of battery is above every pack's", found["ceiling"][0] >= longest)

jobs = dict(
    short=config("short", lambda c: c["battery"]["auto"].update(flight_time_min=3)),
    no_cells=config("no_cells", lambda c: c["propulsion"].pop("motor_rated_voltage")),
    typed=config("typed", lambda c: c["battery"].update(pack="6S2P 2800mAh 150C 448g", count=2, size=[0.076, 0.040, 0.038])),
    fixed_hub=config("fixed_hub", lambda c: (c["battery"]["auto"].update(flight_time_min=2), c["hub"].update(size=[0.155, 0.1, 0.08], mass=0.3),
                                              c["hover_check"].update(torque_reserve=[0.1, 0.1, 0.1]))),
    heavy=config("heavy", lambda c: c["motor"].update(mass=0.4)),
    typo=config("typo", lambda c: c["battery"].update(pack=True)),
)
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    got = dict(zip(jobs, pool.map(load, jobs.values())))
for k in ("short", "typed", "fixed_hub"):
    if got[k][0] is None:
        check(f"config '{k}' loads", False, got[k][1][-900:])
        sys.exit(1)
s = got["short"][0]
ok_rows = [r for r in s["auto"]["rows"] if not r["problems"] and r["minutes"] >= 3]
check("a target within reach: the lightest pack that does it, and it becomes a must-have",
      s["auto"]["reached"] and s["auto"]["best"]["mass"] == min(r["mass"] for r in ok_rows) and s["cfg"]["requirements"]["min_flight_time_min"] == 3,
      f"{s['auto']['best']['label']}, {s['auto']['best']['minutes']:.1f} min")
semi = [p for p in au.load_packs() if p["chemistry"] == "semisolid"]
check("no semi-solid pack may give more than the maker's constant 3C", semi and au.STEADY_C["semisolid"] == 3.0
      and all(p["max_current"] and p["max_current"] <= 3.0 * p["capacity_ah"] + 1e-9 for p in semi), f"{len(semi)} packs")
check("the cell count is asked for, never guessed", got["no_cells"][0] is None and "battery.auto.cells" in got["no_cells"][1])
ty = got["typed"][0]
check("a typed pack with an automatic hub", ty["auto"] is None and ty["cfg"]["battery"]["pack"].startswith("6S2P 2800")
      and np.all(np.array(sorted(ty["cfg"]["hub"]["size"])) > np.array([0.045, 0.05, 0.07])) and len(ty["cfg"]["battery"]["positions"]) == 2,
      " x ".join(f"{1000 * v:.0f}" for v in ty["cfg"]["hub"]["size"]) + " mm")
fx = got["fixed_hub"][0]
check("a typed hub stays as typed and gets a pack that fits", fx["cfg"]["hub"]["size"] == [0.155, 0.1, 0.08] and fx["cfg"]["hub"]["mass"] == 0.3
      and any("does not fit" in q for r in fx["auto"]["rows"] for q in r["problems"]), fx["auto"]["best"]["label"])
check("no pack strong enough: stops with the reasons", got["heavy"][0] is None and "no battery of the list is strong enough" in got["heavy"][1])
check("a wrong battery.pack is refused", got["typo"][0] is None and "Config problem" in got["typo"][1])

with contextlib.redirect_stdout(io.StringIO()):
    rec = opt.result_record({"res": SimpleNamespace(x=raw), "spin": lay.spin}, True, opt.validate_and_report(raw, lay.spin))
again = "\n".join(opt.recheck_battery(json.loads(json.dumps(rec))))
check("the choice repeated with the layout it was made for does not change", "still the best pack" in again, again.splitlines()[-1].strip())

# the settings that a run writes down (<prefix>_config_used.yaml) load to the same drone, without choosing again
used = config("used", lambda c: (c.clear(), c.update(json.loads(json.dumps(opt.CFG)))))
again, text = load(used)
check("the saved settings of a run load to the same drone", again is not None and again["auto"] is None
      and again["cfg"] == json.loads(json.dumps({k: opt.CFG[k] for k in again["cfg"]})) and abs(again["t"] / t["T_fwd"] - 1) < 1e-9,
      "" if again else text[-300:])

print(f"  {'PASS' if fails == 0 else 'FAIL'}  check_autosize.py: {fails} failed")
sys.exit(1 if fails else 0)
