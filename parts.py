"""
Parts finder (version 3.8): which motor, propeller and battery suit a drone that opt.py has laid out.

opt.py works out WHERE the rotors go for given parts.  This script works the other way round: for a design that opt.py
found, it tries every combination of the motors, propellers and batteries in a catalog file and ranks them.

    python parts.py --config my.yaml --catalog my_parts.yaml                     # screen + exact check of the best 8
    python parts.py --config my.yaml --catalog my_parts.yaml --search 2 --fast   # + new layouts for the best 2
    python parts.py --config my.yaml --catalog my_parts.yaml --search 1 --rounds 3   # repeat until the winner stays

1. Screen (every combination, seconds each, PyThrust only).  The saved design needs some max thrust per rotor of the
   chosen type: its own max thrust x (new mass / old mass) / its hover safety factor.  A combination whose motors,
   with every motor at full throttle and the pack at battery.max_thrust_charge (sag, current limits), cannot reach
   that is dropped.  The rest get an estimated hover time: the saved hover thrusts (every attitude opt.py scores,
   reversed rotors with power.reverse_power_factor) scaled with the new mass, PyThrust's power curve, and the
   battery model.  (On a drone with several rotor types only the chosen type's power
   is counted here; the exact check below counts everything.)
2. Exact check (the best --check combinations).  opt.py re-scores the saved design with each combination
   (opt.py --evaluate): every rule, the hover check, hover power and flight time, with the new masses, prop size
   (collisions, wakes) and battery.  When none of them is valid, it goes on down the list until one is.
3. New layouts (--search K).  A different propeller or a heavier battery may want a different layout, so opt.py
   searches again with each of the best K combinations.  With --rounds R, the winner's new layout is screened again
   until the winner stays the same (2 or 3 rounds are usually enough).

Everything is written to <output.prefix>_parts/: one config per combination (ready to run with opt.py), the opt.py
outputs, and parts_ranking.csv / parts_ranking.json.

Catalog file (YAML; paths relative to the catalog file):

    motors:                                    # resistance / no_load_current may be left out (estimated from
                                               # max_current and rated_voltage, e.g. 22.2)
      - {name: "MN4014 400Kv", kv: 400, resistance: 0.11, no_load_current: 0.6, max_current: 30, mass: 0.15}
      - {name: "my motor", motor_file: motors/my_motor.qprop, max_current: 25, mass: 0.12}
    props:                                     # the name on the propeller (looked up, see lookup.py) or a data file
      - {prop: "APC 13x6.5E", mass: 0.030}
      - {name: "my test", file: data/PER3_13x65E.dat, mass: 0.030}
    batteries:                                 # the label; or a cell file (series / parallel may be lists)
      - {pack: "6S 5000mAh 50C 750g"}
      - {pack: ["6S 8000mAh 25C 1100g", "6S 10000mAh 25C 1350g"]}
      - {name: "Li-ion 21700", cell_file: example, series: [4, 6], parallel: [2, 3, 4], cell_mass: 0.070}
      - {name: "LiPo 6S 5000", voltage: 22.2, capacity_wh: 111, max_current: 250, mass: 0.75}
    batteries: auto                            # 3.8: instead of a list: for every motor + propeller the battery that autosize.py
                                               # picks from the real packs in data/battery_packs.csv, for the saved layout and
                                               # battery.auto.flight_time_min.  Every motor then needs rated_voltage (or cells)
    esc: {resistance: 0.01, max_current: 40}   # optional, for every motor
    prop_data_dir: my_tests                    # optional: your own propeller test tables
"""
import argparse
import copy
import csv
import itertools
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import propulsion as prop_mod  # noqa: E402
import lookup  # noqa: E402

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

BASE_TYPE = "base"


# -----------------------------------------------------------------------------
# Files
# -----------------------------------------------------------------------------
def load_file(path):
    with open(path, "r", encoding="utf-8") as fh:
        if path.lower().endswith(".json"):
            return json.load(fh)
        if yaml is None:
            raise ImportError("reading YAML needs PyYAML:  pip install pyyaml")
        return yaml.safe_load(fh) or {}


def save_config(cfg, path):
    with open(path, "w", encoding="utf-8") as fh:
        if yaml is not None:
            yaml.safe_dump(cfg, fh, sort_keys=False)
        else:
            json.dump(cfg, fh, indent=2)


def absolute(p, base):
    if p is None or p in ("example", "auto") or isinstance(p, dict):
        return p
    p = os.path.expanduser(str(p))
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))


# -----------------------------------------------------------------------------
# Catalog
# -----------------------------------------------------------------------------
def expand_catalog(cat, cat_dir):
    motors, props, batteries = [], [], []
    for i, m in enumerate(cat.get("motors") or []):
        m = dict(m)
        m.setdefault("name", f"motor {i + 1}")
        if m.get("motor_file"):
            m["motor_file"] = absolute(m["motor_file"], cat_dir)
        elif m.get("kv") is None or (m.get("max_current") is None
                                     and any(m.get(k) is None for k in ("resistance", "no_load_current"))):
            raise ValueError(f"catalog motor '{m['name']}' needs kv and max_current (resistance and no_load_current "
                             "are estimated when left out), or motor_file")
        if m.get("mass") is None:
            raise ValueError(f"catalog motor '{m['name']}' needs its mass (kg)")
        motors.append(m)
    data_dir = absolute(cat.get("prop_data_dir"), cat_dir)
    folders = [data_dir] if data_dir else [d for d in [os.path.join(cat_dir, "prop_data")] if os.path.isdir(d)]
    for i, p in enumerate(cat.get("props") or []):
        p = dict(p)
        p.setdefault("name", p.get("prop") or f"prop {i + 1}")
        if not (p.get("file") or p.get("prop")) or p.get("mass") is None:
            raise ValueError(f"catalog prop '{p['name']}' needs its name (prop: \"APC 13x6.5E\") or a data file "
                             "(file:), and its mass (kg)")
        if p.get("prop"):          # version 3.5: looked up now, so that a missing propeller stops here
            try:
                _, info = lookup.find_prop(p["prop"], p.get("source", "auto"), folders, bool(p.get("strict")))
            except lookup.LookupError_ as e:
                raise ValueError(f"catalog prop '{p['name']}': {e}") from None
            print(f"  {info['summary']}")
            for w in info["warnings"]:
                print(f"    warning: {w}")
            p["diameter"] = info["diameter_m"]
            p["file"] = None
            p["prop_data_dir"] = folders[0] if folders else None
        else:
            p["file"] = absolute(p["file"], cat_dir)
            if "_static_" in os.path.basename(p["file"]).lower() and not p.get("diameter"):
                raise ValueError(f"catalog prop '{p['name']}': a UIUC file carries no diameter; add diameter: (m)")
            p["diameter"] = prop_mod.load_propeller(p["file"], p.get("diameter") or 0.25).diameter_m
        props.append(p)
    if cat.get("batteries") == "auto":         # version 3.8
        for m in motors:
            if m.get("cells") is None and m.get("rated_voltage") is None:
                raise ValueError(f"catalog motor '{m['name']}': batteries: auto needs its rated_voltage (6S = 22.2) or cells: [4, 6]")
        batteries.append(dict(name="automatic battery", auto=True))
    for i, b in enumerate([] if batteries else cat.get("batteries") or []):
        b = dict(b)
        if b.get("pack"):          # version 3.5: the label(s)
            for label in (b["pack"] if isinstance(b["pack"], list) else [b["pack"]]):
                parsed = lookup.parse_pack(label)
                mass = b.get("mass") if not isinstance(b["pack"], list) and b.get("mass") is not None \
                    else parsed["mass_kg"]
                if mass is None:
                    raise ValueError(f"catalog battery '{label}': add the weight to the label (e.g. '750g') or mass:")
                batteries.append(dict(b, pack=label, name=b.get("name") if not isinstance(b["pack"], list)
                                      and b.get("name") else label, mass=float(mass)))
            continue
        b.setdefault("name", f"battery {i + 1}")
        if b.get("cell_file") is not None:
            b["cell_file"] = absolute(b["cell_file"], cat_dir)
            ss = b.get("series", 4)
            pp = b.get("parallel", 1)
            for s, p in itertools.product(ss if isinstance(ss, list) else [ss], pp if isinstance(pp, list) else [pp]):
                batteries.append(dict(b, series=int(s), parallel=int(p), name=f"{b['name']} {int(s)}S{int(p)}P"))
        else:
            if b.get("voltage") is None or b.get("capacity_wh") is None:
                raise ValueError(f"catalog battery '{b['name']}' needs cell_file (+ series, parallel) "
                                 "or voltage and capacity_wh")
            batteries.append(b)
    if not (motors and props and batteries):
        raise ValueError("the catalog needs at least one motor, one prop and one battery")
    return motors, props, batteries, dict(cat.get("esc") or {})


def battery_block(b):
    """(battery section, power overrides, battery mass) for one catalog battery."""
    if b.get("auto"):
        return dict(pack="auto", cell_file=None, voltage=None, max_current=None, mass=0.0, cell_mass=0.0, max_thrust_load=None,
                    size=None, count=1, positions=None), {}, None
    if b.get("pack"):
        sec = dict(pack=b["pack"], cell_file=None, voltage=None, max_current=None, mass=float(b["mass"]),
                   cell_mass=0.0, cell_resistance=b.get("cell_resistance"), max_thrust_load=None,
                   size=b.get("size"), count=int(b.get("count", 1)), positions=None)
        for k in ("max_thrust_charge", "resistance_factor", "capacity_factor"):
            if k in b:
                sec[k] = b[k]
        return sec, {}, sec["mass"]
    if b.get("cell_file") is not None:
        sec = dict(pack=None, cell_file=b["cell_file"], series=b["series"], parallel=b["parallel"], voltage=None,
                   max_current=None, mass=float(b.get("mass", 0.0)), cell_mass=float(b.get("cell_mass", 0.0)))
        for k in ("max_thrust_charge", "resistance_factor", "capacity_factor"):
            if k in b:
                sec[k] = b[k]
        mass = sec["mass"] + sec["cell_mass"] * sec["series"] * sec["parallel"]
        return sec, {}, mass
    sec = dict(pack=None, cell_file=None, voltage=float(b["voltage"]), max_current=b.get("max_current"),
               mass=float(b.get("mass", 0.0)), cell_mass=0.0)
    return sec, {"battery_wh": float(b["capacity_wh"])}, sec["mass"]


def old_battery_mass(cfg):
    b = cfg.get("battery") or {}
    m = float(b.get("mass", 0.0)) + float(b.get("cell_mass", 0.0)) * int(b.get("series", 4)) * int(b.get("parallel", 1))
    if m == 0.0 and b.get("pack") and b["pack"] != "auto":
        m = lookup.parse_pack(b["pack"])["mass_kg"] or 0.0
    return m


WAKE_DEFAULTS = {"length": 0.25, "near_field_length": 0.06, "hub_near_field_length": 0.15}   # as in opt.py


def scale_wake(c, rtype, ratio):
    """
    Wake lengths typed for the old propeller, scaled to the new one (version 3.6).  opt.py itself scales lengths left at
    their default, lengths with a given wake.reference_diameter, and those a rotor type inherits.
    """
    if not (c.get("rotors") or {}).get("similarity_scaling", True) or abs(ratio - 1.0) < 1e-9:
        return
    if rtype != BASE_TYPE:
        wake = (((c.get("rotor_types") or {}).get(rtype) or {}).get("wake")) or {}
        for k in WAKE_DEFAULTS:
            if wake.get(k) is not None:
                wake[k] = float(wake[k]) * ratio
        return
    wake = c.setdefault("wake", {}) or {}
    ref = wake.get("reference_diameter", "auto")
    for k, default in WAKE_DEFAULTS.items():
        v = float(wake.get(k, default))
        if ref == "main" or (ref == "auto" and v != default):
            wake[k] = v * ratio
    c["wake"] = wake


def combo_config(base_cfg, cfg_dir, rtype, motor, prop, bat, esc, prefix, old_diameter=None, layout=None):
    """The user's config with one combination put in (all paths absolute)."""
    c = copy.deepcopy(base_cfg)
    if old_diameter:
        scale_wake(c, rtype, float(prop["diameter"]) / float(old_diameter))
    # existing relative paths keep pointing at the same files
    for sec in [c.get("propulsion") or {}] + [(t or {}).get("propulsion") or {} for t in (c.get("rotor_types") or {}).values()]:
        for k in ("prop_file", "motor_file", "prop_data_dir", "thrust_table"):
            if sec.get(k):
                sec[k] = absolute(sec[k], cfg_dir)
    if not (c.get("propulsion") or {}).get("prop_data_dir") and os.path.isdir(os.path.join(cfg_dir, "prop_data")):
        c.setdefault("propulsion", {})["prop_data_dir"] = os.path.join(cfg_dir, "prop_data")
    if (c.get("battery") or {}).get("cell_file"):
        c["battery"]["cell_file"] = absolute(c["battery"]["cell_file"], cfg_dir)
    if rtype == BASE_TYPE:
        target = c
    else:
        target = c.setdefault("rotor_types", {}).setdefault(rtype, {})
    pr = target.setdefault("propeller", {})
    if prop.get("prop"):
        pr.pop("diameter", None)          # comes from the name
    else:
        pr["diameter"] = float(prop["diameter"])
    pr["mass"] = float(prop["mass"])
    for k in ("thrust_coeff", "power_coeff", "pitch"):      # they belong to the old propeller
        pr.pop(k, None)
    mo = target.setdefault("motor", {})
    mo["mass"] = float(motor["mass"])
    for k in ("diameter", "height"):
        if motor.get(k) is not None:
            mo[k] = float(motor[k])
    mo.pop("max_rpm", None)
    pu = target.setdefault("propulsion", {})
    pu.update(prop=prop.get("prop"), prop_file=prop.get("file"), thrust_table=None, motor_file=motor.get("motor_file"),
              motor_kv=motor.get("kv"),
              motor_resistance=motor.get("resistance"), motor_no_load_current=motor.get("no_load_current"),
              motor_max_current=motor.get("max_current"), motor_rated_voltage=motor.get("rated_voltage"),
              esc_resistance=float(esc.get("resistance", motor.get("esc_resistance", 0.0)) or 0.0),
              esc_max_current=esc.get("max_current", motor.get("esc_max_current")))
    if prop.get("prop"):
        pu.update(prop_source=prop.get("source", "auto"), prop_strict=bool(prop.get("strict")))
        if prop.get("prop_data_dir"):
            pu["prop_data_dir"] = prop["prop_data_dir"]
    sec, pw, _ = battery_block(bat)
    c["battery"] = {**(c.get("battery") or {}), **sec}
    if bat.get("auto"):                   # version 3.8: opt.py picks the pack for this motor, propeller and layout
        au = c["battery"]["auto"] = dict(c["battery"].get("auto") or {})
        au.update(layout_from=layout, database=absolute(au.get("database"), cfg_dir))
        if motor.get("cells") is not None:
            au["cells"] = motor["cells"]
    if pw:
        c.setdefault("power", {}).update(pw)
    c.setdefault("output", {})["prefix"] = prefix
    c["output"]["plot"] = False
    return c


# -----------------------------------------------------------------------------
# 1. Screen
# -----------------------------------------------------------------------------
def type_settings(cfg, rtype):
    """Merged propeller/motor/propulsion settings of one type (top level + the type's own)."""
    out = {}
    for sec in ("propeller", "motor", "propulsion"):
        d = dict(cfg.get(sec) or {})
        if rtype != BASE_TYPE:
            d.update(((cfg.get("rotor_types") or {}).get(rtype) or {}).get(sec) or {})
        out[sec] = d
    return out


def rate_motors(motors, batteries, power_cfg):
    """
    A motor's resistance is a property of the motor, so an estimated one must not change with the battery it is tried
    with: every motor without resistance or rated_voltage gets the highest pack voltage of the catalog (version 3.6).
    """
    todo = [m for m in motors if m.get("resistance") is None and not m.get("motor_file") and m.get("rated_voltage") is None]
    if not todo:
        return
    volts = max(prop_mod.Pack(battery_block(b)[0], {**power_cfg, **battery_block(b)[1]}).nominal_voltage for b in batteries)
    for m in todo:
        m["rated_voltage"] = float(volts)
    print(f"  motor resistance estimated for {len(todo)} motor(s) as if made for {volts:.1f} V, the highest battery in the "
          "catalog; give resistance (data sheet) or rated_voltage for better numbers")


def screen(base_cfg, cfg_dir, rtype, record, motors, props, batteries, esc, old_battery=None):
    rows = record["rotors"]
    idx = [i for i, r in enumerate(rows) if r["type"] == rtype]
    if not idx:
        raise ValueError(f"the saved design has no rotor of type '{rtype}' (types: "
                         f"{sorted(set(r['type'] for r in rows))})")
    counts = {}
    for r in rows:
        counts[r["type"]] = counts.get(r["type"], 0) + 1
    n_t = len(idx)
    m_old = float(record["total_mass_kg"])
    s_old = float(record["hover_safety_factor"])
    if not (np.isfinite(s_old) and s_old > 0):
        raise ValueError("the saved design does not pass its hover check (safety factor <= 0); "
                         "run opt.py until it finds a valid design first")
    rotor_mass_old = float(rows[idx[0]].get("rotor_mass_kg", np.nan))
    if not np.isfinite(rotor_mass_old):
        ts = type_settings(base_cfg, rtype)
        rotor_mass_old = float(ts["propeller"].get("mass", 0.02)) + float(ts["motor"].get("mass", 0.08))
    bat_old = float(record.get("battery_mass_kg", old_battery_mass(base_cfg)))
    if old_battery is not None:
        bat_old = float(old_battery)
    t_fwd_old = float(rows[idx[0]]["thrust_max_N"])
    D_old = float(rows[idx[0]].get("prop_diameter_m") or 0.0) or None
    thrusts = record.get("hover_thrusts_N")            # one row per hover attitude (3.6); older files: upright only
    timed = record.get("best_hover_thrusts_N")         # version 3.9: the side whose power gives the flight time
    if thrusts is None and record.get("upright_hover_thrusts_N") is not None:
        thrusts = [record["upright_hover_thrusts_N"]]
    power_cfg = {"usable_fraction": 0.8, "battery_wh": 0.0, "avionics_w": 5.0, **(base_cfg.get("power") or {})}
    rho = float(power_cfg.get("air_density", 1.225))
    rev_factor = float(power_cfg.get("reverse_power_factor", 1.5))
    gravity = float((base_cfg.get("hover_check") or {}).get("gravity", 9.81))
    ts = type_settings(base_cfg, rtype)
    D_motor = float(ts["motor"].get("diameter", 0.05))

    out = []
    total = len(motors) * len(props) * len(batteries)
    for k, (mo, pr, ba) in enumerate(itertools.product(motors, props, batteries)):
        name = f"{mo['name']} + {pr['name']} + {ba['name']}"
        sec, pw_over, bat_mass = battery_block(ba)
        m_new = None if bat_mass is None else m_old - n_t * rotor_mass_old + n_t * (float(mo["mass"]) + float(pr["mass"])) - bat_old + bat_mass
        t_req = None if bat_mass is None else t_fwd_old * (m_new / m_old) / s_old
        if bat_mass is None:                 # automatic battery: opt.py works it out in the exact check
            out.append(dict(combo=name, motor=mo["name"], prop=pr["name"], battery=ba["name"], prop_diameter_m=pr["diameter"], status="ok"))
            continue
        row = dict(combo=name, motor=mo["name"], prop=pr["name"], battery=ba["name"], prop_diameter_m=pr["diameter"],
                   mass_kg=m_new, battery_mass_kg=bat_mass, required_max_thrust_N=t_req)
        try:
            # the same settings as in the exact check below (battery charge and ageing, ESC, prop data folder, ...)
            c = combo_config(base_cfg, cfg_dir, rtype, mo, pr, ba, esc, "screen", D_old)
            p = type_settings(c, rtype)["propulsion"]
            bat_cfg = {"series": 4, "parallel": 1, **c["battery"]}
            d = prop_mod.derive({rtype: dict(propulsion=p, D_prop=pr["diameter"], m_prop=float(pr["mass"]),
                                             m_motor=float(mo["mass"]), D_motor=float(mo.get("diameter", D_motor)))},
                                counts, bat_cfg, {**power_cfg, **pw_over}, rho, m_new * gravity, os.getcwd())
        except Exception as e:     # a combination PyThrust cannot solve (e.g. the motor cannot turn the prop)
            row.update(status=f"no operating point ({e})")
            out.append(row)
            continue
        t = d["types"][rtype]
        row.update(max_thrust_N=t["T_fwd"], thrust_limit=t["full"]["limit"], c_tau_m=t["c_tau"],
                   time_constant_ms=None if t["time_constant"] is None else 1000 * t["time_constant"],
                   battery_wh=d["pack"]["energy_wh"])
        if t["T_fwd"] < t_req:
            row.update(status=f"too weak ({t['T_fwd']:.1f} N < {t_req:.1f} N needed)")
            out.append(row)
            continue
        est_p = None
        if thrusts is not None:
            T = np.asarray(thrusts if timed is None else [timed] + list(thrusts), float)[:, idx] * m_new / m_old
            factor = np.where(T < 0.0, rev_factor, 1.0)
            T = np.abs(T)
            watts = np.sum(t["c0_pow"] + factor * t["k_pow"] * T ** t["p_pow"], axis=1)
            est_p = float(np.mean(watts) if timed is None else watts[0]) + float(power_cfg["avionics_w"])
            if t["T_fwd"] < np.max(T) / 0.95:
                row.update(status="hover thrust too close to full throttle")
                out.append(row)
                continue
        minutes = None
        if est_p is not None:
            if d["pack"].get("flight_table"):
                minutes = prop_mod.flight_minutes_from_table(d["pack"]["flight_table"], est_p)
            elif d["pack"]["energy_wh"] > 0:
                minutes = 60.0 * d["pack"]["energy_wh"] * float(power_cfg["usable_fraction"]) / est_p
        row.update(status="ok", est_hover_power_W=est_p, est_flight_min=minutes,
                   thrust_reserve=t["T_fwd"] / t_req)
        out.append(row)
        print(f"  screened {k + 1}/{total}: {name}: max {t['T_fwd']:.1f} N (needs {t_req:.1f}), "
              + (f"~{minutes:.1f} min" if minutes is not None else "no flight estimate"))
    return out


# -----------------------------------------------------------------------------
# 2. / 3. opt.py runs
# -----------------------------------------------------------------------------
def run_opt(cfg_path, extra, log_path):
    cmd = [sys.executable, os.path.join(HERE, "opt.py"), "--config", cfg_path] + extra
    with open(log_path, "w", encoding="utf-8") as log:
        res = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=os.path.dirname(cfg_path),
                             env={k: v for k, v in os.environ.items() if k not in ("DRONE_OPT_CONFIG", "DRONE_OPT_PROPULSION", "DRONE_OPT_AUTO")})
    return res.returncode == 0


def best_record(path):
    with open(path, "r", encoding="utf-8") as fh:
        recs = json.load(fh)
    if isinstance(recs, dict):
        recs = [recs]
    for r in recs:
        if r.get("is_overall_best"):
            return r
    return recs[0]


def exact_numbers(rec):
    pw = rec.get("hover_power_W") or {}
    return dict(battery_pack=rec.get("battery_pack"), battery_mass_kg=rec.get("battery_mass_kg"), feasible=bool(rec["feasible"]), mass_kg=rec["total_mass_kg"], hover_safety_factor=rec["hover_safety_factor"],
                hover_power_W=pw.get("used", pw.get("mean")), flight_min=rec.get("hover_time_min"), goal=rec.get("goal"),
                goal_value=rec.get("goal_value"), max_tip_radius_m=rec.get("max_tip_radius_m"),
                payload_kg=rec.get("payload_capacity_kg"))


def goal_rank(goal):
    """
    Ranking by the config's goal, in real units.  opt.py divides efficiency, flight time, compactness and payload by
    numbers that depend on the parts, so its goal value cannot be compared between combinations (version 3.6).
    """
    def flight(r):
        return r.get("flight_min") or r.get("est_flight_min") or 0.0

    def key(r):
        exact = "goal_value" in r
        if goal == "flight_time":
            return flight(r)
        if goal == "efficiency":
            return -(r.get("hover_power_W") or r.get("est_hover_power_W") or 1e9)
        if goal == "compact":
            return -(r.get("max_tip_radius_m") or r.get("prop_diameter_m") or 1e9)
        if goal == "payload" and exact:
            return r.get("payload_kg") or 0.0
        if goal == "payload":
            return (r.get("thrust_reserve") or 0.0) * (r.get("mass_kg") or 0.0)
        return (r.get("goal_value") or 0.0) if exact else (r.get("thrust_reserve") or 0.0)
    return key


RANK_KEYS = {
    "flight_time": lambda r: (r.get("flight_min") or r.get("est_flight_min") or 0.0),
    "mass": lambda r: -(r.get("mass_kg") or 1e9),
    "margin": lambda r: (r.get("hover_safety_factor") or r.get("thrust_reserve") or 0.0),
    "goal": None,                         # goal_rank(the config's goal)
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="the drone's opt.py config file")
    ap.add_argument("--catalog", required=True, help="motors, props and batteries to try (YAML or JSON)")
    ap.add_argument("--results", help="opt.py results file with the design (default: <output.prefix>_results.json)")
    ap.add_argument("--type", default=None, help="rotor type to choose parts for (default: the only type, or 'base')")
    ap.add_argument("--check", type=int, default=8, help="combinations re-scored exactly with opt.py (default 8; more if none of them is valid)")
    ap.add_argument("--search", type=int, default=0, help="best combinations to give a new layout (full opt.py search)")
    ap.add_argument("--rounds", type=int, default=1, help="screen + search rounds until the winner stays (with --search)")
    ap.add_argument("--rank", choices=sorted(RANK_KEYS), default="flight_time",
                    help="what decides the ranking (default flight_time; 'goal' = the config's goal, in real units)")
    ap.add_argument("--old-battery-mass", type=float, default=None, metavar="KG",
                    help="weight of the battery that is now inside hub.mass; it is taken out before a new one goes in")
    ap.add_argument("--fast", action="store_true", help="pass --fast to the opt.py searches")
    ap.add_argument("--seed", type=int, default=None, help="pass --seed to the opt.py searches")
    args = ap.parse_args()

    cfg_path = os.path.abspath(args.config)
    cfg_dir = os.path.dirname(cfg_path)
    base_cfg = load_file(cfg_path)
    cat_path = os.path.abspath(args.catalog)
    motors, props, batteries, esc = expand_catalog(load_file(cat_path), os.path.dirname(cat_path))
    prefix = str((base_cfg.get("output") or {}).get("prefix", "drone_opt"))
    results = os.path.abspath(args.results) if args.results else os.path.join(cfg_dir, f"{prefix}_results.json")
    if not os.path.isfile(results):
        raise FileNotFoundError(f"no results file {results}: run opt.py with this config first (or give --results)")
    rtype = args.type
    if rtype is None:
        types = list((base_cfg.get("rotor_types") or {}).keys())
        if len(types) > 1:
            raise ValueError(f"this drone has several rotor types ({', '.join(types)}): pick one with --type")
        rtype = types[0] if types else BASE_TYPE
    work = os.path.join(cfg_dir, f"{prefix}_parts")
    os.makedirs(work, exist_ok=True)
    rank = RANK_KEYS[args.rank] or goal_rank(str((base_cfg.get("goal") or {}).get("objective", "balance")))
    old_battery = args.old_battery_mass
    if old_battery is not None:
        hub = base_cfg.setdefault("hub", {})
        if old_battery_mass(base_cfg) > 0:
            raise ValueError("--old-battery-mass is for a battery that is part of hub.mass, but this config already lists "
                             "its battery separately (battery.mass, cell_mass or the weight on battery.pack)")
        if not 0.0 <= old_battery < float(hub.get("mass", 1.0)):
            raise ValueError(f"--old-battery-mass must be between 0 and hub.mass ({float(hub.get('mass', 1.0)):g} kg)")
        hub["mass"] = float(hub.get("mass", 1.0)) - old_battery
    elif old_battery_mass(base_cfg) == 0.0 and (base_cfg.get("battery") or {}).get("pack") != "auto" \
            and (base_cfg.get("hub") or {}).get("mass") != "auto" and any(battery_block(b)[2] != 0 for b in batteries):
        print("WARNING: this config lists no battery weight, so the old battery is probably part of hub.mass, and every new "
              "battery is added ON TOP of it. Give its weight with --old-battery-mass KG (0 = there is none in hub.mass).")
    if batteries[0].get("auto"):
        args.check = len(motors) * len(props)               # nothing to screen: every motor + propeller is worked out by opt.py
    else:
        rate_motors(motors, batteries, {"usable_fraction": 0.8, "battery_wh": 0.0, **(base_cfg.get("power") or {})})
    print(f"{len(motors)} motors x {len(props)} props x {len(batteries)} batteries = "
          f"{len(motors) * len(props) * len(batteries)} combinations for rotor type '{rtype}'")

    lookup = {}
    for mo, pr, ba in itertools.product(motors, props, batteries):
        lookup[f"{mo['name']} + {pr['name']} + {ba['name']}"] = (mo, pr, ba)

    winner, all_rows = None, []
    cur_cfg, cur_dir, cur_results = base_cfg, cfg_dir, results
    for rnd in range(1, max(1, args.rounds) + 1):
        print(f"\n=== Round {rnd}: screening with the design in {cur_results}")
        record = best_record(cur_results)
        old_d = next((r.get("prop_diameter_m") for r in record["rotors"] if r["type"] == rtype), None)
        rows = screen(cur_cfg, cur_dir, rtype, record, motors, props, batteries, esc, old_battery if rnd == 1 else None)
        ok_rows = sorted([r for r in rows if r["status"] == "ok"], key=rank, reverse=True)
        print(f"  {len(ok_rows)} of {len(rows)} combinations pass the screen")

        # 2. exact check of the saved design with the best combinations
        found, wanted = 0, max(1, args.search)
        for j, r in enumerate(ok_rows):
            if j >= max(0, args.check) and (found >= wanted or args.check <= 0):
                break
            if j == args.check:
                print(f"  {found} of the best {args.check} are valid: going on down the list")
            tag = f"r{rnd}_c{j + 1}"
            mo, pr, ba = lookup[r["combo"]]
            c = combo_config(cur_cfg, cur_dir, rtype, mo, pr, ba, esc, os.path.join(work, tag), old_d, cur_results)
            path = os.path.join(work, tag + ".yaml")
            save_config(c, path)
            r["config"] = path
            if run_opt(path, ["--evaluate", cur_results], os.path.join(work, tag + "_evaluate.log")):
                r.update({k: v for k, v in exact_numbers(best_record(os.path.join(work, tag + "_eval_results.json"))).items()})
                r["checked"] = "exact (saved layout)"
                found += int(r["feasible"])
                print(f"  checked {r['combo']}: " + ("VALID" if r["feasible"] else "breaks a rule")
                      + (f", {r['flight_min']:.1f} min" if r.get("flight_min") else "")
                      + (f", {r['battery_pack']}" if ba.get("auto") else ""))
            else:
                r["checked"] = "opt.py failed (see log)"
        checked = [r for r in ok_rows if r.get("checked", "").startswith("exact")]
        valid = sorted([r for r in checked if r["feasible"]], key=rank, reverse=True)

        # 3. new layouts
        searched = []
        if args.search > 0:
            pool = (valid or sorted(checked, key=rank, reverse=True) or ok_rows)[:args.search]
            for j, r in enumerate(pool):
                tag = f"r{rnd}_s{j + 1}"
                mo, pr, ba = lookup[r["combo"]]
                c = combo_config(cur_cfg, cur_dir, rtype, mo, pr, ba, esc, os.path.join(work, tag), old_d, cur_results)
                path = os.path.join(work, tag + ".yaml")
                save_config(c, path)
                extra = (["--fast"] if args.fast else []) + ([] if args.seed is None else ["--seed", str(args.seed)])
                print(f"  new layout for {r['combo']} (opt.py search) ...")
                if run_opt(path, extra, os.path.join(work, tag + "_search.log")) and \
                        os.path.isfile(os.path.join(work, tag + "_results.json")):
                    nr = dict(r, **exact_numbers(best_record(os.path.join(work, tag + "_results.json"))),
                              checked="new layout", config=path, results=os.path.join(work, tag + "_results.json"))
                    searched.append(nr)
                    print(f"    -> " + ("VALID" if nr["feasible"] else "no valid layout")
                          + (f", {nr['flight_min']:.1f} min" if nr.get("flight_min") else ""))
        for r in rows + searched:
            r["round"] = rnd
        all_rows += rows + searched
        finalists = sorted([r for r in valid + searched if r.get("feasible")], key=rank, reverse=True)
        new_winner = finalists[0] if finalists else None
        if new_winner is None:
            print("  no combination gives a valid design in this round")
            break
        print(f"  best this round: {new_winner['combo']} ({new_winner['checked']})")
        if winner is not None and new_winner["combo"] == winner["combo"]:
            winner = new_winner
            print("  the winner did not change: done")
            break
        winner = new_winner
        if new_winner.get("results") and rnd < args.rounds:
            cur_cfg = load_file(new_winner["config"])
            cur_dir = os.path.dirname(new_winner["config"])
            cur_results = new_winner["results"]
        else:
            break

    keys = ["round", "combo", "status", "checked", "feasible", "flight_min", "est_flight_min", "mass_kg",
            "hover_safety_factor", "thrust_reserve", "max_thrust_N", "required_max_thrust_N", "thrust_limit",
            "hover_power_W", "est_hover_power_W", "battery_pack", "battery_wh", "battery_mass_kg", "c_tau_m", "time_constant_ms",
            "prop_diameter_m", "goal_value", "payload_kg", "config"]
    with open(os.path.join(work, "parts_ranking.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in sorted(all_rows, key=lambda r: (-(r["round"]), r["status"] != "ok", -rank(r))):
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items() if k in keys})
    with open(os.path.join(work, "parts_ranking.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(winner=winner, rows=all_rows), fh, indent=2, default=float)

    print("\n" + "=" * 70)
    if winner:
        print(f"Best parts: {winner['combo']}")
        print(f"  {winner['checked']}: mass {winner['mass_kg']:.3f} kg, hover safety factor "
              f"{winner['hover_safety_factor']:.2f}"
              + (f", hover {winner['hover_power_W']:.0f} W" if winner.get("hover_power_W") else "")
              + (f", flight {winner['flight_min']:.1f} min" if winner.get("flight_min") else ""))
        if winner.get("battery_pack"):
            print(f"  battery: {winner['battery_pack']}")
        print(f"  config: {winner['config']}")
    else:
        print("No combination gave a valid design. See parts_ranking.csv for why each was dropped.")
    print(f"Ranking: {os.path.join(work, 'parts_ranking.csv')}")


if __name__ == "__main__":
    main()
