import os
# Prevent NumPy/OpenBLAS from spawning competing threads inside multiprocessing workers
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import copy
import csv
import numpy as np
from itertools import combinations
from types import SimpleNamespace
from scipy.optimize import differential_evolution, minimize, linprog
from scipy.stats import qmc
import multiprocessing
import time
import argparse
from numba import njit
import json

import wash
from attitude import best_attitude

# =============================================================================
# 0. Configuration
# =============================================================================
# Every number that describes the drone or the search lives in a config file
# (YAML or JSON).  Change the file, not this code.
#
#   python opt.py                          -> uses ./drone_config.yaml if it exists
#   python opt.py --config my_drone.yaml   -> uses that file
#   python opt.py --config my_drone.yaml --evaluate drone_opt_results.json
#                                          -> re-scores saved designs with that config (no search)
#
# A config file only needs the settings you want to change; everything else
# keeps the defaults below.
# Unknown or misspelled keys stop the run with a message, so typos are caught.
#
# Version 3 adds (all optional, the defaults reproduce version 2):
#   rotor_types / rotors.layout   different motors and propellers on one drone
#   components, hub.position      off-centre boxes (payload, camera, second battery, keep-out zones)
#   hover_check.attitude_cap_deg  upright-only drones (lifters) as well as omnidirectional ones
#   goal.objective                what to maximize: balance, margin, payload, side_force, efficiency, compact
#                                 (3.3 adds fault_tolerance, agility, contact_force, tilt_range)
#   requirements                  survive one motor failure, minimum flight time, maximum size
#   power                         hover power and flight time (momentum theory)
#
# Version 3.1 adds: tighter collision estimates (geometry.refine_clearance_steps), balance scores that
# respect each rotor's thrust range (control.thrust_weighted_balance), a penalty for using the constraint
# tolerance (penalties.tolerance_band), arm stiffness numbers, a mixer table, and a faster evaluation.
# The settings in tests/legacy_v30.yaml switch the scoring changes off.
#
# Version 3.2 (Dec 2026) merges the fixes from the 7 Dec 2026 code review into 3.1: power numbers only at
# attitudes the job allows, arms checked against components from where they leave the hub, CW/CCW balance
# within each rotor type, wider angle bounds for the search, refinement of several runs in parallel, plot
# arms drawn to the motor, and --evaluate with --plot.  Default-config scores are unchanged.
#
# Version 3.3 (Dec 2026) adds four goals, each an exact face test like the hover check: fault_tolerance (worst
# one-motor-out safety factor), agility (angular acceleration about every axis while hovering), contact_force
# (force a tool can press at goal.contact_point along goal.contact_direction) and tilt_range (upright drones: how
# far from upright the job still fits).  Every report also lists the last three.  Default-config scores are unchanged.
#
# Version 3.4 (Dec 2026) takes the rotor numbers from real parts when a `propulsion` section gives a propeller data
# file and the motor's constants: PyThrust (Apache-2.0, in ./pythrust, called through propulsion.py) works out the
# max thrust (every motor at full throttle on a sagging battery, held to motor/ESC/pack current limits), c_tau, the
# electrical power curve P = c0 + k T^p used by the thrust-split power solver, and the response time.  A `battery`
# section adds a battery model (voltage sag, cutoff, current limit) for flight time, and its mass to the hub.  New
# goal flight_time; goal payload keeps requirements.min_flight_time_min.  parts.py picks motors, props and
# batteries for a layout.  Without the new sections every number is the same as in 3.3.
#
# Version 3.5 (Dec 2026) takes the parts by the names printed on them: propulsion.prop "APC 13x6.5E" (lookup.py
# finds the propeller in your own test tables, the UIUC wind-tunnel tests and APC's calculated files, compares them,
# uses the most trustworthy and reports how far they disagree; the diameter comes from the name), battery.pack
# "6S 5000mAh 50C 750g" (generic LiPo / Li-ion curves; the label weight goes into the hub box), and a motor's
# missing winding resistance / no-load current is estimated from its max current.  No propeller data ships with
# the code any more: it is downloaded on first use into ~/.drone_opt/data.  Configs without the new keys give the
# same numbers as 3.4.
#
# Version 3.6 (Dec 2026) fixes what three reviews of 3.5 found: CW / CCW names were swapped in the exports, the default
# job keeps 30% spare thrust, full throttle respects the pack's cutoff voltage, reverse thrust follows the propeller
# data, the minimum flight time counts for every design, the side force is at a right angle to the weight, and the
# final refinement follows a smoothed score (search.polish).  tests/legacy_v35.yaml brings back the old settings.
#
# Version 3.7 (Dec 2026): a rotor that sits in another rotor's air stream loses thrust (wash.py, wake.thrust_loss).  Every
# rotor's max thrust is lowered by the worst loss it can see, and every check that uses max thrust (hover, one motor
# out, payload, side force, power, ...) uses the lowered one.  wake.thrust_loss: off gives the numbers of 3.6.

#
# Version 3.8 (Dec 2026): battery.pack: auto picks a real battery (data/battery_packs.csv) from the motor and propeller data
# for a wanted flight time, and hub.size: auto makes the centre hub the smallest box that holds it (autosize.py).  Battery,
# mass, max thrust and hub are worked out together, once, when the config is loaded; the search itself is unchanged.
# propulsion.thrust_table takes the motor maker's own test table.  Without these settings every number is as in 3.7.

#
# Version 3.9 (Dec 2026): a drone that can hover at any angle is timed on its cheapest side (attitude.py searches every direction),
# not on the average of six.  Holding every angle stays a must-have.  power.hover_attitude: average gives the old numbers.
# 3.9.1 (Jan 2027): a longer list of real packs (data/battery_packs.csv), some with a measured steady current, with price and stock.

#
# Version 3.10 (Jan 2027): propulsion.thrust_table: auto makes the thrust table from the names of the motor and the propeller (thrust.py):
# a real test from data/motor_tests.csv when there is one, otherwise an estimate from those tests, also for 3D propellers.  The ESC size is
# worked out from the amps at full throttle (propulsion.esc_max_current: auto).  Without thrust_table: auto every number is as in 3.9.1.
#
# Version 3.11 (Jan 2027): that estimate and the ESC margin are learned from 1032 real tests instead of typed-in trends and a fixed 20%
# (thrust_model.py); propulsion.esc_confidence says in how many % of the cases the ESC must be big enough.
#
# Version 3.12 (Jan 2027): propulsion.known_tests: one or two full-throttle tests of your own motor, with any propeller, correct the estimate.
#
# Version 3.13 (Jan 2027): 1609 real tests to learn from instead of 1032, and the power at light load (20% of the full thrust) is learned too;
# before, it was about 20% too low there for 5-inch propellers, so flight times were too long.

VERSION = "3.13"

DEFAULT_CONFIG = {
    "goal": {                             # the ONE thing the search maximizes; everything else is a must-have
        "objective": "balance",           # balance | margin | payload | side_force | efficiency | compact
                                          # | fault_tolerance | agility | contact_force | tilt_range | flight_time
        "payload_position": [0.0, 0.0, 0.0],  # m, where the payload hangs (objective: payload, and the report)
        "contact_point": [0.0, 0.0, 0.0],     # m, body point where a tool touches a surface (objective: contact_force)
        "contact_direction": [1.0, 0.0, 0.0], # body direction the tool presses in (the surface pushes back the other way)
        "tie_break_balance": 0.02,        # small share of the balance score added to the other objectives
    },
    "rotors": {
        "count": 8,                       # N, number of rotors (>= 6 for full 6-DOF control)
        "layout": None,                   # which rotor type each rotor is: [lift, lift, steer, ...] or {lift: 4, steer: 4}
        "similarity_scaling": True,       # a type with another prop diameter gets wake lengths and c_tau scaled with it
        "spin_patterns": "curated",       # "curated" (8 hand-picked for N=8), "all", or a list like ["++++----"]
        "num_spins": 1,                   # how many patterns from that list to optimize
    },
    "rotor_types": {},                    # name -> the settings that differ from the base propeller/motor/arm/wake
    "propeller": {
        "diameter": 0.127,                # m (5 inch)
        "thickness": 0.01,                # m, height of the prop disc cylinder
        "mass": 0.02,                     # kg
        "drag_torque_coeff": 0.02,        # c_tau, m: drag torque per newton of thrust
        "figure_of_merit": 0.65,          # hover efficiency of the propeller (power model only)
        "thrust_coeff": None,             # C_T; with motor.max_rpm it REPLACES max_thrust_forward: T = C_T rho n^2 D^4
        "pitch": None,                    # m, blade pitch (the second number in "5x4.3"); used by wake.thrust_loss only.
                                          # None = from the propeller's name in propulsion.prop, else 0.7 x diameter
        "power_coeff": None,              # C_P; with thrust_coeff it REPLACES drag_torque_coeff and figure_of_merit
    },
    "motor": {
        "diameter": 0.05,                 # m
        "height": 0.04,                   # m
        "mass": 0.08,                     # kg
        "max_thrust_forward": 15.0,       # N
        "max_thrust_reverse": 10.0,       # N (0 = one-way motors; the reverse wake is then ignored)
        "idle_thrust": 0.0,               # N, lowest thrust of a ONE-WAY motor in flight (ESC idle); ignored if reversible
        "max_rpm": None,                  # rev/min at full throttle (only used together with propeller.thrust_coeff)
        "efficiency": 0.80,               # motor + ESC electrical efficiency (power model only)
        "time_constant": 0.05,            # s, thrust response time (reported; big rotors are slower)
    },
    "arm": {
        "diameter": 0.01,                 # m (carbon tube)
        "linear_density": 0.06,           # kg per m of arm
        "hub_radius": 0.05,               # m, arm-to-arm checks start this far from the centre
        "own_prop_clearance": 0.002,      # m, gap between an arm and its own propeller disc
        "wall_thickness": 0.001,          # m, tube wall (stiffness numbers only)
        "youngs_modulus": 70.0e9,         # Pa, tube material stiffness (about 70e9 for woven carbon tube)
    },
    "hub": {                              # central box: battery + electronics
        "size": [0.10, 0.06, 0.08],       # m, x y z
        "mass": 1.0,                      # kg
        "position": [0.0, 0.0, 0.0],      # m, box centre; the arms start at the origin, which must stay inside the box
        "contents": {                     # v3.8: only for hub.size / hub.mass "auto" and battery.pack "auto"
            "electronics_size": [0.05, 0.05, 0.035],  # m, box around flight controller, ESCs and receiver
            "electronics_mass": 0.20,     # kg, with the wiring (hub.mass "auto" only)
            "gap": 0.003,                 # m, free space around every part in the hub (padding, straps, swelling)
            "wall": 0.002,                # m, hub wall
            "shell_kg_per_m2": 3.2,       # kg per m2 of hub surface (2 mm carbon plate = 3.2; hub.mass "auto" only)
        },
    },
    "components": [],                     # extra boxes: {name, size, position, mass, solid, blocks_wake}
    "geometry": {
        "radius_min": 0.08,               # m, closest a rotor may be to the centre (C6)
        "radius_max": 0.25,               # m, farthest a rotor may be from the centre (C6)
        "tilt_range_deg": [0.0, 180.0],   # allowed angle between a thrust axis and +z (0 = straight up)
        "clearance": 0.01,                # m, minimum gap between any two parts (C1)
        "refine_clearance_steps": 12,     # extra closest-point steps for part pairs that look too close (0 = off)
        "com_tolerance": 0.05,            # m, max centre-of-mass offset from com_target (C2)
        "com_target": [0.0, 0.0, 0.0],    # m, where the centre of mass should sit
    },
    "control": {
        "scaling_length": 0.05,           # m, characteristic length l that turns torque into acceleration
        "kappa_max": 20.0,                # C3, max condition number of W
        "weight_force_term": 0.25,        # J = sigma_min(W) + w_F*sigma_min(W_F) + w_M*sigma_min(W_M) - P_aero
        "weight_torque_term": 0.25,
        "thrust_weighted_balance": True,  # mixed rotors: weigh each rotor by its thrust range in the balance score and C3
        "rotor_inertia": "point",         # "point" = each rotor is a point mass (original); "solid" = prop disc + motor cylinder
    },
    "hover_check": {                      # C4
        "method": "all_attitudes",        # "all_attitudes" = exact facet test; "axis_tests" = the original 42 tests
        "attitude_cap_deg": 180.0,        # 180 = hover at EVERY angle; 20 = only up to 20 deg away from upright
        "up_axis": [0.0, 0.0, 1.0],       # body axis that points up when the drone is upright
        "gravity": 9.81,                  # m/s^2
        "weight_margin": 1.3,             # require (margin x weight) of force in the weakest allowed direction (1.0 up to 3.5)
        "min_weight_factor": 1.0,         # 0.7 = must also do the job when 30% lighter (payload dropped); one-way motors only
        "torque_reserve": [1.0, 1.0, 1.0],  # N*m about x, y, z that must stay available for steering
        "torque_reserve_mode": "shared",  # shared = one axis at a time or a mix within one budget; all_axes = all three at once
        "side_force_reserve": 0.0,        # N of extra sideways (horizontal) force that must stay available, e.g. wind
    },
    "requirements": {                     # extra must-haves (off by default)
        "motor_failure": {
            "enabled": False,             # true = must still hover and steer with ANY one motor stopped
            "attitude_cap_deg": None,     # attitudes that must still work after the failure (None = same as hover_check)
            "torque_reserve_scale": 0.5,  # share of the torque reserve that must remain
            "weight_margin": 1.0,
        },
        "min_flight_time_min": 0.0,       # minutes of hover (0 = off; needs power.battery_wh)
        "max_tip_radius": 0.0,            # m, farthest any propeller tip may be from the origin (0 = off)
        "min_arm_frequency_hz": 0.0,      # lowest allowed bending frequency of any arm (0 = off)
    },
    "power": {                            # hover power and flight time (momentum theory unless propulsion data is given)
        "air_density": 1.225,             # kg/m^3 (also used for thrust_coeff, the wake strength and PyThrust)
        "reverse_power_factor": 1.5,      # reverse thrust costs this many times the forward power
        "battery_wh": 0.0,                # battery energy (0 = unknown, flight time is then not reported); set by battery.cell_file
        "usable_fraction": 0.8,           # share of the battery that may be used (depth of discharge with battery.cell_file)
        "avionics_w": 5.0,                # electronics power
        "hover_attitude": "best",         # v3.9: hover time of a drone for every angle: on its cheapest side ("best") or the "average" of 6
    },
    "propulsion": {                       # v3.4: real motor + propeller data, solved with PyThrust (per rotor type too)
        "prop": None,                     # v3.5: the propeller's name, e.g. "APC 13x6.5E": found in APC / UIUC / your data
        "prop_source": "auto",            # auto (your test > UIUC test > APC calculation), measured, calculated, apc, uiuc, user
        "prop_strict": False,             # true = exact maker, size and type only (no nearest-size fallback)
        "prop_data_dir": None,            # folder with your own test tables (None = ./prop_data next to the config, if any)
        "prop_file": None,                # or a data file: APC PER3_*.dat or UIUC *_static_*.txt; None = off
        "thrust_table": None,             # v3.8: or the motor maker's test table (CSV: voltage, current, rpm, thrust);
                                          # v3.10: "auto" = made from `motor` and `prop` (thrust.py)
        "motor": None,                    # v3.10: the motor's name and KV for thrust_table "auto", e.g. "T-Motor V2306 V3 1950KV"
        "known_tests": None,              # v3.12: for thrust_table "auto": tests of this motor, e.g. ["HQ 5.1x4.1x3, 23.7 V, 2048 g, 52.9 A"]
        "motor_file": None,               # QPROP motor file, or the four numbers below
        "motor_kv": None,                 # rpm/V
        "motor_resistance": None,         # ohm, winding resistance (None = estimated from motor_max_current, v3.5)
        "motor_no_load_current": None,    # A (None = estimated from motor_max_current, v3.5)
        "motor_max_current": None,        # A, continuous limit of the motor (None = no limit)
        "esc_resistance": 0.0,            # ohm, ESC + wiring in series with the motor
        "esc_max_current": None,          # A, continuous ESC limit (None or "auto" = big enough; the report says which size, v3.10)
        "esc_confidence": None,           # %, in how many cases that size must be enough (None = 98); from errors on real tests, v3.11
        "rotor_inertia": None,            # kg m^2 of propeller + motor rotor (None = estimated from the masses)
        "motor_rated_voltage": None,      # V, for the resistance estimate (None = the pack's voltage)
        "reverse_thrust_ratio": 0.73,     # reversible rotors: max reverse thrust = this x the computed forward thrust
    },
    "battery": {                          # v3.4: the pack (used with propulsion data, or alone for flight time)
        "pack": None,                     # v3.5: the label, e.g. "6S 5000mAh 50C 750g" (cells, capacity, C rating, weight)
        "cell_resistance": None,          # ohm per cell for `pack` (None = estimated from the capacity)
        "cell_file": None,                # PyThrust cell file (OCV + resistance curves), "example" = PyThrust's sample cell;
                                          # None = a fixed `voltage` (and power.battery_wh for flight time)
        "series": 4,                      # cells in series
        "parallel": 1,                    # cells in parallel
        "voltage": None,                  # V, fixed pack voltage when there is no cell_file
        "max_current": None,              # A, pack limit for a fixed-voltage pack (a cell file has its own)
        "mass": 0.0,                      # kg added to the hub box (0 = the battery is already in hub.mass)
        "cell_mass": 0.0,                 # kg per cell, added to the hub box x series x parallel
        "max_thrust_charge": 0.3,         # state of charge at which max thrust is computed (all motors at full throttle)
        "resistance_factor": 1.0,         # ageing: >1 = worn pack with more internal resistance
        "capacity_factor": 1.0,           # ageing: <1 = worn pack with less capacity
        "size": None,                     # v3.8: m, [length, width, height] of ONE pack (for hub.size "auto" with a typed pack)
        "max_thrust_load": None,          # v3.8: W the pack feeds while a motor gives its max thrust (None = all at full at once)
        "count": 1,                       # equal packs in parallel that make up `pack` (only their places in the hub)
        "positions": None,                # m, centre of each pack; None = the battery's mass sits at the middle of the hub
        "auto": {                         # v3.8: only with pack: "auto" (autosize.py)
            "flight_time_min": 10.0,      # minutes of hover the battery must give
            "margin": 0.05,               # extra share of flight time and strength asked while the layout is not known yet
            "cells": None,                # allowed cell counts, 6 or [4, 6] (None = from propulsion.motor_rated_voltage)
            "packs": [1, 2],              # how many equal packs in parallel may be used
            "chemistry": "any",           # any, lipo, lihv, liion, semisolid, or a list
            "max_mass": None,             # kg, heaviest battery allowed
            "database": None,             # CSV with your own pack list (None = data/battery_packs.csv)
            "layout_from": None,          # opt.py results file whose layout is used (None = a typical layout)
        },
    },
    "wake": {                             # C5 and the airflow penalty P_aero
        "thrust_loss": "middle",          # v3.7: thrust lost in another rotor's stream (wash.py): off, low, middle, high or
                                          # a number (1 = middle, 0.7 = low, 1.3 = high)
        "length": 0.25,                   # m, forward wake length L (reverse length = L*sqrt(T_rev/T_fwd))
        "contraction": None,              # far-wake radius / prop radius; None = 0.707 (open rotor), 1.0 = ducted fan
        "reference_diameter": "auto",     # prop diameter [m] the lengths here belong to; "auto" = a default length belongs
                                          # to the default 5-inch prop, a typed one to the main prop; "main" = the main prop
        "strength_scaling": True,         # wake hits count in proportion to the wake's air speed (1 for identical rotors)
        "max_single_hit": 0.10,           # h_max, largest allowed single wake hit
        "near_field_length": 0.06,        # m, no part may sit in a wake this close to a prop
        "near_field_tolerance": 0.0005,   # m, allowed penetration before that counts as a hit
        "hub_near_field_length": 0.15,    # m, same rule for the hub box and the other boxes
        "stream_deadzone": 0.005,         # m, wake-vs-wake grazing below this costs nothing
        "weight_hardware": 1.0,           # weight of wake-on-part hits in P_aero
        "weight_stream": 0.4,             # weight of wake-on-wake crossings in P_aero
        "arm_hit_factor": 0.25,           # thin arms block less air than props/motors
    },
    "penalties": {                        # how infeasible designs are scored (they always lose to feasible ones)
        "constraint_tolerance": 0.001,
        "baseline": 100.0,
        "overlap": 50.0,
        "com": 20.0,
        "conditioning": 1.0,
        "hover": 2.0,
        "rotor_hit": 25.0,
        "near_field": 50.0,
        "score_bonus": 0.2,
        "motor_failure": 2.0,
        "flight_time": 2.0,
        "tip_radius": 50.0,
        "arm_frequency": 2.0,
        "tolerance_band": 1.0,            # 1 = a design that uses the constraint tolerance pays for it; 0 = it is free (original)
        "goal_aware_guidance": True,      # designs that break a rule are pulled toward the chosen goal (false = toward balance, original)
    },
    "search": {
        "maxiter": 1000,                  # differential evolution generations
        "popsize": 30,                    # population = popsize x (5N)
        "runs": 10,                       # independent runs per spin pattern
        "workers": -1,                    # -1 = all CPU cores, 1 = no multiprocessing
        "seed": None,                     # whole number = repeatable runs; None = different every time
        "mutation": [0.3, 0.9],
        "recombination": 0.5,
        "seed_fraction": 0.6,             # share of the starting population filled with feasible seeds
        "seeds_per_run": 24,
        "seed_attempts": 200,
        "polish": "both",                 # local refinement after DE: "smooth" (follows the slope of a smoothed score),
                                          # "cobyla" (follows the constraint edges), "both" (best of the two), "powell" or false
        "smooth_maxiter": 40,             # steps per stage of the smooth refinement (4 stages)
        "cobyla_maxiter": 6000,
        "powell_maxiter": 1500,
        "powell_ftol": 1.0e-5,
    },
    "output": {
        "prefix": "drone_opt",            # writes <prefix>_results.json / .txt / _config_used.yaml / _mounts.csv
        "plot": False,                    # save interactive 3D plots (needs plotly)
        "mount_table": True,              # save <prefix>_mounts.csv (position, axis, spin, arm of every rotor)
        "mixer_table": True,              # save <prefix>_mixer.csv (wrench matrix and thrust allocation of the best designs)
        "urdf": True,                     # save <prefix>_best.urdf (mass, inertia, parts, rotor frames) for simulators
    },
}

POLISH_MODES = ("both", "smooth", "cobyla", "powell")
OBJECTIVES = ("balance", "margin", "payload", "side_force", "efficiency", "compact",
              "fault_tolerance", "agility", "contact_force", "tilt_range", "flight_time")

# Sections (and keys) that a rotor type may override.  None = every key of that section.
_TYPE_KEYS = {
    "propeller": None,
    "motor": None,
    "arm": ("diameter", "linear_density", "own_prop_clearance", "wall_thickness", "youngs_modulus"),
    "wake": ("length", "contraction", "near_field_length", "hub_near_field_length"),
    "geometry": ("radius_min", "radius_max", "tilt_range_deg"),
    "propulsion": None,
}
_COMPONENT_DEFAULTS = {"name": "", "size": None, "position": [0.0, 0.0, 0.0], "mass": 0.0,
                       "solid": True, "blocks_wake": True}
_FREE_FORM = ("rotor_types", "components")   # checked by their own rules below
BASE_TYPE = "base"                            # name of the rotor built from the top-level sections


def _deep_merge(base, override, path=""):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if key not in base:
            valid = ", ".join(sorted(base.keys()))
            raise KeyError(f"Unknown setting '{path}{key}' in the config file. Valid keys here: {valid}")
        if path == "" and key in _FREE_FORM:
            out[key] = copy.deepcopy(value) if value is not None else copy.deepcopy(base[key])
        elif isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise TypeError(f"Config '{path}{key}' must be a section of 'name: value' lines")
            out[key] = _deep_merge(base[key], value, path + key + ".")
        else:
            out[key] = value
    return out


def turn_name(spin):
    """
    Which way a propeller turns when it pushes FORWARD, seen from the side its thrust points to, looking back at the
    motor (from above, for a rotor that lifts): the usual convention, and PX4's (positive moment coefficient = CCW).
    spin = +1 adds the torque -c_tau T u to the body.  The air pushes back against the turning propeller, so the body
    is twisted the other way: this propeller turns counter-clockwise.  (Up to 3.5 the two names were swapped.)
    """
    return "CCW" if spin > 0 else "CW"


TURN_NOTE = "seen from the side the thrust points to, looking back at the motor, when pushing forward"


def parse_spin_pattern(p, n=None):
    """'++--' or '1,1,-1,-1' or [1, 1, -1, -1] -> array of +-1."""
    if isinstance(p, str):
        s = p.replace(" ", "")
        if set(s) <= {"+", "-"}:
            arr = np.array([1.0 if ch == "+" else -1.0 for ch in s])
        else:
            arr = np.array([float(v) for v in s.split(",")])
    else:
        arr = np.array([float(v) for v in p])
    if not np.all(np.isin(arr, (-1.0, 1.0))):
        raise ValueError(f"Spin pattern {p!r} must contain only + and - (or 1 and -1)")
    if n is not None and len(arr) != n:
        raise ValueError(f"Spin pattern {p!r} has {len(arr)} entries but there are {n} rotors")
    return arr


def _need(cond, msg):
    if not cond:
        raise ValueError("Config problem: " + msg)


def _vec3(value, name, positive=False):
    _need(isinstance(value, (list, tuple)) and len(value) == 3, f"{name} must be three numbers [x, y, z]")
    out = [float(v) for v in value]
    if positive:
        _need(all(v > 0 for v in out), f"{name} must be three positive numbers")
    return out


def _normalize_types_and_layout(cfg, user):
    """Checks rotor_types, turns rotors.layout into a list of type names (or None = all base rotors)."""
    types = cfg["rotor_types"]
    _need(isinstance(types, dict), "rotor_types must be a section: one named block per rotor type")
    counts = {}
    for name, ov in types.items():
        name = str(name)
        _need(name != BASE_TYPE, f"'{BASE_TYPE}' is the built-in name of the top-level rotor; pick another type name")
        _need(isinstance(ov, dict), f"rotor_types.{name} must be a section")
        for sec, body in ov.items():
            if sec == "count":
                _need(int(body) == body and body >= 0, f"rotor_types.{name}.count must be a whole number >= 0")
                counts[name] = int(body)
                continue
            if sec not in _TYPE_KEYS:
                valid = ", ".join(["count"] + sorted(_TYPE_KEYS))
                raise KeyError(f"Unknown setting 'rotor_types.{name}.{sec}'. Valid keys here: {valid}")
            _need(isinstance(body, dict), f"rotor_types.{name}.{sec} must be a section of 'name: value' lines")
            allowed = _TYPE_KEYS[sec] or tuple(DEFAULT_CONFIG[sec].keys())
            for k in body:
                if k not in allowed:
                    raise KeyError(f"Unknown setting 'rotor_types.{name}.{sec}.{k}'. "
                                   f"Valid keys here: {', '.join(sorted(allowed))}")
    cfg["rotor_types"] = {str(k): v for k, v in types.items()}

    layout = cfg["rotors"]["layout"]
    user_count = (user or {}).get("rotors", {}).get("count") if isinstance((user or {}).get("rotors", {}), dict) else None
    if isinstance(layout, dict):
        expanded = []
        for name, c in layout.items():
            _need(int(c) == c and c >= 0, f"rotors.layout.{name} must be a whole number")
            expanded += [str(name)] * int(c)
        layout = expanded
    elif layout is None and counts:
        layout = []
        for name, c in counts.items():
            layout += [name] * c
    elif layout is not None:
        _need(isinstance(layout, (list, tuple)) and len(layout) > 0,
              "rotors.layout must be a list of type names or a 'type: count' section")
        layout = [str(v) for v in layout]
    if layout is not None:
        for name in layout:
            _need(name == BASE_TYPE or name in cfg["rotor_types"],
                  f"rotors.layout uses the rotor type '{name}', which is not defined in rotor_types "
                  f"(defined: {', '.join(cfg['rotor_types']) or 'none'}; '{BASE_TYPE}' = the top-level rotor)")
        if user_count is None:
            cfg["rotors"]["count"] = len(layout)
        _need(len(layout) == int(cfg["rotors"]["count"]),
              f"the rotor layout lists {len(layout)} rotors but rotors.count is {cfg['rotors']['count']}")
    elif cfg["rotor_types"]:
        raise ValueError("Config problem: rotor_types are defined but no rotor uses them. Give each type a "
                         "'count:' or set rotors.layout, e.g.  layout: {lift: 4, steer: 4}")
    cfg["rotors"]["layout"] = layout


def _normalize_components(cfg):
    comps = cfg["components"]
    _need(isinstance(comps, (list, tuple)), "components must be a list of boxes (lines starting with '- name: ...')")
    out = []
    for i, c in enumerate(comps):
        _need(isinstance(c, dict), f"components[{i}] must be a block of 'name: value' lines")
        for k in c:
            if k not in _COMPONENT_DEFAULTS:
                raise KeyError(f"Unknown setting 'components[{i}].{k}'. "
                               f"Valid keys here: {', '.join(sorted(_COMPONENT_DEFAULTS))}")
        item = {**_COMPONENT_DEFAULTS, **c}
        item["name"] = str(item["name"] or f"component_{i + 1}")
        _need(item["size"] is not None, f"components[{i}] ({item['name']}) needs a size: [x, y, z] in metres")
        item["size"] = _vec3(item["size"], f"components[{i}].size", positive=True)
        item["position"] = _vec3(item["position"], f"components[{i}].position")
        item["mass"] = float(item["mass"])
        _need(item["mass"] >= 0, f"components[{i}].mass must be >= 0 (0 = a keep-out zone with no weight)")
        item["solid"] = bool(item["solid"])
        item["blocks_wake"] = bool(item["blocks_wake"])
        out.append(item)
    cfg["components"] = out


def _number(value, name, lo=None, hi=None, optional=False):
    """A finite number inside [lo, hi]; stops the run with a message otherwise."""
    if value is None and optional:
        return
    _need(isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
          and np.isfinite(float(value)), f"{name} must be a number, not {value!r}")
    if lo is not None:
        _need(float(value) >= lo, f"{name} is {value!r}, but must be at least {lo:g}")
    if hi is not None:
        _need(float(value) <= hi, f"{name} is {value!r}, but must be at most {hi:g}")


def _check_values(cfg):
    """
    Version 3.6: every plain setting keeps the kind it has in DEFAULT_CONFIG (a number stays a finite number, a switch
    stays true/false), and numbers that make no sense outside a range are held to it.
    """
    def walk(default, given, path):
        for k, v in default.items():
            name, val = path + k, given[k]
            if path == "" and k in _FREE_FORM:
                continue
            if isinstance(v, dict):
                walk(v, val, name + ".")
            elif isinstance(v, bool):
                _need(isinstance(val, bool), f"{name} must be true or false, not {val!r}")
            elif isinstance(v, (int, float)) and not (name == "hover_check.torque_reserve"):
                _number(val, name)
            elif isinstance(v, list):
                for e in (val if isinstance(val, (list, tuple)) else [val]):
                    _number(e, name)
    walk(DEFAULT_CONFIG, cfg, "")
    for k in cfg["penalties"]:
        if k != "goal_aware_guidance":
            _number(cfg["penalties"][k], f"penalties.{k}", 0.0)
    _number(cfg["penalties"]["baseline"], "penalties.baseline (broken rules must cost more than any score)", 10.0)
    _number(cfg["penalties"]["constraint_tolerance"], "penalties.constraint_tolerance (1 mm = 0.001)", 1e-9, 0.01)
    for k in ("length", "near_field_length", "hub_near_field_length", "near_field_tolerance", "max_single_hit",
              "stream_deadzone", "weight_hardware", "weight_stream", "arm_hit_factor"):
        _number(cfg["wake"][k], f"wake.{k}", 0.0)
    s = cfg["search"]
    _need(isinstance(s["mutation"], (list, tuple)) and len(s["mutation"]) == 2
          and 0.0 <= float(s["mutation"][0]) <= float(s["mutation"][1]) < 2.0,
          "search.mutation must be [low, high] with 0 <= low <= high < 2")
    _number(s["recombination"], "search.recombination", 0.0, 1.0)
    for k in ("seeds_per_run", "seed_attempts", "cobyla_maxiter", "powell_maxiter", "smooth_maxiter"):
        _number(s[k], f"search.{k}", 1)
    _number(s["powell_ftol"], "search.powell_ftol", 0.0)
    for k in ("weight_force_term", "weight_torque_term"):
        _number(cfg["control"][k], f"control.{k}", 0.0)
    # sizes are metres: a drone arm of 25 m is 25 cm typed in the wrong unit
    for sec, k in (("geometry", "radius_max"), ("propeller", "diameter"), ("motor", "diameter"), ("motor", "height"),
                   ("propeller", "thickness"), ("arm", "diameter")):
        _number(cfg[sec][k], f"{sec}.{k} (metres)", 0.0, 5.0)
    _need(0.0 <= float(cfg["arm"]["hub_radius"]) < float(cfg["geometry"]["radius_max"]),
          "arm.hub_radius must be shorter than geometry.radius_max, or arms are never checked against each other")
    ref = cfg["wake"]["reference_diameter"]
    if ref not in ("auto", "main"):
        _number(ref, "wake.reference_diameter (metres, or auto / main)", 1e-3, 5.0)
    try:
        wash.parse_strength(cfg["wake"]["thrust_loss"])
    except ValueError as e:
        raise ValueError(f"Config problem: {e}") from None
    _number(cfg["propulsion"]["reverse_thrust_ratio"], "propulsion.reverse_thrust_ratio", 0.0, 1.0)


def _check_config(cfg, user=None):
    need = _need
    _check_values(cfg)
    _normalize_types_and_layout(cfg, user)
    _normalize_components(cfg)
    r, p, m, a, h, g = cfg["rotors"], cfg["propeller"], cfg["motor"], cfg["arm"], cfg["hub"], cfg["geometry"]
    hc, w, s = cfg["hover_check"], cfg["wake"], cfg["search"]
    need(int(r["count"]) == r["count"] and r["count"] >= 6,
         "rotors.count must be a whole number >= 6 (6 rotors is the minimum to control force and torque independently)")
    sp = r["spin_patterns"]
    need(sp in ("curated", "all") or isinstance(sp, list), "rotors.spin_patterns must be 'curated', 'all' or a list of patterns")
    if isinstance(sp, list):
        need(len(sp) > 0, "rotors.spin_patterns list is empty")
        for pat in sp:
            parse_spin_pattern(pat, int(r["count"]))
    need(int(r["num_spins"]) >= 1, "rotors.num_spins must be >= 1")
    for sec, keys in (("propeller", ("diameter", "thickness", "mass")), ("motor", ("diameter", "height", "mass")),
                      ("arm", ("diameter",)), ("hub", ("mass",))):
        for k in keys:
            need(float(cfg[sec][k]) > 0, f"{sec}.{k} must be > 0")
    if p["pitch"] is not None:
        _number(p["pitch"], "propeller.pitch (metres)", 1e-3, 2.0)
    need(float(p["drag_torque_coeff"]) >= 0, "propeller.drag_torque_coeff must be >= 0")
    need(float(m["max_thrust_forward"]) > 0, "motor.max_thrust_forward must be > 0")
    need(float(m["max_thrust_reverse"]) >= 0, "motor.max_thrust_reverse must be >= 0 (0 = one-way motors)")
    need(float(a["linear_density"]) >= 0 and float(a["hub_radius"]) >= 0 and float(a["own_prop_clearance"]) >= 0,
         "arm values must be >= 0")
    need(isinstance(h["size"], (list, tuple)) and len(h["size"]) == 3 and all(float(v) > 0 for v in h["size"]),
         "hub.size must be three positive numbers [x, y, z] in metres")
    h["position"] = _vec3(h["position"], "hub.position")
    need(all(abs(c) < float(sz) / 2.0 for c, sz in zip(h["position"], h["size"])),
         "hub.position moves the hub so far that the origin (where the arms start) is outside it; "
         "use a 'components' box for anything that sits away from the centre")
    need(0 < float(g["radius_min"]) < float(g["radius_max"]), "geometry.radius_min must be > 0 and < radius_max")
    need(float(g["clearance"]) >= 0 and float(g["com_tolerance"]) >= 0, "geometry clearances must be >= 0")
    need(int(g["refine_clearance_steps"]) == g["refine_clearance_steps"] and 0 <= g["refine_clearance_steps"] <= 100,
         "geometry.refine_clearance_steps must be a whole number from 0 to 100")
    need(isinstance(cfg["control"]["thrust_weighted_balance"], bool), "control.thrust_weighted_balance must be true or false")
    need(cfg["control"]["rotor_inertia"] in ("point", "solid"), "control.rotor_inertia must be 'point' or 'solid'")
    need(float(cfg["requirements"]["min_arm_frequency_hz"]) >= 0, "requirements.min_arm_frequency_hz must be >= 0")
    need(float(cfg["penalties"]["tolerance_band"]) >= 0, "penalties.tolerance_band must be >= 0")
    need(isinstance(cfg["penalties"]["goal_aware_guidance"], bool), "penalties.goal_aware_guidance must be true or false")
    g["com_target"] = _vec3(g["com_target"], "geometry.com_target")
    need(float(cfg["control"]["scaling_length"]) > 0 and float(cfg["control"]["kappa_max"]) > 1,
         "control.scaling_length must be > 0 and control.kappa_max > 1")
    need(hc["method"] in ("all_attitudes", "axis_tests"), "hover_check.method must be 'all_attitudes' or 'axis_tests'")
    tr = hc["torque_reserve"]
    if isinstance(tr, (int, float)):
        hc["torque_reserve"] = [float(tr)] * 3
    need(isinstance(hc["torque_reserve"], (list, tuple)) and len(hc["torque_reserve"]) == 3
         and all(float(v) >= 0 for v in hc["torque_reserve"]),
         "hover_check.torque_reserve must be one number or [x, y, z], all >= 0 (N*m)")
    need(float(hc["gravity"]) > 0 and float(hc["weight_margin"]) > 0, "hover_check.gravity and weight_margin must be > 0")
    need(0.0 < float(hc["min_weight_factor"]) <= 1.0, "hover_check.min_weight_factor must be above 0 and at most 1")
    need(0.0 <= float(hc["attitude_cap_deg"]) <= 180.0, "hover_check.attitude_cap_deg must be between 0 and 180")
    hc["up_axis"] = _vec3(hc["up_axis"], "hover_check.up_axis")
    need(sum(v * v for v in hc["up_axis"]) > 1e-12, "hover_check.up_axis must not be zero")
    need(hc["torque_reserve_mode"] in ("shared", "all_axes"), "hover_check.torque_reserve_mode must be 'shared' or 'all_axes'")
    need(float(hc["side_force_reserve"]) >= 0, "hover_check.side_force_reserve must be >= 0")
    if hc["method"] == "axis_tests":
        need(float(hc["attitude_cap_deg"]) >= 180.0 and hc["torque_reserve_mode"] == "shared"
             and float(hc["side_force_reserve"]) == 0.0 and float(hc["min_weight_factor"]) == 1.0,
             "hover_check.method 'axis_tests' is the original fixed test; attitude_cap_deg, torque_reserve_mode, "
             "side_force_reserve and min_weight_factor need method 'all_attitudes'")
    need(float(w["length"]) > 0, "wake.length must be > 0")
    need(w["contraction"] is None or 0 < float(w["contraction"]) <= 1.5, "wake.contraction must be between 0 and 1.5")
    need(isinstance(s["mutation"], (list, tuple)) and len(s["mutation"]) == 2, "search.mutation must be [low, high]")
    need(0.0 <= float(s["seed_fraction"]) <= 1.0, "search.seed_fraction must be between 0 and 1")
    need(int(s["popsize"]) >= 2 and int(s["maxiter"]) >= 1 and int(s["runs"]) >= 1, "search sizes must be positive")
    need(s["seed"] is None or int(s["seed"]) == s["seed"], "search.seed must be a whole number or empty")
    if s["polish"] is True:
        s["polish"] = "both"
    need(s["polish"] in (False, None) + POLISH_MODES, "search.polish must be both, smooth, cobyla, powell or false")
    need(int(s["cobyla_maxiter"]) >= 1, "search.cobyla_maxiter must be >= 1")

    goal, req, pw = cfg["goal"], cfg["requirements"], cfg["power"]
    need(goal["objective"] in OBJECTIVES, f"goal.objective must be one of: {', '.join(OBJECTIVES)}")
    goal["payload_position"] = _vec3(goal["payload_position"], "goal.payload_position")
    goal["contact_point"] = _vec3(goal["contact_point"], "goal.contact_point")
    goal["contact_direction"] = _vec3(goal["contact_direction"], "goal.contact_direction")
    need(sum(v * v for v in goal["contact_direction"]) > 1e-12, "goal.contact_direction must not be zero")
    if goal["objective"] == "fault_tolerance":
        need(int(r["count"]) >= 7, "goal.objective 'fault_tolerance' needs at least 7 rotors (6 must remain after a failure)")
    if goal["objective"] == "tilt_range":
        need(float(hc["attitude_cap_deg"]) < 180.0,
             "goal.objective 'tilt_range' is for upright drones: set hover_check.attitude_cap_deg below 180 "
             "(an omnidirectional drone already hovers at every angle)")
    need(float(goal["tie_break_balance"]) >= 0, "goal.tie_break_balance must be >= 0")
    mf = req["motor_failure"]
    need(isinstance(mf["enabled"], bool), "requirements.motor_failure.enabled must be true or false")
    need(mf["attitude_cap_deg"] is None or 0.0 <= float(mf["attitude_cap_deg"]) <= 180.0,
         "requirements.motor_failure.attitude_cap_deg must be between 0 and 180 (or empty)")
    need(float(mf["torque_reserve_scale"]) >= 0 and float(mf["weight_margin"]) > 0,
         "requirements.motor_failure: torque_reserve_scale must be >= 0 and weight_margin > 0")
    if mf["enabled"]:
        need(hc["method"] == "all_attitudes", "requirements.motor_failure needs hover_check.method 'all_attitudes'")
        need(int(r["count"]) >= 7, "requirements.motor_failure needs at least 7 rotors (6 must remain after a failure)")
    need(float(req["min_flight_time_min"]) >= 0 and float(req["max_tip_radius"]) >= 0, "requirements must be >= 0")
    need(float(pw["air_density"]) > 0 and float(pw["reverse_power_factor"]) > 0 and float(pw["battery_wh"]) >= 0
         and 0 < float(pw["usable_fraction"]) <= 1 and float(pw["avionics_w"]) >= 0, "power values are out of range")
    need(pw["hover_attitude"] in ("best", "average"), "power.hover_attitude must be best or average")
    bat = cfg["battery"]
    has_cells = bat["cell_file"] is not None or bool(bat["pack"])
    if bat["pack"]:
        need(bat["cell_file"] is None, "battery: give pack (the label) or cell_file, not both")
        try:
            _lookup().parse_pack(bat["pack"])
        except ValueError as e:
            raise ValueError(f"Config problem: battery.pack: {e}") from None
    need(bat["size"] is None or (isinstance(bat["size"], (list, tuple)) and len(bat["size"]) == 3
                                 and all(float(v) > 0 for v in bat["size"])),
         "battery.size must be three positive numbers [length, width, height] in metres (one pack)")
    need(bat["max_thrust_load"] is None or float(bat["max_thrust_load"]) > 0, "battery.max_thrust_load must be > 0 (W)")
    need(int(bat["count"]) == bat["count"] and bat["count"] >= 1, "battery.count must be a whole number >= 1")
    if bat["positions"] is not None:
        need(bat["size"] is not None and isinstance(bat["positions"], (list, tuple)) and len(bat["positions"]) == int(bat["count"]),
             "battery.positions needs battery.size and one [x, y, z] for each of battery.count packs")
        bat["positions"] = [_vec3(q, "battery.positions") for q in bat["positions"]]
        need(battery_mass(cfg) > 0, "battery.positions needs the battery's weight (on the label or in battery.mass)")
    ab, ct = bat["auto"], h["contents"]
    need(float(ab["flight_time_min"]) > 0 and 0 <= float(ab["margin"]) < 1, "battery.auto: flight_time_min must be > 0 and margin 0 to 1")
    for k in ("cells", "packs"):
        for v in (ab[k] if isinstance(ab[k], (list, tuple)) else [ab[k]]):
            need((v is None and k == "cells") or (isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= (24 if k == "cells" else 4)),
                 f"battery.auto.{k} must be a whole number" + (" of cells, or a list of them" if k == "cells" else " from 1 to 4, or a list"))
    kinds = ab["chemistry"] if isinstance(ab["chemistry"], (list, tuple)) else [ab["chemistry"]]
    need(all(k in ("any", "lipo", "lihv", "liion", "semisolid") for k in kinds) and len(kinds) > 0,
         "battery.auto.chemistry must be any, lipo, lihv, liion, semisolid or a list of them")
    need(ab["max_mass"] is None or float(ab["max_mass"]) > 0, "battery.auto.max_mass must be > 0")
    need(isinstance(ct["electronics_size"], (list, tuple)) and len(ct["electronics_size"]) == 3
         and all(float(v) >= 0 for v in ct["electronics_size"]), "hub.contents.electronics_size must be [x, y, z] in metres")
    need(all(float(ct[k]) >= 0 for k in ("electronics_mass", "gap", "wall")) and float(ct["shell_kg_per_m2"]) > 0,
         "hub.contents: values must be >= 0 and shell_kg_per_m2 > 0")
    need(bat["cell_resistance"] is None or float(bat["cell_resistance"]) > 0, "battery.cell_resistance must be > 0")
    need(int(bat["series"]) == bat["series"] and bat["series"] >= 1 and int(bat["parallel"]) == bat["parallel"]
         and bat["parallel"] >= 1, "battery.series and battery.parallel must be whole numbers >= 1")
    need(float(bat["mass"]) >= 0 and float(bat["cell_mass"]) >= 0, "battery.mass and battery.cell_mass must be >= 0")
    need(0.0 <= float(bat["max_thrust_charge"]) <= 1.0, "battery.max_thrust_charge must be between 0 and 1")
    need(float(bat["resistance_factor"]) > 0 and float(bat["capacity_factor"]) > 0,
         "battery.resistance_factor and capacity_factor must be > 0")
    need(bat["voltage"] is None or float(bat["voltage"]) > 0, "battery.voltage must be > 0")
    need(bat["max_current"] is None or float(bat["max_current"]) > 0, "battery.max_current must be > 0")
    for nm in [BASE_TYPE] + list(cfg["rotor_types"]):
        tp = _type_propulsion(cfg, nm)
        where = "propulsion" if nm == BASE_TYPE else f"rotor_types.{nm}.propulsion"
        need(tp["esc_max_current"] in (None, "auto") or (isinstance(tp["esc_max_current"], (int, float)) and float(tp["esc_max_current"]) > 0),
             f"{where}.esc_max_current must be amps or auto")
        need(isinstance(tp["known_tests"] or [], list) and all(isinstance(k, str) for k in tp["known_tests"] or []),
             f"{where}.known_tests must be a list of texts like 'HQ 5.1x4.1x3, 23.7 V, 2048 g, 52.9 A'")
        need(tp["esc_confidence"] is None or (isinstance(tp["esc_confidence"], (int, float)) and 50 <= float(tp["esc_confidence"]) <= 99.5),
             f"{where}.esc_confidence must be between 50 and 99.5 (%)")
        need(sum(bool(tp[k]) for k in ("prop", "prop_file", "thrust_table")) <= 1,
             f"{where}: give one of prop (the name), prop_file or thrust_table, not several")
        if tp["prop"]:
            try:
                _lookup().PropSpec(tp["prop"])
            except ValueError as e:
                raise ValueError(f"Config problem: {where}.prop: {e}") from None
        src = str(tp["prop_source"]).lower()
        need(src in ("auto", "measured", "calculated", "apc", "uiuc", "user") or ":" in src,
             f"{where}.prop_source must be auto, measured, calculated, apc, uiuc, user or a data id like 'uiuc:...'")
    if any(_has_prop(_type_propulsion(cfg, nm)) for nm in [BASE_TYPE] + list(cfg["rotor_types"])):
        need(has_cells or bat["voltage"] is not None,
             "propulsion data needs a battery: battery.pack (the label), battery.cell_file (+ series, parallel) "
             "or battery.voltage")
    if float(req["min_flight_time_min"]) > 0 or goal["objective"] == "flight_time":
        need(float(pw["battery_wh"]) > 0 or has_cells,
             "requirements.min_flight_time_min and goal 'flight_time' need power.battery_wh, battery.pack or battery.cell_file")
    if goal["objective"] != "balance":
        need(hc["method"] == "all_attitudes", f"goal.objective '{goal['objective']}' needs hover_check.method 'all_attitudes'")


def _lookup():
    """lookup.py (version 3.5: propeller names, battery labels), next to this file."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import lookup
    return lookup


def _has_prop(p):
    return bool(p.get("prop") or p.get("prop_file") or p.get("thrust_table"))


def _type_propulsion(cfg, name):
    """
    The propulsion settings of one rotor type: top-level values with the type's own on top.  A type that types its own
    prop diameter or max thrust and has no propulsion section is a different rotor: it keeps its typed numbers instead
    of silently turning into the main rotor's propeller and motor (version 3.6).
    """
    p = dict(cfg["propulsion"])
    if name != BASE_TYPE:
        p.update(cfg["rotor_types"].get(name, {}).get("propulsion", {}))
        if _keeps_typed_rotor(cfg, name):
            p.update(prop=None, prop_file=None, thrust_table=None)
    return p


def _keeps_typed_rotor(cfg, name):
    ov = cfg["rotor_types"].get(name, {})
    own = ("diameter" in ov.get("propeller", {}) or "thrust_coeff" in ov.get("propeller", {})
           or "max_thrust_forward" in ov.get("motor", {}))
    return bool(own and not ov.get("propulsion") and _has_prop(cfg["propulsion"]))


DEFAULT_D = float(DEFAULT_CONFIG["propeller"]["diameter"])


def _pitch_ratio(cfg, name, P, D, typed_prop):
    """Blade pitch / diameter of one rotor type and where it comes from (version 3.7, for wake.thrust_loss)."""
    own = cfg["rotor_types"].get(name, {}) if name != BASE_TYPE else {}
    typed_here = name == BASE_TYPE or "pitch" in own.get("propeller", {})
    if P["pitch"] is not None and (typed_here or not own.get("propulsion", {}).get("prop")):
        ref = D
        if not typed_here:
            # the pitch was typed for the main propeller: another size is taken as the same shape
            main = cfg["propulsion"]["prop"]
            ref = _lookup().prop_diameter_m(main) if main else float(cfg["propeller"]["diameter"])
        ratio, where = float(P["pitch"]) / ref, "propeller.pitch"
        _need(0.1 <= ratio <= 2.0, f"rotor type '{name}': propeller.pitch is {ratio:.2f} x the diameter; both are in metres "
                                   "(5x4.3 inch = 0.127 and 0.109)")
        return ratio, where
    if typed_prop:
        spec = _lookup().PropSpec(typed_prop)
        return spec.pitch_in / spec.diameter_in, f"'{typed_prop}'"
    return wash.TYPICAL_PITCH_RATIO, "typical value"


def resolve_rotor_types(cfg, base_dir=None, apply=True):
    """
    One flat record per rotor type: the top-level propeller/motor/arm/wake/geometry values with the type's own
    overrides on top.  Returns {name: spec}; the top-level rotor itself is called 'base'.
    Types with propulsion data get max thrust, c_tau, power curve and time constant from PyThrust (not with apply=False).
    """
    rho = float(cfg["power"]["air_density"])
    base_D = float(cfg["propeller"]["diameter"])
    if cfg["propulsion"]["prop"]:                 # version 3.5: the size is in the name ("APC 13x6.5E" = 13 in)
        base_D = _lookup().prop_diameter_m(cfg["propulsion"]["prop"])
    scale_on = bool(cfg["rotors"]["similarity_scaling"])
    out = {}
    for name in [BASE_TYPE] + list(cfg["rotor_types"]):
        ov = cfg["rotor_types"].get(name, {}) if name != BASE_TYPE else {}
        sec = {}
        for s_name, keys in _TYPE_KEYS.items():
            keys = keys or tuple(DEFAULT_CONFIG[s_name].keys())
            sec[s_name] = {k: cfg[s_name][k] for k in keys}
            sec[s_name].update(ov.get(s_name, {}))
        P, M, A, W, Gm = sec["propeller"], sec["motor"], sec["arm"], sec["wake"], sec["geometry"]
        notes = []
        if name != BASE_TYPE and _keeps_typed_rotor(cfg, name):
            notes.append("typed prop size / max thrust kept: the top-level propulsion data is for the main rotor "
                         "(give this type its own propulsion section to use real data here too)")
        D = float(P["diameter"])
        typed_prop = _type_propulsion(cfg, name)["prop"]
        if typed_prop:
            D_named = _lookup().prop_diameter_m(typed_prop)
            said = "" if abs(D - float(DEFAULT_CONFIG["propeller"]["diameter"])) < 1e-12 or abs(D_named - D) < 1e-9 \
                else f"; propeller.diameter {D:.4f} m is not used"
            notes.append(f"propeller diameter {D_named:.4f} m ({D_named / 0.0254:g} in) from '{typed_prop}'{said}")
            D = D_named
        ratio = D / base_D
        c_tau = float(P["drag_torque_coeff"])
        fm = float(P["figure_of_merit"])
        t_fwd = float(M["max_thrust_forward"])
        wake_len = {k: float(W[k]) for k in ("length", "near_field_length", "hub_near_field_length")}
        if scale_on:
            for k in wake_len:
                if k in ov.get("wake", {}):
                    continue                        # typed for this rotor type
                # version 3.6: a default length belongs to the default prop, so a bigger MAIN prop scales it too
                ref_D = cfg["wake"]["reference_diameter"]
                if ref_D == "auto":
                    ref_D = DEFAULT_D if wake_len[k] == float(DEFAULT_CONFIG["wake"][k]) else base_D
                elif ref_D == "main":
                    ref_D = base_D
                if abs(D / float(ref_D) - 1.0) > 1e-9:
                    wake_len[k] *= D / float(ref_D)
                    notes.append(f"wake.{k} scaled x{D / float(ref_D):.2f} with the prop diameter, to {wake_len[k]:.3f} m")
        if scale_on and ratio != 1.0:
            if "drag_torque_coeff" not in ov.get("propeller", {}):
                c_tau *= ratio
                notes.append(f"drag_torque_coeff scaled x{ratio:.2f} with the prop diameter")
        pitch_ratio, pitch_from = _pitch_ratio(cfg, name, P, D, typed_prop)
        ct, cp, rpm = P["thrust_coeff"], P["power_coeff"], M["max_rpm"]
        if ct is not None and rpm is not None:
            _need(float(ct) > 0 and float(rpm) > 0, f"rotor type '{name}': thrust_coeff and max_rpm must be > 0")
            t_fwd = float(ct) * rho * (float(rpm) / 60.0) ** 2 * D ** 4
            notes.append(f"max_thrust_forward = {t_fwd:.2f} N from thrust_coeff and max_rpm")
        if ct is not None and cp is not None:
            _need(float(ct) > 0 and float(cp) > 0, f"rotor type '{name}': thrust_coeff and power_coeff must be > 0")
            c_tau = float(cp) * D / (2.0 * np.pi * float(ct))
            fm = min(1.0, float(ct) ** 1.5 / (np.sqrt(2.0) * float(cp)))
            notes.append(f"c_tau = {c_tau:.4f} m and figure of merit = {fm:.2f} from thrust_coeff and power_coeff")
        tilt = Gm["tilt_range_deg"]
        _need(isinstance(tilt, (list, tuple)) and len(tilt) == 2 and 0.0 <= float(tilt[0]) < float(tilt[1]) <= 180.0,
              f"rotor type '{name}': tilt_range_deg must be [low, high] with 0 <= low < high <= 180")
        spec = dict(
            name=name, notes=notes,
            D_prop=D, H_prop=float(P["thickness"]), m_prop=float(P["mass"]), c_tau=c_tau, fm=fm,
            D_motor=float(M["diameter"]), H_motor=float(M["height"]), m_motor=float(M["mass"]),
            T_fwd=t_fwd, T_rev=float(M["max_thrust_reverse"]), idle=float(M["idle_thrust"]),
            eta=float(M["efficiency"]), tau=float(M["time_constant"]),
            pitch_ratio=pitch_ratio, pitch_from=pitch_from, ct=None if ct is None else float(ct),
            k_pow=None, p_pow=1.5, c0_pow=0.0, propulsion=_type_propulsion(cfg, name), derived=None,
            D_arm=float(A["diameter"]), rho_arm=float(A["linear_density"]), self_clear=float(A["own_prop_clearance"]),
            arm_wall=float(A["wall_thickness"]), arm_E=float(A["youngs_modulus"]),
            L_wake=wake_len["length"], near_len=wake_len["near_field_length"], hub_near_len=wake_len["hub_near_field_length"],
            contraction=None if W["contraction"] is None else float(W["contraction"]),
            r_min=float(Gm["radius_min"]), r_max=float(Gm["radius_max"]),
            tilt_lo=float(np.deg2rad(float(tilt[0]))),
            tilt_hi=float(np.pi) if float(tilt[1]) >= 180.0 else float(np.deg2rad(float(tilt[1]))),
        )
        where = f"rotor type '{name}'"
        for k in ("D_prop", "H_prop", "m_prop", "D_motor", "H_motor", "m_motor", "T_fwd", "D_arm", "L_wake"):
            _need(spec[k] > 0, f"{where}: {k} must be > 0")
        for k in ("c_tau", "T_rev", "idle", "rho_arm", "self_clear", "near_len", "hub_near_len"):
            _need(spec[k] >= 0, f"{where}: {k} must be >= 0")
        _need(0 < spec["fm"] <= 1 and 0 < spec["eta"] <= 1, f"{where}: figure_of_merit and efficiency must be in (0, 1]")
        _need(spec["contraction"] is None or 0 < spec["contraction"] <= 1.5, f"{where}: wake.contraction out of range")
        _need(0 < spec["r_min"] < spec["r_max"], f"{where}: radius_min must be > 0 and < radius_max")
        _need(spec["idle"] < spec["T_fwd"], f"{where}: idle_thrust must be below max_thrust_forward")
        if spec["T_rev"] > spec["T_fwd"] * (1.0 + 1e-9) and not _has_prop(spec["propulsion"]):
            notes.append(f"WARNING: reverse thrust ({spec['T_rev']:g} N) is above forward thrust ({spec['T_fwd']:.2f} N); "
                         "propellers push less in reverse, so check max_thrust_reverse")
        _need(0 < spec["arm_wall"] <= spec["D_arm"] / 2.0 and spec["arm_E"] > 0,
              f"{where}: arm.wall_thickness must be above 0 and at most half the arm diameter; youngs_modulus > 0")
        out[name] = spec
    if apply:
        _apply_propulsion(cfg, out, base_dir)
    return out


def battery_mass(cfg):
    """kg the battery block adds to the hub box (version 3.5: the weight on a battery.pack label counts too)."""
    b = cfg["battery"]
    m = float(b["mass"]) + float(b["cell_mass"]) * int(b["series"]) * int(b["parallel"])
    if m == 0.0 and b.get("pack"):
        m = _lookup().parse_pack(b["pack"])["mass_kg"] or 0.0
    return m


def _type_counts(cfg):
    layout = cfg["rotors"]["layout"]
    names = layout if layout is not None else [BASE_TYPE] * int(cfg["rotors"]["count"])
    counts = {}
    for nm in names:
        counts[nm] = counts.get(nm, 0) + 1
    return counts


def _apply_propulsion(cfg, types, base_dir=None):
    """
    Version 3.4: replace the typed thrust / c_tau / power numbers of every rotor type that has a propeller data
    file by PyThrust's, and set up the battery model.  The results go into PROPULSION (and each spec's 'derived').
    Worker processes re-import this file; they reuse the parent's numbers through an environment variable.
    """
    global PROPULSION
    counts = _type_counts(cfg)
    active = {nm: t for nm, t in types.items() if nm in counts and _has_prop(t["propulsion"])}
    PROPULSION = None
    if not active and cfg["battery"]["cell_file"] is None and not cfg["battery"]["pack"]:
        return
    base_dir = base_dir or os.getcwd()
    box_mass = float(cfg["hub"]["mass"]) + battery_mass(cfg) + sum(float(c["mass"]) for c in cfg["components"])
    hover_w = (box_mass + sum(counts[nm] * (types[nm]["m_prop"] + types[nm]["m_motor"]) for nm in counts)) \
        * float(cfg["hover_check"]["gravity"])
    # rotors without propulsion data load the same battery: their full-throttle power from momentum theory (version 3.6)
    typed_w = 0.0
    for nm in counts:
        if nm not in active:
            t = types[nm]
            area = np.pi * (t["D_prop"] / 2.0) ** 2
            typed_w += counts[nm] * t["T_fwd"] ** 1.5 / (t["fm"] * t["eta"] * np.sqrt(2.0 * float(cfg["power"]["air_density"]) * area))
    typed_w = float(typed_w) if active else 0.0
    inputs = dict(typed_w=typed_w, types={nm: dict(propulsion=t["propulsion"], D_prop=t["D_prop"], m_prop=t["m_prop"],
                                  m_motor=t["m_motor"], D_motor=t["D_motor"]) for nm, t in active.items()},
                  counts=counts, battery=cfg["battery"], power=cfg["power"], hover_w=hover_w, base_dir=base_dir)
    files = []
    for t in inputs["types"].values():
        files += [t["propulsion"].get("prop_file"), t["propulsion"].get("motor_file"),
                  t["propulsion"].get("thrust_table")]
    files.append(cfg["battery"]["cell_file"])
    stamp = []
    for f in files:
        if f and f != "example" and not isinstance(f, dict):
            pth = f if os.path.isabs(str(f)) else os.path.join(base_dir, str(f))
            stamp.append([str(f), os.path.getsize(pth) if os.path.isfile(pth) else -1,
                          os.path.getmtime(pth) if os.path.isfile(pth) else -1])
    import hashlib
    key = hashlib.sha1(json.dumps([inputs, stamp], sort_keys=True, default=str).encode()).hexdigest()
    cached = os.environ.get("DRONE_OPT_PROPULSION")
    data = None
    if cached:
        try:
            blob = json.loads(cached)
            data = blob["data"] if blob.get("key") == key else None
        except (ValueError, KeyError):
            data = None
    if data is None:
        try:
            import propulsion as _prop
        except ImportError as e:
            raise ImportError("propulsion data needs propulsion.py and the pythrust folder next to opt.py") from e
        data = _prop.derive(inputs["types"], counts, cfg["battery"], cfg["power"],
                            float(cfg["power"]["air_density"]), hover_w, base_dir, typed_power_w=typed_w)
        os.environ["DRONE_OPT_PROPULSION"] = json.dumps(dict(key=key, data=data))
    for nm, d in data["types"].items():
        t = types[nm]
        t["T_fwd"], t["c_tau"] = d["T_fwd"], d["c_tau"]
        if t["T_rev"] > 0.0:
            # version 3.6: reverse thrust follows the parts.  PyThrust models forward thrust only, so it is a share of it
            share = float(t["propulsion"]["reverse_thrust_ratio"])
            _need(share > 0.0, f"rotor type '{nm}': reverse_thrust_ratio must be above 0 for a reversible motor "
                               "(for one-way motors set motor.max_thrust_reverse: 0)")
            t["notes"].append(f"max reverse thrust {share * d['T_fwd']:.2f} N = {share:g} x forward "
                              f"(propulsion.reverse_thrust_ratio; the typed {t['T_rev']:g} N is not used): an estimate, "
                              "measure it if the drone must fly on it")
            t["T_rev"] = share * d["T_fwd"]
        t["ct"] = d["T_fwd"] / (float(cfg["power"]["air_density"]) * (d["full"]["rpm"] / 60.0) ** 2 * t["D_prop"] ** 4)
        t["k_pow"], t["p_pow"], t["c0_pow"] = d["k_pow"], d["p_pow"], d["c0_pow"]
        if d["time_constant"] is not None:
            t["tau"] = d["time_constant"]
        t["derived"] = d
        t["notes"] = [n for n in t["notes"] if not n.startswith("drag_torque_coeff") and not n.startswith("max_thrust_forward")
                      and not n.startswith("c_tau")]
        t["notes"].append(f"PyThrust: max thrust {d['T_fwd']:.2f} N ({d['full']['limit']}), c_tau {d['c_tau']:.4f} m, "
                          f"power {d['c0_pow']:.2f} + {d['k_pow']:.3f} T^{d['p_pow']:.3f} W (fit within "
                          f"{100 * d['fit_error']:.1f}%), time constant "
                          + ("n/a" if d["time_constant"] is None else f"{1000 * d['time_constant']:.0f} ms"))
        _need(t["idle"] < t["T_fwd"], f"rotor type '{nm}': idle_thrust is above the max thrust PyThrust finds "
                                      f"({t['T_fwd']:.2f} N)")
    PROPULSION = data


PROPULSION = None   # PyThrust numbers (version 3.4), set by resolve_rotor_types when propulsion data is given


def _config_path_from_argv(argv):
    for i, arg in enumerate(argv):
        if arg == "--config" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--config="):
            return arg.split("=", 1)[1]
    return None


def find_config_path():
    path = _config_path_from_argv(sys.argv) or os.environ.get("DRONE_OPT_CONFIG")
    if path:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Config file not found: {path}")
        return path
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in ("drone_config.yaml", os.path.join(here, "drone_config.yaml")):
        if os.path.isfile(cand):
            return cand
    return None


def load_config(path=None):
    user = {}
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            if path.lower().endswith(".json"):
                user = json.load(fh)
            else:
                try:
                    import yaml
                except ImportError as e:
                    raise ImportError("Reading a .yaml config needs PyYAML:  pip install pyyaml  "
                                      "(or write the config as .json)") from e
                user = yaml.safe_load(fh) or {}
    cfg = _deep_merge(DEFAULT_CONFIG, user)
    _resolve_thrust(cfg, user)
    import autosize
    if autosize.wanted(cfg):
        cfg = _resolve_auto(cfg, user, os.path.dirname(os.path.abspath(path)) if path else os.getcwd())
    _check_config(cfg, user)
    return cfg


def _resolve_thrust(cfg, user):
    """
    Version 3.10: every thrust_table 'auto' becomes a table (thrust.py), before anything else reads the config.  The propeller's
    diameter and pitch and, where the data file has them, the motor's weight and size are filled in unless they were typed.
    """
    names = [nm for nm in [*cfg["rotor_types"], BASE_TYPE]                       # the types first: they inherit from the top level
             if (nm == BASE_TYPE or (cfg["rotor_types"][nm] or {}).get("propulsion")) and _type_propulsion(cfg, nm)["thrust_table"] == "auto"]
    if not names:
        return
    import thrust
    for nm in names:
        base = nm == BASE_TYPE
        where = "propulsion" if base else f"rotor_types.{nm}.propulsion"
        typed = user if base else cfg["rotor_types"][nm]
        pu, prop_typed, motor_typed = _type_propulsion(cfg, nm), typed.get("propeller") or {}, typed.get("motor") or {}
        if pu["motor_rated_voltage"] is None:
            bat = cfg["battery"]
            if bat["pack"] and bat["pack"] != "auto":
                pu["motor_rated_voltage"] = 3.7 * _lookup().parse_pack(bat["pack"])["series"]
            elif bat["voltage"] is not None:
                pu["motor_rated_voltage"] = float(bat["voltage"])
        mass = motor_typed.get("mass", None if base else (user.get("motor") or {}).get("mass"))
        try:
            new, prop, made = thrust.resolve(pu, mass, "reverse_thrust_ratio" not in {**(user.get("propulsion") or {}), **(typed.get("propulsion") or {})})
        except ValueError as e:
            raise ValueError(f"Config problem: {where}: {e}") from None
        sec = cfg if base else cfg["rotor_types"][nm]
        for k in ("propeller", "motor"):
            sec[k] = dict(sec.get(k) or {})
        sec["propulsion"] = new if base else {**(sec["propulsion"] or {}), **{k: v for k, v in new.items() if v != cfg["propulsion"].get(k)}}
        if "diameter" in prop_typed:
            _need(abs(float(prop_typed["diameter"]) / prop.diameter_m - 1.0) <= 0.03,
                  f"{where}.prop '{prop.text}' is a {prop.diameter_m:.4f} m propeller, but propeller.diameter says {prop_typed['diameter']} m")
        else:
            sec["propeller"]["diameter"] = float(prop.diameter_m)
        if prop_typed.get("pitch") is None:
            sec["propeller"]["pitch"] = float(prop.p * 0.0254)
        for k, key, scale in (("mass", "mass_g", 1e-3), ("diameter", "diameter_mm", 1e-3), ("height", "height_mm", 1e-3)):
            if k not in motor_typed and made["spec"].get(key):
                sec["motor"][k] = made["spec"][key] * scale
        if base and prop.three_d and not cfg["rotor_types"] and "reverse_power_factor" not in (user.get("power") or {}):
            cfg["power"]["reverse_power_factor"] = 1.0        # a 3D propeller works the same both ways


AUTO = None         # what autosize.py chose (version 3.8); None when the battery is typed


def _resolve_auto(cfg, user, base_dir):
    """
    Version 3.8: battery.pack, hub.size and hub.mass 'auto' become numbers before anything else reads the config.  Worker
    processes re-import this file; they reuse the parent's choice through an environment variable.
    """
    global AUTO
    import autosize
    import hashlib
    for sec, key, ok in (("battery", "pack", str), ("hub", "size", (list, tuple)), ("hub", "mass", (int, float))):
        v = cfg[sec][key]
        _need(v is None or v == "auto" or isinstance(v, ok), f"{sec}.{key} must be a value or 'auto', not {v!r}")
    _need(cfg["battery"]["pack"], "hub.size / hub.mass 'auto' needs a battery: set battery.pack: auto, or type the pack")
    trial = copy.deepcopy(cfg)                          # every other setting is checked first, with stand-ins for 'auto'
    if trial["battery"]["pack"] == "auto":
        _need(trial["battery"]["cell_file"] is None, "battery: give pack: auto or cell_file, not both")
        trial["battery"].update(pack="4S 5000mAh 50C 500g", positions=None)
    for k in ("size", "mass"):
        if trial["hub"][k] == "auto":
            trial["hub"][k] = copy.deepcopy(DEFAULT_CONFIG["hub"][k])
    _check_config(trial, user)
    types = resolve_rotor_types(trial, base_dir, apply=False)
    ready = copy.deepcopy(trial)
    ready["battery"], ready["hub"] = copy.deepcopy(cfg["battery"]), {**copy.deepcopy(cfg["hub"]), "position": trial["hub"]["position"]}
    files = [autosize.DATABASE, cfg["battery"]["auto"]["database"], cfg["battery"]["auto"]["layout_from"]]
    files += [t["propulsion"].get(k) for t in types.values() for k in ("thrust_table", "prop_file", "motor_file")
              if not isinstance(t["propulsion"].get(k), dict)]
    stamp = [os.path.getmtime(p) for p in (os.path.join(base_dir, str(f)) for f in files if f) if os.path.isfile(p)]
    key = hashlib.sha1(json.dumps([VERSION, ready, stamp, base_dir], sort_keys=True, default=str).encode()).hexdigest()
    blob = {}
    try:
        blob = json.loads(os.environ.get("DRONE_OPT_AUTO") or "{}")
    except ValueError:
        pass
    if blob.get("key") != key:
        try:
            done, found = autosize.resolve(ready, types, _type_counts(trial), base_dir)
        except ValueError as e:
            raise ValueError(f"Config problem: {e}") from None
        blob = json.loads(json.dumps(dict(key=key, found=found, **{k: done[k] for k in ("battery", "hub", "components", "requirements")})))
        # the workers need the choice, not the ranking (Windows allows 32767 characters in an environment variable)
        os.environ["DRONE_OPT_AUTO"] = json.dumps({**blob, "found": found and {k: v for k, v in blob["found"].items() if k != "rows"}})
    AUTO = blob["found"]
    cfg.update({k: blob[k] for k in ("battery", "hub", "components", "requirements")})
    return cfg


def recheck_battery(rec):
    """Version 3.8: the automatic choice again with a layout that opt.py scored.  Lines for the report."""
    if AUTO is None:
        return []
    import autosize
    base_dir = os.path.dirname(os.path.abspath(CONFIG_PATH)) if CONFIG_PATH else os.getcwd()
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        user = json.load(fh) if CONFIG_PATH.lower().endswith(".json") else __import__("yaml").safe_load(fh)
    cfg = copy.deepcopy(CFG)
    raw = _deep_merge(DEFAULT_CONFIG, user)
    cfg["battery"], cfg["requirements"] = copy.deepcopy(raw["battery"]), copy.deepcopy(raw["requirements"])
    cfg["hub"] = {**copy.deepcopy(raw["hub"]), "position": _vec3(raw["hub"]["position"], "hub.position")}
    cfg["components"] = [c for c in CFG["components"] if c["name"] != "electronics"] if raw["hub"]["mass"] == "auto" else CFG["components"]
    found = autosize.choose(cfg, ROTOR_TYPES, _type_counts(CFG), base_dir, autosize.record_layout(rec, "this design"))
    old, new = AUTO["best"], found["best"]
    now = next((r for r in found["rows"] if r["label"] == old["label"]), None)
    lines = ["Battery check with this layout instead of the typical one:"]
    if now is not None and now.get("minutes") is not None:
        lines.append(f"  {now['label']}: {now['minutes']:.1f} min estimated ({old['minutes']:.1f} before the search), hover "
                     f"{now['power']:.0f} W ({old['power']:.0f} W before)")
    if now is not None and now["problems"]:
        lines.append("  With this layout it no longer passes: " + "; ".join(now["problems"]) + ".")
    elif now is not None and (now["minutes"] >= found["target"] or not found["reached"]) and \
            (new["label"] == old["label"] or (new["mass"] > 0.97 * now["mass"] if found["reached"] else new["minutes"] < 1.05 * now["minutes"])):
        lines.append("  It is still the best pack of the list, or within a few percent of it.")
        return lines
    if new["label"] == old["label"]:
        lines.append("  No other pack of the list does better.")
    else:
        lines.append(f"  A better pack for this layout: {new['label']} ({new['name']}), {new['minutes']:.1f} min, drone {new['mass']:.2f} kg"
                     + ("." if found["reached"] else f"; no pack reaches {found['target']:g} min."))
        lines.append("  To use it, set battery.auto.layout_from to this results file and run again.")
    return lines


CONFIG_PATH = find_config_path()
CFG = load_config(CONFIG_PATH)
if CONFIG_PATH:
    # child processes (spawn on Windows/macOS) re-import this file and must read the same config
    os.environ["DRONE_OPT_CONFIG"] = os.path.abspath(CONFIG_PATH)

# =============================================================================
# 1. Hardware Parameters & Constants (all taken from the config)
# =============================================================================
N = int(CFG["rotors"]["count"])
ROTOR_TYPES = resolve_rotor_types(CFG, os.path.dirname(os.path.abspath(CONFIG_PATH)) if CONFIG_PATH else None)
LAYOUT = CFG["rotors"]["layout"]              # list of type names (one per rotor) or None = all base rotors
_BASE = ROTOR_TYPES[BASE_TYPE]

# Values of the base rotor, kept under their original names (other scripts import them)
c_tau = _BASE["c_tau"]
D_prop = _BASE["D_prop"]
H_prop = _BASE["H_prop"]
D_arm = _BASE["D_arm"]
R_ARM = D_arm / 2.0
ARM_SELF_CLEARANCE = _BASE["self_clear"]
D_motor = _BASE["D_motor"]
H_motor = _BASE["H_motor"]
m_prop = _BASE["m_prop"]
m_motor = _BASE["m_motor"]
rho_arm = _BASE["rho_arm"]
T_max_fwd = _BASE["T_fwd"]
T_max_rev = _BASE["T_rev"]
L_exhaust = _BASE["L_wake"]                              # Forward downwash length (-u)
L_intake = L_exhaust * np.sqrt(T_max_rev / T_max_fwd)   # Reverse wake length (+u); 0 for one-way motors
NEAR_FIELD_LEN = _BASE["near_len"]
BOX_HARD_LEN = _BASE["hub_near_len"]

RADIUS_MIN = min(t["r_min"] for t in ROTOR_TYPES.values())
BOUND = max(t["r_max"] for t in ROTOR_TYPES.values())
R_HUB = float(CFG["arm"]["hub_radius"])

# the hub box carries the battery, unless battery.positions says where the packs are (version 3.8)
m_core = float(CFG["hub"]["mass"]) + (battery_mass(CFG) if CFG["battery"]["positions"] is None else 0.0)
d_clearance = float(CFG["geometry"]["clearance"])
COM_TOLERANCE = float(CFG["geometry"]["com_tolerance"])
COM_TARGET = np.array(CFG["geometry"]["com_target"], dtype=float)
CONSTRAINT_TOLERANCE = float(CFG["penalties"]["constraint_tolerance"])
REFINE_STEPS = int(CFG["geometry"]["refine_clearance_steps"])
TOLERANCE_BAND = float(CFG["penalties"]["tolerance_band"])
GOAL_GUIDANCE = bool(CFG["penalties"]["goal_aware_guidance"])

# Aerodynamic Wake Penalty Tuning & Limits
STREAM_DEADZONE = float(CFG["wake"]["stream_deadzone"])
MAX_SINGLE_ROTOR_HIT = float(CFG["wake"]["max_single_hit"])
AERO_HW_WEIGHT = float(CFG["wake"]["weight_hardware"])
AERO_STREAM_WEIGHT = float(CFG["wake"]["weight_stream"])
ARM_WAKE_FACTOR = float(CFG["wake"]["arm_hit_factor"])
THRUST_LOSS = wash.parse_strength(CFG["wake"]["thrust_loss"])      # version 3.7: 0 = off, 1 = middle
WAKE_STRENGTH_SCALING = bool(CFG["wake"]["strength_scaling"])
NEAR_FIELD_TOL = float(CFG["wake"]["near_field_tolerance"])
NF_WEIGHT = float(CFG["penalties"]["near_field"])

# Control / objective
L_INERTIA = float(CFG["control"]["scaling_length"])
KAPPA_MAX = float(CFG["control"]["kappa_max"])
W_FORCE_TERM = float(CFG["control"]["weight_force_term"])
W_TORQUE_TERM = float(CFG["control"]["weight_torque_term"])
THRUST_WEIGHTED = bool(CFG["control"]["thrust_weighted_balance"])
SOLID_ROTORS = CFG["control"]["rotor_inertia"] == "solid"

# Hover check (C4)
HOVER_METHOD = CFG["hover_check"]["method"]
GRAVITY = float(CFG["hover_check"]["gravity"])
WEIGHT_MARGIN = float(CFG["hover_check"]["weight_margin"])
MIN_WEIGHT_FACTOR = float(CFG["hover_check"]["min_weight_factor"])
TORQUE_RESERVE = np.array([float(v) for v in CFG["hover_check"]["torque_reserve"]])
TORQUE_MODE = CFG["hover_check"]["torque_reserve_mode"]
ATT_CAP = float(np.deg2rad(float(CFG["hover_check"]["attitude_cap_deg"])))   # pi = every attitude
FULL_SPHERE = float(CFG["hover_check"]["attitude_cap_deg"]) >= 180.0
UP_AXIS = np.array(CFG["hover_check"]["up_axis"], dtype=float)
UP_AXIS = UP_AXIS / np.linalg.norm(UP_AXIS)
SIDE_RESERVE = float(CFG["hover_check"]["side_force_reserve"])
HOVER_SHORTFALL_SCALE = 30.0   # all_attitudes: penalty = 30 x (fraction of the requirement that is missing); similar size to the old 42-test penalty

# Goal and extra requirements
GOAL = CFG["goal"]["objective"]
PAYLOAD_POS = np.array(CFG["goal"]["payload_position"], dtype=float)
CONTACT_POS = np.array(CFG["goal"]["contact_point"], dtype=float)
CONTACT_DIR = np.array(CFG["goal"]["contact_direction"], dtype=float)
CONTACT_DIR = CONTACT_DIR / np.linalg.norm(CONTACT_DIR)
TIE_BALANCE = float(CFG["goal"]["tie_break_balance"])
_MF = CFG["requirements"]["motor_failure"]
REQ_FAIL = bool(_MF["enabled"])
FAIL_CAP = ATT_CAP if _MF["attitude_cap_deg"] is None else float(np.deg2rad(float(_MF["attitude_cap_deg"])))
FAIL_TR_SCALE = float(_MF["torque_reserve_scale"])
FAIL_MARGIN = float(_MF["weight_margin"])
REQ_FLIGHT_MIN = float(CFG["requirements"]["min_flight_time_min"])
REQ_TIP = float(CFG["requirements"]["max_tip_radius"])
REQ_ARM_HZ = float(CFG["requirements"]["min_arm_frequency_hz"])

# Power model
AIR_DENSITY = float(CFG["power"]["air_density"])
REV_POWER_FACTOR = float(CFG["power"]["reverse_power_factor"])
BATTERY_WH = float(CFG["power"]["battery_wh"])
FLIGHT_TABLE = None                       # version 3.4: flight time against power from the battery model
if PROPULSION is not None and PROPULSION["pack"].get("flight_table"):
    FLIGHT_TABLE = PROPULSION["pack"]["flight_table"]
    BATTERY_WH = float(PROPULSION["pack"]["energy_wh"])
FIXED_PACK_W = float("inf")               # most power a fixed-voltage pack may deliver
if FLIGHT_TABLE is None and CFG["battery"]["voltage"] is not None and CFG["battery"]["max_current"] is not None:
    FIXED_PACK_W = float(CFG["battery"]["voltage"]) * float(CFG["battery"]["max_current"])
USABLE_FRACTION = float(CFG["power"]["usable_fraction"])
AVIONICS_W = float(CFG["power"]["avionics_w"])
HOVER_ATTITUDE = str(CFG["power"]["hover_attitude"])

PEN = {k: float(v) for k, v in CFG["penalties"].items()}

# Fallback cube-corner seeds (pos_mag, tilt, swirl); positions scale with radius_max
_SEED_SCALE = BOUND / 0.25
SEED_CONFIGS = [
    (0.135 * _SEED_SCALE, 55.0,  1.0),
    (0.135 * _SEED_SCALE, 55.0, -1.0),
    (0.125 * _SEED_SCALE, 50.0,  1.0),
    (0.125 * _SEED_SCALE, 60.0, -1.0),
    (0.140 * _SEED_SCALE, 62.0,  1.0),
    (0.140 * _SEED_SCALE, 48.0, -1.0),
]

# Boxes: index 0 is the hub (battery + electronics), the rest are the config's `components`
_BOXES = [dict(name="hub", size=[float(v) for v in CFG["hub"]["size"]], position=CFG["hub"]["position"],
               mass=m_core, solid=True, blocks_wake=True)] + CFG["components"]
if CFG["battery"]["positions"] is not None:                  # packs inside the hub: weight at their real places, nothing else
    _BOXES = _BOXES + [dict(name=f"battery {i + 1}", size=[float(v) for v in CFG["battery"]["size"]], position=q,
                            mass=battery_mass(CFG) / len(CFG["battery"]["positions"]), solid=False, blocks_wake=False)
                       for i, q in enumerate(CFG["battery"]["positions"])]
BOX_NAMES = [b["name"] for b in _BOXES]
BOX_DIMS = np.array([b["size"] for b in _BOXES], dtype=float)
BOX_HE = BOX_DIMS / 2.0
BOX_C = np.array([b["position"] for b in _BOXES], dtype=float)
BOX_MASS = np.array([b["mass"] for b in _BOXES], dtype=float)
BOX_SOLID = np.array([b["solid"] for b in _BOXES], dtype=np.bool_)
BOX_WAKE = np.array([b["blocks_wake"] for b in _BOXES], dtype=np.bool_)
BOX_MASS_TOTAL = m_core if len(_BOXES) == 1 else float(np.sum(BOX_MASS))
BOX_MOMENT = (BOX_MASS[:, None] * BOX_C).sum(axis=0)        # sum of mass x position of the boxes
HAS_BOX_MOMENT = bool(np.any(BOX_MOMENT != 0.0))
box_dims = BOX_DIMS[0]                                       # the hub box, under its original names
box_half_extents = BOX_HE[0]

# Global tracker for safe Ctrl+C recovery during Differential Evolution
LIVE_BEST_X = None

_ROTOR_TABLES = {}


def rotor_table(n=None):
    """
    Per-rotor arrays (length n) of everything that can differ between rotors: sizes, masses, thrust
    limits, drag-torque coefficient, wake columns, power coefficients and search bounds.
    Rotor i is of type LAYOUT[i]; without a layout every rotor is the base rotor.
    """
    n = N if n is None else int(n)
    if n in _ROTOR_TABLES:
        return _ROTOR_TABLES[n]
    if LAYOUT is None:
        names = [BASE_TYPE] * n
    elif len(LAYOUT) == n:
        names = list(LAYOUT)
    else:
        raise ValueError(f"The config lays out {len(LAYOUT)} rotors by type, but {n} rotors were asked for. "
                         "Change rotors.layout / the type counts instead of --N or --spin-pattern.")
    S = [ROTOR_TYPES[nm] for nm in names]

    def col(key):
        return np.array([s[key] for s in S], dtype=float)

    t = SimpleNamespace()
    t.n = n
    t.names = names
    t.uniform = len(set(names)) == 1
    t.D_prop, t.H_prop, t.m_prop = col("D_prop"), col("H_prop"), col("m_prop")
    t.D_motor, t.H_motor, t.m_motor = col("D_motor"), col("H_motor"), col("m_motor")
    t.R_prop = t.D_prop / 2.0
    t.R_motor = t.D_motor / 2.0
    t.R_arm = col("D_arm") / 2.0
    t.rho_arm = col("rho_arm")
    t.self_clear = col("self_clear")
    t.c_tau = col("c_tau")
    t.m_rotor = t.m_prop + t.m_motor
    # each rotor's position r is the mass centre of its motor + propeller
    d_centers = (t.H_prop / 2.0) + (t.H_motor / 2.0)
    t.offset_prop = (t.m_motor / (t.m_prop + t.m_motor)) * d_centers
    t.offset_motor = (t.m_prop / (t.m_prop + t.m_motor)) * d_centers

    # thrust range [t_lo, t_fwd]; reversible motors go down to -T_rev, one-way motors down to their idle thrust
    t.t_fwd = col("T_fwd")
    t.t_rev = col("T_rev")
    t.t_lo = np.where(t.t_rev > 0.0, -t.t_rev, col("idle"))
    t.t_rev_eff = -t.t_lo                      # the facet test uses "reverse reach"; negative for idling motors
    t.reversible = t.t_rev > 0.0
    # share of the control authority of each rotor (half its thrust range, relative to the average rotor);
    # used to weigh the columns of the balance score when rotors differ.  All 1 for identical rotors.
    auth = 0.5 * (t.t_fwd - t.t_lo)
    t.auth_rel = auth / np.mean(auth)
    t.weighted = bool(THRUST_WEIGHTED and np.ptp(auth) > 1e-12 * np.max(auth))

    # 'solid' rotors: inertia of the prop disc and motor cylinder about the rotor's own mass centre,
    # written as  a_i * I + b_i * u_i u_i^T  (added to the point-mass inertia)
    pair = t.m_prop * t.offset_prop ** 2 + t.m_motor * t.offset_motor ** 2
    ax_p, ax_m = 0.5 * t.m_prop * t.R_prop ** 2, 0.5 * t.m_motor * t.R_motor ** 2
    pe_p = t.m_prop * (3.0 * t.R_prop ** 2 + t.H_prop ** 2) / 12.0
    pe_m = t.m_motor * (3.0 * t.R_motor ** 2 + t.H_motor ** 2) / 12.0
    t.inertia_iso = pair + pe_p + pe_m
    t.inertia_axial = -pair + (ax_p - pe_p) + (ax_m - pe_m)

    # arm tube bending stiffness E*I (cantilever numbers)
    d_out = col("D_arm")
    d_in = d_out - 2.0 * col("arm_wall")
    t.arm_EI = col("arm_E") * np.pi / 64.0 * (d_out ** 4 - d_in ** 4)

    # wake columns: a near part with the prop radius, then a contracted far part
    L_exh = col("L_wake")
    L_int = L_exh * np.sqrt(t.t_rev / t.t_fwd)
    R_far = np.array([s["D_prop"] / (2.0 * np.sqrt(2.0)) if s["contraction"] is None
                      else (s["D_prop"] / 2.0) * s["contraction"] for s in S])
    t.L_exh_tot, t.L_int_tot = L_exh, L_int
    t.L_exh_near = np.minimum(t.D_prop, L_exh)
    t.L_exh_far = np.maximum(0.0, L_exh - t.L_exh_near)
    t.L_int_near = np.minimum(t.D_prop, L_int)
    t.L_int_far = np.maximum(0.0, L_int - t.L_int_near)
    t.R_wake_near = t.D_prop / 2.0
    t.R_wake_far = R_far
    t.near_len = col("near_len")
    t.box_near_len = col("hub_near_len")

    # momentum theory: air speed in the wake (for the hit weights) and power per thrust^1.5
    area = np.pi * (t.D_prop / 2.0) ** 2
    v_wake = np.sqrt(t.t_fwd / (2.0 * AIR_DENSITY * area))
    t.wake_w = v_wake / np.max(v_wake) if WAKE_STRENGTH_SCALING else np.ones(n)
    # version 3.7: for the thrust lost in another rotor's stream (wash.py)
    t.v_fwd = wash.hover_speed(t.t_fwd, t.R_prop, AIR_DENSITY)
    t.v_rev = wash.hover_speed(t.t_rev, t.R_prop, AIR_DENSITY)
    t.pitch_ratio = col("pitch_ratio")
    t.ct = np.array([wash.TYPICAL_CT if s["ct"] is None else s["ct"] for s in S], dtype=float)
    t.ducted = np.array([s["contraction"] is not None and s["contraction"] >= 0.95 for s in S])
    t.loss_fwd = t.loss_rev = np.zeros(n)
    t.k_fwd = 1.0 / (col("fm") * col("eta") * np.sqrt(2.0 * AIR_DENSITY * area))
    # version 3.4: rotors with propulsion data use PyThrust's fitted curve  P = c0 + k |T|^p  instead
    has_curve = np.array([s["k_pow"] is not None for s in S])
    if np.any(has_curve):
        t.k_fwd = np.where(has_curve, [s["k_pow"] if s["k_pow"] is not None else 0.0 for s in S], t.k_fwd)
    t.p_pow = col("p_pow")
    t.c0_pow = col("c0_pow")
    t.power_offset = float(np.sum(t.c0_pow))
    t.k_rev = t.k_fwd * REV_POWER_FACTOR
    t.time_constant = col("tau")

    # search bounds per rotor
    t.r_min, t.r_max = col("r_min"), col("r_max")
    t.tilt_lo, t.tilt_hi = col("tilt_lo"), col("tilt_hi")
    t.free_tilt = bool(np.all(t.tilt_lo <= 0.0) and np.all(t.tilt_hi >= np.pi - 1e-12))
    t.tip_ref = float(np.max(t.r_max + t.R_prop))
    _ROTOR_TABLES[n] = t
    return t


def limits_in_wash(tab, p_prop, u):
    """
    Version 3.7: the rotor table with every thrust limit lowered by what the rotor loses in the other rotors' streams
    (wash.py), for this design.  Each rotor gets the worst loss it can see, as if every other rotor pushed at full
    thrust in its worst direction.  With wake.thrust_loss: off this is the table itself.
    """
    if THRUST_LOSS == 0.0:
        return tab
    lim = copy.copy(tab)
    lim.loss_fwd, lim.loss_rev, lim.wash_speed = wash.thrust_loss(p_prop, u, tab.R_prop, tab.v_fwd, tab.v_rev,
                                                                  tab.pitch_ratio, tab.ct, THRUST_LOSS)
    lim.t_rev = tab.t_rev * (1.0 - lim.loss_rev)
    lim.t_lo = np.where(tab.reversible, -lim.t_rev, tab.t_lo)
    lim.t_rev_eff = -lim.t_lo
    lim.t_fwd = np.maximum(tab.t_fwd * (1.0 - lim.loss_fwd), np.maximum(tab.t_lo, 0.0))
    return lim


def design_bounds(n=None, angle_bound=2.0 * np.pi):
    """Search bounds of the 5 numbers per rotor: radius, azimuth, polar angle, thrust tilt, thrust heading offset."""
    t = rotor_table(n)
    ab = float(angle_bound)
    bounds = []
    for i in range(t.n):
        bounds.extend([
            (float(t.r_min[i]), float(t.r_max[i])), (-ab, ab), (0.0, np.pi),
            (float(t.tilt_lo[i]), float(t.tilt_hi[i])), (-ab, ab)
        ])
    return bounds


def wrap_periodic_angles(x):
    """Wraps the periodic azimuth and heading-offset angles back into [-pi, pi]."""
    out = np.array(x, dtype=float, copy=True)
    out[1::5] = (out[1::5] + np.pi) % (2.0 * np.pi) - np.pi
    out[4::5] = (out[4::5] + np.pi) % (2.0 * np.pi) - np.pi
    return out


# =============================================================================
# 2. Numba-Compiled Geometry, SAT & Gradual Wake Helpers (Cached to Disk)
# =============================================================================
@njit(fastmath=True, cache=True)
def dot3(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


@njit(fastmath=True, cache=True)
def cross3(a, b):
    return np.array([
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0]
    ])


@njit(fastmath=True, cache=True)
def proj_radius(u, R, H, v):
    udotv = dot3(u, v)
    c3 = cross3(u, v)
    cross_mag = np.sqrt(c3[0]*c3[0] + c3[1]*c3[1] + c3[2]*c3[2])
    return (H / 2.0) * abs(udotv) + R * cross_mag


@njit(fastmath=True, cache=True)
def box_proj_radius(half_extents, v):
    return (
        half_extents[0] * abs(v[0]) +
        half_extents[1] * abs(v[1]) +
        half_extents[2] * abs(v[2])
    )


@njit(cache=True)
def cylinder_aabb_clearance_SAT(p_cyl, u_cyl, R_cyl, H_cyl, half_extents):
    """
    Conservative lower bound on the clearance between a cylinder (p_cyl, u_cyl, R_cyl, H_cyl)
    and an origin-centered AABB (half_extents) using the 8-axis Separating Axis Theorem (SAT).
    """
    max_sep = -np.inf

    # 1. Box face normals (e_x, e_y, e_z) and 3. Cross products (e_k x u_cyl)
    for k in range(3):
        v = np.zeros(3)
        v[k] = 1.0
        r_c = proj_radius(u_cyl, R_cyl, H_cyl, v)
        r_b = half_extents[k]
        sep = abs(p_cyl[k]) - (r_c + r_b)
        if sep > max_sep:
            max_sep = sep

        c = cross3(v, u_cyl)
        c_norm = np.sqrt(dot3(c, c))
        if c_norm > 1e-8:
            vc = c / c_norm
            r_c_cross = proj_radius(u_cyl, R_cyl, H_cyl, vc)
            r_b_cross = box_proj_radius(half_extents, vc)
            sep_cross = abs(dot3(p_cyl, vc)) - (r_c_cross + r_b_cross)
            if sep_cross > max_sep:
                max_sep = sep_cross

    # 2. Cylinder axis (u_cyl)
    r_b_u = box_proj_radius(half_extents, u_cyl)
    sep_u = abs(dot3(p_cyl, u_cyl)) - ((H_cyl / 2.0) + r_b_u)
    if sep_u > max_sep:
        max_sep = sep_u

    # 4. Vector from closest point on AABB to cylinder center p_cyl
    clamped = np.zeros(3)
    for k in range(3):
        clamped[k] = min(max(p_cyl[k], -half_extents[k]), half_extents[k])
    diff = p_cyl - clamped
    diff_norm = np.sqrt(dot3(diff, diff))
    if diff_norm > 1e-8:
        vd = diff / diff_norm
        r_c_d = proj_radius(u_cyl, R_cyl, H_cyl, vd)
        r_b_d = box_proj_radius(half_extents, vd)
        sep_d = abs(dot3(p_cyl, vd)) - (r_c_d + r_b_d)
        if sep_d > max_sep:
            max_sep = sep_d

    return max_sep


@njit(cache=True)
def cylinder_clearance_SAT(p1, u1, R1, H1, p2, u2, R2, H2):
    """
    Conservative lower bound on the clearance between two arbitrary 3D cylinders
    using the 4-axis Separating Axis Theorem (u1, u2, u1 x u2, closest segment vector).
    """
    w0 = p2 - p1

    # Axis 1: u1
    r1_u1 = proj_radius(u1, R1, H1, u1)
    r2_u1 = proj_radius(u2, R2, H2, u1)
    dist_u1 = abs(dot3(w0, u1)) - (r1_u1 + r2_u1)

    # Axis 2: u2
    r1_u2 = proj_radius(u1, R1, H1, u2)
    r2_u2 = proj_radius(u2, R2, H2, u2)
    dist_u2 = abs(dot3(w0, u2)) - (r1_u2 + r2_u2)

    # Axis 3: Cross product of axes (v_cross = u1 x u2)
    cross_u1_u2 = cross3(u1, u2)
    cross_mag_sq = dot3(cross_u1_u2, cross_u1_u2)

    if cross_mag_sq > 1e-8:
        v_cross = cross_u1_u2 / np.sqrt(cross_mag_sq)
        r1_v_cross = proj_radius(u1, R1, H1, v_cross)
        r2_v_cross = proj_radius(u2, R2, H2, v_cross)
        dist_v_cross = abs(dot3(w0, v_cross)) - (r1_v_cross + r2_v_cross)
    else:
        dist_v_cross = -np.inf

    # Axis 4: Segment-to-segment shortest vector (Lateral)
    w = p1 - p2
    a = dot3(u1, u1)
    b = dot3(u1, u2)
    c = dot3(u2, u2)
    d = dot3(u1, w)
    e = dot3(u2, w)

    D = a*c - b*b

    if D < 1e-8:
        sN, sD = 0.0, 1.0
        tN, tD = e, c
    else:
        sN = (b*e - c*d)
        tN = (a*e - b*d)
        sD = tD = D
        if sN < -sD * (H1/2.0):
            sN = -sD * (H1/2.0)
            tN = e + b * (-H1/2.0)
            tD = c
        elif sN > sD * (H1/2.0):
            sN = sD * (H1/2.0)
            tN = e + b * (H1/2.0)
            tD = c

    if tN < -tD * (H2/2.0):
        tN = -tD * (H2/2.0)
        if -d + b * (-H2/2.0) < -a * (H1/2.0):
            sN = -sD * (H1/2.0)
        elif -d + b * (-H2/2.0) > a * (H1/2.0):
            sN = sD * (H1/2.0)
        else:
            sN = -d + b * (-H2/2.0)
            sD = a
    elif tN > tD * (H2/2.0):
        tN = tD * (H2/2.0)
        if -d + b * (H2/2.0) < -a * (H1/2.0):
            sN = -sD * (H1/2.0)
        elif -d + b * (H2/2.0) > a * (H1/2.0):
            sN = sD * (H1/2.0)
        else:
            sN = -d + b * (H2/2.0)
            sD = a

    sc = sN / sD if sD != 0.0 else 0.0
    tc = tN / tD if tD != 0.0 else 0.0

    sc = min(max(sc, -H1/2.0), H1/2.0)
    tc = min(max(tc, -H2/2.0), H2/2.0)

    closest_p1 = p1 + sc * u1
    closest_p2 = p2 + tc * u2
    dP = closest_p2 - closest_p1

    dP_norm = np.sqrt(dot3(dP, dP))
    if dP_norm > 1e-8:
        v3 = dP / dP_norm
        r1_v3 = proj_radius(u1, R1, H1, v3)
        r2_v3 = proj_radius(u2, R2, H2, v3)
        dist_v3 = abs(dot3(w0, v3)) - (r1_v3 + r2_v3)
    else:
        dist_v3 = -np.inf

    return max(dist_u1, dist_u2, dist_v_cross, dist_v3)


@njit(cache=True)
def ray_intersect_aabb(ro, rd, half_extents):
    """Slab method for Ray-AABB intersection."""
    epsilon = 1e-8
    inv_rd = np.zeros_like(rd)
    for i in range(3):
        if abs(rd[i]) < epsilon:
            inv_rd[i] = 1e10 if rd[i] >= 0 else -1e10
        else:
            inv_rd[i] = 1.0 / rd[i]

    t0 = (-half_extents - ro) * inv_rd
    t1 = (half_extents - ro) * inv_rd

    tmin = np.minimum(t0, t1)
    tmax = np.maximum(t0, t1)

    t_enter = np.max(tmin)
    t_exit = np.min(tmax)

    if t_enter <= t_exit and t_exit > 0:
        t_enter_forward = max(t_enter, 0.0)
        return True, t_enter_forward, t_exit

    return False, 0.0, 0.0


@njit(cache=True)
def closest_pt_on_arm_to_ray(ray_orig, ray_dir, arm_dir, arm_len):
    """Finds the exact closest point on an arm segment [0, arm_len*arm_dir] to a wake axis ray."""
    b = dot3(ray_dir, arm_dir)
    d = dot3(ray_dir, ray_orig)
    e = dot3(arm_dir, ray_orig)
    denom = 1.0 - b * b
    if denom > 1e-8:
        t = (e - b * d) / denom
    else:
        t = e
    t_clamped = min(max(t, 0.0), arm_len)
    return t_clamped * arm_dir


# -----------------------------------------------------------------------------
# Fast paths and tighter estimates around the SAT tests (version 3.1)
# -----------------------------------------------------------------------------
# A cylinder lies inside a ball of radius R + H/2 around its centre, and the SAT value is never
# below (centre distance - both ball radii).  So when that bound is already positive the SAT test
# cannot report an overlap and can be skipped: the results are exactly the same, only faster.
@njit(fastmath=True, cache=True)
def far_apart(p1, R1, H1, p2, R2, H2):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dz = p2[2] - p1[2]
    s = (R1 + 0.5 * H1) + (R2 + 0.5 * H2)
    return dx * dx + dy * dy + dz * dz > s * s


@njit(cache=True)
def wake_margin(p1, u1, R1, H1, p2, u2, R2, H2):
    """SAT margin between a wake column and a part; 1.0 (= clear) when they are certainly apart."""
    if far_apart(p1, R1, H1, p2, R2, H2):
        return 1.0
    return cylinder_clearance_SAT(p1, u1, R1, H1, p2, u2, R2, H2)


@njit(cache=True)
def wake_box_margin(p_cyl, u_cyl, R_cyl, H_cyl, half_extents):
    """Same for a wake column and a box centred at the origin."""
    d2 = 0.0
    for a in range(3):
        e = abs(p_cyl[a]) - half_extents[a]
        if e > 0.0:
            d2 += e * e
    s = R_cyl + 0.5 * H_cyl
    if d2 > s * s:
        return 1.0
    return cylinder_aabb_clearance_SAT(p_cyl, u_cyl, R_cyl, H_cyl, half_extents)


@njit(cache=True)
def closest_point_on_cylinder(x, p, u, R, H):
    """Point of a solid cylinder (centre p, axis u) closest to x."""
    d = x - p
    ax = dot3(d, u)
    rad = d - ax * u
    rn = np.sqrt(dot3(rad, rad))
    if ax > 0.5 * H:
        ax = 0.5 * H
    elif ax < -0.5 * H:
        ax = -0.5 * H
    if rn > R:
        rad = rad * (R / rn)
    return p + ax * u + rad


@njit(cache=True)
def refine_cylinder_clearance(base, p1, u1, R1, H1, p2, u2, R2, H2, steps):
    """
    The 4-axis SAT value can understate the real gap between two tilted parts by several millimetres.
    This walks between the closest points of the two real cylinders and tests the direction between them
    as one more separating axis.  The gap along ANY axis is a safe lower bound of the true distance, so
    taking the largest one never overstates the clearance.
    """
    best = base
    w0 = p2 - p1
    x = closest_point_on_cylinder(p2, p1, u1, R1, H1)
    for _ in range(steps):
        y = closest_point_on_cylinder(x, p2, u2, R2, H2)
        x = closest_point_on_cylinder(y, p1, u1, R1, H1)
        d = y - x
        nd = np.sqrt(dot3(d, d))
        if nd < 1e-9:
            break
        v = d / nd
        g = abs(dot3(w0, v)) - (proj_radius(u1, R1, H1, v) + proj_radius(u2, R2, H2, v))
        if g > best:
            best = g
    return best


@njit(cache=True)
def hw_clearance(p1, u1, R1, H1, p2, u2, R2, H2, need, current_min, steps):
    """
    Clearance between two hardware parts.  Skips the SAT test when the parts are certainly farther apart
    than both the required gap and the smallest gap found so far (nothing would change), and refines the
    value only when the 4-axis estimate is below the required gap.
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dz = p2[2] - p1[2]
    rsum = (R1 + 0.5 * H1) + (R2 + 0.5 * H2)
    s = rsum + max(need, current_min)
    d2 = dx * dx + dy * dy + dz * dz
    if d2 > s * s:
        return np.sqrt(d2) - rsum
    raw = cylinder_clearance_SAT(p1, u1, R1, H1, p2, u2, R2, H2)
    if steps > 0 and raw < need:
        raw = refine_cylinder_clearance(raw, p1, u1, R1, H1, p2, u2, R2, H2, steps)
    return raw


@njit(cache=True)
def refine_box_clearance(base, p_cyl, u_cyl, R_cyl, H_cyl, half_extents, steps):
    """refine_cylinder_clearance for a cylinder and a box centred at the origin (version 3.6)."""
    best = base
    y = np.zeros(3)
    x = p_cyl.copy()
    for _ in range(steps):
        for a in range(3):
            y[a] = min(max(x[a], -half_extents[a]), half_extents[a])
        x = closest_point_on_cylinder(y, p_cyl, u_cyl, R_cyl, H_cyl)
        d = x - y
        nd = np.sqrt(dot3(d, d))
        if nd < 1e-9:
            break
        v = d / nd
        g = abs(dot3(p_cyl, v)) - (proj_radius(u_cyl, R_cyl, H_cyl, v) + box_proj_radius(half_extents, v))
        if g > best:
            best = g
    return best


@njit(cache=True)
def hw_box_clearance(p_cyl, u_cyl, R_cyl, H_cyl, half_extents, need, current_min, steps):
    """Clearance between a hardware part and a box centred at the origin, with the same skip and refinement rules."""
    d2 = 0.0
    for a in range(3):
        e = abs(p_cyl[a]) - half_extents[a]
        if e > 0.0:
            d2 += e * e
    rsum = R_cyl + 0.5 * H_cyl
    s = rsum + max(need, current_min)
    if d2 > s * s:
        return np.sqrt(d2) - rsum
    raw = cylinder_aabb_clearance_SAT(p_cyl, u_cyl, R_cyl, H_cyl, half_extents)
    if steps > 0 and raw < need:
        raw = refine_box_clearance(raw, p_cyl, u_cyl, R_cyl, H_cyl, half_extents, steps)
    return raw


@njit(fastmath=True, cache=True)
def smooth_aero_decay_penalty(margin, prop_orig, wake_dir, target_pt, R_wake, R_target, length):
    """
    Unitless normalized penalty for wake hitting hardware:
    - Full-radius penetration (depth == R_wake) right at the rotor disc (axial_dist == 0) returns 1.0.
    - Quadratic in radial penetration depth and quadratic decay in axial distance.
    """
    if margin >= 0.0:
        return 0.0
    depth = -margin

    diff = target_pt - prop_orig
    axial_dist = max(0.0, dot3(diff, wake_dir) - R_target)
    if axial_dist >= length:
        return 0.0

    axial_weight = (1.0 - (axial_dist / length)) ** 2
    norm_depth = depth / max(R_wake, 1e-4)

    return (norm_depth ** 2) * axial_weight


@njit(fastmath=True, cache=True)
def near_field_violation(margin, prop_orig, wake_dir, target_pt, R_target, near_len, tol):
    """Returns penetration depth beyond tol if the contact lies within near_len of the rotor disc, else 0."""
    if margin >= -tol:
        return 0.0
    depth = -margin
    diff = target_pt - prop_orig
    axial_dist = max(0.0, dot3(diff, wake_dir) - R_target)
    if axial_dist < near_len:
        return depth - tol
    return 0.0


@njit(fastmath=True, cache=True)
def stream_pair_decay_penalty(
    p_A, u_A, R_A, L_A, prop_A, total_L_A,
    p_B, u_B, R_B, L_B, prop_B, total_L_B,
    d_factor, deadzone
):
    """
    Unitless normalized stream-vs-stream penalty with a radial deadzone so minor outer-boundary
    grazing (< deadzone) costs 0.0, while deeper crossings ramp up smoothly from zero.
    """
    if far_apart(p_A, R_A, L_A, p_B, R_B, L_B):
        return 0.0
    margin = cylinder_clearance_SAT(p_A, u_A, R_A, L_A, p_B, u_B, R_B, L_B)
    if margin >= -deadzone:
        return 0.0
    eff_depth = (-margin) - deadzone

    w = p_A - p_B
    b = dot3(u_A, u_B)
    d = dot3(u_A, w)
    e = dot3(u_B, w)
    denom = 1.0 - b * b

    if denom > 1e-8:
        s_c = (b * e - d) / denom
        t_c = (e - b * d) / denom
    else:
        s_c = 0.0
        t_c = e

    s_c = min(max(s_c, -L_A / 2.0), L_A / 2.0)
    t_c = min(max(t_c, -L_B / 2.0), L_B / 2.0)

    pt_A = p_A + s_c * u_A
    pt_B = p_B + t_c * u_B

    s_A = max(0.0, dot3(pt_A - prop_A, u_A))
    s_B = max(0.0, dot3(pt_B - prop_B, u_B))

    if s_A >= total_L_A or s_B >= total_L_B:
        return 0.0

    w_A = (1.0 - (s_A / total_L_A)) ** 2
    w_B = (1.0 - (s_B / total_L_B)) ** 2
    axial_weight = np.sqrt(w_A * w_B)

    R_avg = max(0.5 * (R_A + R_B) - deadzone, 1e-4)
    norm_depth = eff_depth / R_avg

    align_weight = 1.0 - 0.5 * d_factor
    return (norm_depth ** 2) * axial_weight * align_weight


@njit(cache=True)
def check_split_exhaust(
    p_A_near, u_A_near, R_A_near, L_A_near, p_A_far, u_A_far, R_A_far, L_A_far, prop_A, total_L_A,
    p_B_near, u_B_near, R_B_near, L_B_near, p_B_far, u_B_far, R_B_far, L_B_far, prop_B, total_L_B,
    d_factor, deadzone
):
    pen_nn = stream_pair_decay_penalty(
        p_A_near, u_A_near, R_A_near, L_A_near, prop_A, total_L_A,
        p_B_near, u_B_near, R_B_near, L_B_near, prop_B, total_L_B,
        d_factor, deadzone
    )
    pen_nf = 0.0
    if L_B_far > 0.0:
        pen_nf = stream_pair_decay_penalty(
            p_A_near, u_A_near, R_A_near, L_A_near, prop_A, total_L_A,
            p_B_far, u_B_far, R_B_far, L_B_far, prop_B, total_L_B,
            d_factor, deadzone
        )
    pen_fn = 0.0
    if L_A_far > 0.0:
        pen_fn = stream_pair_decay_penalty(
            p_A_far, u_A_far, R_A_far, L_A_far, prop_A, total_L_A,
            p_B_near, u_B_near, R_B_near, L_B_near, prop_B, total_L_B,
            d_factor, deadzone
        )
    pen_ff = 0.0
    if L_A_far > 0.0 and L_B_far > 0.0:
        pen_ff = stream_pair_decay_penalty(
            p_A_far, u_A_far, R_A_far, L_A_far, prop_A, total_L_A,
            p_B_far, u_B_far, R_B_far, L_B_far, prop_B, total_L_B,
            d_factor, deadzone
        )
    return max(pen_nn, pen_nf, pen_fn, pen_ff)


def get_vectors(x):
    reshaped = x.reshape((-1, 5))
    r_mag = reshaped[:, 0]
    theta = reshaped[:, 1]
    phi   = reshaped[:, 2]
    alpha = reshaped[:, 3]
    beta_offset = reshaped[:, 4]

    r = np.array([
        r_mag * np.sin(phi) * np.cos(theta),
        r_mag * np.sin(phi) * np.sin(theta),
        r_mag * np.cos(phi)
    ])

    beta = theta + beta_offset
    u = np.array([
        np.sin(alpha) * np.cos(beta),
        np.sin(alpha) * np.sin(beta),
        np.cos(alpha)
    ])
    return r, u



def vectors_to_x(r, u):
    """Inverse of get_vectors: rotor positions r (3 x N) and unit thrust axes u (3 x N) -> the 5N search numbers."""
    n = r.shape[1]
    x = np.zeros(n * 5)
    for i in range(n):
        r_mag = float(np.linalg.norm(r[:, i]))
        theta = float(np.arctan2(r[1, i], r[0, i]))
        phi = float(np.arccos(np.clip(r[2, i] / max(r_mag, 1e-12), -1.0, 1.0)))
        ui = u[:, i] / np.linalg.norm(u[:, i])
        alpha = float(np.arccos(np.clip(ui[2], -1.0, 1.0)))
        beta = float(np.arctan2(ui[1], ui[0]))
        offset = (beta - theta + np.pi) % (2.0 * np.pi) - np.pi
        x[i * 5:(i + 1) * 5] = (r_mag, theta, phi, alpha, offset)
    return x


# =============================================================================
# 3. Single-Pass Compiled Physics Kernel & Model Analysis
# =============================================================================
@njit(cache=True)
def _evaluate_geometry_and_inertia_numba(
    r_T, u_T, com_vector, H_arm, u_arm_T, p_arm_T,
    p_prop_T, p_motor_T,
    p_exh_near_T, u_exh_T, L_exh_near, R_wake_near,
    p_exh_far_T, L_exh_far, R_wake_far, L_exh_tot,
    p_int_near_T, u_int_T, L_int_near,
    p_int_far_T, L_int_far, L_int_tot,
    m_rotor, m_arm_i,
    box_c, box_dims, box_he, box_mass, box_solid, box_wake,
    Rp, Hp, Rm, Hm, Ra, self_clear, near_len, box_near_len, wake_w,
    d_clearance, stream_deadzone, nf_tol, R_hub, arm_wake_factor, refine_steps
):
    """
    Everything is per rotor (arrays of length N), so rotors may differ in size, mass and wake.
    Boxes (hub first, then the config's components) may sit anywhere; each has its own mass,
    and flags for 'solid' (collision checks) and 'blocks wake' (airflow checks).
    """
    local_N = r_T.shape[0]
    n_box = box_c.shape[0]

    # 1. Exact 3D Inertia Tensor about true COM (Parallel Axis Theorem)
    J_total = np.zeros((3, 3))
    for b in range(n_box):
        mb = box_mass[b]
        J_total[0, 0] += (mb / 12.0) * (box_dims[b, 1]**2 + box_dims[b, 2]**2)
        J_total[1, 1] += (mb / 12.0) * (box_dims[b, 0]**2 + box_dims[b, 2]**2)
        J_total[2, 2] += (mb / 12.0) * (box_dims[b, 0]**2 + box_dims[b, 1]**2)
        db = box_c[b] - com_vector
        db_sq = dot3(db, db)
        for a in range(3):
            J_total[a, a] += mb * db_sq
            for c in range(3):
                J_total[a, c] -= mb * db[a] * db[c]

    for i in range(local_N):
        dr = r_T[i] - com_vector
        dr_sq = dot3(dr, dr)
        for a in range(3):
            J_total[a, a] += m_rotor[i] * dr_sq
            for b in range(3):
                J_total[a, b] -= m_rotor[i] * dr[a] * dr[b]

        if H_arm[i] > 1e-8:
            L = H_arm[i]
            mass = m_arm_i[i]
            c_rod = mass * L * L / 12.0
            da = p_arm_T[i] - com_vector
            da_sq = dot3(da, da)
            ua = u_arm_T[i]
            for a in range(3):
                J_total[a, a] += c_rod + mass * da_sq
                for b in range(3):
                    J_total[a, b] -= c_rod * ua[a] * ua[b] + mass * da[a] * da[b]

    # 2. All-Pairs Hardware & Separated Aerodynamic Wake Collisions
    min_clearance = 1e9
    overlap_penalty = 0.0
    aero_hw_penalty = 0.0
    aero_stream_penalty = 0.0
    max_single_rotor_hit = 0.0
    nf_max = 0.0

    for i in range(local_N):
        has_rev_i = L_int_near[i] > 0.0   # one-way motors (no reverse thrust) have no reverse wake
        w_i = wake_w[i]

        # Pairwise Rotor-Rotor & Arm-Arm (j > i)
        for j in range(i + 1, local_N):
            raw_pp = hw_clearance(p_prop_T[i], u_T[i], Rp[i], Hp[i], p_prop_T[j], u_T[j], Rp[j], Hp[j], d_clearance, min_clearance, refine_steps)
            if raw_pp < min_clearance: min_clearance = raw_pp
            if raw_pp < d_clearance: overlap_penalty += (d_clearance - raw_pp)

            raw_pm = hw_clearance(p_prop_T[i], u_T[i], Rp[i], Hp[i], p_motor_T[j], u_T[j], Rm[j], Hm[j], d_clearance, min_clearance, refine_steps)
            if raw_pm < min_clearance: min_clearance = raw_pm
            if raw_pm < d_clearance: overlap_penalty += (d_clearance - raw_pm)

            raw_mp = hw_clearance(p_motor_T[i], u_T[i], Rm[i], Hm[i], p_prop_T[j], u_T[j], Rp[j], Hp[j], d_clearance, min_clearance, refine_steps)
            if raw_mp < min_clearance: min_clearance = raw_mp
            if raw_mp < d_clearance: overlap_penalty += (d_clearance - raw_mp)

            raw_mm = hw_clearance(p_motor_T[i], u_T[i], Rm[i], Hm[i], p_motor_T[j], u_T[j], Rm[j], Hm[j], d_clearance, min_clearance, refine_steps)
            if raw_mm < min_clearance: min_clearance = raw_mm
            if raw_mm < d_clearance: overlap_penalty += (d_clearance - raw_mm)

            if H_arm[i] > R_hub and H_arm[j] > R_hub:
                L_i = H_arm[i] - R_hub
                L_j = H_arm[j] - R_hub
                p_ai = u_arm_T[i] * (R_hub + L_i / 2.0)
                p_aj = u_arm_T[j] * (R_hub + L_j / 2.0)
                raw_aa = hw_clearance(p_ai, u_arm_T[i], Ra[i], L_i, p_aj, u_arm_T[j], Ra[j], L_j, d_clearance, min_clearance, refine_steps)
                if raw_aa < min_clearance: min_clearance = raw_aa
                if raw_aa < d_clearance: overlap_penalty += (d_clearance - raw_aa)

        hit_hub, _, t_hub_raw = ray_intersect_aabb(-box_c[0], u_arm_T[i], box_he[0])
        t_hub_exit = t_hub_raw if hit_hub else 0.0
        for b in range(n_box):
            cb = box_c[b]
            he = box_he[b]

            if box_solid[b]:
                # Box Hardware Clearance (hub and solid components)
                raw_pb = hw_box_clearance(p_prop_T[i] - cb, u_T[i], Rp[i], Hp[i], he, d_clearance, min_clearance, refine_steps)
                if raw_pb < min_clearance: min_clearance = raw_pb
                if raw_pb < d_clearance: overlap_penalty += (d_clearance - raw_pb)

                raw_mb = hw_box_clearance(p_motor_T[i] - cb, u_T[i], Rm[i], Hm[i], he, d_clearance, min_clearance, refine_steps)
                if raw_mb < min_clearance: min_clearance = raw_mb
                if raw_mb < d_clearance: overlap_penalty += (d_clearance - raw_mb)

                if b == 0:
                    # the arm starts inside the hub and must be long enough to leave it
                    if hit_hub and H_arm[i] < t_hub_raw:
                        overlap_penalty += (t_hub_raw - H_arm[i])
                elif H_arm[i] > t_hub_exit + 1e-8:
                    # an arm may not pass through another component (checked from where it leaves the hub)
                    L_i = H_arm[i] - t_hub_exit
                    p_ai = u_arm_T[i] * (t_hub_exit + L_i / 2.0)
                    raw_ab = hw_box_clearance(p_ai - cb, u_arm_T[i], Ra[i], L_i, he, d_clearance, min_clearance, refine_steps)
                    if raw_ab < min_clearance: min_clearance = raw_ab
                    if raw_ab < d_clearance: overlap_penalty += (d_clearance - raw_ab)

            if box_wake[b]:
                # Box occlusion: Gradual Exhaust (-u) and Intake/Reverse-Exhaust (+u) + Near-Field Box Check
                r_box_proj = box_proj_radius(he, u_T[i])
                m_exh_bn = wake_box_margin(p_exh_near_T[i] - cb, u_exh_T[i], R_wake_near[i], L_exh_near[i], he)
                m_exh_bf = wake_box_margin(p_exh_far_T[i] - cb, u_exh_T[i], R_wake_far[i], L_exh_far[i], he) if L_exh_far[i] > 0.0 else 0.0
                nf_max = max(nf_max, near_field_violation(m_exh_bn, p_prop_T[i], u_exh_T[i], cb, r_box_proj, box_near_len[i], nf_tol))
                if L_exh_far[i] > 0.0:
                    nf_max = max(nf_max, near_field_violation(m_exh_bf, p_prop_T[i], u_exh_T[i], cb, r_box_proj, box_near_len[i], nf_tol))

                hit_box_exh = w_i * max(
                    smooth_aero_decay_penalty(m_exh_bn, p_prop_T[i], u_exh_T[i], cb, R_wake_near[i], r_box_proj, L_exh_tot[i]),
                    smooth_aero_decay_penalty(m_exh_bf, p_prop_T[i], u_exh_T[i], cb, R_wake_far[i], r_box_proj, L_exh_tot[i])
                )
                aero_hw_penalty += hit_box_exh
                if hit_box_exh > max_single_rotor_hit:
                    max_single_rotor_hit = hit_box_exh

                if has_rev_i:
                    m_int_bn = wake_box_margin(p_int_near_T[i] - cb, u_int_T[i], R_wake_near[i], L_int_near[i], he)
                    m_int_bf = wake_box_margin(p_int_far_T[i] - cb, u_int_T[i], R_wake_far[i], L_int_far[i], he) if L_int_far[i] > 0.0 else 0.0
                    nf_max = max(nf_max, near_field_violation(m_int_bn, p_prop_T[i], u_int_T[i], cb, r_box_proj, box_near_len[i], nf_tol))
                    if L_int_far[i] > 0.0:
                        nf_max = max(nf_max, near_field_violation(m_int_bf, p_prop_T[i], u_int_T[i], cb, r_box_proj, box_near_len[i], nf_tol))

                    hit_box_int = w_i * max(
                        smooth_aero_decay_penalty(m_int_bn, p_prop_T[i], u_int_T[i], cb, R_wake_near[i], r_box_proj, L_int_tot[i]),
                        smooth_aero_decay_penalty(m_int_bf, p_prop_T[i], u_int_T[i], cb, R_wake_far[i], r_box_proj, L_int_tot[i])
                    )
                    aero_hw_penalty += hit_box_int
                    if hit_box_int > max_single_rotor_hit:
                        max_single_rotor_hit = hit_box_int

        # Arm-to-Component & Gradual Wake-to-Component Collisions
        for j in range(local_N):
            if i == j:
                # 2mm structural mount clearance between arm i and its own tilted propeller disc i
                raw_self_ap = hw_clearance(p_arm_T[i], u_arm_T[i], Ra[i], H_arm[i], p_prop_T[i], u_T[i], Rp[i], Hp[i], self_clear[i], self_clear[i], refine_steps)
                if raw_self_ap < self_clear[i]:
                    overlap_penalty += (self_clear[i] - raw_self_ap)
                continue

            raw_ap = hw_clearance(p_arm_T[i], u_arm_T[i], Ra[i], H_arm[i], p_prop_T[j], u_T[j], Rp[j], Hp[j], d_clearance, min_clearance, refine_steps)
            if raw_ap < min_clearance: min_clearance = raw_ap
            if raw_ap < d_clearance: overlap_penalty += (d_clearance - raw_ap)

            raw_am = hw_clearance(p_arm_T[i], u_arm_T[i], Ra[i], H_arm[i], p_motor_T[j], u_T[j], Rm[j], Hm[j], d_clearance, min_clearance, refine_steps)
            if raw_am < min_clearance: min_clearance = raw_am
            if raw_am < d_clearance: overlap_penalty += (d_clearance - raw_am)

            # Exhaust (-u) hitting j prop & motor (tracked against near-field & per-contact rotor hit cap)
            m_ep_n = wake_margin(p_exh_near_T[i], u_exh_T[i], R_wake_near[i], L_exh_near[i], p_prop_T[j], u_T[j], Rp[j], Hp[j])
            nf_max = max(nf_max, near_field_violation(m_ep_n, p_prop_T[i], u_exh_T[i], p_prop_T[j], Rp[j], near_len[i], nf_tol))
            m_ep_f = wake_margin(p_exh_far_T[i], u_exh_T[i], R_wake_far[i], L_exh_far[i], p_prop_T[j], u_T[j], Rp[j], Hp[j]) if L_exh_far[i] > 0.0 else 0.0
            hit_ep = w_i * max(
                smooth_aero_decay_penalty(m_ep_n, p_prop_T[i], u_exh_T[i], p_prop_T[j], R_wake_near[i], Rp[j], L_exh_tot[i]),
                smooth_aero_decay_penalty(m_ep_f, p_prop_T[i], u_exh_T[i], p_prop_T[j], R_wake_far[i], Rp[j], L_exh_tot[i])
            )
            aero_hw_penalty += hit_ep
            if hit_ep > max_single_rotor_hit:
                max_single_rotor_hit = hit_ep

            m_em_n = wake_margin(p_exh_near_T[i], u_exh_T[i], R_wake_near[i], L_exh_near[i], p_motor_T[j], u_T[j], Rm[j], Hm[j])
            nf_max = max(nf_max, near_field_violation(m_em_n, p_prop_T[i], u_exh_T[i], p_motor_T[j], Rm[j], near_len[i], nf_tol))
            m_em_f = wake_margin(p_exh_far_T[i], u_exh_T[i], R_wake_far[i], L_exh_far[i], p_motor_T[j], u_T[j], Rm[j], Hm[j]) if L_exh_far[i] > 0.0 else 0.0
            hit_em = w_i * max(
                smooth_aero_decay_penalty(m_em_n, p_prop_T[i], u_exh_T[i], p_motor_T[j], R_wake_near[i], Rm[j], L_exh_tot[i]),
                smooth_aero_decay_penalty(m_em_f, p_prop_T[i], u_exh_T[i], p_motor_T[j], R_wake_far[i], Rm[j], L_exh_tot[i])
            )
            aero_hw_penalty += hit_em
            if hit_em > max_single_rotor_hit:
                max_single_rotor_hit = hit_em

            # Exhaust (-u) hitting j arm (near-field hard check + far-field weighted by thin tube blockage ratio)
            arm_pt_exh = closest_pt_on_arm_to_ray(p_prop_T[i], u_exh_T[i], u_arm_T[j], H_arm[j])
            m_ea_n = wake_margin(p_exh_near_T[i], u_exh_T[i], R_wake_near[i], L_exh_near[i], p_arm_T[j], u_arm_T[j], Ra[j], H_arm[j])
            nf_max = max(nf_max, near_field_violation(m_ea_n, p_prop_T[i], u_exh_T[i], arm_pt_exh, Ra[j], near_len[i], nf_tol))
            m_ea_f = wake_margin(p_exh_far_T[i], u_exh_T[i], R_wake_far[i], L_exh_far[i], p_arm_T[j], u_arm_T[j], Ra[j], H_arm[j]) if L_exh_far[i] > 0.0 else 0.0
            aero_hw_penalty += w_i * (arm_wake_factor * max(
                smooth_aero_decay_penalty(m_ea_n, p_prop_T[i], u_exh_T[i], arm_pt_exh, R_wake_near[i], Ra[j], L_exh_tot[i]),
                smooth_aero_decay_penalty(m_ea_f, p_prop_T[i], u_exh_T[i], arm_pt_exh, R_wake_far[i], Ra[j], L_exh_tot[i])
            ))

            if has_rev_i:
                # Intake / Reverse-Exhaust (+u) hitting j prop & motor (with Vena Contracta)
                m_ip_n = wake_margin(p_int_near_T[i], u_int_T[i], R_wake_near[i], L_int_near[i], p_prop_T[j], u_T[j], Rp[j], Hp[j])
                nf_max = max(nf_max, near_field_violation(m_ip_n, p_prop_T[i], u_int_T[i], p_prop_T[j], Rp[j], near_len[i], nf_tol))
                m_ip_f = wake_margin(p_int_far_T[i], u_int_T[i], R_wake_far[i], L_int_far[i], p_prop_T[j], u_T[j], Rp[j], Hp[j]) if L_int_far[i] > 0.0 else 0.0
                hit_ip = w_i * max(
                    smooth_aero_decay_penalty(m_ip_n, p_prop_T[i], u_int_T[i], p_prop_T[j], R_wake_near[i], Rp[j], L_int_tot[i]),
                    smooth_aero_decay_penalty(m_ip_f, p_prop_T[i], u_int_T[i], p_prop_T[j], R_wake_far[i], Rp[j], L_int_tot[i])
                )
                aero_hw_penalty += hit_ip
                if hit_ip > max_single_rotor_hit:
                    max_single_rotor_hit = hit_ip

                m_im_n = wake_margin(p_int_near_T[i], u_int_T[i], R_wake_near[i], L_int_near[i], p_motor_T[j], u_T[j], Rm[j], Hm[j])
                nf_max = max(nf_max, near_field_violation(m_im_n, p_prop_T[i], u_int_T[i], p_motor_T[j], Rm[j], near_len[i], nf_tol))
                m_im_f = wake_margin(p_int_far_T[i], u_int_T[i], R_wake_far[i], L_int_far[i], p_motor_T[j], u_T[j], Rm[j], Hm[j]) if L_int_far[i] > 0.0 else 0.0
                hit_im = w_i * max(
                    smooth_aero_decay_penalty(m_im_n, p_prop_T[i], u_int_T[i], p_motor_T[j], R_wake_near[i], Rm[j], L_int_tot[i]),
                    smooth_aero_decay_penalty(m_im_f, p_prop_T[i], u_int_T[i], p_motor_T[j], R_wake_far[i], Rm[j], L_int_tot[i])
                )
                aero_hw_penalty += hit_im
                if hit_im > max_single_rotor_hit:
                    max_single_rotor_hit = hit_im

                arm_pt_int = closest_pt_on_arm_to_ray(p_prop_T[i], u_int_T[i], u_arm_T[j], H_arm[j])
                m_ia_n = wake_margin(p_int_near_T[i], u_int_T[i], R_wake_near[i], L_int_near[i], p_arm_T[j], u_arm_T[j], Ra[j], H_arm[j])
                nf_max = max(nf_max, near_field_violation(m_ia_n, p_prop_T[i], u_int_T[i], arm_pt_int, Ra[j], near_len[i], nf_tol))
                m_ia_f = wake_margin(p_int_far_T[i], u_int_T[i], R_wake_far[i], L_int_far[i], p_arm_T[j], u_arm_T[j], Ra[j], H_arm[j]) if L_int_far[i] > 0.0 else 0.0
                aero_hw_penalty += w_i * (arm_wake_factor * max(
                    smooth_aero_decay_penalty(m_ia_n, p_prop_T[i], u_int_T[i], arm_pt_int, R_wake_near[i], Ra[j], L_int_tot[i]),
                    smooth_aero_decay_penalty(m_ia_f, p_prop_T[i], u_int_T[i], arm_pt_int, R_wake_far[i], Ra[j], L_int_tot[i])
                ))

            # Gradual Stream-vs-Stream Interference with Deadzone (evaluated once per pair: j > i)
            if j > i:
                has_rev_j = L_int_near[j] > 0.0
                w_ij = np.sqrt(w_i * wake_w[j])
                d_align = dot3(u_T[i], u_T[j])
                d_cross = -d_align

                # Exhaust vs Exhaust
                aero_stream_penalty += w_ij * check_split_exhaust(
                    p_exh_near_T[i], u_exh_T[i], R_wake_near[i], L_exh_near[i], p_exh_far_T[i], u_exh_T[i], R_wake_far[i], L_exh_far[i], p_prop_T[i], L_exh_tot[i],
                    p_exh_near_T[j], u_exh_T[j], R_wake_near[j], L_exh_near[j], p_exh_far_T[j], u_exh_T[j], R_wake_far[j], L_exh_far[j], p_prop_T[j], L_exh_tot[j],
                    d_align, stream_deadzone
                )
                if has_rev_i and has_rev_j:
                    # Intake vs Intake
                    aero_stream_penalty += w_ij * check_split_exhaust(
                        p_int_near_T[i], u_int_T[i], R_wake_near[i], L_int_near[i], p_int_far_T[i], u_int_T[i], R_wake_far[i], L_int_far[i], p_prop_T[i], L_int_tot[i],
                        p_int_near_T[j], u_int_T[j], R_wake_near[j], L_int_near[j], p_int_far_T[j], u_int_T[j], R_wake_far[j], L_int_far[j], p_prop_T[j], L_int_tot[j],
                        d_align, stream_deadzone
                    )
                if has_rev_j:
                    # Exhaust i vs Intake j
                    aero_stream_penalty += w_ij * check_split_exhaust(
                        p_exh_near_T[i], u_exh_T[i], R_wake_near[i], L_exh_near[i], p_exh_far_T[i], u_exh_T[i], R_wake_far[i], L_exh_far[i], p_prop_T[i], L_exh_tot[i],
                        p_int_near_T[j], u_int_T[j], R_wake_near[j], L_int_near[j], p_int_far_T[j], u_int_T[j], R_wake_far[j], L_int_far[j], p_prop_T[j], L_int_tot[j],
                        d_cross, stream_deadzone
                    )
                if has_rev_i:
                    # Exhaust j vs Intake i
                    aero_stream_penalty += w_ij * check_split_exhaust(
                        p_exh_near_T[j], u_exh_T[j], R_wake_near[j], L_exh_near[j], p_exh_far_T[j], u_exh_T[j], R_wake_far[j], L_exh_far[j], p_prop_T[j], L_exh_tot[j],
                        p_int_near_T[i], u_int_T[i], R_wake_near[i], L_int_near[i], p_int_far_T[i], u_int_T[i], R_wake_far[i], L_int_far[i], p_prop_T[i], L_int_tot[i],
                        d_cross, stream_deadzone
                    )

    return J_total, min_clearance, overlap_penalty, aero_hw_penalty, aero_stream_penalty, max_single_rotor_hit, nf_max


# =============================================================================
# 3b. Capability engine: what the drone can push and twist, tested exactly
# =============================================================================
# All thrust settings within the motor limits make a 6-D shape Z of reachable (force, torque) pairs.
# A job (hold the weight over a set of attitudes + keep a steering reserve + ...) is another shape S.
# The design can do the job when S fits inside Z.  Z is a zonotope: each flat face is perpendicular to 5
# of the rotor columns, so checking the C(N,5) candidate face directions is an exact test, with no
# sampled directions and no LP solves.  For a face direction n = (n_F, n_M):
#     reach of the drone   h_Z(n) = sum_i  T_hi,i * max(n.g_i, 0) + T_lo,i * min(n.g_i, 0)
#     need of the job      h_S(n) = sum of the reaches of its pieces (weight cap, torque reserve, ...)
# and the job fits when h_S(n) <= h_Z(n) on every face.  Every rotor has its own limits, so mixed rotors,
# one-way motors with an idle thrust, and a stopped motor are all the same formula.

_SUBSET_CACHE = {}


def _generator_subsets(n, k=5):
    key = (n, k)
    if key not in _SUBSET_CACHE:
        _SUBSET_CACHE[key] = np.array(list(combinations(range(n), k)), dtype=np.int64)
    return _SUBSET_CACHE[key]


@njit(cache=True)
def _face_normals(G, subsets):
    """
    For every group of 5 rotor columns: the unit direction perpendicular to all five (the normal of a
    possible face).  Gaussian elimination with full pivoting on the 5 x 6 block, then back-substitution.
    Groups that span fewer than 5 dimensions are skipped.  Returns (normals, how many were kept).
    """
    C = subsets.shape[0]
    out = np.empty((C, 6))
    A = np.empty((5, 6))
    perm = np.empty(6, dtype=np.int64)
    z = np.empty(6)
    count = 0
    for c in range(C):
        for i in range(5):
            col = subsets[c, i]
            for j in range(6):
                A[i, j] = G[j, col]
        for j in range(6):
            perm[j] = j
        ok = True
        first = 0.0
        for k in range(5):
            best = -1.0
            bi = k
            bj = k
            for i in range(k, 5):
                for j in range(k, 6):
                    v = abs(A[i, j])
                    if v > best:
                        best = v
                        bi = i
                        bj = j
            if k == 0:
                first = best
            if best <= 1e-9 * first or best == 0.0:
                ok = False
                break
            if bi != k:
                for j in range(6):
                    t = A[k, j]
                    A[k, j] = A[bi, j]
                    A[bi, j] = t
            if bj != k:
                for i in range(5):
                    t = A[i, k]
                    A[i, k] = A[i, bj]
                    A[i, bj] = t
                tp = perm[k]
                perm[k] = perm[bj]
                perm[bj] = tp
            for i in range(k + 1, 5):
                f = A[i, k] / A[k, k]
                if f != 0.0:
                    for j in range(k, 6):
                        A[i, j] -= f * A[k, j]
        if not ok:
            continue
        z[5] = 1.0
        for k in range(4, -1, -1):
            acc = 0.0
            for j in range(k + 1, 6):
                acc += A[k, j] * z[j]
            z[k] = -acc / A[k, k]
        nrm = 0.0
        for j in range(6):
            nrm += z[j] * z[j]
        nrm = np.sqrt(nrm)
        if not (nrm > 0.0) or not np.isfinite(nrm):
            continue
        for j in range(6):
            out[count, perm[j]] = z[j] / nrm
        count += 1
    return out, count


def build_faces_svd(G):
    """Original (version 3.0) face directions through one SVD per group; kept for the checks."""
    n = G.shape[1]
    if n < 6 or not np.all(np.isfinite(G)) or np.linalg.matrix_rank(G) < 6:
        return None
    S = np.transpose(G[:, _generator_subsets(n, 5)], (1, 2, 0))      # (C, 5, 6): 5 rotor columns per row block
    _, sv, Vt = np.linalg.svd(S)
    keep = sv[:, -1] > 1e-9 * sv[:, 0]                                # skip subsets that span < 5 dimensions
    normals = Vt[keep, -1, :]
    if normals.shape[0] == 0:
        return None
    normals = np.vstack((normals, -normals))
    return normals, normals @ G


def build_faces(G):
    """Candidate face directions of the reachable shape (both signs) and their products with the rotor columns."""
    n = G.shape[1]
    if n < 6 or not np.all(np.isfinite(G)) or np.linalg.matrix_rank(G) < 6:
        return None
    normals, count = _face_normals(np.ascontiguousarray(G), _generator_subsets(n, 5))
    if count == 0:
        return None
    normals = normals[:count]
    normals = np.vstack((normals, -normals))
    return normals, normals @ G


def reach(a, t_fwd, t_rev):
    """h_Z for every face direction.  t_rev is the reverse reach (= -lower thrust limit), per rotor or one number."""
    return (t_fwd * np.maximum(a, 0.0) + t_rev * np.maximum(-a, 0.0)).sum(axis=1)


def cap_support(V, up, cap):
    """max of V.d over unit vectors d within the angle `cap` of `up` (rows of V).  cap = pi gives |V|."""
    nrm = np.linalg.norm(V, axis=1)
    if cap >= np.pi - 1e-12:
        return nrm
    psi = np.arccos(np.clip((V @ up) / np.where(nrm > 1e-300, nrm, 1.0), -1.0, 1.0))
    return nrm * np.cos(np.maximum(0.0, psi - cap))


def polar_range(V, up, cap):
    """
    |V| and the range [lo, hi] of angles that a unit vector d within `cap` of `up` can make with each row of V.
    """
    nrm = np.linalg.norm(V, axis=1)
    if cap >= np.pi - 1e-12:
        return nrm, np.zeros_like(nrm), np.full_like(nrm, np.pi)
    psi = np.arccos(np.clip((V @ up) / np.where(nrm > 1e-300, nrm, 1.0), -1.0, 1.0))
    return nrm, np.maximum(0.0, psi - cap), np.minimum(np.pi, psi + cap)


# Weight and side force together (version 3.6).  The side force is horizontal, so it is always at a right angle to
# the thrust that carries the weight.  On a face whose force part is n_F, at an angle psi to the weight-carrying
# direction d, the best horizontal direction gives sin(psi), so the reach of both together is
#     |n_F| * max over the allowed psi of  W cos(psi) + S sin(psi)
# (up to 3.5 the two were added as if they could point the same way, which asked for more than the job needs).
def force_need(nrm, lo, hi, W, S):
    """Reach of 'hold the weight W and push sideways with S, every horizontal direction' on each face (exact)."""
    psi = np.clip(np.arctan2(S, W), lo, hi)
    return nrm * (W * np.cos(psi) + S * np.sin(psi))


def _weight_limits(nrm, lo, hi, S, b):
    """
    For each face with budget b [N, already divided by |n_F|]: the largest and the smallest weight W with
    W cos(psi) + S sin(psi) <= b for all psi in [lo, hi], and whether W = anything can satisfy psi = 90 deg.
    """
    crit = np.arcsin(np.clip(S / np.where(b > 1e-300, b, 1e-300), -1.0, 1.0))   # least room for weight
    top, bottom = np.full_like(nrm, np.inf), np.zeros_like(nrm)
    for psi in (lo, hi, np.clip(crit, lo, hi)):
        cs = np.cos(psi)
        w = (b - S * np.sin(psi)) / np.where(np.abs(cs) > 1e-7, cs, 1.0)
        top = np.where(cs > 1e-7, np.minimum(top, w), top)
        bottom = np.where(cs < -1e-7, np.maximum(bottom, w), bottom)
    level = (lo <= np.pi / 2.0 + 1e-7) & (hi >= np.pi / 2.0 - 1e-7)
    return top, bottom, ~level | (b >= S - 1e-9)


def _side_limit(lo, hi, W, b):
    """For each face with budget b: the largest S with W cos(psi) + S sin(psi) <= b for all psi in [lo, hi]."""
    crit = np.arccos(np.clip(W / np.where(b > 1e-300, b, 1e-300), -1.0, 1.0))
    out = np.full_like(lo, np.inf)
    for psi in (lo, hi, np.clip(crit, lo, hi)):
        sn = np.sin(psi)
        out = np.where(sn > 1e-9, np.minimum(out, (b - W * np.cos(psi)) / np.where(sn > 1e-9, sn, 1.0)), out)
    return out


@njit(cache=True)
def _push_and_side(A, B, up, cap):
    """
    max of A.d + B.e over unit d within `cap` of `up` and unit e at a right angle to d, for vectors A and B that need
    not be parallel (weight + payload moment against the side force).  Without a cap it is sigma_1 + sigma_2 of the
    3 x 2 matrix [A B]; with one, the best d is that same maximizer if it lies inside the cap, else on its edge.
    """
    AA, BB, AB = dot3(A, A), dot3(B, B), dot3(A, B)
    cx = cross3(A, B)
    det = np.sqrt(dot3(cx, cx))
    best = np.sqrt(max(AA + BB + 2.0 * det, 0.0))
    if cap >= np.pi - 1e-12:
        return best
    # the free maximizer: first column of the polar factor M (M^T M)^(-1/2)
    if det > 1e-12 * max(AA + BB, 1e-300):
        # (M^T M)^(1/2) = (M^T M + det I) / best ; its inverse times M^T gives d = (A (BB + det) - B AB) / (det best)
        d = (A * (BB + det) - B * AB) / (det * best)
        if dot3(d, up) >= np.cos(cap) * np.sqrt(dot3(d, d)):
            return best
    elif AA + BB > 0.0:                          # A and B parallel: d is any unit vector at the right angle to them
        L = A if AA >= BB else B
        ln = np.sqrt(dot3(L, L))
        sb = np.sqrt(BB)
        wa = np.sqrt(AA) * (1.0 if dot3(A, L) >= 0.0 else -1.0)
        psi0 = np.arccos(min(1.0, max(-1.0, dot3(L, up) / ln)))
        psi = min(max(np.arctan2(sb, wa), max(0.0, psi0 - cap)), min(np.pi, psi0 + cap))
        return wa * np.cos(psi) + sb * np.sin(psi)
    else:
        return 0.0
    h = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = cross3(up, h)
    e1 = e1 / np.sqrt(dot3(e1, e1))
    e2 = cross3(up, e1)
    sc, cc = np.sin(cap), np.cos(cap)
    a0, a1, a2 = cc * dot3(A, up), sc * dot3(A, e1), sc * dot3(A, e2)
    b0, b1, b2 = cc * dot3(B, up), sc * dot3(B, e1), sc * dot3(B, e2)
    n = 24
    vals = np.empty(n)
    for k in range(n):
        t = 2.0 * np.pi * k / n
        c, s = np.cos(t), np.sin(t)
        p = b0 + b1 * c + b2 * s
        vals[k] = a0 + a1 * c + a2 * s + np.sqrt(max(BB - p * p, 0.0))
    top = -np.inf
    g = 0.6180339887498949
    for k in range(n):
        if vals[k] < vals[k - 1] or vals[k] < vals[(k + 1) % n]:
            continue
        lo, hi = 2.0 * np.pi * (k - 1) / n, 2.0 * np.pi * (k + 1) / n
        for _ in range(32):                      # golden section inside the bracket
            t1, t2 = hi - g * (hi - lo), lo + g * (hi - lo)
            p1, p2 = b0 + b1 * np.cos(t1) + b2 * np.sin(t1), b0 + b1 * np.cos(t2) + b2 * np.sin(t2)
            f1 = a0 + a1 * np.cos(t1) + a2 * np.sin(t1) + np.sqrt(max(BB - p1 * p1, 0.0))
            f2 = a0 + a1 * np.cos(t2) + a2 * np.sin(t2) + np.sqrt(max(BB - p2 * p2, 0.0))
            if f1 > f2:
                hi = t2
            else:
                lo = t1
        top = max(top, f1, f2)
    return top


@njit(cache=True)
def _push_and_side_rows(A, B, up, cap):
    out = np.empty(A.shape[0])
    for i in range(A.shape[0]):
        out[i] = _push_and_side(A[i], B[i], up, cap)
    return out


class Job:
    """
    What the drone has to do, seen from every face direction: the weight in every allowed attitude, a side force at a
    right angle to it, and the torque reserve.
      nF, lo, hi   |n_F| and the angles the weight-carrying thrust can make with n_F
      c            weight piece per newton of weight (without side force)
      h_tau        torque reserve (shared budget = octahedron, or all three axes at once = box)
      side         side force [N] that is part of the job (hover_check.side_force_reserve)
    """

    def __init__(self, normals, tr, tr_mode, cap, up, side):
        self.normals, self.cap, self.up, self.side = normals, cap, up, float(side)
        self.nF_vec = normals[:, :3]
        self.nF, self.lo, self.hi = polar_range(self.nF_vec, up, cap)
        if tr_mode == "all_axes":
            self.h_tau = (np.abs(normals[:, 3:]) * tr).sum(axis=1)
        else:
            self.h_tau = np.max(np.abs(normals[:, 3:]) * tr, axis=1)
        self.c = self.nF * np.cos(self.lo)

    def force(self, weight_req, weight_light=None, side=None):
        """Reach of weight + side force on every face (without the torque); the worst weight between the two given."""
        S = self.side if side is None else side
        if S <= 0.0:
            return _weight_piece(self.c, weight_req, weight_light)
        need = force_need(self.nF, self.lo, self.hi, weight_req, S)
        if weight_light is not None and weight_light < weight_req:
            need = np.maximum(need, force_need(self.nF, self.lo, self.hi, weight_light, S))
        return need


def fit_job(h_Z, job, weight_req, weight_light=None):
    """
    Does the job (weight_req in every allowed attitude + side force + torque reserve) fit inside the reachable shape?
    weight_light (below weight_req) asks for the same job at every weight from weight_light up to
    weight_req: with one-way motors a LIGHTER drone can be the harder case, because the weight is what
    lets the motors be throttled down to steer.
        safety_factor  the whole job fits this many times over (>= 1 means it is met)
        min_force      largest weight [N] that can be held while keeping the full reserves
        torque_ok      the reserves fit on the faces that the weight does not touch
        deficit        [N] missing on faces the scale factor cannot see (only with idling one-way motors)
        min_weight     smallest weight [N] the drone needs to keep its reserves (0 for reversible motors)
    """
    h_tau, c = job.h_tau, job.c
    h_H = job.force(weight_req, weight_light) + h_tau
    active = h_H > 1e-12
    factor_rows = h_Z[active] / h_H[active]
    s_star = float(np.min(factor_rows)) if np.any(active) else float("inf")
    if job.side <= 0.0:
        flat = np.abs(c) <= 1e-7
        torque_ok = bool(np.all(h_Z[flat] >= h_tau[flat] - 1e-9))
        rows = c > 1e-7
        force_rows = (h_Z[rows] - h_tau[rows]) / c[rows]
        r_star = float(np.min(force_rows)) if np.any(rows) else 0.0
        neg = c < -1e-7
        min_weight = float(max(0.0, np.max((h_tau[neg] - h_Z[neg]) / (-c[neg])))) if np.any(neg) else 0.0
    else:
        push = job.nF > 1e-7
        torque_ok = bool(np.all(h_Z[~push] >= h_tau[~push] - 1e-9))
        r_star, min_weight, force_rows = 0.0, 0.0, np.zeros(0)
        if np.any(push):
            nF = job.nF[push]
            top, bottom, level = _weight_limits(nF, job.lo[push], job.hi[push], job.side, (h_Z - h_tau)[push] / nF)
            torque_ok = torque_ok and bool(np.all(level))
            r_star, min_weight, force_rows = float(np.min(top)), float(np.max(bottom)), top[np.isfinite(top)]
    if not torque_ok:
        r_star = min(r_star, 0.0)
    quiet = ~active
    deficit = float(max(0.0, np.max(h_H[quiet] - h_Z[quiet]))) if np.any(quiet) else 0.0
    return dict(safety_factor=s_star, min_force=r_star, torque_ok=torque_ok, deficit=deficit, min_weight=min_weight,
                factor_rows=factor_rows, force_rows=force_rows)


def thrust_headroom(a_faces, tab, job, weight, weight_light=None):
    """
    How strong the motors must be for the hover job at the real weight (margin 1): the smallest factor s so that the job
    still fits when every motor reaches only s x its max thrust (idle thrust unchanged).  Exact: on every face the reach
    is s x (what the limits give) + (what idling motors give).  0.80 = the job survives motors 20% weaker than planned.
    """
    idle = np.maximum(tab.t_lo, 0.0)
    strong = reach(a_faces, tab.t_fwd, np.maximum(tab.t_rev_eff, 0.0))
    fixed = -(idle * np.maximum(-a_faces, 0.0)).sum(axis=1)
    need = job.force(weight, weight_light) + job.h_tau - fixed
    rows = need > 1e-9
    if np.any(rows & (strong <= 1e-12)):
        return float("inf")
    return float(np.max(need[rows] / strong[rows])) if np.any(rows) else 0.0


def simple_split_fit(G, tab, weight_req, weight_light=None):
    """
    The hover job when the flight controller splits every command with the plain least-squares table (allocation_matrix
    in the results, the mixer table) and nothing else.  Then each thrust is one row of that table times the command, and
    the commands that keep all thrusts inside their limits form a shape whose faces are exactly those rows.
    """
    P = np.linalg.pinv(G)
    rows = np.vstack((P, -P))
    limits = np.concatenate((tab.t_fwd, tab.t_rev_eff))
    job = Job(rows, TORQUE_RESERVE, TORQUE_MODE, ATT_CAP, UP_AXIS, SIDE_RESERVE)
    fit = fit_job(limits, job, weight_req, weight_light)
    shortfall, ok = job_shortfall(fit, weight_req)
    return dict(safety_factor=reported_factor(fit, shortfall, ok), min_force=max(0.0, fit["min_force"]))


def job_shortfall(fit, weight_req):
    """0 when the job is met, up to 1 (and beyond) when nothing of it is; and the pass/fail flag."""
    shortfall = max(0.0, 1.0 - fit["safety_factor"])
    if not fit["torque_ok"]:
        shortfall = max(shortfall, 1.0)
    if fit["deficit"] > 1e-9:
        shortfall = max(shortfall, min(1.0, fit["deficit"] / max(weight_req, 1e-9)))
    ok = fit["torque_ok"] and fit["safety_factor"] >= 1.0 - 1e-9 and fit["deficit"] <= 1e-9
    return shortfall, ok


def reported_factor(fit, shortfall, ok):
    """
    Safety factor for reports.  The scale factor only sees faces that the job pushes against; when the job
    fails on another face (possible with one-way motors) it could read >= 1 for a failed job.  In that case
    report a number below 1 instead, so 'factor >= 1' always means 'job met'.
    """
    sf = fit["safety_factor"]
    if ok or sf < 1.0:
        return sf
    return max(0.0, 1.0 - shortfall)


def hover_capability(A_F, A_M, total_mass, t_fwd=None, t_rev=None, torque_reserve=None,
                     gravity=None, margin=None, cap=None, up=None, tr_mode=None, side=None):
    """
    EXACT check that the drone can hover in every allowed attitude (every gravity direction within
    `cap` of straight down, not a sample) while still being able to steer with the torque reserve.

    The thrusts T in [T_lo, T_fwd] (per rotor) create the set of reachable wrenches Z = {[A_F; A_M] T},
    a zonotope in 6-D.  Hovering over the attitude cap with steering means the set
        H = {force of size m*g*margin in any direction within cap of up} x {torque reserve}
    must lie inside Z (see the notes at the top of this section).  cap = pi is every attitude.
    t_rev is the reverse reach per rotor: +T_rev for reversible motors, -idle thrust for one-way motors.
    Returns the dict of fit_job (safety_factor, min_force, torque_ok, ...).
    """
    n = A_F.shape[1]
    tab = rotor_table(n) if (t_fwd is None or t_rev is None) else None
    t_fwd = tab.t_fwd if t_fwd is None else t_fwd
    t_rev = tab.t_rev_eff if t_rev is None else t_rev
    tr = TORQUE_RESERVE if torque_reserve is None else np.asarray(torque_reserve, float)
    gravity = GRAVITY if gravity is None else gravity
    margin = WEIGHT_MARGIN if margin is None else margin
    cap = ATT_CAP if cap is None else cap
    up = UP_AXIS if up is None else np.asarray(up, float)
    tr_mode = TORQUE_MODE if tr_mode is None else tr_mode
    side = SIDE_RESERVE if side is None else side

    G = np.vstack((A_F, A_M))
    faces = build_faces(G)
    if faces is None:
        return dict(safety_factor=0.0, min_force=0.0, torque_ok=False, deficit=0.0, min_weight=0.0)
    normals, a = faces
    h_Z = reach(a, t_fwd, t_rev)
    return fit_job(h_Z, Job(normals, tr, tr_mode, cap, up, side), total_mass * gravity * margin)


def smallest(values, beta=None):
    """
    The smallest entry; with beta, a smooth stand-in for it (soft minimum, never above the real one; the larger beta,
    the closer).  The refinement uses the stand-in: the real minimum has a kink wherever two faces are equally weak.
    """
    if len(values) == 0:
        return 0.0
    m = float(np.min(values))
    if beta is None or not np.isfinite(m):
        return m
    return m - float(np.log(np.sum(np.exp(-beta * (values - m))))) / beta


def payload_rows(h_Z, job, base_mass, lever, grav_req):
    """
    For every face: the largest point mass [kg] that can be added at `lever` (its position relative to the centre of
    mass) before the hover job no longer fits there.  The payload adds weight AND shifts the centre of mass; both are
    exact here: on each face the weight piece becomes g * cap_support((m + m_p) n_F + m_p (n_M x lever)).
    The need on a face is a convex function of the payload that fits at 0, so bisection finds its one crossing.
    """
    shift = np.cross(job.normals[:, 3:], lever)
    budget = h_Z - job.h_tau + 1e-9
    side = job.side * job.nF_vec

    def fits(mp, sel):
        V = grav_req * ((base_mass + mp)[:, None] * job.nF_vec[sel] + mp[:, None] * shift[sel])
        if job.side > 0.0:
            need = _push_and_side_rows(np.ascontiguousarray(V), np.ascontiguousarray(side[sel]), job.up, job.cap)
        else:
            need = cap_support(V, job.up, job.cap)
        return need <= budget[sel]

    n = len(budget)
    every = np.arange(n)
    ok = fits(np.zeros(n), every)
    lo, hi = np.zeros(n), np.full(n, max(0.05, 0.25 * base_mass))
    grow = every[ok]
    while len(grow) and hi[grow[0]] < 1e4 * max(base_mass, 1.0):     # double until it no longer fits
        good = fits(hi[grow], grow)
        lo[grow] = np.where(good, hi[grow], lo[grow])
        hi[grow] = np.where(good, 2.0 * hi[grow], hi[grow])
        grow = grow[good]
        if len(grow) < np.sum(ok):                                   # a face has its limit: the others only matter
            break                                                    # below it (their hi is a lower bound)
    top = float(np.min(hi[ok])) if np.any(ok) else 0.0
    sel = every[ok]
    hi[sel] = np.minimum(hi[sel], 2.0 * top)
    lo[sel] = np.minimum(lo[sel], hi[sel])
    for _ in range(45):
        mid = 0.5 * (lo[sel] + hi[sel])
        good = fits(mid, sel)
        lo[sel] = np.where(good, mid, lo[sel])
        hi[sel] = np.where(good, hi[sel], mid)
    return np.where(ok, lo, 0.0)


def side_force_rows(h_Z, job, weight_req, weight_light=None):
    """
    For every face: the largest sideways force [N], in any horizontal direction, while hovering with the torque
    reserve.  weight_light: also at every weight down to this one (faces on which weight helps use the light value).
    """
    push = job.nF > 1e-9
    b = (h_Z - job.h_tau)[push] / job.nF[push]
    out = _side_limit(job.lo[push], job.hi[push], weight_req, b)
    if weight_light is not None and weight_light < weight_req:
        out = np.minimum(out, _side_limit(job.lo[push], job.hi[push], weight_light, b))
    return out[np.isfinite(out)]


def _weight_piece(c, weight_req, weight_light=None):
    """Reach the weight takes on each face; with weight_light, the worst weight between the two (see fit_job)."""
    if weight_light is None or weight_light >= weight_req:
        return weight_req * c
    return np.where(c >= 0.0, weight_req, weight_light) * c


def angular_accel_rows(h_Z, job, weight_req, J, weight_light=None):
    """
    For every face: the largest angular acceleration [rad/s^2] about ANY axis while hovering at every allowed attitude.
    It takes the place of the torque reserve (the side-force reserve is kept).  At hover the torque for an angular
    acceleration alpha is J alpha (no gyroscopic term), so the piece on face n is |alpha| * |J n_M| (J symmetric).
    """
    unit = np.linalg.norm(job.normals[:, 3:] @ J, axis=1)
    rows = unit > 1e-12
    free = h_Z - job.force(weight_req, weight_light)
    return free[rows] / unit[rows]


def contact_force_rows(h_Z, job, weight_req, w_contact, weight_light=None):
    """
    For every face: the largest force [N] a tool can press along goal.contact_direction at goal.contact_point while
    the drone hovers at every allowed attitude and keeps its torque and side-force reserves.  w_contact is the wrench
    the rotors must add per newton of contact force: the force along the direction plus its moment about the centre of
    mass.  Faces that the contact does not push against only need the hover job itself (checked by the caller).
    """
    k = job.normals @ w_contact
    rows = k > 1e-12
    free = h_Z - job.force(weight_req, weight_light) - job.h_tau
    return free[rows] / k[rows]


def tilt_rows(h_Z, job, weight_req, weight_light=None, steps=30):
    """
    For every face: the largest tilt from upright [rad] up to which the whole hover job (weight, torque reserve,
    side-force reserve) still fits there.  A wider cap only ever asks for more, so bisection finds the edge
    (30 steps: about 3e-9 rad).  0 if not even upright works.
    """
    nrm = job.nF
    psi = np.arccos(np.clip((job.nF_vec @ job.up) / np.where(nrm > 1e-300, nrm, 1.0), -1.0, 1.0))
    room = h_Z + 1e-9 * max(1.0, float(np.max(np.abs(h_Z)))) - job.h_tau

    def fits(cap):
        lo_, hi_ = np.maximum(0.0, psi - cap), np.minimum(np.pi, psi + cap)
        if job.side > 0.0:
            need = force_need(nrm, lo_, hi_, weight_req, job.side)
            if weight_light is not None and weight_light < weight_req:
                need = np.maximum(need, force_need(nrm, lo_, hi_, weight_light, job.side))
        else:
            need = _weight_piece(nrm * np.cos(lo_), weight_req, weight_light)
        return need <= room

    n = len(nrm)
    upright, always = fits(np.zeros(n)), fits(np.full(n, np.pi))
    lo, hi = np.zeros(n), np.full(n, np.pi)
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        good = fits(mid)
        lo, hi = np.where(good, mid, lo), np.where(good, hi, mid)
    return np.where(always, np.pi, np.where(upright, lo, 0.0))


def motor_out_analysis(G, normals, a, t_fwd, t_rev, total_mass, cap=None, tr_scale=None, margin=None, beta=None):
    """
    Stops each motor in turn (thrust fixed at 0) and repeats the exact hover test on the remaining ones.
    A stopped motor only removes its own term from the reach of every face, so this costs almost nothing.
    With hover_check.min_weight_factor below 1 the lighter drone must pass too (version 3.6).  The side-force reserve is
    not part of this job.
    Returns per-rotor safety factors, whether full 6-D control is kept, and the worst-case shortfall.  beta: also a
    smooth stand-in for the worst factor (see smallest), for the refinement.
    """
    cap = FAIL_CAP if cap is None else cap
    tr_scale = FAIL_TR_SCALE if tr_scale is None else tr_scale
    margin = FAIL_MARGIN if margin is None else margin
    n = G.shape[1]
    contrib = t_fwd * np.maximum(a, 0.0) + t_rev * np.maximum(-a, 0.0)
    h_Z = contrib.sum(axis=1)
    job = Job(normals, TORQUE_RESERVE * tr_scale, TORQUE_MODE, cap, UP_AXIS, 0.0)
    weight_req = total_mass * GRAVITY * margin
    weight_light = None if MIN_WEIGHT_FACTOR >= 1.0 else total_mass * GRAVITY * MIN_WEIGHT_FACTOR
    factors, controls, worst, rows = [], [], 0.0, []
    ranks = np.linalg.matrix_rank(np.stack([np.delete(G, k, axis=1) for k in range(n)]))   # all N cases in one call
    for k in range(n):
        full = bool(ranks[k] == 6)
        fit = fit_job(h_Z - contrib[:, k], job, weight_req, weight_light)
        rows.append(fit["factor_rows"])
        shortfall, ok = job_shortfall(fit, weight_req)
        if not full:
            shortfall, ok = max(shortfall, 1.0), False
        factors.append(reported_factor(fit, shortfall, ok) if full else 0.0)
        controls.append(full)
        worst = max(worst, shortfall)
    out = dict(safety_factors=factors, full_control=controls, shortfall=worst,
               ok=worst <= 1e-9, worst_rotor=int(np.argmin(factors)), worst_factor=float(np.min(factors)))
    if beta is not None:
        out["smooth_factor"] = smallest(np.concatenate(rows), beta)
    return out


# =============================================================================
# 3c. Hover power (momentum theory or PyThrust's fitted curves) and flight time
# =============================================================================
@njit(cache=True)
def _power_newton(T0, Z, t_lo, t_hi, k_fwd, k_rev, y0, eps, hp):
    """
    Barrier-Newton solver for   min sum_i k_i * ((T_i^2 + eps)^h_i - eps^h_i)   with  T = T0 + Z y  inside
    the thrust limits (h_i = p_i / 2: half the power-curve exponent, 0.75 for momentum theory).  The problem has
    only N-6 unknowns and is convex (p_i > 1), so a few Newton steps per barrier level are enough.  y0 must be
    strictly inside the limits.  Returns (y, converged).
    """
    n, m = Z.shape
    y = y0.copy()
    T = T0 + Z @ y
    for i in range(n):
        if not (T[i] > t_lo[i] and T[i] < t_hi[i]):
            return y, False
    eh = np.empty(n)
    for i in range(n):
        eh[i] = eps ** hp[i]
    f0 = 0.0
    for i in range(n):
        k = k_fwd[i] if T[i] >= 0.0 else k_rev[i]
        f0 += k * ((T[i] * T[i] + eps) ** hp[i] - eh[i])
    scale_f = max(f0, 1e-9)
    t = 2.0 * n / scale_f                # barrier weight: the gap to the optimum is 2n / t
    t_end = 2.0 * n / (1e-10 * scale_f)
    g = np.empty(m)
    Hm = np.empty((m, m))
    w = np.empty(n)
    q = np.empty(n)
    ok = True
    while True:
        for _ in range(60):
            # value, gradient and Hessian of  t*f + barrier  in thrust space
            val = 0.0
            for i in range(n):
                k = k_fwd[i] if T[i] >= 0.0 else k_rev[i]
                a = T[i] * T[i] + eps
                s_lo = T[i] - t_lo[i]
                s_hi = t_hi[i] - T[i]
                h = hp[i]
                val += t * k * (a ** h - eh[i]) - np.log(s_lo) - np.log(s_hi)
                q[i] = t * k * (2.0 * h) * T[i] * a ** (h - 1.0) - 1.0 / s_lo + 1.0 / s_hi
                w[i] = (t * k * (2.0 * h) * a ** (h - 2.0) * ((2.0 * h - 1.0) * T[i] * T[i] + eps)
                        + 1.0 / (s_lo * s_lo) + 1.0 / (s_hi * s_hi))
            for a_ in range(m):
                acc = 0.0
                for i in range(n):
                    acc += Z[i, a_] * q[i]
                g[a_] = acc
                for b_ in range(a_, m):
                    acc2 = 0.0
                    for i in range(n):
                        acc2 += Z[i, a_] * w[i] * Z[i, b_]
                    Hm[a_, b_] = acc2
                    Hm[b_, a_] = acc2
            d = np.linalg.solve(Hm, -g)
            dec = 0.0
            for a_ in range(m):
                dec -= g[a_] * d[a_]
            if not np.isfinite(dec):
                return y, False
            if dec < 1e-12 * max(1.0, abs(val)):
                break
            dT = Z @ d
            # longest step that stays inside the limits, then backtrack until the value drops
            step = 1.0
            for i in range(n):
                if dT[i] < 0.0:
                    step = min(step, 0.99 * (t_lo[i] - T[i]) / dT[i])
                elif dT[i] > 0.0:
                    step = min(step, 0.99 * (t_hi[i] - T[i]) / dT[i])
            moved = False
            for _ls in range(40):
                val_new = 0.0
                for i in range(n):
                    Ti = T[i] + step * dT[i]
                    k = k_fwd[i] if Ti >= 0.0 else k_rev[i]
                    val_new += t * k * ((Ti * Ti + eps) ** hp[i] - eh[i]) - np.log(Ti - t_lo[i]) - np.log(t_hi[i] - Ti)
                if val_new <= val - 0.25 * step * dec:
                    moved = True
                    break
                step *= 0.5
            if not moved:
                break
            y = y + step * d
            T = T0 + Z @ y
        if t >= t_end:
            break
        t = min(t * 30.0, t_end)
    for i in range(n):
        if not (T[i] >= t_lo[i] and T[i] <= t_hi[i]):
            ok = False
    return y, ok


def min_power_split(G, w, t_lo, t_hi, k_fwd, k_rev, solver="newton", p_pow=None, offset=0.0):
    """
    Thrusts that produce the wrench w with the least electrical power  P = offset + sum_i k_i |T_i|^p_i
    (momentum theory: p = 1.5, k_i from disc area, figure of merit and motor efficiency; with propulsion data
    k_i, p_i and the thrust-independent offset come from PyThrust; reverse thrust costs more).
    The thrusts giving one wrench leave N-6 free numbers, so this is a tiny smooth convex problem.
    Returns (T, power) or (None, inf) when the wrench cannot be produced within the limits.
    solver: "newton" (compiled barrier method, default) or "slsqp" (the version 3.0 route, kept for the checks).
    """
    rows, n = G.shape            # 6 rows (a whole wrench), or 4 from attitude.py (force along one line, and the torque)
    pp = np.full(n, 1.5) if p_pow is None else np.asarray(p_pow, dtype=float)
    hp = np.ascontiguousarray(pp / 2.0)
    T0 = np.linalg.lstsq(G, w, rcond=None)[0]
    scale = float(max(1.0, np.max(np.abs(t_hi)), np.max(np.abs(t_lo))))
    tol = 1e-7 * scale

    def power(T):
        return float(offset + np.sum(np.where(T >= 0.0, k_fwd, k_rev) * np.abs(T) ** pp))

    def inside(T):
        return bool(np.all(T >= t_lo - tol) and np.all(T <= t_hi + tol))

    if np.max(np.abs(G @ T0 - w)) > 1e-6 * max(1.0, float(np.max(np.abs(w)))):
        return None, float("inf")
    if n == rows:
        return (T0, power(T0)) if inside(T0) else (None, float("inf"))

    Z = np.ascontiguousarray(np.linalg.svd(G)[2][rows:].T)   # null space: moves that do not change the wrench
    m = Z.shape[1]
    y0 = np.zeros(m)
    margin0 = float(min(np.min(T0 - t_lo), np.min(t_hi - T0)))
    if margin0 <= 1e-6 * scale:
        # T0 is outside (or on the edge of) the limits: find the most central feasible split to start from
        cost = np.zeros(m + 1)
        cost[-1] = -1.0
        A_ub = np.vstack((np.hstack((-Z, np.ones((n, 1)))), np.hstack((Z, np.ones((n, 1))))))
        b_ub = np.concatenate((T0 - t_lo, t_hi - T0))
        res = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * m + [(None, scale)], method="highs")
        if not res.success or res.x[-1] < -tol:
            return None, float("inf")
        y0 = res.x[:m]
        margin0 = float(res.x[-1])

    eps = (1e-4 * scale) ** 2
    if solver == "newton" and margin0 > 1e-9 * scale:
        y, ok = _power_newton(np.ascontiguousarray(T0), Z, t_lo, t_hi, k_fwd, k_rev, y0, eps, hp)
        if ok:
            T = np.clip(T0 + Z @ y, t_lo, t_hi)
            return T, power(T)

    # general route (also used when the limits leave no room for an interior start)
    eh = eps ** hp      # subtracted so that forward and reverse branches meet at exactly 0 for T = 0

    def f(y):
        T = T0 + Z @ y
        return float(np.sum(np.where(T >= 0.0, k_fwd, k_rev) * ((T * T + eps) ** hp - eh)))

    def grad(y):
        T = T0 + Z @ y
        return Z.T @ (np.where(T >= 0.0, k_fwd, k_rev) * pp * T * (T * T + eps) ** (hp - 1.0))

    cons = [{"type": "ineq",
             "fun": lambda y: np.concatenate((T0 + Z @ y - t_lo, t_hi - T0 - Z @ y)),
             "jac": lambda y: np.vstack((Z, -Z))}]
    res = minimize(f, y0, jac=grad, constraints=cons, method="SLSQP", options={"maxiter": 200, "ftol": 1e-10})
    T = T0 + Z @ res.x
    if not inside(T):
        T = T0 + Z @ y0
        if not inside(T):
            return None, float("inf")
    T = np.clip(T, t_lo, t_hi)
    return T, power(T)


def hover_attitudes():
    """Thrust directions (body frame) used for the power numbers: upright only for upright drones, up to 6 axes otherwise."""
    if ATT_CAP < np.pi / 2.0 - 1e-9:
        return [UP_AXIS]
    helper = np.array([0.0, 1.0, 0.0]) if abs(UP_AXIS[1]) < 0.9 else np.array([-1.0, 0.0, 0.0])
    e1 = np.cross(helper, UP_AXIS)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(UP_AXIS, e1)
    dirs = [UP_AXIS, e1, -e1, e2, -e2]
    if ATT_CAP >= np.pi - 1e-9:
        dirs.append(-UP_AXIS)
    return dirs


def hover_operating_points(tab, thrusts):
    """
    Version 3.4: throttle, rpm and current of each rotor at the given thrusts (from PyThrust's sampled curve of its
    type), and the battery current and C-rate at their total power.  None without propulsion data.
    """
    if PROPULSION is None:
        return None
    rows, total = [], 0.0
    for i, nm in enumerate(tab.names):
        d = ROTOR_TYPES[nm]["derived"]
        T = float(thrusts[i])
        row = dict(rotor=i + 1, type=nm, thrust_N=T, throttle=None, rpm=None, current_A=None, current_limit_A=None)
        if d is not None and d["curve"] and T >= 0.0:      # the curve is forward thrust: no numbers for a reversed rotor
            c = d["curve"]
            Ts = np.array([p["thrust"] for p in c])
            Tq = float(np.clip(abs(T), Ts[0], Ts[-1]))
            row.update(throttle=float(np.interp(Tq, Ts, [p["throttle"] for p in c])),
                       rpm=float(np.interp(Tq, Ts, [p["rpm"] for p in c])),
                       current_A=float(np.interp(Tq, Ts, [p["current"] for p in c])),
                       current_limit_A=d["i_limit"])
        rows.append(row)
        k = tab.k_fwd[i] if T >= 0 else tab.k_rev[i]
        total += tab.c0_pow[i] + k * abs(T) ** tab.p_pow[i]
    total += AVIONICS_W
    amps = crate = None
    ft = PROPULSION["pack"].get("flight_table")
    if ft is not None:
        P = np.array(ft["power"])
        ok = [j for j, a in enumerate(ft["current"]) if a is not None]
        if ok and total <= P[ok[-1]]:
            amps = float(np.interp(total, P[ok], [ft["current"][j] for j in ok]))
            crate = float(np.interp(total, P[ok], [ft["c_rate"][j] for j in ok]))
    elif PROPULSION["pack"]["nominal_voltage"]:
        amps = total / PROPULSION["pack"]["nominal_voltage"]
    return dict(rotors=rows, battery_current_A=amps, c_rate=crate, power_W=total)


def flight_minutes(power_w):
    """Hover minutes at a constant electrical power (rotors + avionics): the battery model's table (version 3.4)
    when there is one, else usable Wh / power.  None when the battery is unknown."""
    if FLIGHT_TABLE is not None:
        from propulsion import flight_minutes_from_table
        return flight_minutes_from_table(FLIGHT_TABLE, power_w)
    if BATTERY_WH > 0 and power_w > FIXED_PACK_W:
        return 0.0                            # more than a fixed-voltage pack may deliver (battery.max_current)
    return (60.0 * BATTERY_WH * USABLE_FRACTION / power_w) if BATTERY_WH > 0 else None


def best_side(G, total_mass, tab, payload=0.0, lever=None, extra=()):
    """Version 3.9: the cheapest allowed hover attitude over ALL directions: (watts, thrust direction, thrusts) or None."""
    moment = None
    if payload > 0.0:                         # the payload's weight acts at lever: torque = share of the thrust x lever
        x, y, z = np.asarray(lever, dtype=float) * payload / (total_mass + payload)
        moment = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])

    def solve(A, b):
        return min_power_split(A, b, tab.t_lo, tab.t_fwd, tab.k_fwd, tab.k_rev, p_pow=tab.p_pow, offset=tab.power_offset)
    return best_attitude(solve, G, (total_mass + payload) * GRAVITY, tab.k_fwd, tab.k_rev, tab.p_pow, tab.t_lo, tab.t_fwd,
                         UP_AXIS, ATT_CAP, moment=moment, extra=extra)


def hover_power(G, total_mass, tab, payload=0.0, lever=None, full=True):
    """
    Electrical hover power [W].  "used" is the one that counts for flight time and efficiency: the cheapest side of a drone
    that can hover at any angle (power.hover_attitude: best), the average over the body axes (average, the rule up to 3.8), or
    upright for jobs with a tilt limit below 90 deg.
    payload [kg] at lever (relative to the centre of mass) adds its weight and the moment it makes.
    full=False leaves out what the search does not need (the body axes, when only the cheapest side counts).
    """
    on_best = HOVER_ATTITUDE == "best" and not UPRIGHT_JOB
    side = best_side(G, total_mass, tab, payload, lever) if on_best else None
    if on_best and side is None:
        return None
    if on_best and not full:
        return dict(used=side[0], direction=side[1], used_thrusts=side[2], flight_time_min=flight_minutes(side[0] + AVIONICS_W))
    powers, thrusts = [], []
    for d in hover_attitudes():
        if payload > 0.0:
            w = np.concatenate(((total_mass + payload) * GRAVITY * d, payload * GRAVITY * np.cross(lever, d)))
        else:
            w = np.concatenate((total_mass * GRAVITY * d, np.zeros(3)))
        T, P = min_power_split(G, w, tab.t_lo, tab.t_fwd, tab.k_fwd, tab.k_rev, p_pow=tab.p_pow,
                               offset=tab.power_offset)
        if T is None:
            return None
        powers.append(P)
        thrusts.append(T)
    powers = np.array(powers)
    mean = float(np.mean(powers))
    used = side[0] if on_best else mean
    flight = flight_minutes(used + AVIONICS_W)
    return dict(used=used, direction=side[1] if on_best else None, used_thrusts=side[2] if on_best else None,
                upright=float(powers[0]), mean=mean, worst=float(np.max(powers)), best=min(used, float(np.min(powers))),
                upright_thrusts=thrusts[0], thrusts=thrusts, flight_time_min=flight, attitudes=len(powers))


def hover_power_all_round(G, total_mass, tab, count=60):
    """
    Version 3.8.1, report only: hover power in many other directions than the one or few that the search is after.
    Upright jobs: leaning at the tilt limit, all the way round.
    Others: evenly spread directions inside the limit.  Returns (mean, worst) [W], or None if a direction cannot be held.
    """
    helper = np.array([0.0, 1.0, 0.0]) if abs(UP_AXIS[1]) < 0.9 else np.array([-1.0, 0.0, 0.0])
    e1 = np.cross(helper, UP_AXIS)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(UP_AXIS, e1)
    i = np.arange(count)
    turn = i * np.pi * (3.0 - np.sqrt(5.0))
    cos_t = np.full(count, np.cos(ATT_CAP)) if UPRIGHT_JOB else 1.0 - (1.0 - np.cos(ATT_CAP)) * (i + 0.5) / count
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t ** 2))
    powers = []
    for c, s, t in zip(cos_t, sin_t, turn):
        d = c * UP_AXIS + s * (np.cos(t) * e1 + np.sin(t) * e2)
        T, P = min_power_split(G, np.concatenate((total_mass * GRAVITY * d, np.zeros(3))), tab.t_lo, tab.t_fwd, tab.k_fwd,
                               tab.k_rev, p_pow=tab.p_pow, offset=tab.power_offset)
        if T is None:
            return None
        powers.append(P)
    return float(np.mean(powers)), float(np.max(powers))


def reference_power(tab, mass):
    """Least hover power of the same rotors all pointing straight up and sharing the weight (no limits): the ideal."""
    W = mass * GRAVITY
    p = tab.p_pow
    if np.all(p == 1.5):
        return float(W ** 1.5 / np.sqrt(np.sum(tab.k_fwd ** -2.0))) + tab.power_offset
    # general curves: equal marginal power k_i p_i T_i^(p_i - 1) = lam, sum T_i = W (bisection on lam)
    def thrusts(lam):
        return (lam / (tab.k_fwd * p)) ** (1.0 / (p - 1.0))
    lo, hi = 1e-12, 1.0
    while np.sum(thrusts(hi)) < W:
        hi *= 2.0
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if np.sum(thrusts(mid)) < W:
            lo = mid
        else:
            hi = mid
    T = thrusts(hi) * W / np.sum(thrusts(hi))
    return float(np.sum(tab.k_fwd * T ** p)) + tab.power_offset


_REF_FLIGHT = {}


def reference_flight(tab):
    """Hover minutes of the ideal (arm-free, straight-up) drone: the scale of goal 'flight_time'."""
    if tab.n not in _REF_FLIGHT:
        ref = flight_minutes(reference_power(tab, BOX_MASS_TOTAL + float(np.sum(tab.m_rotor))) + AVIONICS_W)
        _REF_FLIGHT[tab.n] = ref if ref else 1.0
    return _REF_FLIGHT[tab.n]


def payload_for_flight(G, total_mass, tab, lever, upper):
    """Largest payload in [0, upper] kg with which the drone still hovers for requirements.min_flight_time_min."""
    def spare(mp):
        pw = hover_power(G, total_mass, tab, mp, lever, full=False)
        return -REQ_FLIGHT_MIN if pw is None or pw["flight_time_min"] is None else pw["flight_time_min"] - REQ_FLIGHT_MIN
    if upper <= 0.0:
        return upper
    f_hi = spare(upper)
    if f_hi >= 0.0:
        return upper
    lo, hi, f_lo = 0.0, upper, spare(0.0)
    if f_lo < 0.0:
        return 0.0
    # false position (Illinois variant): the flight time falls smoothly with the payload, so a few steps give it to
    # 1e-9 kg; the refinement takes differences of this number, which 14 halvings were too coarse for
    for _ in range(40):
        mid = (lo * f_hi - hi * f_lo) / (f_hi - f_lo)
        if not (lo < mid < hi):
            mid = 0.5 * (lo + hi)
        f = spare(mid)
        if f >= 0.0:
            lo, f_lo, f_hi = mid, f, 0.5 * f_hi
        else:
            hi, f_hi, f_lo = mid, f, 0.5 * f_lo
        if hi - lo < 1e-9 or f == 0.0 or (f > 0.0 and f < 1e-9 * REQ_FLIGHT_MIN):
            break
    return lo


def tip_radius(p_prop, u, R_prop):
    """Distance from the origin to the farthest propeller tip of each rotor."""
    along = np.sum(p_prop * u, axis=0)
    perp = np.linalg.norm(p_prop - along * u, axis=0)
    return np.sqrt(np.sum(p_prop * p_prop, axis=0) + R_prop ** 2 + 2.0 * R_prop * perp)


def hub_exit(u_arm):
    """Distance from the origin to where each arm direction leaves the hub box."""
    with np.errstate(divide="ignore"):
        t = (np.sign(u_arm) * BOX_HE[0][:, None] + BOX_C[0][:, None]) / np.where(np.abs(u_arm) > 1e-12, u_arm, np.inf)
    return np.min(np.where(np.abs(u_arm) > 1e-12, t, np.inf), axis=0)


def analyze_configuration(x, spin, detail=False, force_goal=False, smooth=None):
    """
    Full evaluation of one design.  detail=True also computes the report-only numbers (payload capacity,
    side force, one-motor-out table, hover power) even when the goal does not need them.
    force_goal=True computes the goal value even for designs that break a rule (used by the local
    refinement, which needs the goal to change smoothly across the edge of the valid region).
    smooth=beta adds the entry "smooth": the goal and the safety factors with every "worst of many" replaced by a soft
    minimum (see smallest), which the gradient-based refinement can follow through the kinks (version 3.6).
    """
    local_N = len(x) // 5
    tab = rotor_table(local_N)
    r, u = get_vectors(x)

    p_prop = r + tab.offset_prop * u
    p_motor = r - tab.offset_motor * u
    lim = limits_in_wash(tab, p_prop, u)     # version 3.7: thrust limits of this design (tab: a rotor on its own)

    p_arm = p_motor / 2.0
    H_arm = np.linalg.norm(p_motor, axis=0)
    u_arm = np.divide(p_motor, H_arm, out=np.zeros_like(p_motor), where=H_arm > 1e-8)

    m_arm_i = tab.rho_arm * H_arm
    if tab.uniform:
        total_mass = BOX_MASS_TOTAL + local_N * tab.m_rotor[0] + np.sum(m_arm_i)
    else:
        total_mass = BOX_MASS_TOTAL + np.sum(tab.m_rotor) + np.sum(m_arm_i)

    moment = np.sum(r * tab.m_rotor, axis=1) + np.sum(p_arm * m_arm_i, axis=1)
    if HAS_BOX_MOMENT:
        moment = moment + BOX_MOMENT
    com_vector = moment / total_mass
    com_penalty = max(0.0, float(np.linalg.norm(com_vector - COM_TARGET)) - COM_TOLERANCE)

    # Forward Exhaust (-u) and Reverse-Thrust / Intake (+u) columns, each split into a near and a contracted far part
    p_exh_near = p_prop - ((tab.H_prop / 2.0) + (tab.L_exh_near / 2.0)) * u
    p_exh_far = p_prop - ((tab.H_prop / 2.0) + tab.L_exh_near + (tab.L_exh_far / 2.0)) * u
    u_exh = -u
    p_int_near = p_prop + ((tab.H_prop / 2.0) + (tab.L_int_near / 2.0)) * u
    p_int_far = p_prop + ((tab.H_prop / 2.0) + tab.L_int_near + (tab.L_int_far / 2.0)) * u

    (
        J_total, min_clearance, overlap_penalty,
        aero_hw_penalty, aero_stream_penalty, max_single_rotor_hit, nf_max
    ) = _evaluate_geometry_and_inertia_numba(
        np.ascontiguousarray(r.T), np.ascontiguousarray(u.T), com_vector,
        H_arm, np.ascontiguousarray(u_arm.T), np.ascontiguousarray(p_arm.T),
        np.ascontiguousarray(p_prop.T), np.ascontiguousarray(p_motor.T),
        np.ascontiguousarray(p_exh_near.T), np.ascontiguousarray(u_exh.T), tab.L_exh_near, tab.R_wake_near,
        np.ascontiguousarray(p_exh_far.T), tab.L_exh_far, tab.R_wake_far, tab.L_exh_tot,
        np.ascontiguousarray(p_int_near.T), np.ascontiguousarray(u.T), tab.L_int_near,
        np.ascontiguousarray(p_int_far.T), tab.L_int_far, tab.L_int_tot,
        tab.m_rotor, m_arm_i,
        BOX_C, BOX_DIMS, BOX_HE, BOX_MASS, BOX_SOLID, BOX_WAKE,
        tab.R_prop, tab.H_prop, tab.R_motor, tab.H_motor, tab.R_arm, tab.self_clear,
        tab.near_len, tab.box_near_len, tab.wake_w,
        d_clearance, STREAM_DEADZONE, NEAR_FIELD_TOL, R_HUB, ARM_WAKE_FACTOR, REFINE_STEPS
    )

    aero_total_weighted = (AERO_HW_WEIGHT * aero_hw_penalty) + (AERO_STREAM_WEIGHT * aero_stream_penalty)
    rotor_hit_violation = max(0.0, max_single_rotor_hit - MAX_SINGLE_ROTOR_HIT)
    nf_violation = max(0.0, nf_max)

    if SOLID_ROTORS:
        # prop disc + motor cylinder instead of one point mass per rotor (does not move the centre of mass)
        J_total = J_total + float(np.sum(tab.inertia_iso)) * np.eye(3) + (u * tab.inertia_axial) @ u.T

    J_inv = np.linalg.inv(J_total)
    L_inertia = L_INERTIA

    A_F = u
    r_rel = r - com_vector[:, np.newaxis]
    A_M = np.cross(r_rel, A_F, axis=0) - (spin * tab.c_tau * A_F)

    A_F_scaled = A_F / total_mass
    A_M_scaled = L_inertia * (J_inv @ A_M)
    A_W = np.vstack((A_F_scaled, A_M_scaled))

    # Balance score and C3 look at the response to "one unit of thrust on every rotor".  With different
    # rotors that unit is each rotor's own thrust range (relative to the average rotor), not 1 N.
    if tab.weighted:
        bal_F, bal_M, bal_W = A_F_scaled * tab.auth_rel, A_M_scaled * tab.auth_rel, A_W * tab.auth_rel
    else:
        bal_F, bal_M, bal_W = A_F_scaled, A_M_scaled, A_W

    try:
        s_F = np.linalg.svd(bal_F, compute_uv=False)
        s_M = np.linalg.svd(bal_M, compute_uv=False)
        s_W = np.linalg.svd(bal_W, compute_uv=False)
        sigma_max_W = float(s_W[0])
        sigma_min_W = float(s_W[-1])
        sigma_min_F = float(s_F[-1])
        sigma_min_M = float(s_M[-1])
    except np.linalg.LinAlgError:
        s_F = np.zeros(3)
        s_M = np.zeros(3)
        s_W = np.zeros(6)
        sigma_max_W = sigma_min_W = sigma_min_F = sigma_min_M = 0.0

    # Composite omni-directional score (rewards overall wrench + translational & rotational isotropy)
    composite_score = sigma_min_W + W_FORCE_TERM * sigma_min_F + W_TORQUE_TERM * sigma_min_M

    kappa_max = KAPPA_MAX
    kappa = float("inf")
    if sigma_min_W > 1e-6:
        kappa = sigma_max_W / sigma_min_W
        rank_violation = max(0.0, kappa - kappa_max)
    else:
        rank_violation = 1000.0

    # Exact hover capability over the allowed attitudes (always computed so it can be reported)
    G = np.vstack((A_F, A_M))
    weight_req = total_mass * GRAVITY * WEIGHT_MARGIN
    faces = build_faces(G)
    if faces is None:
        hover_cap = dict(safety_factor=0.0, min_force=0.0, torque_ok=False, deficit=0.0, min_weight=0.0,
                         factor_rows=np.zeros(1), force_rows=np.zeros(1))
        normals = a_faces = h_Z = job = None
    else:
        normals, a_faces = faces
        h_Z = reach(a_faces, lim.t_fwd, lim.t_rev_eff)
        job = Job(normals, TORQUE_RESERVE, TORQUE_MODE, ATT_CAP, UP_AXIS, SIDE_RESERVE)
        hover_cap = fit_job(h_Z, job, weight_req,
                            None if MIN_WEIGHT_FACTOR >= 1.0 else total_mass * GRAVITY * MIN_WEIGHT_FACTOR)
    cap_shortfall, cap_ok = job_shortfall(hover_cap, weight_req)

    hover_penalty = 0.0
    if HOVER_METHOD == "all_attitudes":
        shortfall, hover_ok = cap_shortfall, cap_ok
        hover_penalty = HOVER_SHORTFALL_SCALE * shortfall
    else:
        # 42-State 6-DOF Omnidirectional Hover + Attitude Control Torque Check (Smooth Evaluation)
        g = GRAVITY * WEIGHT_MARGIN
        hover_forces = g * np.vstack((np.eye(3), -np.eye(3)))
        unit_torques = np.vstack((np.diag(TORQUE_RESERVE), -np.diag(TORQUE_RESERVE)))
        norm_torques = (L_inertia * (J_inv @ unit_torques.T)).T

        W_tests_list = []
        for f_vec in hover_forces:
            W_tests_list.append(np.concatenate((f_vec, np.zeros(3))))
            for m_vec in norm_torques:
                W_tests_list.append(np.concatenate((f_vec, m_vec)))
        W_tests = np.array(W_tests_list)  # Shape: (42, 6)

        t_hi, t_dn = lim.t_fwd, lim.t_rev_eff
        hover_penalty = 0.0
        W_max_pos = np.sum(np.maximum(A_W * t_hi, -A_W * t_dn), axis=1)
        W_max_neg = np.sum(np.minimum(A_W * t_hi, -A_W * t_dn), axis=1)
        A_W_pinv = np.linalg.pinv(A_W)

        T_pinv_all = A_W_pinv @ W_tests.T
        res_err_all = np.max(np.abs(A_W @ T_pinv_all - W_tests.T), axis=0)

        # Only invoke expensive HiGHS LP solver when geometry/rank/near-field are feasible;
        # otherwise use the exact same smooth pseudoinverse bound-excess formula directly.
        run_exact_lp = (
            (overlap_penalty <= CONSTRAINT_TOLERANCE) and
            (com_penalty <= CONSTRAINT_TOLERANCE) and
            (rank_violation <= CONSTRAINT_TOLERANCE) and
            (rotor_hit_violation <= CONSTRAINT_TOLERANCE) and
            (nf_violation <= 1e-9)
        )

        if lim is tab and tab.uniform and tab.t_lo[0] == -T_max_rev and tab.t_fwd[0] == T_max_fwd:
            lp_bounds = (-T_max_rev, T_max_fwd)
        else:
            lp_bounds = [(float(lo_i), float(hi_i)) for lo_i, hi_i in zip(lim.t_lo, t_hi)]
        c = np.zeros(local_N)
        for k in range(len(W_tests)):
            w_req = W_tests[k]
            pos_excess = np.maximum(0.0, w_req - W_max_pos)
            neg_excess = np.maximum(0.0, W_max_neg - w_req)
            if np.any(pos_excess > 1e-6) or np.any(neg_excess > 1e-6):
                hover_penalty += float(np.sum(pos_excess + neg_excess))
                continue

            T_pinv = T_pinv_all[:, k]
            if res_err_all[k] <= 1e-5 and np.all((T_pinv >= -t_dn - 1e-6) & (T_pinv <= t_hi + 1e-6)):
                continue

            if run_exact_lp:
                res = linprog(c, A_eq=A_W, b_eq=w_req, bounds=lp_bounds, method='highs')
                if not res.success:
                    over_fwd = np.maximum(0.0, T_pinv - t_hi)
                    over_rev = np.maximum(0.0, -t_dn - T_pinv)
                    hover_penalty += 0.1 * float(np.sum(over_fwd + over_rev))
            else:
                over_fwd = np.maximum(0.0, T_pinv - t_hi)
                over_rev = np.maximum(0.0, -t_dn - T_pinv)
                hover_penalty += 0.1 * float(np.sum(over_fwd + over_rev))
        hover_ok = hover_penalty <= CONSTRAINT_TOLERANCE

    # ---- extra must-haves (all off by default) ---------------------------------------------------
    tips = tip_radius(p_prop, u, tab.R_prop)
    max_tip = float(np.max(tips))
    tip_violation = max(0.0, max_tip - REQ_TIP) if REQ_TIP > 0.0 else 0.0

    failure = None
    failure_shortfall = 0.0
    if (REQ_FAIL or detail or GOAL == "fault_tolerance") and local_N >= 7:
        if faces is None:
            failure_shortfall = 1.0 if REQ_FAIL else 0.0
        else:
            failure = motor_out_analysis(G, normals, a_faces, lim.t_fwd, lim.t_rev_eff, total_mass, beta=smooth)
            failure_shortfall = failure["shortfall"] if REQ_FAIL else 0.0

    # Arm stiffness: each arm as a tube clamped at the hub surface with its rotor as the tip mass
    arm_hz = arm_defl = arm_tilt = None
    arm_shortfall = 0.0
    if REQ_ARM_HZ > 0.0 or detail:
        # version 3.6: clamped where the arm leaves the hub box (up to 3.5: at arm.hub_radius, for every arm)
        arm_free = np.maximum(H_arm - hub_exit(u_arm), 1e-3)
        tip_mass = tab.m_rotor + 0.24 * tab.rho_arm * arm_free
        arm_hz = np.sqrt(3.0 * tab.arm_EI / (tip_mass * arm_free ** 3)) / (2.0 * np.pi)
        # bending load: the part of the largest thrust (either direction) that acts across the arm
        across = np.linalg.norm(np.cross(u, u_arm, axis=0), axis=0)
        f_across = np.maximum(tab.t_fwd, np.abs(tab.t_lo)) * across
        arm_defl = f_across * arm_free ** 3 / (3.0 * tab.arm_EI)
        arm_tilt = f_across * arm_free ** 2 / (2.0 * tab.arm_EI)
        if REQ_ARM_HZ > 0.0:
            arm_shortfall = max(0.0, 1.0 - float(np.min(arm_hz)) / REQ_ARM_HZ)

    is_feasible = (
        (overlap_penalty <= CONSTRAINT_TOLERANCE) and
        (com_penalty <= CONSTRAINT_TOLERANCE) and
        (rank_violation <= CONSTRAINT_TOLERANCE) and
        hover_ok and
        (rotor_hit_violation <= CONSTRAINT_TOLERANCE) and
        (nf_violation <= 1e-9)  # NEAR_FIELD_TOL (0.5mm) is already subtracted inside near_field_violation
    )
    if REQ_FAIL or REQ_TIP > 0.0:
        is_feasible = is_feasible and (failure_shortfall <= 1e-9) and (tip_violation <= CONSTRAINT_TOLERANCE)
    if REQ_ARM_HZ > 0.0:
        is_feasible = is_feasible and (arm_shortfall <= 1e-9)

    # Hover power is the only expensive number: computed when the goal or the report needs it, and, with a minimum
    # flight time, for every design that can hover.  (Up to 3.5 the flight time was only charged once every other rule
    # passed, so a design that broke another rule scored better than the same design made legal.)
    power = None
    flight_shortfall = 0.0
    wants_goal = is_feasible or force_goal
    needs_power = wants_goal and GOAL in ("efficiency", "flight_time")
    if faces is not None and ((hover_ok and (needs_power or REQ_FLIGHT_MIN > 0.0 or detail))
                              or (force_goal and (needs_power or REQ_FLIGHT_MIN > 0.0))):
        power = hover_power(G, total_mass, lim, full=detail)
    if REQ_FLIGHT_MIN > 0.0:
        if power is None or power["flight_time_min"] is None:
            flight_shortfall = 1.0          # cannot hover yet, so no flight time at all
        else:
            flight_shortfall = max(0.0, 1.0 - power["flight_time_min"] / REQ_FLIGHT_MIN)
        is_feasible = is_feasible and flight_shortfall <= 1e-9

    extra_penalty = 0.0
    if failure_shortfall > 0.0 or tip_violation > 0.0 or flight_shortfall > 0.0:
        extra_penalty = (
            PEN["motor_failure"] * HOVER_SHORTFALL_SCALE * failure_shortfall +
            PEN["tip_radius"] * tip_violation +
            PEN["flight_time"] * HOVER_SHORTFALL_SCALE * flight_shortfall
        )
    if arm_shortfall > 0.0:
        extra_penalty += PEN["arm_frequency"] * HOVER_SHORTFALL_SCALE * arm_shortfall

    headroom = split = factor_no_loss = None                  # report only (version 3.6; the last one 3.7)
    if detail and faces is not None:
        if lim is not tab:                   # the same job if no rotor lost thrust in another rotor's stream
            fit = fit_job(reach(a_faces, tab.t_fwd, tab.t_rev_eff), job, weight_req,
                          None if MIN_WEIGHT_FACTOR >= 1.0 else total_mass * GRAVITY * MIN_WEIGHT_FACTOR)
            factor_no_loss = reported_factor(fit, *job_shortfall(fit, weight_req))
        light = None if MIN_WEIGHT_FACTOR >= 1.0 else total_mass * GRAVITY * MIN_WEIGHT_FACTOR
        headroom = thrust_headroom(a_faces, lim, job, total_mass * GRAVITY, light)
        split = simple_split_fit(G, lim, total_mass * GRAVITY, light)

    # ---- the goal: one physical number to maximize (plus a small share of the balance score) -----
    weight = total_mass * GRAVITY
    goal_value = composite_score
    goal_score = composite_score
    payload_kg = side_force_n = None
    weight_light = None if MIN_WEIGHT_FACTOR >= 1.0 else weight * MIN_WEIGHT_FACTOR
    goal_rows = None                        # the goal on every face, before taking the smallest (refinement only)
    if faces is not None and (detail or (wants_goal and GOAL in ("payload", "side_force"))):
        if detail or GOAL == "payload":
            rows = payload_rows(h_Z, job, total_mass, PAYLOAD_POS - com_vector, GRAVITY * WEIGHT_MARGIN)
            if GOAL == "payload":
                goal_rows = rows / total_mass
            payload_kg = smallest(rows)
            if not cap_ok:
                payload_kg = 0.0       # a design that cannot do the job itself carries nothing
            elif REQ_FLIGHT_MIN > 0.0 and payload_kg > 0.0 and (is_feasible or force_goal or detail):
                # version 3.4: the payload must also leave the required hover time (heavier = more power)
                limited = payload_for_flight(G, total_mass, lim, PAYLOAD_POS - com_vector, payload_kg)
                if limited < payload_kg and goal_rows is not None:
                    goal_rows = np.append(goal_rows, limited / total_mass)
                payload_kg = limited
        if detail or GOAL == "side_force":
            rows = side_force_rows(h_Z, job, weight_req, weight_light)
            if GOAL == "side_force":
                goal_rows = rows / weight
            side_force_n = smallest(rows)
            if not cap_ok:
                side_force_n = min(side_force_n, 0.0)
    # version 3.3 goals: steering authority, contact force at a tool, tilt range (exact face tests, like the above)
    agility = contact_n = tilt = None
    agility_raw = contact_raw = None
    if faces is not None:
        if detail or GOAL == "agility":
            rows = angular_accel_rows(h_Z, job, weight_req, J_total, weight_light)
            if GOAL == "agility":
                goal_rows = rows * L_INERTIA / GRAVITY
            agility_raw = smallest(rows)
            agility = agility_raw if cap_ok else min(agility_raw, 0.0)
        if detail or GOAL == "contact_force":
            w_contact = np.concatenate((CONTACT_DIR, np.cross(CONTACT_POS - com_vector, CONTACT_DIR)))
            rows = contact_force_rows(h_Z, job, weight_req, w_contact, weight_light)
            if GOAL == "contact_force":
                goal_rows = rows / weight
            contact_raw = smallest(rows)
            contact_n = contact_raw if cap_ok else min(contact_raw, 0.0)
        if not FULL_SPHERE and (detail or (wants_goal and GOAL == "tilt_range")):
            rows = tilt_rows(h_Z, job, weight_req, weight_light)
            if GOAL == "tilt_range":
                goal_rows = rows / (np.pi / 2.0)
            tilt = smallest(rows)
    if wants_goal and GOAL != "balance":
        if GOAL == "margin":
            goal_value = hover_cap["min_force"] / weight
        elif GOAL == "payload":
            goal_value = (payload_kg / total_mass) if payload_kg is not None else 0.0
        elif GOAL == "side_force":
            goal_value = (side_force_n / weight) if side_force_n is not None else 0.0
        elif GOAL == "efficiency":
            goal_value = (reference_power(tab, BOX_MASS_TOTAL + float(np.sum(tab.m_rotor))) / power["used"]
                          if power is not None else 0.0)
        elif GOAL == "flight_time":
            goal_value = (power["flight_time_min"] / reference_flight(tab)
                          if power is not None and power["flight_time_min"] is not None else 0.0)
        elif GOAL == "compact":
            goal_value = 1.0 - max_tip / tab.tip_ref
        elif GOAL == "fault_tolerance":
            goal_value = failure["worst_factor"] if failure is not None else 0.0
        elif GOAL == "agility":
            goal_value = (agility * L_INERTIA / GRAVITY) if agility is not None else 0.0
        elif GOAL == "contact_force":
            goal_value = (contact_n / weight) if contact_n is not None else 0.0
        elif GOAL == "tilt_range":
            goal_value = (tilt / (np.pi / 2.0)) if tilt is not None else 0.0
        goal_score = goal_value + TIE_BALANCE * composite_score

    net_score = goal_score - aero_total_weighted

    # A design counts as valid while its violations stay below the tolerance.  Inside that band the
    # violation used to be free, so the search would lean on it (e.g. 9.0 mm gaps for a 10 mm rule).
    # It now costs the same as outside the band, which removes the incentive without moving the pass line.
    band_penalty = 0.0
    if is_feasible and TOLERANCE_BAND > 0.0:
        band_penalty = TOLERANCE_BAND * (
            overlap_penalty * PEN["overlap"] + com_penalty * PEN["com"] + rank_violation * PEN["conditioning"] +
            rotor_hit_violation * PEN["rotor_hit"] + (hover_penalty * PEN["hover"] if HOVER_METHOD == "axis_tests" else 0.0)
        )
        if band_penalty != 0.0:
            net_score = net_score - band_penalty

    # What pulls designs that still break a rule: a cheap stand-in for the chosen goal (the balance score
    # for goal 'balance', as before), so they drift toward the right kind of drone before becoming valid.
    guide_score = composite_score
    if GOAL != "balance" and not is_feasible and GOAL_GUIDANCE:
        proxy = None
        if GOAL in ("margin", "payload"):
            proxy = hover_cap["min_force"] / weight
        elif GOAL == "side_force" and faces is not None:
            proxy = smallest(side_force_rows(h_Z, job, weight_req, weight_light)) / weight
        elif GOAL == "compact":
            proxy = 1.0 - max_tip / tab.tip_ref
        elif GOAL in ("efficiency", "flight_time") and UPRIGHT_JOB:
            proxy = float(np.sum(lim.t_fwd * np.maximum(UP_AXIS @ u, 0.0)) / np.sum(tab.t_fwd))   # share of thrust that lifts
        elif GOAL == "fault_tolerance" and failure is not None:
            proxy = failure["worst_factor"]
        elif GOAL == "agility" and agility_raw is not None:
            proxy = agility_raw * L_INERTIA / GRAVITY
        elif GOAL == "contact_force" and contact_raw is not None:
            proxy = contact_raw / weight
        elif GOAL == "tilt_range":
            proxy = hover_cap["min_force"] / weight      # stronger hover first; the tilt range follows
        if proxy is not None:
            proxy = float(np.clip(proxy, -1.0, 3.0)) if np.isfinite(proxy) else -1.0
            guide_score = proxy + TIE_BALANCE * composite_score

    soft = None
    if smooth is not None:
        balance = (smallest(s_W, smooth) + W_FORCE_TERM * smallest(s_F, smooth) + W_TORQUE_TERM * smallest(s_M, smooth))
        if GOAL == "balance":
            goal_soft = balance
        else:
            if GOAL == "margin":
                goal_soft = smallest(hover_cap["force_rows"] / weight, smooth)
            elif GOAL == "compact":
                goal_soft = 1.0 + smallest(-tips / tab.tip_ref, smooth)
            elif GOAL == "fault_tolerance":
                goal_soft = failure["smooth_factor"] if failure is not None else 0.0
            elif goal_rows is not None:
                goal_soft = smallest(goal_rows, smooth)
            else:                                       # efficiency, flight_time: smooth already
                goal_soft = goal_value
            goal_soft += TIE_BALANCE * balance
        soft = dict(goal=goal_soft, hover=smallest(hover_cap["factor_rows"], max(smooth, 200.0)),
                    failure=failure["smooth_factor"] if (REQ_FAIL and failure is not None) else None)

    return {
        "smooth": soft,
        "sigma_min_W": sigma_min_W,
        "sigma_min_F": sigma_min_F,
        "sigma_min_M": sigma_min_M,
        "composite_score": composite_score,
        "goal_value": goal_value,
        "goal_score": goal_score,
        "net_score": net_score,
        "kappa": kappa,
        "s_W": s_W,
        "s_F": s_F,
        "s_M": s_M,
        "min_clearance": min_clearance,
        "overlap_penalty": overlap_penalty,
        "aero_hw_penalty": aero_hw_penalty,
        "aero_stream_penalty": aero_stream_penalty,
        "aero_penalty": aero_total_weighted,
        "max_single_rotor_hit": max_single_rotor_hit,
        "rotor_hit_violation": rotor_hit_violation,
        "com_penalty": com_penalty,
        "com_vector": com_vector,
        "rank_violation": rank_violation,
        "hover_penalty": hover_penalty,
        "hover_ok": hover_ok,
        "hover_safety_factor": reported_factor(hover_cap, cap_shortfall, cap_ok),
        "hover_min_force": hover_cap["min_force"],
        "hover_min_weight": hover_cap["min_weight"],
        "thrust_needed": headroom,
        "simple_split": split,
        "limits": lim,
        "hover_safety_factor_no_loss": factor_no_loss,
        "total_mass": total_mass,
        "nf_max": nf_violation,
        "nf_violation": nf_violation,
        "max_tip_radius": max_tip,
        "tip_violation": tip_violation,
        "motor_failure": failure,
        "failure_shortfall": failure_shortfall,
        "power": power,
        "flight_shortfall": flight_shortfall,
        "payload_kg": payload_kg,
        "side_force_n": side_force_n,
        "agility_rad_s2": agility,
        "contact_force_n": contact_n,
        "tilt_range_rad": tilt,
        "extra_penalty": extra_penalty,
        "band_penalty": band_penalty,
        "guide_score": guide_score,
        "arm_frequency_hz": arm_hz,
        "arm_deflection_m": arm_defl,
        "arm_tilt_rad": arm_tilt,
        "arm_shortfall": arm_shortfall,
        "arm_lengths": H_arm,
        "wrench_matrix": G,          # 6 x N: force rows, then torque rows about the centre of mass, per newton of thrust
        "inertia_tensor": J_total,   # kg m^2 about the centre of mass, body axes
        "is_feasible": is_feasible
    }


# =============================================================================
# 4. Population Seeding & Objective Function
# =============================================================================
def generate_cube_guess(spin, pos_mag=0.135, tilt_deg=55.0, swirl_sign=1.0):
    """
    Generates a full-rank 8-rotor octant starting guess with configurable radius,
    tilt angle, and swirl parity so the initial population spans diverse symmetries.
    """
    local_N = len(spin)
    guess = np.zeros(local_N * 5)

    signs = [
        ( 1,  1,  1), (-1,  1,  1), (-1, -1,  1), ( 1, -1,  1),  # Top 4
        ( 1,  1, -1), (-1,  1, -1), (-1, -1, -1), ( 1, -1, -1)   # Bottom 4
    ]

    for i in range(min(local_N, 8)):
        idx = i * 5
        x, y, z = signs[i][0]*pos_mag, signs[i][1]*pos_mag, signs[i][2]*pos_mag

        r_mag = min(np.linalg.norm([x, y, z]), BOUND - 1e-3)
        theta = np.arctan2(y, x)
        phi = np.arccos(z / np.linalg.norm([x, y, z]))

        guess[idx]   = r_mag
        guess[idx+1] = theta
        guess[idx+2] = phi
        guess[idx+3] = np.deg2rad(tilt_deg) if z > 0 else np.deg2rad(180.0 - tilt_deg)

        z_sign = 1.0 if z > 0 else -1.0
        alt_sign = 1.0 if (i % 2 == 0) else -1.0
        guess[idx+4] = swirl_sign * z_sign * alt_sign * (np.pi / 2.0)

    return guess


def generate_sphere_guess(spin, radius, tilt_deg=55.0, swirl_sign=1.0, twist=0.0):
    """
    Starting guess for ANY rotor count: rotors spread evenly over a sphere (Fibonacci points),
    each thrust axis tilted like the cube seeds (tilt from vertical, alternating sideways swirl).
    """
    n = len(spin)
    guess = np.zeros(n * 5)
    k = np.arange(n) + 0.5
    phis = np.arccos(1.0 - 2.0 * k / n)
    thetas = np.pi * (1.0 + 5.0 ** 0.5) * k + twist
    radius = min(radius, BOUND - 1e-3)
    for i in range(n):
        idx = i * 5
        theta = (thetas[i] + np.pi) % (2.0 * np.pi) - np.pi
        z_sign = 1.0 if np.cos(phis[i]) >= 0.0 else -1.0
        alt_sign = 1.0 if (i % 2 == 0) else -1.0
        guess[idx] = max(radius, RADIUS_MIN)
        guess[idx + 1] = theta
        guess[idx + 2] = phis[i]
        guess[idx + 3] = np.deg2rad(tilt_deg) if z_sign > 0 else np.deg2rad(180.0 - tilt_deg)
        guess[idx + 4] = swirl_sign * z_sign * alt_sign * (np.pi / 2.0)
    return guess


def interleaved_order(names):
    """Rotor order that alternates the types around a ring (e.g. big, small, big, small, ...)."""
    groups = {}
    for i, nm in enumerate(names):
        groups.setdefault(nm, []).append(i)
    queues = sorted(groups.values(), key=len, reverse=True)
    order = []
    while any(queues):
        for q in queues:
            if q:
                order.append(q.pop(0))
    return np.array(order, dtype=int)


def generate_ring_guess(spin, radius_factor=1.3, cant_deg=15.0, swirl_sign=1.0, twist=0.0, order=None,
                        thrusters=None, lift_cant_deg=8.0):
    """
    Starting guess for UPRIGHT drones: rotors on a flat ring around the up axis.
      - 'canted ring' (thrusters=None): every thrust axis is tipped sideways by cant_deg, alternating
        left/right, so sideways force and yaw torque are available (a canted hexacopter, for any count);
      - 'lift + thrusters' (thrusters = list of rotor numbers): those rotors lie flat and push along the
        ring (sideways force and yaw), the others point up with a small cant and carry the weight.
    The ring is just big enough for neighbouring propellers to clear each other, times radius_factor.
    """
    n = len(spin)
    tab = rotor_table(n)
    order = np.arange(n) if order is None else np.asarray(order)
    thrusters = set() if thrusters is None else set(int(v) for v in thrusters)
    Rs = tab.R_prop[order]
    need = float(np.max(Rs + np.roll(Rs, -1) + 2.0 * d_clearance)) / (2.0 * np.sin(np.pi / n))
    helper = np.array([1.0, 0.0, 0.0]) if abs(UP_AXIS[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(UP_AXIS, helper)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(UP_AXIS, e1)
    r = np.zeros((3, n))
    u = np.zeros((3, n))
    seen = {}                       # left/right alternates within each group, so each group balances itself
    for slot in range(n):
        i = int(order[slot])
        group = (tab.names[i], i in thrusters)
        alt_sign = 1.0 if seen.get(group, 0) % 2 == 0 else -1.0
        seen[group] = seen.get(group, 0) + 1
        ang = twist + 2.0 * np.pi * slot / n
        radial = np.cos(ang) * e1 + np.sin(ang) * e2
        tangent = -np.sin(ang) * e1 + np.cos(ang) * e2
        rad = float(np.clip(radius_factor * need, tab.r_min[i] + 1e-3, tab.r_max[i] - 1e-3))
        if i in thrusters:
            cant = np.pi / 2.0
        else:
            cant = np.deg2rad(lift_cant_deg if thrusters else cant_deg)
        r[:, i] = rad * radial
        u[:, i] = np.cos(cant) * UP_AXIS + np.sin(cant) * swirl_sign * alt_sign * tangent
    return vectors_to_x(r, u)


UPRIGHT_JOB = ATT_CAP < np.pi / 2.0 - 1e-9


def default_seed_style(tab):
    """'thrusters' when one-way and reversible rotors are mixed (the reversible ones lie flat), else 'cant'."""
    return "thrusters" if (np.any(tab.reversible) and not np.all(tab.reversible)) else "cant"


def seed_guess(spin, pos_mag, tilt_deg, swirl_sign, twist=0.0, order=None, style=None):
    """
    Starting layout.  Omnidirectional jobs: cube corners for 8 rotors (the original method) or a sphere for
    any other count.  Upright jobs (attitude cap below 90 deg): a flat ring, either all canted ('cant') or
    lifting rotors plus flat thrusters ('thrusters').
    `order` shuffles which rotor takes which place, which matters when the rotors are not all the same.
    """
    n = len(spin)
    tab = rotor_table(n)
    if UPRIGHT_JOB:
        # reuse the seed numbers: pos_mag 0.118..0.144 -> ring 1.05..1.8 x the tightest ring; tilt 45..65 -> cant.
        # To hold the weight while tipped by the attitude cap, a canted ring needs a cant well above the cap.
        factor = 1.05 + 0.75 * float(np.clip((pos_mag / _SEED_SCALE - 0.118) / 0.026, 0.0, 1.0))
        u01 = float(np.clip((tilt_deg - 45.0) / 20.0, 0.0, 1.0))
        cant_deg = float(np.clip(np.rad2deg(ATT_CAP) + 5.0 + 35.0 * u01, 8.0, 75.0))
        if order is None and not tab.uniform:
            order = interleaved_order(tab.names)
        style = default_seed_style(tab) if style is None else style
        thrusters = None
        if style == "thrusters":
            if np.any(tab.reversible) and not np.all(tab.reversible):
                thrusters = [i for i in range(n) if tab.reversible[i] and tab.tilt_hi[i] >= np.pi / 2.0]
            else:
                ring_order = np.arange(n) if order is None else np.asarray(order)
                thrusters = [int(ring_order[s]) for s in range(1, n, 2) if tab.tilt_hi[int(ring_order[s])] >= np.pi / 2.0]
        guess = generate_ring_guess(spin, radius_factor=factor, cant_deg=cant_deg, swirl_sign=swirl_sign,
                                    twist=twist, order=order, thrusters=thrusters, lift_cant_deg=3.0 + 12.0 * u01)
    else:
        if n == 8:
            guess = generate_cube_guess(spin, pos_mag=pos_mag, tilt_deg=tilt_deg, swirl_sign=swirl_sign)
        else:
            guess = generate_sphere_guess(spin, radius=np.sqrt(3.0) * pos_mag, tilt_deg=tilt_deg,
                                          swirl_sign=swirl_sign, twist=twist)
        if n == 8 and twist != 0.0:
            # the hub and any extra boxes are not round: also try the cube turned about z (the axes turn with it)
            guess[1::5] = (guess[1::5] + twist + np.pi) % (2.0 * np.pi) - np.pi
        if order is not None:
            guess = guess.reshape((n, 5))[np.asarray(order)].ravel()
    if tab.uniform and tab.free_tilt and LAYOUT is None:
        # Cube corners can fall inside a custom minimum radius. Check the same
        # bounded layout that can actually be retained as a search result.
        guess[::5] = np.clip(guess[::5], tab.r_min, tab.r_max)
    else:
        b = np.array(design_bounds(n, angle_bound=np.pi))
        inset = np.minimum(1e-9, (b[:, 1] - b[:, 0]) / 2.0)
        guess = np.clip(guess, b[:, 0] + inset, b[:, 1] - inset)
    return guess


def objective_function(x, spin):
    analysis = analyze_configuration(x, spin)

    if not analysis["is_feasible"]:
        hard_penalty = (
            analysis["overlap_penalty"] * PEN["overlap"] +
            analysis["com_penalty"] * PEN["com"] +
            analysis["rank_violation"] * PEN["conditioning"] +
            analysis["hover_penalty"] * PEN["hover"] +
            analysis["rotor_hit_violation"] * PEN["rotor_hit"] +
            analysis["nf_violation"] * NF_WEIGHT
        )
        if analysis["extra_penalty"] != 0.0:
            hard_penalty += analysis["extra_penalty"]
        return PEN["baseline"] + hard_penalty + analysis["aero_penalty"] - (PEN["score_bonus"] * analysis["guide_score"])

    # Once physically valid and able to do its job, maximize the goal while minimizing gradual wake overlap
    # (goal 'balance' is the original composite wrench score)
    if analysis["band_penalty"] != 0.0:
        return -analysis["goal_score"] + analysis["aero_penalty"] + analysis["band_penalty"]
    return -analysis["goal_score"] + analysis["aero_penalty"]


def cobyla_polish(x0, spin, bounds, maxiter=6000):
    """
    Local refinement that knows the rules.  Powell searches along one direction at a time on a score with a
    cliff at every rule, so near the optimum (where several rules are tight at once) it mostly steps off the
    cliff.  COBYLA is given the goal and each rule separately, builds linear models of them, and slides along
    the edges of the valid region.  Returns the best valid design seen (or x0 if none is better).
    """
    b = np.array(bounds, dtype=float)
    lo, span = b[:, 0], b[:, 1] - b[:, 0]
    tol = CONSTRAINT_TOLERANCE
    last = {}
    best = {"x": np.array(x0, dtype=float), "fun": objective_function(x0, spin)}

    def analysis_at(z):
        key = z.tobytes()
        if last.get("key") != key:
            x = lo + np.clip(z, 0.0, 1.0) * span
            a = analyze_configuration(x, spin, force_goal=True)
            last["key"], last["a"] = key, a
            if a["is_feasible"]:
                fun = -a["goal_score"] + a["aero_penalty"] + a["band_penalty"]
                if fun < best["fun"]:
                    best["x"], best["fun"] = x, fun
        return last["a"]

    def soft_objective(z):
        a = analysis_at(z)
        return (-a["goal_score"] + a["aero_penalty"]
                + a["overlap_penalty"] * PEN["overlap"] + a["com_penalty"] * PEN["com"]
                + a["rotor_hit_violation"] * PEN["rotor_hit"])

    def rules(z):
        a = analysis_at(z)
        sf = a["hover_safety_factor"]
        hover = (min(sf, 10.0) - 1.0) if (HOVER_METHOD == "all_attitudes" and np.isfinite(sf)) else (tol - a["hover_penalty"])
        rows = [
            (tol - a["overlap_penalty"]) * 100.0,
            (tol - a["com_penalty"]) * 100.0,
            (tol - min(a["rank_violation"], 100.0)) * 0.1,
            (tol - a["rotor_hit_violation"]) * 10.0,
            -a["nf_violation"] * 100.0,
            hover,
            -a["failure_shortfall"], -a["flight_shortfall"], -a["arm_shortfall"], -a["tip_violation"] * 100.0,
        ]
        return np.array(rows)

    z = (np.array(x0, dtype=float) - lo) / span
    for rho in (0.01, 0.003):                                    # a coarse pass, then a fine pass from the best design so far
        try:
            minimize(soft_objective, z, method="COBYLA", constraints=[{"type": "ineq", "fun": rules}],
                     bounds=[(0.0, 1.0)] * len(z), options={"rhobeg": rho, "maxiter": int(maxiter), "tol": 1e-7})
        except Exception as e:                                   # never lose a finished DE result to the refinement
            print(f"  (COBYLA stopped early: {e})")
            break
        z = (best["x"] - lo) / span
    return best["x"], best["fun"]


SMOOTH_STAGES = (15.0, 50.0, 200.0, 1000.0)    # sharpness of the soft minimum, stage by stage


def smooth_polish(x0, spin, bounds, maxiter=40):
    """
    Local refinement that follows the slope (version 3.6).  Every goal here is a "worst of many" number: the weakest
    direction, the weakest face, the worst stopped motor.  At a good design several of them are equally weak, so the
    score has a ridge there, and COBYLA, which fits flat planes to the score, stalls on it.  This refinement rounds the
    ridge off with a soft minimum, climbs with SLSQP (rules as constraints, slopes from small differences), sharpens the
    soft minimum and climbs again.  Every design it looks at is scored with the real score; the best valid one is kept.
    Returns (best design, its score); x0 itself if nothing better was found.
    """
    b = np.array(bounds, dtype=float)
    lo, hi = b[:, 0], b[:, 1]
    unit = np.tile([0.02 * _SEED_SCALE, 0.15, 0.15, 0.15, 0.15], len(x0) // 5)      # a typical step of each number
    best = {"x": np.array(x0, dtype=float), "fun": float(objective_function(x0, spin))}

    def full(z, beta):
        x = np.clip(z * unit, lo, hi)
        a = analyze_configuration(x, spin, force_goal=True, smooth=beta)
        if a["is_feasible"]:
            fun = float(-a["goal_score"] + a["aero_penalty"] + a["band_penalty"])
            if fun < best["fun"]:
                best["x"], best["fun"] = x, fun
        soft = a["smooth"]
        hover = min(soft["hover"], 10.0) - 1.0 if HOVER_METHOD == "all_attitudes" else -a["hover_penalty"]
        rows = [-soft["goal"] + a["aero_penalty"],
                -a["overlap_penalty"] * 100.0, -a["com_penalty"] * 100.0, -min(a["rank_violation"], 100.0) * 0.1,
                -a["rotor_hit_violation"] * 10.0, -a["nf_violation"] * 100.0, hover,
                0.0 if soft["failure"] is None else min(soft["failure"], 10.0) - 1.0,
                -a["flight_shortfall"], -a["arm_shortfall"], -a["tip_violation"] * 100.0]
        return np.nan_to_num(np.array(rows, dtype=float), nan=-100.0, posinf=100.0, neginf=-100.0)

    z = np.array(x0, dtype=float) / unit
    zlo, zhi = lo / unit, hi / unit
    h = 1e-5
    for beta in SMOOTH_STAGES:
        seen = {}

        def rows_at(z, beta=beta, seen=seen):
            key = z.tobytes()
            if key not in seen:
                if len(seen) > 50:
                    seen.clear()
                seen[key] = full(z, beta)
            return seen[key]

        slopes = {}

        def slopes_at(z, beta=beta, slopes=slopes):
            key = z.tobytes()
            if key not in slopes:
                slopes.clear()
                f0 = rows_at(z)
                M = np.empty((len(f0), len(z)))
                for i in range(len(z)):
                    step = h if z[i] + h <= zhi[i] else -h
                    zz = z.copy()
                    zz[i] += step
                    M[:, i] = (full(zz, beta) - f0) / step
                slopes[key] = M
            return slopes[key]

        try:
            res = minimize(lambda z: rows_at(z)[0], z, jac=lambda z: slopes_at(z)[0], method="SLSQP",
                           bounds=list(zip(zlo, zhi)),
                           constraints=[{"type": "ineq", "fun": lambda z: rows_at(z)[1:], "jac": lambda z: slopes_at(z)[1:]}],
                           options={"maxiter": int(maxiter), "ftol": 1e-7})
        except Exception as e:                                   # never lose a finished DE result to the refinement
            print(f"  (smooth refinement stopped early: {e})")
            break
        # go on from the best valid design; without one yet, from where the climb ended
        z = best["x"] / unit if best["fun"] < PEN["baseline"] / 2.0 else np.clip(res.x, zlo, zhi)
    return best["x"], best["fun"]


def total_violation(analysis):
    """One number for 'how badly does this design break the rules' (used to keep the least-bad design)."""
    return (
        analysis['overlap_penalty'] * PEN["overlap"] +
        analysis['com_penalty'] * PEN["com"] +
        analysis['rank_violation'] * PEN["conditioning"] +
        analysis['hover_penalty'] * PEN["hover"] +
        analysis['rotor_hit_violation'] * PEN["rotor_hit"] +
        analysis['nf_violation'] * NF_WEIGHT +
        analysis['aero_penalty'] +
        analysis['extra_penalty']
    )


def de_callback(xk, convergence=0.0):
    global LIVE_BEST_X
    LIVE_BEST_X = np.copy(xk)


def counting_checks(n):
    """Simple counts that tell 'impossible' apart from 'not found'.  Returns (errors, warnings)."""
    tab = rotor_table(n)
    errors, warnings = [], []
    if n < 6:
        errors.append("At least 6 rotors are needed to control force and torque independently.")
    n_rev = int(np.sum(tab.reversible))
    directions = 2 * n_rev + (n - n_rev)     # a reversible rotor pushes both ways
    if FULL_SPHERE and directions < 7:
        errors.append(f"Hovering at every angle needs at least 7 independent push directions; this drone has "
                      f"{directions} ({n_rev} reversible + {n - n_rev} one-way rotors). Add rotors, make some "
                      f"reversible, or lower hover_check.attitude_cap_deg.")
    if battery_mass(CFG) > 0 and float(CFG["hub"]["mass"]) == float(DEFAULT_CONFIG["hub"]["mass"]):
        warnings.append(f"the battery adds {battery_mass(CFG):.3f} kg on top of hub.mass, which is still the default "
                        f"{DEFAULT_CONFIG['hub']['mass']:g} kg that already has a battery in it. Set hub.mass to the frame and "
                        "electronics WITHOUT the battery, or the battery counts twice.")
    if n == 6:
        warnings.append("With exactly 6 rotors there is no spare thrust split, so margins tend to be small.")
    weight_guess = (BOX_MASS_TOTAL + float(np.sum(tab.m_rotor))) * GRAVITY * WEIGHT_MARGIN
    if float(np.sum(tab.t_fwd)) < weight_guess:
        errors.append(f"All rotors together give {np.sum(tab.t_fwd):.1f} N at full thrust, less than the weight "
                      f"without arms x margin ({weight_guess:.1f} N). Use stronger rotors or a lighter build.")
    idle_total = float(np.sum(np.maximum(tab.t_lo, 0.0)))
    if idle_total > 0.6 * weight_guess:
        warnings.append(f"Idle thrust adds up to {idle_total:.1f} N, a large share of the weight; steering "
                        f"downwards will be weak.")
    if GOAL in ("efficiency", "flight_time") and not UPRIGHT_JOB:
        warnings.append(f"goal '{GOAL}' on an omnidirectional job looks for the "
                        + ("cheapest hover side" if HOVER_ATTITUDE == "best" else "power on 6 sides")
                        + " of every valid design; expect a slower search.")
    # version 3.8.1: how far the power numbers are from measured ones (December 2026 audit)
    if GOAL in ("efficiency", "flight_time") or REQ_FLIGHT_MIN > 0.0:
        for nm in sorted(set(tab.names)):
            t = ROTOR_TYPES[nm]
            if t["k_pow"] is None and t["D_prop"] < 0.18 and t["fm"] * t["eta"] > 0.42:
                warnings.append(f"rotor type '{nm}': hover power comes from typed efficiencies ({t['fm']:g} x {t['eta']:g} = "
                                f"{t['fm'] * t['eta']:.2f}). Makers' tests of 5-inch propellers give 0.28 to 0.39, so the real flight time "
                                "is likely about a third shorter. Use propulsion.thrust_table, or type lower values.")
    if PROPULSION is not None:
        for nm, d in PROPULSION["types"].items():
            source = str(((d.get("prop_data") or {}).get("chosen") or {}).get("id", ""))
            if source.startswith("estimate:"):
                warnings.append(f"rotor type '{nm}': the thrust table is an ESTIMATE (no test of this motor with this propeller is in the data). "
                                "Put your own thrust-stand numbers into propulsion.thrust_table when you have them.")
            elif not source.startswith("table:"):
                warnings.append(f"rotor type '{nm}': worked out from the printed motor constants, not from a thrust test. Against makers' "
                                "tests this gave about 20% too little power and up to 1.5 x too much full-throttle thrust. "
                                "Use propulsion.thrust_table if you can get one.")
            if d["fit_error"] > 0.08:
                warnings.append(f"rotor type '{nm}': the power curve fits PyThrust's points only within "
                                f"{100 * d['fit_error']:.0f}%; hover power is that uncertain.")
    return errors, warnings


def print_rotor_table(n, out=print):
    """One line per rotor type: what the search will actually use (after inheritance, scaling and coefficients)."""
    tab = rotor_table(n)
    if AUTO is not None:
        import autosize
        for line in autosize.report(AUTO):
            out(line)
    out(f"Rotor types on this drone ({n} rotors):")
    seen = []
    for i, nm in enumerate(tab.names):
        if nm in seen:
            continue
        seen.append(nm)
        idx = [j + 1 for j, other in enumerate(tab.names) if other == nm]
        lo = tab.t_lo[i]
        out(f"  {nm:<10s} rotors {idx}: prop {tab.D_prop[i] * 1000:.0f} mm, {tab.m_rotor[i] * 1000:.0f} g, "
            f"thrust {lo:+.1f} to {tab.t_fwd[i]:+.1f} N, c_tau {tab.c_tau[i]:.4f} m, "
            f"wake {tab.L_exh_tot[i] * 1000:.0f} mm (x{tab.wake_w[i]:.2f}), "
            f"radius {tab.r_min[i]:.3f}-{tab.r_max[i]:.3f} m, "
            f"tilt {np.rad2deg(tab.tilt_lo[i]):.0f}-{np.rad2deg(tab.tilt_hi[i]):.0f} deg, "
            f"response {tab.time_constant[i] * 1000:.0f} ms")
        for note in ROTOR_TYPES[nm]["notes"]:
            out(f"             note: {note}")
        d = ROTOR_TYPES[nm]["derived"]
        if d is not None:
            f = d["full"]
            who = "all motors" if CFG["battery"]["max_thrust_load"] is None else \
                f"one motor while the drone draws {float(CFG['battery']['max_thrust_load']):.0f} W"
            out(f"             full throttle ({who}, battery at {100 * PROPULSION['pack']['max_thrust_charge']:.0f}% "
                f"charge, {f['voltage']:.1f} V): {f['rpm']:.0f} rpm, {f['current']:.1f} A, {f['power']:.0f} W, "
                f"throttle {f['throttle']:.2f} ({f['limit']})")
            pdata = d.get("prop_data")
            if pdata:                          # version 3.5: where the propeller numbers came from
                out(f"             prop data: {pdata['summary']}")
                for w in pdata["warnings"]:
                    out(f"             warning: {w}")
                for w in pdata["notes"]:
                    out(f"             note: {w}")
            for w in d.get("motor_notes") or []:
                out(f"             note: {w}")
            esc = d.get("esc")
            if esc:                            # version 3.10
                need_a = f"{esc['amps']:.0f} A at full throttle on a full battery ({esc['volts']:.1f} V), {100 * (esc['margin'] - 1):.0f}% to spare"
                out(f"             ESC: " + (f"{esc['size']} A continuous per motor or more ({need_a})" if esc["size"] else need_a)
                    + ("" if esc["typed"] is None else f"; yours: {esc['typed']:g} A"))
                for w in esc["warnings"]:
                    out(f"             warning: {w}")
    if PROPULSION is not None:
        pk = PROPULSION["pack"]
        line = f"Battery: {pk['name']}, {pk['energy_wh']:.0f} Wh, {pk['nominal_voltage']:.1f} V at half charge"
        if pk.get("max_current") is not None:
            line += f", max {pk['max_current']:.0f} A"
        if pk.get("full_throttle_current") is not None:
            line += ("; all motors at full throttle draw" if CFG["battery"]["max_thrust_load"] is None else
                     "; the hardest hover job draws") + f" {pk['full_throttle_current']:.0f} A"
        if battery_mass(CFG) > 0:
            line += f"; adds {battery_mass(CFG):.3f} kg to the hub"
        out(line)
        for w in pk.get("notes") or []:
            out(f"         note: {w}")
        if CFG["battery"]["pack"] and battery_mass(CFG) == 0:
            out("         note: no weight on the battery label (e.g. '750g') or in battery.mass: "
                "taken as already included in hub.mass")
    if len(BOX_NAMES) > 1:
        out("Boxes:")
        for b, nm in enumerate(BOX_NAMES):
            out(f"  {nm:<10s} size {np.round(BOX_DIMS[b], 3).tolist()} m at {np.round(BOX_C[b], 3).tolist()} m, "
                f"{BOX_MASS[b]:.3f} kg" + ("" if BOX_SOLID[b] else ", not solid")
                + ("" if BOX_WAKE[b] else ", wake may pass"))


# =============================================================================
# 5. Visualization
# =============================================================================
def _box_mesh(go, centre, half, color, name, opacity=0.25):
    cx, cy, cz = centre
    hx, hy, hz = half
    return go.Mesh3d(
        x=[cx - hx, cx - hx, cx + hx, cx + hx, cx - hx, cx - hx, cx + hx, cx + hx],
        y=[cy - hy, cy + hy, cy + hy, cy - hy, cy - hy, cy + hy, cy + hy, cy - hy],
        z=[cz - hz, cz - hz, cz - hz, cz - hz, cz + hz, cz + hz, cz + hz, cz + hz],
        i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
        j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
        k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
        opacity=opacity, color=color, name=name, showlegend=True
    )


def plot_configuration(r, u, spin, analysis, filepath):
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("\n[WARNING] Plotly is not installed. Skipping 3D visualization.")
        print("To generate 3D plots, please run: pip install plotly")
        return

    local_N = len(spin)
    tab = rotor_table(local_N)
    fig = go.Figure()

    # 1. Origin (where the arms start)
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0],
        mode='markers',
        marker=dict(size=8, color='black', symbol='cross'),
        name='Origin'
    ))

    # 2. Hub box and the other components
    for b, nm in enumerate(BOX_NAMES):
        fig.add_trace(_box_mesh(go, BOX_C[b], BOX_HE[b], 'orange' if b == 0 else 'purple',
                                'Battery Box' if b == 0 else nm))

    added_cw_legend = False
    added_ccw_legend = False
    p_prop = r + tab.offset_prop * u
    p_motor = r - tab.offset_motor * u
    ring = np.linspace(0.0, 2.0 * np.pi, 49)

    for i in range(local_N):
        is_cw = turn_name(spin[i]) == "CW"
        color = 'blue' if is_cw else 'red'
        name = 'CW Rotor' if is_cw else 'CCW Rotor'

        showlegend = False
        if is_cw and not added_cw_legend:
            showlegend = True
            added_cw_legend = True
        elif not is_cw and not added_ccw_legend:
            showlegend = True
            added_ccw_legend = True

        fig.add_trace(go.Scatter3d(
            x=[0, p_motor[0, i]], y=[0, p_motor[1, i]], z=[0, p_motor[2, i]],
            mode='lines',
            line=dict(color='gray', width=4),
            showlegend=False,
            hoverinfo='skip'
        ))

        fig.add_trace(go.Scatter3d(
            x=[p_motor[0, i], p_prop[0, i]], y=[p_motor[1, i], p_prop[1, i]], z=[p_motor[2, i], p_prop[2, i]],
            mode='lines',
            line=dict(color='dimgray', width=7),
            showlegend=False,
            hoverinfo='skip'
        ))

        fig.add_trace(go.Scatter3d(
            x=[r[0, i]], y=[r[1, i]], z=[r[2, i]],
            mode='markers',
            marker=dict(size=6, color=color),
            name=name,
            text=[f"rotor {i + 1} ({tab.names[i]})"],
            showlegend=showlegend
        ))

        # propeller disc drawn at its true size
        helper = np.array([1.0, 0.0, 0.0]) if abs(u[0, i]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(u[:, i], helper)
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(u[:, i], e1)
        circle = p_prop[:, i][:, None] + tab.R_prop[i] * (np.outer(e1, np.cos(ring)) + np.outer(e2, np.sin(ring)))
        fig.add_trace(go.Scatter3d(
            x=circle[0], y=circle[1], z=circle[2],
            mode='lines', line=dict(color=color, width=3), showlegend=False, hoverinfo='skip'
        ))

    vec_length = 0.08
    fig.add_trace(go.Cone(
        x=p_prop[0, :] + u[0, :] * vec_length,
        y=p_prop[1, :] + u[1, :] * vec_length,
        z=p_prop[2, :] + u[2, :] * vec_length,
        u=u[0, :],
        v=u[1, :],
        w=u[2, :],
        sizemode="absolute",
        sizeref=vec_length * 0.6,
        showscale=False,
        colorscale=[[0, 'green'], [1, 'green']],
        name='Thrust Vector',
        showlegend=True,
        hoverinfo='skip'
    ))

    title_spin = ",".join(["+1" if s > 0 else "-1" for s in spin])

    fig.update_layout(
        title=f"Spin Pattern: [{title_spin}]<br>"
              f"Goal {GOAL}: {analysis['goal_value']:.4f}, net score {analysis['net_score']:.4f}"
              + ("" if analysis["is_feasible"] else " (BREAKS A RULE)"),
        scene=dict(
            xaxis_title='X [m]',
            yaxis_title='Y [m]',
            zaxis_title='Z [m]',
            aspectmode='data'
        ),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )

    fig.write_html(filepath)


# =============================================================================
# 6. Validation & Reporting
# =============================================================================
GOAL_TEXT = {
    "balance": "balance (equal response in all directions, the original score)",
    "margin": "margin (weakest-direction force over the allowed attitudes / weight)",
    "payload": "payload (heaviest extra mass at goal.payload_position / drone mass)",
    "side_force": "side_force (sideways force in every horizontal direction while hovering / weight)",
    "efficiency": "efficiency (ideal arm-free straight-up hover power / actual hover power)",
    "compact": "compact (1 - farthest prop tip / largest allowed)",
    "fault_tolerance": "fault_tolerance (worst one-motor-out safety factor)",
    "agility": "agility (angular acceleration about every axis while hovering x control.scaling_length / g)",
    "contact_force": "contact_force (force a tool at goal.contact_point can press along goal.contact_direction / weight)",
    "tilt_range": "tilt_range (largest tilt from upright at which the hover job still fits / 90 deg)",
    "flight_time": "flight_time (hover minutes on the battery / minutes of the ideal arm-free straight-up drone)",
}


def attitude_text():
    if FULL_SPHERE:
        return "EVERY attitude"
    return f"every attitude within {np.rad2deg(ATT_CAP):.0f} deg of upright"


def broken_rules(a):
    """The must-haves a design misses, in words."""
    tol = CONSTRAINT_TOLERANCE
    return [text for bad, text in (
        (a["overlap_penalty"] > tol, "parts too close together"),
        (a["com_penalty"] > tol, "centre of mass too far off"),
        (a["rank_violation"] > tol, "kappa above control.kappa_max"),
        (not a["hover_ok"], "hover job not met"),
        (a["rotor_hit_violation"] > tol, "a wake blows too hard on a rotor"),
        (a["nf_violation"] > 1e-9, "a part sits right in a wake"),
        (a["failure_shortfall"] > 1e-9, "motor-failure job not met"),
        (a["tip_violation"] > tol, "too big (requirements.max_tip_radius)"),
        (a["flight_shortfall"] > 1e-9, "flight time below requirements.min_flight_time_min"),
        (a["arm_shortfall"] > 1e-9, "arm bending frequency too low")) if bad]


def wash_report(x, lim):
    """
    Version 3.7, for the report and the results file: what every rotor loses in the other rotors' streams, whose
    streams they are, and whether wind-tunnel tests cover the case.  None with wake.thrust_loss: off.
    """
    if THRUST_LOSS == 0.0:
        return None
    r, u = get_vectors(x)
    rows = wash.classify(r + lim.offset_prop * u, u, lim.R_prop, lim.wash_speed, lim.v_fwd, lim.v_rev, lim.ducted)
    return [dict(rotor=i + 1, loss_forward=float(lim.loss_fwd[i]), loss_reverse=float(lim.loss_rev[i]),
                 streams=[dict(rotor=j + 1, distance_diameters=d, axis_angle_deg=ang) for j, d, ang in row["sources"]],
                 tests=row["group"], why=row["why"]) for i, row in enumerate(rows)]


def wash_text(rows, analysis):
    """The report lines about thrust lost in other rotors' streams."""
    if rows is None:
        return ["Thrust lost in other rotors' air streams: not counted (wake.thrust_loss is off)"]
    head = f"Thrust lost in other rotors' air streams (strength {THRUST_LOSS:g}, every other rotor at full thrust): "
    hit = [row for row in rows if max(row["loss_forward"], row["loss_reverse"]) >= 0.005]
    if not hit:
        return [head + "less than 0.5% on every rotor"]
    before, after = analysis["hover_safety_factor_no_loss"], analysis["hover_safety_factor"]
    lines = [head + f"{len(hit)} of {len(rows)} rotors lose some, at worst "
             f"{100.0 * max(max(row['loss_forward'], row['loss_reverse']) for row in hit):.0f}%"
             + ("" if before is None else f"; hover safety factor {after:.3f} with it, {before:.3f} without")]
    for row in hit:
        from_ = ", ".join(f"rotor {q['rotor']} ({q['distance_diameters']:.1f} prop diameters away along its stream, axes "
                          f"{q['axis_angle_deg']:.0f} deg apart)" for q in row["streams"]) or "several weak streams"
        parts = [f"{100.0 * row[k]:.0f}% {way}" for k, way in (("loss_forward", "pushing forward"), ("loss_reverse", "in reverse"))
                 if row[k] >= 0.005]
        lines.append(f"  rotor {row['rotor']}: up to {' and '.join(parts)}, from {from_}")
        if row["tests"] in ("rough", "not covered"):
            lines.append(("    ROUGH ESTIMATE" if row["tests"] == "rough" else "    WARNING: NOT COVERED by any test found")
                         + f": {', '.join(row['why'])}")
    if any(ROTOR_TYPES[nm]["pitch_from"] == "typical value" for nm in set(analysis["limits"].names)):
        lines.append(f"  (propeller pitch not given: {wash.TYPICAL_PITCH_RATIO:g} x diameter assumed; set propulsion.prop or "
                     "propeller.pitch. Flatter propellers lose more)")
    lines.append("  (the hover power below does not include the extra power a rotor needs in moving air)")
    return lines


def validate_and_report(res_x, spin, f=None):
    analysis = analyze_configuration(res_x, spin, detail=True)
    r, u = get_vectors(res_x)
    tab = rotor_table(len(spin))

    def output(msg):
        print(msg)
        if f:
            f.write(msg + "\n")

    output("\n--- INDEPENDENT VALIDATION ---")
    radii = np.linalg.norm(r, axis=0)
    bounds_ok = bool(np.all(radii <= tab.r_max + 1e-5) and np.all(radii >= tab.r_min - 1e-5))
    output(f"Rotor positions within their radial bounds: {bounds_ok} "
           f"(Max: {np.max(radii):.4f} m; farthest prop tip {analysis['max_tip_radius']:.4f} m)")

    u_norms = np.linalg.norm(u, axis=0)
    u_ok = np.allclose(u_norms, 1.0)
    output(f"Thrust vectors are unit vectors: {u_ok}")

    rank_F = int(np.sum(analysis["s_F"] > 1e-4))
    rank_W = int(np.sum(analysis["s_W"] > 1e-4))
    output(f"Force Matrix Rank: {rank_F} (Expected: 3)")
    output(f"Wrench Matrix Rank: {rank_W} (Expected: 6)")

    output(f"Force Singular Values (m/s^2/N): {np.round(analysis['s_F'], 4)}")
    output(f"Scaled Torque Singular Values:   {np.round(analysis['s_M'], 4)}")
    output(f"Combined Wrench Singular Values: {np.round(analysis['s_W'], 4)}")
    output(f"Condition number kappa(W):       {analysis['kappa']:.2f} (Limit <= {KAPPA_MAX:g})")
    output(f"Composite Optimization Score:    {analysis['composite_score']:.4f}")
    if GOAL == "balance":
        top = np.sqrt(np.sum(tab.auth_rel ** 2) / 3.0) / analysis["total_mass"] if tab.weighted \
            else np.sqrt(len(spin) / 3.0) / analysis["total_mass"]
        output(f"  Weakest direction {analysis['sigma_min_W']:.4f} = {100.0 * analysis['sigma_min_W'] / top:.1f}% of the most "
               f"any layout with this mass can have ({top:.4f})")
    output(
        f"Aero Wake Penalties -> Hardware: {analysis['aero_hw_penalty']:.4f}, "
        f"Stream-vs-Stream: {analysis['aero_stream_penalty']:.4f}, "
        f"Max Single Rotor Hit: {analysis['max_single_rotor_hit']:.4f} (Limit <= {MAX_SINGLE_ROTOR_HIT}), "
        f"Near-Field Excess: {analysis['nf_violation']:.6f} m"
    )
    output(f"Goal: {GOAL_TEXT[GOAL]} = {analysis['goal_value']:.4f}")
    output(f"Net Score (Goal + tie-break - Aero): {analysis['net_score']:.4f}")
    if abs(analysis["goal_score"]) > 1e-12 and analysis["aero_penalty"] >= 5e-4 * abs(analysis["goal_score"]):
        output(f"  The wake penalty takes {100.0 * analysis['aero_penalty'] / abs(analysis['goal_score']):.1f}% of the goal score "
               f"(wake.weight_hardware and weight_stream set this trade-off)")

    output(
        f"Minimum Physical Clearance: {analysis['min_clearance']:.6f} m "
        f"(Required: >= {d_clearance} m) -> OK: "
        f"{analysis['min_clearance'] >= d_clearance - 1e-5 or analysis['overlap_penalty'] < 1e-8}"
    )
    weight = analysis["total_mass"] * GRAVITY
    com = analysis["com_vector"]
    output(f"Total mass: {analysis['total_mass']:.3f} kg (weight {weight:.2f} N); centre of mass at "
           f"{np.round(com, 4).tolist()} m ({np.linalg.norm(com - COM_TARGET) * 1000:.1f} mm from its target, "
           f"limit {COM_TOLERANCE * 1000:.0f} mm)")
    reserve = f"+-{np.round(TORQUE_RESERVE, 3).tolist()} N*m to steer" + (" on all axes at once" if TORQUE_MODE == "all_axes" else "")
    if SIDE_RESERVE > 0:
        reserve += f" and {SIDE_RESERVE:g} N of side force"
    output(
        f"Hover in {attitude_text()} while keeping {reserve} (exact): "
        f"weakest-direction force {analysis['hover_min_force']:.2f} N = {analysis['hover_min_force'] / weight:.3f} x weight; "
        f"safety factor {analysis['hover_safety_factor']:.3f} (>= 1 needed"
        + (f", includes the {WEIGHT_MARGIN:g} x weight margin)" if WEIGHT_MARGIN != 1.0 else ")")
    )
    if analysis["thrust_needed"] is not None and np.isfinite(analysis["thrust_needed"]):
        need_t = analysis["thrust_needed"]
        output(f"  Motor strength: that job at the real weight needs {100.0 * need_t:.0f}% of the max thrust in the config"
               + (f", so it still works with motors up to {100.0 * (1.0 - need_t):.0f}% weaker (warm motors, low battery, optimistic data)"
                  if need_t <= 1.0 else ": MORE than these motors have"))
    if analysis["simple_split"] is not None:
        sp = analysis["simple_split"]
        output(f"  With the plain least-squares mixer table alone (no re-sharing of thrust near a limit): weakest-direction "
               f"force {sp['min_force']:.2f} N = {sp['min_force'] / weight:.3f} x weight, safety factor "
               f"{sp['safety_factor']:.3f} at the real weight" + ("" if sp["safety_factor"] >= 1.0 else
               ". Below 1: the flight controller must re-share thrust between the rotors to do the full job"))
    for line in wash_text(wash_report(res_x, analysis["limits"]), analysis):
        output(line)
    if analysis["hover_min_weight"] > 0:
        light = weight * MIN_WEIGHT_FACTOR
        output(f"  One-way motors: the drone must weigh at least {analysis['hover_min_weight']:.2f} N "
               f"({analysis['hover_min_weight'] / weight:.2f} x its weight) to keep that reserve; "
               f"checked down to {light:.2f} N (hover_check.min_weight_factor = {MIN_WEIGHT_FACTOR:g}).")
    output(f"Hover check used for feasibility: {HOVER_METHOD}" +
           (" (original 42 tests: gravity along +-x, +-y, +-z)" if HOVER_METHOD == "axis_tests"
            else (" (every direction)" if FULL_SPHERE else " (every direction inside the attitude cap)")))
    if analysis["payload_kg"] is not None:
        output(f"Payload capacity at {PAYLOAD_POS.tolist()} m while keeping the hover job: +{analysis['payload_kg']:.3f} kg")
    if analysis["side_force_n"] is not None:
        output(f"Sideways force in every horizontal direction while hovering with the torque reserve: "
               f"{analysis['side_force_n']:.2f} N = {analysis['side_force_n'] / weight:.3f} x weight")
    if analysis["agility_rad_s2"] is not None:
        output(f"Angular acceleration available about every axis while hovering in {attitude_text()}"
               + (f" (keeping {SIDE_RESERVE:g} N of side force)" if SIDE_RESERVE > 0 else "")
               + f": {analysis['agility_rad_s2']:.1f} rad/s^2")
    if analysis["contact_force_n"] is not None:
        output(f"Contact force a tool at {np.round(CONTACT_POS, 4).tolist()} m can press along "
               f"{np.round(CONTACT_DIR, 3).tolist()} while hovering with the reserves: "
               f"{analysis['contact_force_n']:.2f} N = {analysis['contact_force_n'] / weight:.3f} x weight")
    if analysis["tilt_range_rad"] is not None:
        output(f"Tilt range: the hover job still fits up to {np.rad2deg(analysis['tilt_range_rad']):.1f} deg from upright "
               f"(required {np.rad2deg(ATT_CAP):.0f} deg)")
    pw = analysis["power"]
    if pw is not None:
        ref = reference_power(tab, analysis["total_mass"])
        model = "PyThrust motor/prop curves" if np.any(tab.p_pow != 1.5) or tab.power_offset > 0 else "momentum theory"
        on_best = pw["direction"] is not None
        if on_best:
            line = f"Hover power on its best side ({model}, best thrust split): {pw['used']:.0f} W"
        else:
            line = (f"Hover power ({model}, best thrust split): upright {pw['upright']:.0f} W"
                    + (f", over {pw['attitudes']} attitudes {pw['best']:.0f}-{pw['worst']:.0f} W (mean {pw['mean']:.0f} W)"
                       if pw["attitudes"] > 1 else ""))
        line += f"; {pw['used'] / ref:.2f} x the same rotors all pointing up at this total mass"
        if pw["flight_time_min"] is not None:
            line += (f"; hover time {pw['flight_time_min']:.1f} min on {BATTERY_WH:.0f} Wh"
                     + (" (battery model: sag, cutoff, current limit)" if FLIGHT_TABLE is not None else ""))
            if REQ_FLIGHT_MIN > 0:
                line += f" (required >= {REQ_FLIGHT_MIN:g})"
        output(line)
        if on_best:
            d = pw["direction"]
            lean = np.rad2deg(np.arccos(np.clip(d @ UP_AXIS, -1.0, 1.0)))
            output(f"  Best side: the body direction [{d[0]:.3f}, {d[1]:.3f}, {d[2]:.3f}] points to the sky, {lean:.0f} deg from the up axis"
                   " (the cheapest of all allowed directions)")
        around = hover_power_all_round(analysis["wrench_matrix"], analysis["total_mass"], analysis["limits"])

        def minutes(w):
            t = flight_minutes(w + AVIONICS_W)
            return "" if t is None else f" ({t:.1f} min)"
        if around is not None and (not UPRIGHT_JOB or ATT_CAP > 1e-6):
            what = (f"leaning at the {np.rad2deg(ATT_CAP):.0f} deg limit" if UPRIGHT_JOB
                    else "over 60 directions all round")
            output(f"  The same hover {what}: {around[0]:.0f} W on average{minutes(around[0])}, "
                   f"{around[1]:.0f} W in the worst direction{minutes(around[1])}")
            if on_best:
                output(f"  Upright: {pw['upright']:.0f} W{minutes(pw['upright'])}")
        if UPRIGHT_JOB and ATT_CAP > 1e-6:
            side = best_side(analysis["wrench_matrix"], analysis["total_mass"], analysis["limits"])
            if side is not None and side[0] < 0.99 * pw["upright"]:
                lean = np.rad2deg(np.arccos(np.clip(side[1] @ UP_AXIS, -1.0, 1.0)))
                output(f"  Leaning {lean:.0f} deg would be cheaper than upright: {side[0]:.0f} W{minutes(side[0])}, with "
                       f"[{side[1][0]:.3f}, {side[1][1]:.3f}, {side[1][2]:.3f}] pointing to the sky")
        shown, where = (pw["used_thrusts"], "Best-side") if on_best else (pw["upright_thrusts"], "Upright")
        output(f"  {where} hover thrusts [N]: {np.round(shown, 2).tolist()}")
        hov = hover_operating_points(tab, shown)
        if hov is not None:
            for row in hov["rotors"]:
                if row["current_A"] is not None:
                    output(f"  rotor {row['rotor']} ({row['type']}): {row['thrust_N']:.2f} N = throttle "
                           f"{row['throttle']:.2f}, {row['rpm']:.0f} rpm, {row['current_A']:.1f} A"
                           + (f" of {row['current_limit_A']:.0f} A" if row["current_limit_A"] else ""))
                elif row["thrust_N"] < 0.0 and ROTOR_TYPES[row["type"]]["derived"] is not None:
                    output(f"  rotor {row['rotor']} ({row['type']}): {row['thrust_N']:.2f} N in reverse "
                           "(no propeller data in that direction)")
            if hov["battery_current_A"] is not None:
                output(f"  Battery while hovering {'on the best side' if on_best else 'upright'}: {hov['battery_current_A']:.1f} A"
                       + (f", {hov['c_rate']:.1f} C per cell" if hov["c_rate"] is not None else ""))
    most = PROPULSION["pack"].get("most_power_w") if PROPULSION is not None else None
    if most is not None and pw is not None and CFG["battery"]["max_thrust_load"] is not None:
        # version 3.8.1: the limits above let every motor reach its max thrust; the pack has to feed them all
        output(f"  Battery limit: the pack gives at most {most:.0f} W when nearly empty. The max thrust assumes it feeds "
               f"{float(CFG['battery']['max_thrust_load']):.0f} W; payload, side force, agility, contact force and the one-motor-out "
               "numbers do not check the watts they need.")
        if analysis["payload_kg"]:
            heavy = hover_power(analysis["wrench_matrix"], analysis["total_mass"], analysis["limits"], analysis["payload_kg"],
                                PAYLOAD_POS - com)
            watts = float("inf") if heavy is None else heavy["worst"] + AVIONICS_W
            if watts > most:
                output(f"  WARNING: just hovering with that payload needs {watts:.0f} W, more than the pack gives: "
                       "the payload number is too high for this battery.")
    mf = analysis["motor_failure"]
    if mf is not None:
        cap_txt = "every attitude" if FAIL_CAP >= np.pi - 1e-12 else f"within {np.rad2deg(FAIL_CAP):.0f} deg of upright"
        output(f"One motor stopped ({cap_txt}, {FAIL_TR_SCALE:g} x torque reserve): full control kept in "
               f"{int(np.sum(mf['full_control']))}/{len(mf['full_control'])} cases; safety factor per stopped rotor "
               f"{np.round(mf['safety_factors'], 2).tolist()} (>= 1 = still does that job)"
               + (f" -> requirement {'MET' if mf['ok'] else 'NOT met'}" if REQ_FAIL else ""))
    if REQ_TIP > 0:
        output(f"Farthest prop tip {analysis['max_tip_radius']:.4f} m (required <= {REQ_TIP:g} m)")
    if analysis["arm_frequency_hz"] is not None:
        hz = analysis["arm_frequency_hz"]
        output(f"Arms (tube clamped at the hub surface, rotor as tip mass): lowest bending frequency {np.min(hz):.0f} Hz "
               f"(rotor {int(np.argmin(hz)) + 1}); at full thrust a tip moves up to {np.max(analysis['arm_deflection_m']) * 1000:.2f} mm "
               f"and its thrust axis tilts up to {np.rad2deg(np.max(analysis['arm_tilt_rad'])):.2f} deg"
               + (f" (required >= {REQ_ARM_HZ:g} Hz)" if REQ_ARM_HZ > 0 else ""))
    if analysis["band_penalty"] != 0.0:
        output(f"Note: this design uses part of the constraint tolerance (cost in the score: {analysis['band_penalty']:.4f}).")
    if tab.weighted:
        output("Balance score and kappa weigh each rotor by its thrust range (control.thrust_weighted_balance).")
    if not tab.uniform or np.ptp(tab.time_constant) > 0:
        output(f"Thrust response times per rotor [ms]: {np.round(tab.time_constant * 1000).astype(int).tolist()} "
               f"(static model: slow rotors should carry weight, fast ones should steer)")
    tilts = np.arccos(np.clip(u[2], -1.0, 1.0))
    tilt_ok = bool(np.all(tilts <= tab.tilt_hi + 1e-5) and np.all(tilts >= tab.tilt_lo - 1e-5))
    reasons = broken_rules(analysis) + ([] if bounds_ok else ["a rotor is outside geometry.radius_min / radius_max"]) \
        + ([] if tilt_ok else ["a thrust axis is outside geometry.tilt_range_deg"])
    analysis["is_feasible"] = bool(analysis["is_feasible"] and bounds_ok and tilt_ok)
    output(f"Hardware & Hover Feasibility: {analysis['is_feasible']}"
           + (f" -> broken: {'; '.join(reasons)}" if reasons else ""))
    output("------------------------------\n")
    return analysis


def rotor_rows(res_x, spin):
    """One record per rotor for the JSON file and the mount table."""
    r, u = get_vectors(res_x)
    tab = rotor_table(len(spin))
    p_prop = r + tab.offset_prop * u
    p_motor = r - tab.offset_motor * u
    lim = limits_in_wash(tab, p_prop, u)
    rows = []
    for i in range(len(spin)):
        arm = p_motor[:, i]
        arm_len = float(np.linalg.norm(arm))
        rows.append({
            "rotor": i + 1,
            "type": tab.names[i],
            "spin": turn_name(spin[i]),
            "x_m": float(r[0, i]), "y_m": float(r[1, i]), "z_m": float(r[2, i]),
            "axis_x": float(u[0, i]), "axis_y": float(u[1, i]), "axis_z": float(u[2, i]),
            "motor_x_m": float(p_motor[0, i]), "motor_y_m": float(p_motor[1, i]), "motor_z_m": float(p_motor[2, i]),
            "prop_x_m": float(p_prop[0, i]), "prop_y_m": float(p_prop[1, i]), "prop_z_m": float(p_prop[2, i]),
            "arm_length_m": arm_len,
            "arm_azimuth_deg": float(np.rad2deg(np.arctan2(arm[1], arm[0]))),
            "arm_elevation_deg": float(np.rad2deg(np.arcsin(np.clip(arm[2] / max(arm_len, 1e-12), -1.0, 1.0)))),
            "tilt_from_up_deg": float(np.rad2deg(np.arccos(np.clip(float(u[:, i] @ UP_AXIS), -1.0, 1.0)))),
            "prop_diameter_m": float(tab.D_prop[i]),
            "thrust_min_N": float(tab.t_lo[i]), "thrust_max_N": float(tab.t_fwd[i]),
            # version 3.7: the same limits with the worst thrust loss in the other rotors' streams
            "thrust_min_in_stream_N": float(lim.t_lo[i]), "thrust_max_in_stream_N": float(lim.t_fwd[i]),
            "rotor_mass_kg": float(tab.m_rotor[i]),
        })
    return rows


class _SpinResult:
    """Keep the strongest valid layout or, if none passes, the least violation."""
    def __init__(self, spin):
        self.spin = spin
        self.best = None
        self._rank = None

    def consider(self, x, analysis):
        feasible = bool(analysis["is_feasible"])
        rank = (feasible, analysis["net_score"] if feasible else -total_violation(analysis))
        if self._rank is None or rank > self._rank:
            # Refinement may overwrite the optimizer's result in place.
            self.best = {
                "spin": self.spin, "res": SimpleNamespace(x=np.copy(x)),
                "score": analysis["sigma_min_W"], "composite_score": analysis["composite_score"],
                "net_score": analysis["net_score"], "feasible": feasible,
            }
            self._rank = rank


def _best_feasible(records):
    """Break ties in input order and leave all-failed batches without a winner."""
    return max((r for r in records if r["feasible"]), key=lambda r: r["net_score"], default=None)


def _worker_init(n_rotors):
    """Initializes each worker process by loading cached Numba code before DE starts."""
    dummy_x = np.full(n_rotors * 5, 0.15)
    dummy_spin = np.ones(n_rotors)
    _ = objective_function(dummy_x, dummy_spin)


def _wrap_if_safe(x, fun, spin):
    xw = wrap_periodic_angles(x)
    fw = float(objective_function(xw, spin))
    if fw <= fun + 1e-12 and analyze_configuration(xw, spin)["is_feasible"] >= analyze_configuration(x, spin)["is_feasible"]:
        return xw, fw
    return x, float(fun)


def _polish_worker(task):
    """Local refinement of one DE result; also the entry point for parallel refinement."""
    x0, fun0, spin, bounds, mode, settings = task
    x_best, fun_best = np.copy(x0), float(fun0)
    before = float(objective_function(x0, spin))
    steps = {"both": ("smooth", "cobyla")}.get(mode, (mode,))
    for step in steps:                       # each step goes on from the best design so far
        if step == "smooth":
            px, pfun = smooth_polish(x_best, spin, bounds, maxiter=settings["smooth_maxiter"])
        elif step == "cobyla":
            px, pfun = cobyla_polish(x_best, spin, bounds, maxiter=settings["cobyla_maxiter"])
        else:
            polished = minimize(objective_function, x_best, args=(spin,), method='Powell', bounds=bounds,
                                options={'maxiter': settings["powell_maxiter"], 'ftol': settings["powell_ftol"]})
            px, pfun = polished.x, float(polished.fun)
        if pfun < fun_best:
            x_best, fun_best = np.copy(px), float(pfun)
    print(f"  Refinement ({' then '.join(steps)}) changed the score from {-before:.4f} to {-min(fun_best, before):.4f}")
    return _wrap_if_safe(x_best, fun_best, spin)


def _print_run_summary(res, analysis):
    print(f"  Optimizer Success: {res.success} ({res.message})")
    print(
        f"  Goal ({GOAL}): {analysis['goal_value']:.4f} | "
        f"Wrench: {analysis['sigma_min_W']:.4f} | "
        f"Composite: {analysis['composite_score']:.4f} | "
        f"Hover safety factor: {analysis['hover_safety_factor']:.3f} | "
        f"Aero (HW: {analysis['aero_hw_penalty']:.4f}, Stream: {analysis['aero_stream_penalty']:.4f}, "
        f"MaxHit: {analysis['max_single_rotor_hit']:.4f}, NF: {analysis['nf_violation']:.5f}) | "
        f"Feasible: {analysis['is_feasible']}"
    )
    if not analysis['is_feasible']:
        print(
            f"    Hard Violations -> Overlap: {analysis['overlap_penalty']:.2e}, "
            f"COM: {analysis['com_penalty']:.2e}, "
            f"Rank: {analysis['rank_violation']:.2f}, Hover: {analysis['hover_penalty']:.2f}, "
            f"RotorHit: {analysis['rotor_hit_violation']:.4f}, NF: {analysis['nf_violation']:.5f}, "
            f"MotorOut: {analysis['failure_shortfall']:.3f}, FlightTime: {analysis['flight_shortfall']:.3f}, "
            f"Tip: {analysis['tip_violation']:.4f}, ArmFreq: {analysis['arm_shortfall']:.3f}"
        )


def print_run_spread(runs):
    """How far the independent runs of one spin pattern agree: the only sign that the search has converged."""
    good = sorted((r["net_score"] for r in runs if r["valid"]), reverse=True)
    print(f"\nRuns that ended with a valid design: {len(good)} of {len(runs)}")
    if not good:
        return
    print("  Net scores, best first: " + ", ".join(f"{v:.4f}" for v in good))
    if len(good) == 1:
        print("  One run says nothing about how good this is: use several (search.runs, without --fast) before you trust it.")
        return
    second = good[min(2, len(good) - 1)]
    gap = (good[0] - second) / max(abs(good[0]), 1e-12)
    if gap > 0.02:
        print(f"  WARNING: the best runs differ by {100.0 * gap:.1f}%, so a better design probably exists: "
              "use more runs or more generations (search.runs, search.maxiter).")
    else:
        print(f"  The best runs agree within {100.0 * gap:.1f}%.")


def preflight_seed_check(spin, on_feasible=None):
    print("\nPre-flight seed check:")
    any_feasible = False
    for pos_m, tilt_d, sw_s in SEED_CONFIGS:
        g = seed_guess(spin, pos_m, tilt_d, sw_s)
        a = analyze_configuration(g, spin)
        any_feasible |= a["is_feasible"]
        if a["is_feasible"] and on_feasible is not None:
            on_feasible(g, a)
        print(
            f"  pos={pos_m:.3f} tilt={tilt_d:5.1f} swirl={sw_s:+.0f} | "
            f"nf={a['nf_violation']:.5f} overlap={a['overlap_penalty']:.2e} "
            f"aero_hw={a['aero_hw_penalty']:.3f} hover={a['hover_penalty']:.2f} "
            f"feasible={a['is_feasible']}"
        )
    if not any_feasible:
        print("  WARNING: none of the fixed starting layouts is feasible.")
    return any_feasible


# =============================================================================
# 7. Main Execution Loop
# =============================================================================
CURATED_8 = [
    np.array([ 1., -1.,  1., -1.,  1., -1.,  1., -1.]),  # Alternating
    np.array([ 1.,  1., -1., -1.,  1.,  1., -1., -1.]),  # Pairs
    np.array([ 1.,  1.,  1.,  1., -1., -1., -1., -1.]),  # Halves
    np.array([ 1., -1., -1.,  1.,  1., -1., -1.,  1.]),  # Mirrored
    np.array([ 1., -1.,  1.,  1., -1.,  1., -1., -1.]),  # Offset Alternating 1
    np.array([-1.,  1., -1., -1.,  1., -1.,  1.,  1.]),  # Offset Alternating 2
    np.array([ 1.,  1., -1.,  1., -1., -1.,  1., -1.]),  # Custom Symmetrical 1
    np.array([-1., -1.,  1., -1.,  1.,  1., -1.,  1.]),  # Custom Symmetrical 2
]


def mirror_matters():
    """
    Flipping every propeller's direction gives the mirror image of a design.  That is the same problem again when the
    hub sits in the middle and nothing else has a place of its own.
    """
    return bool(len(BOX_NAMES) > 1 or GOAL == "contact_force" or np.any(BOX_C[0] != 0.0) or np.any(COM_TARGET != 0.0)
                or np.any(PAYLOAD_POS != 0.0) or np.count_nonzero(UP_AXIS) > 1)


def identical_rotor_spins(n):
    """
    Version 3.6: with identical rotors the search may put any rotor anywhere, so two patterns with the same number of
    CCW rotors are the SAME problem with the rotors renumbered (70 balanced patterns of 8 rotors = one problem).  Only
    the count matters: half and half first, then one and two more of one kind.
    """
    counts = []
    for extra in range(3):
        for c in ((n + 1) // 2 + extra, n // 2 - extra):
            if 0 < c < n and c not in counts and (c >= n / 2.0 or mirror_matters()):
                counts.append(c)
    out = []
    for c in counts:
        spin = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n)])
        for i in (range(1, n, 2) if c > int(np.sum(spin > 0)) else range(0, n, 2)):
            have = int(np.sum(spin > 0))
            if have == c:
                break
            spin[i] = 1.0 if c > have else -1.0
        out.append(spin)
    return out


def build_spin_list(n, spec, num_spins, test_all):
    """Spin patterns to optimize: an explicit list from the config, or 'curated' / 'all' patterns."""
    if isinstance(spec, list):
        pats = [parse_spin_pattern(p, n) for p in spec]
        if rotor_table(n).uniform and len(set(int(np.sum(p > 0)) for p in pats)) < len(pats):
            print("NOTE: all rotors are the same, so patterns with the same number of CCW rotors are one and the same "
                  "problem; score differences between them are run-to-run scatter.")
        return pats
    if rotor_table(n).uniform:
        combs = identical_rotor_spins(n)
        return combs if test_all else combs[:max(1, min(num_spins, len(combs)))]
    all_combs = []
    for pos_indices in combinations(range(n), n // 2):
        spin = np.full(n, -1.0)
        spin[list(pos_indices)] = 1.0
        all_combs.append(spin)
    if spec == "curated" and n == 8:
        combs = []
        for c in CURATED_8:
            for idx, ac in enumerate(all_combs):
                if np.array_equal(c, ac):
                    combs.append(ac)
                    all_combs.pop(idx)
                    break
        combs.extend(all_combs)
    elif spec == "curated":
        # no hand-picked list for this rotor count: start with the alternating pattern (+-+-...), then the rest
        alt = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n)])
        combs = [alt] + [c for c in all_combs if not np.array_equal(c, alt)]
    else:
        combs = all_combs
    if LAYOUT is not None and len(LAYOUT) == n and len(set(LAYOUT)) > 1:
        groups = {}
        for idx, nm in enumerate(LAYOUT):
            groups.setdefault(nm, []).append(idx)
        balanced = [c for c in combs if all(abs(int(np.sum(c[idxs]))) <= (len(idxs) % 2) for idxs in groups.values())]
        if balanced:
            if spec == "curated" and n != 8:
                type_alt = np.empty(n, dtype=float)
                flip = 0
                for idxs in groups.values():
                    for k, pos in enumerate(idxs):
                        type_alt[pos] = 1.0 if (k + flip) % 2 == 0 else -1.0
                    if len(idxs) % 2 == 1:
                        flip ^= 1
                if int(np.sum(type_alt == 1.0)) != n // 2:
                    type_alt = -type_alt
                for idx, c in enumerate(balanced):
                    if np.array_equal(c, type_alt):
                        if idx != 0:
                            balanced.insert(0, balanced.pop(idx))
                        break
            combs = balanced
    if not test_all:
        combs = combs[:max(1, min(num_spins, len(combs)))]
    return combs


def result_record(result, is_best, analysis):
    """Everything about one finished design, for the JSON file."""
    x, spin = result['res'].x, result['spin']
    r, u = get_vectors(x)
    pw, mf = analysis["power"], analysis["motor_failure"]
    return {
        "is_overall_best": bool(is_best),
        "feasible": bool(analysis["is_feasible"]),
        "program_version": VERSION,
        "spin": spin.tolist(),
        "spin_note": f"+1 = CCW, -1 = CW; {TURN_NOTE}",
        "wrench_score": float(analysis["sigma_min_W"]),
        "composite_score": float(analysis["composite_score"]),
        "goal": GOAL,
        "goal_value": float(analysis["goal_value"]),
        "net_score": float(analysis["net_score"]),
        "positions": r.tolist(),
        "orientations": u.tolist(),
        "raw_x": np.asarray(x).tolist(),
        "rotors": rotor_rows(x, spin),
        "total_mass_kg": float(analysis["total_mass"]),
        "battery_mass_kg": battery_mass(CFG),
        "battery_pack": CFG["battery"]["pack"],
        "hub_size_m": [float(v) for v in CFG["hub"]["size"]],
        "hub_position_m": [float(v) for v in CFG["hub"]["position"]],
        "battery_positions_m": CFG["battery"]["positions"],
        "automatic_battery": None if AUTO is None else {**{k: AUTO[k] for k in ("target", "reached", "valid", "layout")},
                                                        **{k: AUTO["best"].get(k) for k in ("name", "count", "source", "minutes")}},
        "centre_of_mass_m": analysis["com_vector"].tolist(),
        "kappa": float(analysis["kappa"]),
        "hover_min_force_N": float(analysis["hover_min_force"]),
        "hover_safety_factor": float(analysis["hover_safety_factor"]),
        "weight_margin": WEIGHT_MARGIN,
        "motor_strength_needed": analysis["thrust_needed"],       # share of the max thrust that the job at the real weight needs
        "simple_split_safety_factor": None if analysis["simple_split"] is None else analysis["simple_split"]["safety_factor"],
        "simple_split_min_force_N": None if analysis["simple_split"] is None else analysis["simple_split"]["min_force"],
        "hover_safety_factor_without_stream_loss": analysis["hover_safety_factor_no_loss"],
        "thrust_loss_strength": THRUST_LOSS,
        "thrust_loss_in_streams": wash_report(x, analysis["limits"]),
        "hover_check": HOVER_METHOD,
        "attitude_cap_deg": float(np.rad2deg(ATT_CAP)),
        "max_tip_radius_m": float(analysis["max_tip_radius"]),
        "payload_capacity_kg": None if analysis["payload_kg"] is None else float(analysis["payload_kg"]),
        "side_force_N": None if analysis["side_force_n"] is None else float(analysis["side_force_n"]),
        "angular_accel_rad_s2": None if analysis["agility_rad_s2"] is None else float(analysis["agility_rad_s2"]),
        "contact_force_N": None if analysis["contact_force_n"] is None else float(analysis["contact_force_n"]),
        "tilt_range_deg": None if analysis["tilt_range_rad"] is None else float(np.rad2deg(analysis["tilt_range_rad"])),
        "hover_power_W": None if pw is None else {k: pw[k] for k in ("used", "upright", "mean", "best", "worst")},
        "hover_time_attitude": None if pw is None else "upright" if UPRIGHT_JOB else HOVER_ATTITUDE,     # what hover_time_min is for
        "best_hover_direction": None if pw is None or pw["direction"] is None else np.asarray(pw["direction"]).tolist(),
        "best_hover_thrusts_N": None if pw is None or pw["direction"] is None else np.asarray(pw["used_thrusts"]).tolist(),
        "hover_time_min": None if pw is None else pw["flight_time_min"],
        "upright_hover_thrusts_N": None if pw is None else np.asarray(pw["upright_thrusts"]).tolist(),
        "hover_directions": None if pw is None else [np.asarray(d).tolist() for d in hover_attitudes()],
        "hover_thrusts_N": None if pw is None else [np.asarray(T).tolist() for T in pw["thrusts"]],
        "upright_hover_operating_points": (None if pw is None else
                                           hover_operating_points(rotor_table(len(spin)), pw["upright_thrusts"])),
        "one_motor_out_safety_factors": None if mf is None else [float(v) for v in mf["safety_factors"]],
        "one_motor_out_full_control": None if mf is None else [bool(v) for v in mf["full_control"]],
        "arm_bending_frequency_hz": None if analysis["arm_frequency_hz"] is None else analysis["arm_frequency_hz"].tolist(),
        "arm_tip_deflection_at_full_thrust_m": None if analysis["arm_deflection_m"] is None else analysis["arm_deflection_m"].tolist(),
        # mixer data, body axes, torques about the centre of mass:
        #   wrench = wrench_matrix @ thrusts      (6 x N: Fx Fy Fz Mx My Mz per newton of each rotor)
        #   thrusts = allocation_matrix @ wrench  (N x 6: least-squares split; add null-space moves to stay within limits)
        "inertia_tensor_kgm2": analysis["inertia_tensor"].tolist(),
        "wrench_matrix": analysis["wrench_matrix"].tolist(),
        "allocation_matrix": np.linalg.pinv(analysis["wrench_matrix"]).tolist(),
    }


def write_mount_table(path, records):
    """CSV with one line per rotor of every reported design (for CAD and for the build)."""
    rows = []
    for k, rec in enumerate(records):
        for row in rec["rotors"]:
            rows.append({"design": k + 1, "valid": rec["feasible"], "is_overall_best": rec["is_overall_best"], **row})
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in row.items()})


def write_mixer_table(path, records):
    """
    CSV with one line per rotor: its column of the wrench matrix (force and torque about the centre of mass per
    newton of thrust, body axes) and its row of the allocation matrix (newtons of thrust per unit of each
    wrench component, least-squares split).  This is the table a flight-controller mixer is built from.
    """
    axes = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["design", "valid", "is_overall_best", "rotor", "type", "spin", "thrust_min_N", "thrust_max_N"]
                        + [f"wrench_{a}_per_N" for a in axes] + [f"thrust_N_per_{a}" for a in axes])
        for k, rec in enumerate(records):
            Gm, Am = np.array(rec["wrench_matrix"]), np.array(rec["allocation_matrix"])
            for i, row in enumerate(rec["rotors"]):
                writer.writerow([k + 1, rec["feasible"], rec["is_overall_best"], row["rotor"], row["type"], row["spin"],
                                 f"{row['thrust_min_N']:.4f}", f"{row['thrust_max_N']:.4f}"]
                                + [f"{v:.8f}" for v in Gm[:, i]] + [f"{v:.8f}" for v in Am[i, :]])


def _rpy_from_z(zaxis):
    """URDF roll, pitch, yaw of a frame whose z axis is `zaxis`; its x axis is kept horizontal, so pitch is 0."""
    z = np.asarray(zaxis, float) / np.linalg.norm(zaxis)
    roll = float(np.arccos(np.clip(z[2], -1.0, 1.0)))
    yaw = 0.0 if np.hypot(z[0], z[1]) < 1e-12 else float(np.arctan2(z[0], -z[1]))
    return roll, 0.0, yaw


def write_urdf(path, x, spin, name="drone_opt"):
    """
    URDF of one design for simulators (Gazebo, Isaac Sim, MuJoCo, PyBullet).  base_link carries the whole mass and
    inertia (about the centre of mass) plus the hub, the boxes with mass, and the arms; each rotor is a child link
    on a continuous joint whose z axis is the thrust axis, ready for a motor/thrust plugin.  Rotor links are
    near-massless placeholders (1e-5 kg) because their mass is already in base_link.
    """
    a = analyze_configuration(x, spin, detail=True)
    r, u = get_vectors(x)
    tab = rotor_table(len(spin))
    p_motor = r - tab.offset_motor * u
    J, com, M = a["inertia_tensor"], a["com_vector"], a["total_mass"]
    f = lambda v: f"{float(v):.9g}"
    xyz = lambda v: " ".join(f(c) for c in v)
    L = ['<?xml version="1.0"?>',
         f'<!-- Generated by opt.py v{VERSION} from a design with goal {GOAL}. Units: m, kg, s. Body axes as in the optimizer. -->',
         '<!-- Rotor joints: z axis = thrust axis. Thrust limits, drag-torque coefficient and spin are listed per rotor. -->',
         f'<!-- CW / CCW: {TURN_NOTE} (positive rotation about the joint axis = CCW). -->',
         f'<robot name="{name}">',
         '  <material name="frame"><color rgba="0.35 0.35 0.35 1"/></material>',
         '  <material name="payload"><color rgba="0.55 0.35 0.75 1"/></material>',
         '  <material name="cw"><color rgba="0.2 0.4 0.9 0.6"/></material>',
         '  <material name="ccw"><color rgba="0.9 0.3 0.2 0.6"/></material>',
         '  <link name="base_link">',
         '    <inertial>',
         f'      <origin xyz="{xyz(com)}" rpy="0 0 0"/>',
         f'      <mass value="{f(M)}"/>',
         f'      <inertia ixx="{f(J[0, 0])}" ixy="{f(J[0, 1])}" ixz="{f(J[0, 2])}" iyy="{f(J[1, 1])}" iyz="{f(J[1, 2])}" izz="{f(J[2, 2])}"/>',
         '    </inertial>']
    for b, nm in enumerate(BOX_NAMES):
        if BOX_MASS[b] <= 0.0:
            continue                       # keep-out zones are not parts
        geo = f'<origin xyz="{xyz(BOX_C[b])}" rpy="0 0 0"/><geometry><box size="{xyz(BOX_DIMS[b])}"/></geometry>'
        mat = "frame" if b == 0 else "payload"
        L.append(f'    <visual name="{nm}">{geo}<material name="{mat}"/></visual>')
        if BOX_SOLID[b]:
            L.append(f'    <collision name="{nm}">{geo}</collision>')
    for i in range(len(spin)):
        length = float(np.linalg.norm(p_motor[:, i]))
        if length < 1e-6:
            continue
        roll, pitch, yaw = _rpy_from_z(p_motor[:, i])
        geo = (f'<origin xyz="{xyz(p_motor[:, i] / 2.0)}" rpy="{f(roll)} {f(pitch)} {f(yaw)}"/>'
               f'<geometry><cylinder radius="{f(tab.R_arm[i])}" length="{f(length)}"/></geometry>')
        L.append(f'    <visual name="arm_{i + 1}">{geo}<material name="frame"/></visual>')
        L.append(f'    <collision name="arm_{i + 1}">{geo}</collision>')
    L.append('  </link>')
    for i in range(len(spin)):
        roll, pitch, yaw = _rpy_from_z(u[:, i])
        mat = turn_name(spin[i]).lower()
        prop = (f'<origin xyz="0 0 {f(tab.offset_prop[i])}" rpy="0 0 0"/>'
                f'<geometry><cylinder radius="{f(tab.R_prop[i])}" length="{f(tab.H_prop[i])}"/></geometry>')
        motor = (f'<origin xyz="0 0 {f(-tab.offset_motor[i])}" rpy="0 0 0"/>'
                 f'<geometry><cylinder radius="{f(tab.R_motor[i])}" length="{f(tab.H_motor[i])}"/></geometry>')
        L += [f'  <!-- rotor {i + 1} ({tab.names[i]}): spin {turn_name(spin[i])}, thrust {f(tab.t_lo[i])} to {f(tab.t_fwd[i])} N, '
              f'drag torque {f(tab.c_tau[i])} N*m per N, time constant {f(tab.time_constant[i])} s -->',
              f'  <link name="rotor_{i + 1}">',
              '    <inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="1e-05"/>'
              '<inertia ixx="1e-09" ixy="0" ixz="0" iyy="1e-09" iyz="0" izz="1e-09"/></inertial>',
              f'    <visual name="prop">{prop}<material name="{mat}"/></visual>',
              f'    <visual name="motor">{motor}<material name="frame"/></visual>',
              f'    <collision name="prop">{prop}</collision>',
              f'    <collision name="motor">{motor}</collision>',
              '  </link>',
              f'  <joint name="rotor_{i + 1}_joint" type="continuous">',
              '    <parent link="base_link"/>',
              f'    <child link="rotor_{i + 1}"/>',
              f'    <origin xyz="{xyz(r[:, i])}" rpy="{f(roll)} {f(pitch)} {f(yaw)}"/>',
              '    <axis xyz="0 0 1"/>',
              '  </joint>']
    L.append('</robot>')
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def keep_previous(path):
    """Renames an existing results file to <name>_<date-time>.json, so a new run does not wipe out an old best design."""
    if not os.path.isfile(path):
        return None
    root, ext = os.path.splitext(path)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(os.path.getmtime(path)))
    new, k = f"{root}_{stamp}{ext}", 1
    while os.path.exists(new):
        k += 1
        new = f"{root}_{stamp}_{k}{ext}"
    os.replace(path, new)
    return new


def evaluate_saved(path, do_plot=False):
    """Re-scores the designs of an earlier results file with the current config (no search)."""
    with open(path, "r", encoding="utf-8") as fh:
        saved = json.load(fh)
    if isinstance(saved, dict):
        saved = [saved]
    print(f"Re-evaluating {len(saved)} saved design(s) from {path} with the current config.")
    prefix = str(CFG["output"]["prefix"])
    records = []
    for k, rec in enumerate(saved):
        x = np.array(rec["raw_x"], dtype=float)
        spin = np.array(rec["spin"], dtype=float)
        print(f"\n=== Saved design {k + 1}/{len(saved)}: spin {spin} ===")
        print_rotor_table(len(spin))
        fin = validate_and_report(x, spin)
        records.append(result_record({"res": SimpleNamespace(x=x), "spin": spin}, False, fin))
        if do_plot:
            r, u = get_vectors(x)
            spin_str = "_".join(["1" if s > 0 else "0" for s in spin])
            filepath = f"{prefix}_eval_{k + 1}_spin_{spin_str}.html"
            plot_configuration(r, u, spin, fin, filepath)
            print(f"Saved interactive 3D plot to {filepath}")
    # the best design under the CURRENT settings: valid first, then the net score (up to 3.5: simply the first one)
    best = _best_feasible(records)
    if best is not None:
        best["is_overall_best"] = True
        print(f"Best valid design: {records.index(best) + 1} (net score {best['net_score']:.4f})")
        print("\n".join(recheck_battery(best)))
    else:
        print("None of the saved designs is valid under the current settings.")
    # version 3.4: the re-scored numbers as JSON too (the parts finder reads them)
    with open(f"{prefix}_eval_results.json", "w") as jf:
        json.dump(records, jf, indent=4)
    print(f"Saved the re-scored designs to {prefix}_eval_results.json")
    if records and bool(CFG["output"]["mount_table"]):
        write_mount_table(f"{prefix}_eval_mounts.csv", records)
        print(f"Saved the rotor mount table to {prefix}_eval_mounts.csv")
    if records and bool(CFG["output"]["mixer_table"]):
        write_mixer_table(f"{prefix}_eval_mixer.csv", records)
        print(f"Saved the mixer table to {prefix}_eval_mixer.csv")


if __name__ == "__main__":
    S = CFG["search"]
    parser = argparse.ArgumentParser(
        allow_abbrev=False,        # "--conf x" would be taken for --config here but not by the config loader
        description="Multirotor layout optimizer (omnidirectional or upright, identical or mixed rotors). "
                    "All settings come from the config file (see drone_config.yaml); the flags below override it for one run.")
    parser.add_argument('--config', type=str, default=None, help='YAML/JSON config file (default: ./drone_config.yaml if it exists)')
    parser.add_argument('--maxiter', type=int, default=None, help=f"DE generations (config: {S['maxiter']})")
    parser.add_argument('--popsize', type=int, default=None, help=f"DE population multiplier (config: {S['popsize']})")
    parser.add_argument('--fast', action='store_true', help='Force 1 run, maxiter<=100, popsize<=15 for fast testing')
    parser.add_argument('--workers', type=int, default=None, help=f"Parallel workers, -1 = all cores (config: {S['workers']})")
    parser.add_argument('--runs', type=int, default=None, help=f"Independent runs per spin pattern (config: {S['runs']})")
    parser.add_argument('--seed', type=int, default=None, help=f"Random seed for repeatable runs (config: {S['seed']})")
    parser.add_argument('--N', type=int, default=None, help=f"Number of rotors (config: {N}); only without a rotor layout")
    parser.add_argument('--spin-pattern', type=str, default=None, help='One spin pattern, e.g. ++++---- or 1,1,1,1,-1,-1,-1,-1. Overrides N.')
    parser.add_argument('--test-all-spins', action='store_true', help='Test every spin pattern on the list (identical rotors: every pattern that is really different).')
    parser.add_argument('--num-spins', type=int, default=None, help=f"How many spin patterns to test (config: {CFG['rotors']['num_spins']})")
    parser.add_argument('--plot', action='store_true', help='Save 3D plots of the final configurations.')
    parser.add_argument('--no-polish', action='store_true', help='Skip the local refinement after DE.')
    parser.add_argument('--polish', choices=POLISH_MODES + ('none',), default=None,
                        help=f"Local refinement after DE (config: {S['polish']})")
    parser.add_argument('--evaluate', type=str, default=None, metavar='RESULTS.json',
                        help='Do not search: re-score the designs saved in a results file with the current config.')
    args = parser.parse_args()

    if CONFIG_PATH:
        print(f"Using config file: {os.path.abspath(CONFIG_PATH)}")
    else:
        print("No config file found: using the built-in defaults (copy drone_config.yaml to change them).")

    do_plot = args.plot or bool(CFG["output"]["plot"])
    if args.evaluate:
        evaluate_saved(args.evaluate, do_plot=do_plot)
        raise SystemExit(0)

    maxiter = args.maxiter if args.maxiter is not None else int(S["maxiter"])
    popsize = args.popsize if args.popsize is not None else int(S["popsize"])
    workers = args.workers if args.workers is not None else int(S["workers"])
    num_spins = args.num_spins if args.num_spins is not None else int(CFG["rotors"]["num_spins"])
    polish_mode = None if args.no_polish else (S["polish"] or None)
    if args.polish is not None:
        polish_mode = None if args.polish == "none" else args.polish
    do_polish = polish_mode is not None
    polish_settings = {k: int(S[k]) for k in ("smooth_maxiter", "cobyla_maxiter", "powell_maxiter")}
    polish_settings["powell_ftol"] = float(S["powell_ftol"])
    # version 3.6: a run without a seed gets a random one, which is printed and saved, so every result can be repeated
    base_seed = args.seed if args.seed is not None else S["seed"]
    base_seed = int(np.random.SeedSequence().generate_state(1)[0] % 10 ** 6) if base_seed is None else int(base_seed)
    for name, val, low in (("--maxiter", maxiter, 1), ("--popsize", popsize, 2), ("--num-spins", num_spins, 1),
                           ("--runs", 1 if args.runs is None else args.runs, 1), ("--seed", base_seed, 0)):
        if val < low:
            raise SystemExit(f"{name} must be at least {low}")
    if workers != -1 and workers < 1:
        raise SystemExit("--workers must be -1 (all cores) or at least 1")

    if args.spin_pattern:
        spin0 = parse_spin_pattern(args.spin_pattern)
        N = len(spin0)
        if N < 6:
            raise SystemExit("At least 6 rotors are needed to control force and torque independently.")
        try:
            TAB = rotor_table(N)
        except ValueError as e:
            raise SystemExit(str(e))
        combs = [spin0]
    else:
        if args.N is not None:
            N = args.N
        if N < 6:
            raise SystemExit("At least 6 rotors are needed to control force and torque independently.")
        try:
            TAB = rotor_table(N)
        except ValueError as e:
            raise SystemExit(str(e))
        spec = CFG["rotors"]["spin_patterns"]
        if isinstance(spec, list) and args.N is not None and args.N != int(CFG["rotors"]["count"]):
            spec = "curated"   # the config's explicit patterns are for a different rotor count
        combs = build_spin_list(N, spec, num_spins, args.test_all_spins)
    # packs and electronics inside an automatic hub (version 3.8) do not make the drone less plain
    inner = 0 if CFG["battery"]["positions"] is None else sum(b["name"].startswith("battery ") or b["name"] == "electronics" for b in _BOXES)
    PLAIN_CUBE = (N == 8 and not UPRIGHT_JOB and TAB.uniform and len(BOX_NAMES) - inner == 1)

    if args.fast:
        num_runs = 1
        maxiter = min(maxiter, 100)
        popsize = min(popsize, 15)
        polish_settings["powell_maxiter"] = min(polish_settings["powell_maxiter"], 300)
        polish_settings["cobyla_maxiter"] = min(polish_settings["cobyla_maxiter"], 1500)
    else:
        num_runs = args.runs if args.runs is not None else int(S["runs"])

    print(f"Rotors: {N} | goal: {GOAL} | hover: {attitude_text()} ({HOVER_METHOD}) | "
          f"torque reserve: {TORQUE_RESERVE.tolist()} N*m ({TORQUE_MODE})"
          + (f" | side-force reserve: {SIDE_RESERVE:g} N" if SIDE_RESERVE > 0 else "")
          + (" | must survive one motor failure" if REQ_FAIL else ""))
    print(f"Random seed: {base_seed} (use --seed {base_seed} with the same settings to repeat this search)")
    print_rotor_table(N)
    errors, warnings = counting_checks(N)
    for wmsg in warnings:
        print(f"NOTE: {wmsg}")
    if errors:
        raise SystemExit("This job cannot be done by any layout:\n  - " + "\n  - ".join(errors))

    # 1. Pre-compile and write Numba cache to disk in the main process first
    print("Warming up and caching Numba JIT compilation in main process...")
    dummy_x = np.full(N * 5, 0.15)
    dummy_spin = np.ones(N)
    _ = objective_function(dummy_x, dummy_spin)
    print("Numba JIT cache ready.")

    # 2. Create ONE persistent multiprocessing Pool across all runs so workers never respawn mid-run
    n_procs = None if workers == -1 else workers
    pool = None
    if workers != 1:
        cpu_count = os.cpu_count() if n_procs is None else n_procs
        print(f"Starting persistent multiprocessing Pool with {cpu_count} workers...")
        pool = multiprocessing.Pool(processes=n_procs, initializer=_worker_init, initargs=(N,))

    print(f"Testing {len(combs)} spin configuration(s).")

    dim = N * 5
    num_pop = popsize * dim
    num_seeded_slots = int(float(S["seed_fraction"]) * num_pop)
    spin_results = []
    run_scores = []            # one record per run, saved with the results
    start_time = time.time()

    current = None

    try:
        for c_idx, spin in enumerate(combs):
            LIVE_BEST_X = None
            current = _SpinResult(spin)
            spin_results.append(current)
            if len(combs) > 1:
                print(f"\n=== Testing Spin Combination {c_idx+1}/{len(combs)}: {spin} ===")
            else:
                print(f"Testing canonical spin combination: {spin}")
            preflight_seed_check(spin, current.consider if num_seeded_slots else None)
            print(f"Performing {num_runs} independent optimization run(s) for this spin...")

            bounds = design_bounds(N)
            parallel_polish = bool(do_polish and pool is not None and num_runs > 1)
            de_results = []

            def note_run(i, analysis):
                run_scores.append(dict(spin_number=c_idx + 1, run=i + 1, seed=base_seed + 1000 * c_idx + i,
                                       net_score=float(analysis["net_score"]), valid=bool(analysis["is_feasible"])))

            for i in range(num_runs):
                print(f"--- Optimization Run {i+1} / {num_runs} ---")
                LIVE_BEST_X = None

                def solve_wrapper():
                    rng = np.random.default_rng(base_seed + 1000 * c_idx + i)

                    sampler = qmc.LatinHypercube(d=dim, seed=rng)
                    sample = sampler.random(n=num_pop)

                    lhs_bounds = design_bounds(N, angle_bound=np.pi)
                    lhs_min = np.array([b[0] for b in lhs_bounds])
                    lhs_max = np.array([b[1] for b in lhs_bounds])
                    init_pop = lhs_min + sample * (lhs_max - lhs_min)
                    b_min = np.array([b[0] for b in bounds])
                    b_max = np.array([b[1] for b in bounds])

                    def random_seed_config():
                        # Cube corners sit at sqrt(3)*pos_mag, so pos_mag <= 0.144*scale keeps them inside radius_max
                        return (
                            rng.uniform(0.118 * _SEED_SCALE, 0.144 * _SEED_SCALE),
                            rng.uniform(45.0, 65.0),
                            rng.choice([-1.0, 1.0])
                        )

                    # Build a fresh pool of strictly feasible random seeds per run
                    seeds = []
                    failed = []             # (score, layout) of the tries that break a rule
                    attempts = 0
                    while num_seeded_slots and len(seeds) < int(S["seeds_per_run"]) and attempts < int(S["seed_attempts"]):
                        attempts += 1
                        # mixed rotors: also shuffle which rotor sits where (every second try keeps the tidy order)
                        order = rng.permutation(N) if (not TAB.uniform and attempts % 2 == 0) else None
                        # upright jobs: try both ring styles (all canted / lifting rotors + flat thrusters)
                        style = ("cant", "thrusters")[(attempts // 2) % 2] if UPRIGHT_JOB else None
                        twist = rng.uniform(0.0, 2.0 * np.pi)
                        if PLAIN_CUBE and attempts % 2 == 1:
                            twist = 0.0     # plain 8-rotor drone: every second start keeps the original cube orientation
                        candidate = seed_guess(spin, *random_seed_config(), twist=twist, order=order, style=style)
                        seed_analysis = analyze_configuration(candidate, spin)
                        if seed_analysis["is_feasible"]:
                            # keep the exact layout too: the noise added below can only lose it (version 3.8.1)
                            current.consider(candidate, seed_analysis)
                            seeds.append(candidate)
                        elif not seeds:
                            failed.append((float(objective_function(candidate, spin)), candidate))

                    # No valid layout among them: start from the ones that miss the rules by the least (version 3.6;
                    # up to 3.5 only from the few fixed seed layouts, whatever they missed)
                    if num_seeded_slots and not seeds:
                        fixed = [seed_guess(spin, pm, td, sw) for pm, td, sw in SEED_CONFIGS]
                        failed += [(float(objective_function(g, spin)), g) for g in fixed]
                        failed.sort(key=lambda item: item[0])
                        seeds = [g for _, g in failed[:int(S["seeds_per_run"])]]
                        print(f"  (no valid starting layout in {attempts} tries; starting from the {len(seeds)} that miss the rules by the least)")
                    elif seeds:
                        print(f"  ({len(seeds)} feasible starting layouts found in {attempts} tries)")

                    # Scale noise properly: 5mm for r_mag, ~4-8 deg for angles (in radians)
                    noise_sigma = np.tile([0.005 * _SEED_SCALE, 0.07, 0.07, 0.12, 0.15], N)

                    # Fill part of init_pop with noisy variants of the feasible seeds
                    for slot in range(num_seeded_slots):
                        base_seed_x = seeds[slot % len(seeds)]
                        if slot < len(seeds):
                            jitter = rng.normal(0.0, noise_sigma * 0.2)
                            init_pop[slot] = np.clip(base_seed_x + jitter, b_min, b_max)
                        else:
                            noise = rng.normal(0.0, noise_sigma)
                            init_pop[slot] = np.clip(base_seed_x + noise, b_min, b_max)

                    de_kwargs = dict(
                        args=(spin,),
                        maxiter=maxiter,
                        popsize=popsize,
                        mutation=tuple(float(v) for v in S["mutation"]),
                        recombination=float(S["recombination"]),
                        init=init_pop,
                        callback=de_callback,
                        disp=True,
                        polish=False,
                        updating='deferred',        # same search, same result, whatever the number of workers
                        workers=pool.map if pool is not None else 1
                    )
                    try:
                        return differential_evolution(objective_function, bounds, rng=rng, **de_kwargs)
                    except TypeError:   # older SciPy calls it 'seed'
                        return differential_evolution(objective_function, bounds, seed=rng, **de_kwargs)

                res = solve_wrapper()
                if do_polish:                # the refinement may only add to what the search found
                    de_analysis = analyze_configuration(res.x, spin)
                    current.consider(res.x, de_analysis)

                if parallel_polish:
                    print(f"  DE complete (run {i+1}/{num_runs}): obj={res.fun:.4f}, feasible={de_analysis['is_feasible']}")
                    de_results.append(res)
                else:
                    if do_polish:
                        print(f"  Running local {polish_mode} refinement...")
                        res.x, res.fun = _polish_worker(
                            (res.x, float(res.fun), spin, bounds, polish_mode, polish_settings))
                    else:
                        res.x, res.fun = _wrap_if_safe(res.x, float(res.fun), spin)
                    analysis = analyze_configuration(res.x, spin)
                    _print_run_summary(res, analysis)
                    current.consider(res.x, analysis)
                    note_run(i, analysis)

            if parallel_polish and de_results:
                LIVE_BEST_X = None
                print(f"\n--- Running {len(de_results)} local {polish_mode} refinement passes in parallel ---")
                tasks = [(r.x, float(r.fun), spin, bounds, polish_mode, polish_settings) for r in de_results]
                for i, (px, pfun) in enumerate(pool.imap(_polish_worker, tasks)):
                    de_results[i].x = px
                    de_results[i].fun = pfun
                    analysis = analyze_configuration(px, spin)
                    print(f"--- Polished Run {i+1} / {len(de_results)} ---")
                    _print_run_summary(de_results[i], analysis)
                    current.consider(px, analysis)
                    note_run(i, analysis)
            print_run_spread([r for r in run_scores if r["spin_number"] == c_idx + 1])

            if current.best is not None and current.best["feasible"]:
                print(f"  Best valid net score for this spin pattern: {current.best['net_score']:.6f}")

        print(f"\nOptimization finished normally in {time.time() - start_time:.2f} seconds.")
    except KeyboardInterrupt:
        print(f"\n\nOptimization INTERRUPTED by user after {time.time() - start_time:.2f} seconds.")
        print("Saving partial results completed up to this point...")
        if current is not None and LIVE_BEST_X is not None:
            current.consider(LIVE_BEST_X, analyze_configuration(LIVE_BEST_X, current.spin))
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    # --- EXPORT RESULTS ---
    results_per_spin = [s.best for s in spin_results if s.best is not None]
    overall_best = _best_feasible(results_per_spin)
    prefix = str(CFG["output"]["prefix"])
    json_results = []
    with open(f'{prefix}_results.txt', 'w') as f:
        print_rotor_table(N, out=lambda msg: f.write(msg + "\n"))
        if results_per_spin:
            header = "\n" + "=" * 50 + "\nFINAL RESULTS FOR ALL TESTED SPINS\n" + "=" * 50
            print(header)
            f.write(header + "\n")

            for idx, result in enumerate(results_per_spin):
                is_best = result is overall_best
                msg = f"\n--- Result {idx+1}/{len(results_per_spin)} ---"
                if not result.get('feasible', True):
                    msg += " [INFEASIBLE]"
                print(msg)
                f.write(msg + "\n")

                for line in [
                    f"Spin Array: {result['spin']}",
                    f"Wrench Score (sigma_min_W): {result['score']:.4f}",
                    f"Composite Score: {result.get('composite_score', result['score']):.4f}"
                ]:
                    print(line)
                    f.write(line + "\n")

                if is_best and result.get('feasible', True):
                    msg = ">>> THIS IS THE OVERALL BEST CONFIGURATION <<<"
                    print(msg)
                    f.write(msg + "\n")

                r, u = get_vectors(result['res'].x)
                for label, arr in [("Positions (r):", r), ("Orientations (u):", u)]:
                    print(f"\n{label}\n{np.round(arr, 4)}")
                    f.write(f"\n{label}\n{np.round(arr, 4)}\n")

                fin = validate_and_report(result['res'].x, result['spin'], f)
                json_results.append(result_record(result, is_best, fin))
                if is_best:
                    for line in recheck_battery(json_results[-1]):
                        print(line)
                        f.write(line + "\n")

                if do_plot:
                    spin_str = "_".join(["1" if s > 0 else "0" for s in result['spin']])
                    filepath = f"{prefix}_spin_{spin_str}.html"
                    plot_configuration(r, u, result['spin'], fin, filepath)
                    print(f"Saved interactive 3D plot to {filepath}")
        else:
            msg = "\nNo valid configuration found that strictly satisfied all physical constraints."
            print(msg)
            f.write(msg + "\n")

    if PROPULSION is not None:
        with open(f'{prefix}_propulsion.json', 'w') as pf:
            json.dump(PROPULSION, pf, indent=2)
        print(f"Saved the PyThrust motor, propeller and battery numbers to {prefix}_propulsion.json")
    if json_results:
        json_results[0]["all_runs"] = run_scores
        old = keep_previous(f'{prefix}_results.json')
        if old:
            print(f"Kept the results of the previous run as {old}")
        with open(f'{prefix}_results.json', 'w') as jf:
            json.dump(json_results, jf, indent=4)
        if bool(CFG["output"]["mount_table"]):
            write_mount_table(f'{prefix}_mounts.csv', json_results)
            print(f"Saved the rotor mount table to {prefix}_mounts.csv")
        if bool(CFG["output"]["mixer_table"]):
            write_mixer_table(f'{prefix}_mixer.csv', json_results)
            print(f"Saved the mixer table to {prefix}_mixer.csv")
        if bool(CFG["output"]["urdf"]) and overall_best is not None:
            write_urdf(f'{prefix}_best.urdf', overall_best["res"].x, overall_best["spin"])
            print(f"Saved the best design as a simulator model to {prefix}_best.urdf")

    # Record exactly which settings produced these results
    used = copy.deepcopy(CFG)
    used["rotors"]["count"] = int(N)
    # version 3.6: with the values of the command line, not only those of the file
    used["rotors"]["num_spins"] = int(num_spins)
    if args.spin_pattern:
        used["rotors"]["spin_patterns"] = ["".join("+" if v > 0 else "-" for v in combs[0])]
    used["search"].update(maxiter=int(maxiter), popsize=int(popsize), runs=int(num_runs), workers=int(workers),
                          seed=int(base_seed), polish=polish_mode or False, **polish_settings)
    used["output"]["plot"] = do_plot
    for nm, t in ROTOR_TYPES.items():          # version 3.10: the thrust table that thrust.py made, as a file
        table = (t.get("propulsion") or {}).get("thrust_table")
        if isinstance(table, dict) and t["derived"] is not None:
            with open(f"{prefix}_thrust_table{'' if nm == BASE_TYPE else '_' + nm}.csv", "w", encoding="utf-8") as tf:
                tf.write(table["text"])
    try:
        import yaml
        with open(f'{prefix}_config_used.yaml', 'w') as cf:
            yaml.safe_dump(used, cf, sort_keys=False)
    except ImportError:
        with open(f'{prefix}_config_used.json', 'w') as cf:
            json.dump(used, cf, indent=2)
