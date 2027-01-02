"""
Real motor, propeller and battery numbers for opt.py, computed with PyThrust (version 3.4).

opt.py describes each rotor by a few numbers: its thrust range, the drag torque per newton (c_tau) and the
electrical power it needs for a thrust.  Without data these are typed guesses.  With a propeller data file and
the motor's constants, this module works them out with PyThrust's steady-state solver (Mark Drela's DC motor
model + a measured or computed propeller table + a battery with voltage sag), once, when the config is loaded:

  max thrust     every motor at full throttle together, the battery at battery.max_thrust_charge state of
                 charge or at the end of the flight if that is lower (sagging under the total current), each
                 motor held to its own, its ESC's and the pack's current limits, and the pack kept above its
                 cutoff voltage (3.6)
  c_tau          least-squares slope of shaft torque against thrust over the thrust range
  power curve    battery-side electrical power P = k T^p fitted over the thrust range (momentum theory is the
                 special case p = 1.5); the fit error is reported
  time constant  small-signal speed (and thrust) response time at the hover thrust:
                 tau = J / (Kt^2 / R + dQ/domega), J = propeller + motor rotor inertia
  flight time    the battery model discharged at constant power from full charge to the usable depth of
                 discharge, its cutoff voltage or its current limit, whichever comes first; tabulated against
                 power so that opt.py can look it up in the search

The search itself (numba code) never calls PyThrust, so it runs as fast as before.  PyThrust is Apache-2.0
licensed and kept unchanged in ./pythrust (see THIRD_PARTY_NOTICES.md).

Version 3.5: the propeller can be named instead of given as a file (propulsion.prop: "APC 13x6.5E"; lookup.py
finds and compares APC, UIUC and your own data), the battery can be given by its label (battery.pack:
"6S 5000mAh 50C 750g"), and a motor's missing winding resistance / no-load current is estimated.

Version 3.8: propulsion.thrust_table, the motor maker's own test table (volts, amps, thrust, rpm at some throttles with one
propeller).  It replaces the propeller data and the motor's Kv under load: see read_thrust_table.

Version 3.10: thrust_table: auto makes that table from the names of the parts (thrust.py: a real test, or an estimate from real tests), and
the ESC size is worked out from the amps at full throttle on a full battery (esc_size).
"""
import copy
import csv
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from pythrust import dataset_dir                                     # noqa: E402
from pythrust.battery import BatteryNetwork, FixedVoltageBattery, RateMapBattery  # noqa: E402
from pythrust.battery.network import NetworkState                    # noqa: E402
from pythrust.battery.state import BatteryState                      # noqa: E402
from pythrust.io import read_apc, read_qprop_motor, read_uiuc_performance  # noqa: E402
from pythrust.motor import MotorSpec                                 # noqa: E402
from pythrust.propeller.table import PropellerDataPoint, TablePropeller  # noqa: E402
from pythrust.propulsion import PropulsionSolver, SystemSpec         # noqa: E402
import lookup                                                        # noqa: E402

CURVE_POINTS = 14          # thrust levels sampled for c_tau and the power curve
CURVE_LOW = 0.08           # lowest sampled thrust, as a share of the max thrust
FLIGHT_TABLE_POINTS = 48   # powers at which the battery is discharged for the flight-time table

ESC_SIZES = (5, 6, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 80, 100, 120, 150, 180, 200, 250, 300)   # A, as sold

_SOLVER = PropulsionSolver()


def _path(p, base_dir):
    p = os.path.expanduser(str(p))
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(base_dir, p))


# -----------------------------------------------------------------------------
# Parts
# -----------------------------------------------------------------------------
def load_propeller(prop_file, diameter, base_dir="."):
    """APC performance file (PER3_*.dat) or UIUC static test file (*_static_*.txt) -> TablePropeller."""
    path = _path(prop_file, base_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"propeller data file not found: {path}")
    name = os.path.basename(path).lower()
    if "_static_" in name:
        return read_uiuc_performance(float(diameter), static=path)
    return read_apc(path)


def has_data(p):
    """True when a propulsion section names real propeller data (a name, a data file or the maker's test table)."""
    return bool(p.get("prop") or p.get("prop_file") or p.get("thrust_table"))


_TABLE_COLUMNS = (("throttle", ("throttle",)), ("voltage", ("volt",)), ("current", ("current", "amp")), ("rpm", ("rpm",)),
                  ("thrust", ("thrust", "pull")), ("power", ("power", "watt")))


def read_thrust_table(path, motor, r_total, rho, diameter):
    """
    A motor maker's thrust table -> (TablePropeller, MotorSpec with the Kv under load, info).

    CSV with a header line; one propeller, one motor:

        # propeller: T-Motor P49436-3        optional
        throttle (%), voltage (V), current (A), rpm, thrust (g)
        20, 24.0, 2.2, 12307, 194.5
        ...

    thrust in g, kg, N or lb; power (W) may replace current (or be added: then it is used); rpm may be left out, then it
    follows from thrust ~ rpm^2 and the full-throttle row.  Power is what the battery side delivers.

    How: the row with the most thrust is full throttle.  Its volts, amps and rpm give the Kv under load,
    (V - I R) / rpm, usually 10-20% below the printed Kv.  In every row the motor current I_m follows from
    P = (E + R I_m) I_m with E = rpm / Kv, and the shaft torque is (I_m - I_0) / Kv.  Those torques make the propeller table, so
    the solver gives the measured power at the measured thrust, and carries it over to another battery voltage.  Losses that
    the DC-motor model does not know (iron, ESC switching) end up in the torque, so c_tau is a few percent too high.
    """
    made = path if isinstance(path, dict) else None              # version 3.10: dict(name, kind, text, warnings) from thrust.py
    name = made["name"] if made else os.path.basename(str(path))
    if made:
        lines = [ln for ln in made["text"].splitlines() if ln.strip()]
    else:
        with open(path, encoding="utf-8-sig") as fh:
            lines = [ln for ln in fh if ln.strip()]
    notes = [ln.lstrip("# ").strip() for ln in lines if ln.startswith("#")]
    rows = list(csv.reader(ln for ln in lines if not ln.startswith("#")))
    if len(rows) < 4:
        raise ValueError(f"thrust_table {name}: needs a header line and at least 3 rows")
    head, col = [h.strip().lower() for h in rows[0]], {}
    for i, h in enumerate(head):
        for key, words in _TABLE_COLUMNS:
            if key not in col and any(w in h for w in words) and "/" not in h:
                col[key] = i
                break
    missing = [k for k in ("thrust", "voltage") if k not in col] + ([] if "current" in col or "power" in col else ["current (or power)"])
    if missing:
        raise ValueError(f"thrust_table {name}: no column for {', '.join(missing)} (found: {', '.join(head)})")
    unit = lookup._unit_of(rows[0][col["thrust"]], "thrust") or "g"
    if unit not in lookup._THRUST_UNITS:
        raise ValueError(f"thrust_table {name}: unknown thrust unit in '{rows[0][col['thrust']]}'")
    data = []
    for j, r in enumerate(rows[1:]):
        try:
            v = {k: float(r[i]) for k, i in col.items()}
        except (ValueError, IndexError):
            raise ValueError(f"thrust_table {name}: row {j + 1} has a cell that is not a number: {','.join(r)}") from None
        v["thrust"] *= lookup._THRUST_UNITS[unit]
        v["power"] = v["power"] if "power" in col else v["voltage"] * v["current"]
        if not all(math.isfinite(x) and x > 0 for x in v.values()):
            raise ValueError(f"thrust_table {name}: row {j + 1} must have numbers above 0")
        data.append(v)
    data.sort(key=lambda v: v["thrust"])
    if any(b["power"] <= a["power"] for a, b in zip(data, data[1:])):
        raise ValueError(f"thrust_table {name}: power must rise with thrust (one motor and one propeller per file)")
    top = data[-1]
    i_top = top["power"] / top["voltage"]
    e_top = top["voltage"] - i_top * r_total
    if e_top <= 0.3 * top["voltage"]:
        raise ValueError(f"thrust_table {name}: with {1000 * r_total:.0f} mOhm the motor would lose most of its voltage at full "
                         "throttle; check motor_resistance and the table")
    kv = motor.kv_rpm_per_v
    if "rpm" in col:
        if any(b["rpm"] <= a["rpm"] for a, b in zip(data, data[1:])):
            raise ValueError(f"thrust_table {name}: rpm must rise with thrust")
        kv = top["rpm"] / e_top
        if not 0.5 < kv / motor.kv_rpm_per_v < 1.15:
            raise ValueError(f"thrust_table {name}: full throttle gives {kv:.0f} rpm/V under load, but motor_kv is "
                             f"{motor.kv_rpm_per_v:.0f}: is this the table of another motor, or is its top row not full throttle?")
    else:
        for v in data:
            v["rpm"] = kv * e_top * math.sqrt(v["thrust"] / top["thrust"])
    table = {}
    for v in data:
        e = v["rpm"] / kv
        i_m = v["power"] / e if r_total <= 0 else (math.sqrt(e * e + 4.0 * r_total * v["power"]) - e) / (2.0 * r_total)
        torque = 30.0 / (math.pi * kv) * (i_m - motor.no_load_current_a)
        if torque <= 0.0:
            raise ValueError(f"thrust_table {name}: at {v['thrust']:.1f} N the current is not above motor_no_load_current")
        n = v["rpm"] / 60.0
        table[v["rpm"]] = [PropellerDataPoint(j=0.0, ct=v["thrust"] / (rho * n ** 2 * diameter ** 4),
                                              cp=2.0 * math.pi * torque / (rho * n ** 2 * diameter ** 5))]
    spec = MotorSpec(kv_rpm_per_v=kv, resistance_ohm=motor.resistance_ohm, no_load_current_a=motor.no_load_current_a,
                     current_max_a=motor.current_max_a)
    estimated = bool(made and made["kind"] == "estimate")
    kind_text = "ESTIMATED table" if estimated else "real test" if made else "maker's test table"
    text = (f"{kind_text} {name}: {len(data)} rows, {data[0]['thrust']:.1f} to {top['thrust']:.1f} N at about "
            f"{top['voltage']:.1f} V" + (f"; Kv under load {kv:.0f} (printed {motor.kv_rpm_per_v:.0f})" if "rpm" in col else
                                         "; no rpm column: rpm estimated from the printed Kv"))
    info = dict(summary=text, warnings=list(made["warnings"]) if made else [], notes=notes if made else notes[:4],
                thrust_range=[data[0]["thrust"], top["thrust"]],
                chosen=dict(id=("estimate:" if estimated else "table:") + name, label=name,
                            kind="estimated" if estimated else "measured", source="thrust.py" if made else "user"))
    return TablePropeller(diameter, table), spec, info


def prop_data_folders(p, base_dir="."):
    """Folders with the user's own propeller tables: propulsion.prop_data_dir, else ./prop_data next to the config."""
    if p.get("prop_data_dir"):
        d = _path(p["prop_data_dir"], base_dir)
        if not os.path.isdir(d):
            raise FileNotFoundError(f"propulsion.prop_data_dir not found: {d}")
        return [d]
    d = os.path.join(base_dir, "prop_data")
    return [d] if os.path.isdir(d) else []


def find_propeller(p, diameter, base_dir="."):
    """(TablePropeller, lookup info or None) from propulsion.prop (a name) or propulsion.prop_file."""
    if p.get("prop"):
        try:
            return lookup.find_prop(p["prop"], p.get("prop_source") or "auto", prop_data_folders(p, base_dir),
                                    bool(p.get("prop_strict")))
        except lookup.LookupError_ as e:
            raise ValueError(str(e)) from None
    return load_propeller(p["prop_file"], diameter, base_dir), None


def load_motor(p, base_dir="."):
    """MotorSpec from propulsion.motor_file (QPROP format) or motor_kv / motor_resistance / motor_no_load_current."""
    i_max = math.inf if p.get("motor_max_current") is None else float(p["motor_max_current"])
    if p.get("motor_file"):
        return read_qprop_motor(_path(p["motor_file"], base_dir), current_max_a=i_max)
    missing = [k for k in ("motor_kv", "motor_resistance", "motor_no_load_current") if p.get(k) is None]
    if missing:
        raise ValueError("propulsion needs a motor: set motor_file, or " + ", ".join(missing))
    return MotorSpec(kv_rpm_per_v=float(p["motor_kv"]), resistance_ohm=float(p["motor_resistance"]),
                     no_load_current_a=float(p["motor_no_load_current"]), current_max_a=i_max)


class Pack:
    """The battery: a PyThrust rate-map pack (cell curves x series x parallel) or a fixed voltage."""

    def __init__(self, bat, power_cfg, base_dir="."):
        self.cell_model = bat.get("cell_file") is not None or bool(bat.get("pack"))
        self.max_thrust_charge = float(bat.get("max_thrust_charge", 0.3))
        self.usable_fraction = float(power_cfg["usable_fraction"])
        self.notes, self.label_mass = [], None
        if bat.get("pack"):          # version 3.5: the label, e.g. "6S 5000mAh 50C 750g"
            parsed = lookup.parse_pack(bat["pack"])
            kw, notes = lookup.pack_cell(parsed, bat.get("cell_resistance"))
            self.notes = list(notes)
            self.label_mass = parsed["mass_kg"]
            self.pack = RateMapBattery(resistance_factor=float(bat.get("resistance_factor", 1.0)),
                                       capacity_factor=float(bat.get("capacity_factor", 1.0)), **kw)
        elif self.cell_model:
            cf = str(bat["cell_file"])
            path = (os.path.join(str(dataset_dir()), "batteries", "example_liion_cell.json") if cf == "example"
                    else _path(cf, base_dir))
            if not os.path.isfile(path):
                raise FileNotFoundError(f"battery.cell_file not found: {path}")
            self.pack = RateMapBattery.from_json(
                path, series=int(bat["series"]), parallel=int(bat["parallel"]),
                resistance_factor=float(bat.get("resistance_factor", 1.0)),
                capacity_factor=float(bat.get("capacity_factor", 1.0)))
        self.cutoff_v = 0.0                   # lowest allowed pack voltage under load (0 = none: fixed voltage)
        if self.cell_model:
            self.cutoff_v = float(self.pack.cutoff_voltage_v) * self.pack.series
            # version 3.6: the thrust must still be there when the usable charge has been flown out
            end = max(0.05, 1.0 - self.usable_fraction)
            if end < self.max_thrust_charge - 1e-9:
                self.notes.append(f"max thrust is worked out at {100 * end:.0f}% charge, where the flight ends "
                                  f"(power.usable_fraction), not at {100 * self.max_thrust_charge:.0f}%")
                self.max_thrust_charge = end
            self.network = BatteryNetwork.single(self.pack)
            p = self.pack
            self.series, self.parallel = p.series, p.parallel
            self.max_current = p.max_current_a * p.parallel
            # nominal energy: open-circuit voltage integrated over the discharge (pack, after capacity fade)
            dod = np.linspace(0.0, 1.0, 201)
            ocv = np.array([p.ocv(d) for d in dod])
            self.energy_wh = float(np.trapezoid(ocv, dod) if hasattr(np, "trapezoid") else np.trapz(ocv, dod)) \
                * p.series * p.parallel * p.capacity_factor * p.capacity_ah
            self.name = p.name if bat.get("pack") else f"{p.name} {p.series}S{p.parallel}P"
            self.nominal_voltage = self.ocv(0.5)
        else:
            if bat.get("voltage") is None:
                raise ValueError("propulsion needs a battery: set battery.pack (the label, e.g. '6S 5000mAh 50C'), "
                                 "battery.cell_file (+ series, parallel) or a fixed battery.voltage")
            self.fixed_v = float(bat["voltage"])
            self.max_current = math.inf if bat.get("max_current") is None else float(bat["max_current"])
            self.energy_wh = float(power_cfg["battery_wh"])
            self.name = f"fixed {self.fixed_v:g} V"
            self.nominal_voltage = self.fixed_v
            self.series = self.parallel = None

    def ocv(self, soc):
        if not self.cell_model:
            return self.fixed_v
        return self.network.thevenin(NetworkState((BatteryState(soc=float(soc)),)))[0]

    def thevenin(self, soc):
        if not self.cell_model:
            return self.fixed_v, 0.0
        return self.network.thevenin(NetworkState((BatteryState(soc=float(soc)),)))

    def flight_minutes(self, power_w):
        """Minutes of constant-power discharge until the usable share, the cutoff voltage or the current limit."""
        if not self.cell_model:
            if power_w > self.fixed_v * self.max_current:
                return 0.0                    # above the pack's current limit (version 3.6)
            return 60.0 * self.energy_wh * self.usable_fraction / power_w if self.energy_wh > 0 else None
        rough_s = 3600.0 * self.energy_wh * self.usable_fraction / max(float(power_w), 1e-9)
        res = self.pack.integrate_power_to_dod(BatteryState(soc=1.0), float(power_w),
                                               dod_final=self.usable_fraction, max_step_s=max(2.0, rough_s / 400.0))
        t = list(res.time_s)
        return (t[-1] / 60.0) if t else 0.0

    def current_at_power(self, power_w, soc=0.5):
        """Pack current [A] and cell C-rate drawing power_w at a state of charge."""
        if not self.cell_model:
            return power_w / self.fixed_v, None
        pt = self.pack.state_at_power(BatteryState(soc=float(soc)), float(power_w))
        if not pt.is_feasible:
            return math.inf, math.inf
        return pt.current_a, pt.c_rate


# -----------------------------------------------------------------------------
# Operating points
# -----------------------------------------------------------------------------
class Unit:
    """One rotor type: motor + propeller + ESC, with its count on the drone."""

    def __init__(self, name, count, prop, motor, p, mass_prop, mass_motor, d_motor, d_prop):
        self.name, self.count, self.prop, self.motor = name, int(count), prop, motor
        typed = p.get("esc_max_current") not in (None, "auto")
        self.system = SystemSpec(resistance_ohm=float(p.get("esc_resistance") or 0.0),
                                 max_current_a=float(p["esc_max_current"]) if typed else None)
        self.i_limit = min(motor.current_max_a, self.system.max_current_a or math.inf)
        if p.get("rotor_inertia") is not None:
            self.inertia = float(p["rotor_inertia"])
        else:   # propeller as a slender blade + 40 % of the motor mass as a ring at the motor radius
            self.inertia = mass_prop * d_prop ** 2 / 12.0 + 0.4 * mass_motor * (d_motor / 2.0) ** 2

    def at(self, throttle, voltage, rho):
        return _SOLVER.solve_operating_point(self.motor, FixedVoltageBattery(voltage), self.system, self.prop,
                                             rho, 0.0, float(throttle))

    def at_thrust(self, thrust, voltage, rho):
        """Operating point that gives `thrust` at a fixed supply voltage (None if out of reach)."""
        top = self.at(1.0, voltage, rho)
        if not np.isfinite(top.thrust_n) or top.thrust_n < thrust:
            return None
        th = brentq(lambda s: self.at(s, voltage, rho).thrust_n - thrust, 1e-3, 1.0, xtol=1e-7)
        return self.at(th, voltage, rho), th


def solve_bus(units, throttles, pack, soc, rho, extra_w=0.0):
    """
    Every unit at its throttle, all fed by the pack, whose terminal voltage sags with the total current.
    extra_w: constant power drawn by rotors without propulsion data.
    Returns (bus voltage, {unit name: OperatingPoint}, pack current).
    """
    ocv, r_int = pack.thevenin(soc)

    def points(v):
        return {u.name: u.at(throttles[u.name], v, rho) for u in units}

    def total_current(pts, v):
        return sum(u.count * pts[u.name].battery_current_a for u in units) + extra_w / v

    if r_int <= 0.0:
        pts = points(ocv)
        return ocv, pts, total_current(pts, ocv)

    def residual(v):
        return v - (ocv - r_int * total_current(points(v), v))

    lo = 0.25 * ocv
    if residual(lo) > 0.0:       # the pack cannot hold even a quarter of its voltage: report there
        pts = points(lo)
        return lo, pts, total_current(pts, lo)
    v = brentq(residual, lo, ocv, xtol=1e-6 * ocv)
    pts = points(v)
    return v, pts, total_current(pts, v)


def full_throttle(units, pack, rho, soc, extra_w=0.0):
    """
    Every motor at the highest throttle its motor, ESC and the pack allow, all at once.  The pack allows its current
    limit and, since version 3.6, its cutoff voltage: below that the flight-time half of this module already calls
    the battery empty, so full thrust must not count on it either.
    Returns (bus voltage, {name: point}, {name: throttle}, pack current, {name: what limits it}).
    """
    th = {u.name: 1.0 for u in units}
    limit = {u.name: "full throttle" for u in units}

    def solve(throttles):
        return solve_bus(units, throttles, pack, soc, rho, extra_w)

    def turn_down(excess, why):
        """Scale every throttle by the largest common factor for which excess <= 0."""
        base = dict(th)
        if excess(solve({k: 0.02 * b for k, b in base.items()})) > 0.0:
            raise ValueError(f"the battery ({pack.name}) cannot feed these rotors at {100 * soc:.0f}% charge even near "
                             f"zero throttle ({why}): use a bigger pack or fewer / smaller rotors")
        f = brentq(lambda f: excess(solve({k: f * b for k, b in base.items()})), 0.02, 1.0, xtol=1e-6)
        return {k: f * b for k, b in base.items()}, {k: why for k in limit}

    for _ in range(4):
        changed = False
        for u in units:
            v, pts, _ = solve(th)
            if pts[u.name].motor_current_a > u.i_limit * (1.0 + 1e-6):
                def over(s, u=u):
                    trial = dict(th)
                    trial[u.name] = s
                    return solve(trial)[1][u.name].motor_current_a - u.i_limit
                th[u.name] = brentq(over, 0.02, th[u.name], xtol=1e-6)
                limit[u.name] = "motor current limit" if u.motor.current_max_a <= u.i_limit else "ESC current limit"
                changed = True
        if solve(th)[2] > pack.max_current * (1.0 + 1e-6):
            th, limit = turn_down(lambda r: r[2] - pack.max_current, "battery current limit")
            changed = True
        if solve(th)[0] < pack.cutoff_v * (1.0 - 1e-6):
            th, limit = turn_down(lambda r: pack.cutoff_v - r[0], "battery cutoff voltage")
            changed = True
        if not changed:
            break
    v, pts, i_pack = solve(th)
    return v, pts, th, i_pack, limit


def most_power(pack, soc):
    """The most watts the pack gives at a state of charge, above its cutoff voltage and below its current limit."""
    ocv, r_int = pack.thevenin(soc)
    amps = min(pack.max_current, max(0.0, ocv - pack.cutoff_v) / r_int if r_int > 0.0 else math.inf)
    return amps * (ocv - r_int * amps)


def loaded_throttle(units, pack, rho, soc, load_w):
    """
    Version 3.8: the most thrust of ONE motor while the pack feeds load_w watts for the whole drone (the hardest hover job),
    instead of every motor at full throttle at once, which no hover ever asks for.  The pack must be able to deliver load_w
    above its cutoff voltage and below its current limit; ValueError when it cannot.  Same return values as full_throttle.
    """
    ocv, r_int = pack.thevenin(soc)
    disc = ocv * ocv - 4.0 * r_int * load_w
    v = 0.5 * (ocv + math.sqrt(disc)) if disc > 0.0 else 0.0
    i_pack = load_w / v if v > 0.0 else math.inf
    if v < pack.cutoff_v * (1.0 - 1e-9) or i_pack > pack.max_current * (1.0 + 1e-9):
        raise ValueError(f"the battery gives at most {most_power(pack, soc):.0f} W at {100 * soc:.0f}% charge, "
                         f"the hardest hover job needs {load_w:.0f} W")
    pts, th, limit = {}, {}, {}
    for u in units:
        th[u.name], limit[u.name] = 1.0, "full throttle"
        if u.at(1.0, v, rho).motor_current_a > u.i_limit * (1.0 + 1e-6):
            th[u.name] = brentq(lambda s, u=u: u.at(s, v, rho).motor_current_a - u.i_limit, 0.02, 1.0, xtol=1e-6)
            limit[u.name] = "motor current limit" if u.motor.current_max_a <= u.i_limit else "ESC current limit"
        pts[u.name] = u.at(th[u.name], v, rho)
    return v, pts, th, i_pack, limit


def fit_power_curve(T, P):
    """
    Fit P = c0 + k T^p (c0 >= 0: no-load and ESC losses that do not depend on thrust; p > 1 keeps the thrust
    split convex) by relative least squares.  Returns (c0, k, p, largest relative error).
    """
    T, P = np.asarray(T, float), np.asarray(P, float)
    best = None
    for p in np.arange(1.05, 2.4001, 0.005):
        A = np.column_stack((np.ones_like(T), T ** p)) / P[:, None]
        sol = np.linalg.lstsq(A, np.ones_like(T), rcond=None)[0]
        if sol[0] < 0.0:                      # no negative offset: refit k alone
            sol = np.array([0.0, float(np.sum(A[:, 1]) / np.sum(A[:, 1] ** 2))])
        if sol[1] <= 0.0:
            continue
        rel = (sol[0] + sol[1] * T ** p) / P - 1.0
        rms = float(np.sqrt(np.mean(rel * rel)))
        if best is None or rms < best[0]:
            best = (rms, float(sol[0]), float(sol[1]), float(p), float(np.max(np.abs(rel))))
    return best[1], best[2], best[3], best[4]


# -----------------------------------------------------------------------------
# What opt.py needs
# -----------------------------------------------------------------------------
def esc_margin(p, table):
    """
    Version 3.11: full-throttle amps x this = the ESC rating that is enough in esc_confidence % of the cases.  It follows from the errors
    that thrust_model.py counted on real tests: small for a tested pair, larger the less the tests say about the parts.
    """
    if isinstance(table, dict) and table.get("esc_margin"):
        return float(table["esc_margin"])
    import thrust
    percent = float(p.get("esc_confidence") or thrust.CONFIDENCE)
    return thrust.model().spare_tested(percent) if table else thrust.model().spare_any(percent)


def esc_size(unit, full_volts, rho, margin, typed=None):
    """
    Version 3.10: the ESC of one motor.  The most amps are drawn at full throttle on a full battery, before it sags; the ESC's
    CONTINUOUS rating should be `margin` x that (esc_margin), rounded up to a size that is sold.  A typed ESC is kept and only compared.
    """
    free = copy.copy(unit)
    free.system = SystemSpec(resistance_ohm=unit.system.resistance_ohm, max_current_a=None)
    amps = float(free.at(1.0, full_volts, rho).motor_current_a)
    if not math.isfinite(amps) or amps <= 0.0:
        return None
    size = next((s for s in ESC_SIZES if s >= margin * amps - 1e-9), None)
    i_max = unit.motor.current_max_a
    warnings = []
    if size is None:
        warnings.append(f"no common ESC is big enough for {amps:.0f} A with {100 * (margin - 1):.0f}% to spare")
    if typed is not None and float(typed) < amps:
        warnings.append(f"your {float(typed):g} A ESC is too small: full throttle on a full battery draws {amps:.0f} A" + (f", take {size} A or more" if size else ""))
    if math.isfinite(i_max) and amps > i_max:
        warnings.append(f"full throttle on a full battery draws {amps:.0f} A, more than the motor's {i_max:g} A limit: limit the throttle in the "
                        "flight controller or take a smaller propeller")
    return dict(size=size, amps=amps, volts=float(full_volts), margin=float(margin), typed=None if typed is None else float(typed), warnings=warnings)


def build_units(types, counts, pack, base_dir=".", rho=1.225):
    """One Unit per rotor type with propulsion data, and what the report says about its parts."""
    units = []
    extras = {}
    for name, t in types.items():
        p = t["propulsion"]
        table = p.get("thrust_table")
        what = p.get("prop") or (table["name"] if isinstance(table, dict) else os.path.basename(str(table or p.get("prop_file"))))
        prop, info = (None, None) if table else find_propeller(p, t["D_prop"], base_dir)
        if prop is not None and abs(prop.diameter_m - t["D_prop"]) > 0.03 * t["D_prop"]:
            raise ValueError(f"rotor type '{name}': propeller.diameter is {t['D_prop']:.4f} m but "
                             f"{what} is a {prop.diameter_m:.4f} m propeller")
        p, motor_notes = lookup.estimate_motor(p, pack.nominal_voltage)
        motor = load_motor(p, base_dir)
        if prop is None:                      # version 3.8: the motor maker's test table
            path = table if isinstance(table, dict) else _path(table, base_dir)
            if path is not table and not os.path.isfile(path):
                raise FileNotFoundError(f"propulsion.thrust_table not found: {path}")
            prop, motor, info = read_thrust_table(path, motor, motor.resistance_ohm + float(p.get("esc_resistance") or 0.0),
                                                  rho, t["D_prop"])
        extras[name] = dict(prop_data=info, motor_notes=motor_notes,
                            motor=dict(kv=p.get("motor_kv"), resistance=p.get("motor_resistance"),
                                       no_load_current=p.get("motor_no_load_current")))
        units.append(Unit(name, counts[name], prop, motor, p,
                          t["m_prop"], t["m_motor"], t["D_motor"], t["D_prop"]))
        typed = p.get("esc_max_current")
        extras[name]["esc"] = esc_size(units[-1], pack.ocv(1.0), rho, esc_margin(p, table), None if typed == "auto" else typed)
    return units, extras


def power_curve(u, T_fwd, v_nom, rho):
    """
    P = c0 + k T^p and c_tau of one unit, fitted over its thrust range at the supply voltage v_nom.
    Returns (c0, k, p, c_tau, largest relative error of the fit, sampled operating points).
    """
    Ts, Ps, Qs, rows = [], [], [], []
    for T in np.linspace(CURVE_LOW * T_fwd, T_fwd, CURVE_POINTS):
        r = u.at_thrust(T, v_nom, rho)
        if r is None:
            continue
        op, s = r
        Ts.append(op.thrust_n)
        Ps.append(op.battery_power_w)
        Qs.append(op.torque_nm)
        rows.append(dict(thrust=op.thrust_n, throttle=s, rpm=op.rpm, current=op.motor_current_a,
                         power=op.battery_power_w, torque=op.torque_nm))
    Ts, Ps, Qs = map(np.array, (Ts, Ps, Qs))
    if len(Ts) < 4:
        raise ValueError(f"rotor type '{u.name}': too few operating points for a power curve")
    c0, k, p_exp, fit_err = fit_power_curve(Ts, Ps)
    c_tau = float(np.sum(Qs * Ts) / np.sum(Ts * Ts))
    return c0, k, p_exp, c_tau, fit_err, rows


def derive(types, counts, battery_cfg, power_cfg, rho, hover_weight_n, base_dir=".", typed_power_w=0.0):
    """
    types:   {name: dict(propulsion=..., D_prop, m_prop, m_motor, D_motor)} of the rotor types that have a
             propeller data file
    counts:  {name: number of rotors of that type} for EVERY type on the drone
    typed_power_w: electrical power [W] of all rotors WITHOUT propulsion data at their full thrust; it loads the pack
    hover_weight_n: rough weight [N] (boxes + rotors) for the time constant and the report

    Returns a JSON-friendly dict: per type T_fwd, c_tau, k_pow, p_pow, fit error, time constant, full-throttle
    and hover numbers; and the pack (name, energy, voltage, current limit, flight-time table).
    """
    pack = Pack(battery_cfg, power_cfg, base_dir)
    units, extras = build_units(types, counts, pack, base_dir, rho)
    out = dict(pack=dict(name=pack.name, energy_wh=pack.energy_wh, nominal_voltage=pack.nominal_voltage,
                         max_current=None if not math.isfinite(pack.max_current) else pack.max_current,
                         cell_model=pack.cell_model, series=pack.series, parallel=pack.parallel,
                         max_thrust_charge=pack.max_thrust_charge, notes=pack.notes, label_mass=pack.label_mass),
               types={})
    if pack.cell_model:                       # version 3.8.1: what the pack can really feed when nearly empty
        out["pack"]["most_power_w"] = most_power(pack, pack.max_thrust_charge)

    if units:
        # 1. max thrust: everything at full throttle together, the pack at max_thrust_charge
        load = battery_cfg.get("max_thrust_load")
        if load is not None and pack.cell_model:
            v_full, pts, th, i_pack, limit = loaded_throttle(units, pack, rho, pack.max_thrust_charge, float(load))
            pack.notes.append(f"max thrust is that of one motor while the pack delivers {float(load):.0f} W for the whole drone "
                              "(battery.max_thrust_load)")
        else:
            v_full, pts, th, i_pack, limit = full_throttle(units, pack, rho, pack.max_thrust_charge, typed_power_w)
        if typed_power_w > 0.0 and load is None:
            pack.notes.append(f"the rotors without propulsion data load the pack with {typed_power_w:.0f} W at full "
                              "thrust (momentum theory from their typed numbers)")
        if "battery cutoff voltage" in limit.values():
            guess = " The cell resistance is an estimate from the capacity: a measured battery.cell_resistance may " \
                    "change this a lot." if battery_cfg.get("pack") and battery_cfg.get("cell_resistance") is None else ""
            pack.notes.append(f"max thrust is held back by the battery: with every motor at full throttle it would sag "
                              f"below its cutoff ({pack.cutoff_v / pack.series:g} V per cell).{guess}")
        out["pack"]["full_throttle_current"] = i_pack
        out["pack"]["full_throttle_voltage"] = v_full
        n_all = sum(counts.values())
        # 2. curves at the pack's mid-charge voltage under a typical hover load (one sag pass)
        v_nom = pack.ocv(0.5)
        for u in units:
            T_fwd = pts[u.name].thrust_n
            if not (np.isfinite(T_fwd) and T_fwd > 0.0):
                raise ValueError(f"rotor type '{u.name}': PyThrust found no full-throttle operating point "
                                 f"({pts[u.name].infeasible_reason}); check the motor, propeller and battery")
            c0, k, p_exp, c_tau, fit_err, rows = power_curve(u, T_fwd, v_nom, rho)
            # 3. time constant at a share of the hover weight
            T_h = float(np.clip(hover_weight_n / max(n_all, 1), CURVE_LOW * T_fwd, 0.9 * T_fwd))
            hov = u.at_thrust(T_h, v_nom, rho)
            tau = None
            if hov is not None:
                op = hov[0]
                w = op.rpm * np.pi / 30.0
                dw = 0.01 * w
                q_up = u.prop.thrust_torque(rho, 0.0, (w + dw) * 30.0 / np.pi)[1]
                q_dn = u.prop.thrust_torque(rho, 0.0, (w - dw) * 30.0 / np.pi)[1]
                dq_dw = (q_up - q_dn) / (2.0 * dw)
                kt = 30.0 / (np.pi * u.motor.kv_rpm_per_v * u.motor.torque_constant_kv_ratio)
                r_tot = u.motor.get_winding_resistance(op.motor_current_a) + u.system.resistance_ohm
                if np.isfinite(dq_dw):
                    tau = float(u.inertia / (kt * kt / r_tot + max(dq_dw, 0.0)))
            fp = pts[u.name]
            info = extras[u.name]["prop_data"]
            if info is not None:              # version 3.5: is the propeller run inside its data?
                span = info.get("thrust_range")
                if span and hov is not None and hov[0].thrust_n < 0.8 * span[0]:
                    info["warnings"].append(f"hover needs about {hov[0].thrust_n:.1f} N per rotor, below the table's lowest row "
                                            f"({span[0]:.1f} N): hover power is extrapolated")
                levels = u.prop.rpm_levels
                info["rpm_range"] = [float(levels[0]), float(levels[-1])]
                if fp.rpm > 1.02 * levels[-1]:
                    info["warnings"].append(
                        f"full throttle ({fp.rpm:.0f} rpm) is above the fastest speed in the data "
                        f"({levels[-1]:.0f} rpm): the coefficients there are held at that speed's values")
                if hov is not None and hov[0].rpm > 1.02 * levels[-1]:
                    info["warnings"].append(
                        f"even hover ({hov[0].rpm:.0f} rpm) is above the fastest speed in the data ({levels[-1]:.0f} rpm): "
                        "hover power and flight time are extrapolated too; use your own thrust test (prop_data_dir)")
            out["types"][u.name] = dict(
                T_fwd=float(T_fwd), c_tau=c_tau, k_pow=k, p_pow=float(p_exp), c0_pow=c0, fit_error=fit_err,
                time_constant=tau, inertia=u.inertia, prop_diameter=u.prop.diameter_m,
                full=dict(throttle=th[u.name], rpm=fp.rpm, current=fp.motor_current_a, power=fp.battery_power_w,
                          voltage=v_full, limit=limit[u.name]),
                hover_ref=None if hov is None else dict(thrust=hov[0].thrust_n, throttle=hov[1], rpm=hov[0].rpm,
                                                        current=hov[0].motor_current_a, power=hov[0].battery_power_w),
                curve=rows, i_limit=None if not math.isfinite(u.i_limit) else u.i_limit,
                motor_kv=u.motor.kv_rpm_per_v, **extras[u.name])

    # 4. flight-time table (cell model only; the fixed-voltage pack uses Wh x usable share / power)
    if pack.cell_model:
        p_hi = pack.pack.series * pack.pack.parallel * pack.pack.max_current_a * pack.pack.ocv(0.0)
        # flight time falls steeply where the pack nears its current limit: more points there
        P = np.unique(np.concatenate((np.geomspace(1.0, p_hi, FLIGHT_TABLE_POINTS),
                                      np.linspace(0.4 * p_hi, p_hi, 40))))
        mins, amps, crates = [], [], []
        for pw in P:
            mins.append(pack.flight_minutes(pw))
            a, c = pack.current_at_power(pw, soc=1.0 - 0.5 * pack.usable_fraction)
            amps.append(a if math.isfinite(a) else None)
            crates.append(c if (c is not None and math.isfinite(c)) else None)
        out["pack"]["flight_table"] = dict(power=[float(v) for v in P], minutes=[float(v) for v in mins],
                                           current=amps, c_rate=crates)
    return out


def flight_minutes_from_table(table, power_w):
    """Log-log interpolation in the flight-time table (0 past its end)."""
    P = np.asarray(table["power"])
    M = np.asarray(table["minutes"])
    if power_w <= P[0]:
        return float(M[0] * P[0] / power_w)
    if power_w >= P[-1]:
        return 0.0
    i = int(np.searchsorted(P, power_w))
    if M[i] <= 0.0 or M[i - 1] <= 0.0:
        return float(np.interp(power_w, P, M))
    a = (np.log(power_w) - np.log(P[i - 1])) / (np.log(P[i]) - np.log(P[i - 1]))
    return float(np.exp((1 - a) * np.log(M[i - 1]) + a * np.log(M[i])))
