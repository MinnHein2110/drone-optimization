"""
Thrust table of a motor and a propeller from the names printed on them (version 3.10, learned estimate since 3.11, known_tests since 3.12, more tests and light load since 3.13).

    propulsion:
      thrust_table: auto
      motor: "BrotherHobby LPD 2306.5 2000KV"      # maker, model, KV
      prop: "Gemfan 513D 5.1x3.5x3 3D"             # maker, name, diameter x pitch (inches) x blades; 3D = pushes both ways

    python thrust.py --motor "BrotherHobby LPD 2306.5 2000KV" --prop "Gemfan 513D 5.1x3.5x3 3D"
    python thrust.py ... --save my_table.csv       write the table as a file for propulsion.thrust_table
    python thrust.py --list "T-Motor V2306"        the real tests in the data file
    python thrust.py --check                       how far the estimate is from the real tests, each one hidden first
    python thrust.py --compare [my_tests.csv]      the same with tests that are not in the data file (default data/unseen_tests.csv)

1. A REAL TEST of this motor, KV and propeller in data/motor_tests.csv (1609 tests, 2 Jan 2027) is used as it is.
2. Otherwise the table is an ESTIMATE, and says so everywhere.  thrust_model.py: the physics of a motor and a propeller, plus a correction
   learned from all real tests.  Thrust, watts and rpm at full throttle and watts at 40% and 20% thrust come from there, each with how uncertain
   it is.  Tests of the motor that the user types (propulsion.known_tests, --known) shift the estimate (version 3.12).  Thrust ~ rpm^(2 + a) and
   torque = a part that grows with rpm^2 + a part that does not, so that the curve goes through these points.
3. 3D propellers: the data file has no test of one, nobody seems to have published one.  PyThrust calculates a typical blade of this size
   twice, with a normal (curved) and with a symmetric section, and the ratio of the two is applied to the normal propeller's
   coefficients.  The blade's width is set so that the normal one gives the thrust coefficient of step 2; the sections are assumptions
   (NORMAL, SYMMETRIC below).  Nothing was tuned to 3D propellers; tests/check_thrust.py compares with the published facts for the
   Gemfan 513D: 12.6 N maximum with this motor (arXiv 2209.10024, voltage not given), and 88 / 121 W per motor in hover at 2.6 / 3.1 N
   on a quadcopter with T-Motor F60 Pro motors (PMC12606098, whole drone).
"""
import argparse
import copy
import csv
import functools
import math
import os
import re
import sys

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import thrust_model                                       # noqa: E402
from thrust_model import LIGHT, PART, balance, part_watts         # noqa: E402

TESTS = os.path.join(HERE, "data", "motor_tests.csv")
SPECS = os.path.join(HERE, "data", "motor_specs.csv")
LEARNED = os.path.join(HERE, "data", "thrust_model.json")     # what thrust_model.py learned from the two files above
UNSEEN = os.path.join(HERE, "data", "unseen_tests.csv")      # only for --compare: nothing of it goes into an estimate
INCH, GRAM, RHO0 = 0.0254, 9.80665e-3, 1.225
SPEEDS = (0.35, 0.5, 0.62, 0.74, 0.87, 1.0)        # rows of an estimated table, as shares of the full-throttle rpm
SAME_SIZE = 0.06                    # inches
# section data (QPROP form) at Reynolds 100000, typical of thin plastic blades; only the RATIO of the two is used
NORMAL = dict(cl0=0.45, cl_alpha_per_rad=5.5, cl_min=-0.6, cl_max=1.25, cd0=0.022, cd2_upper=0.02, cd2_lower=0.02,
              cl_at_cd0=0.4, reynolds_ref=1e5, reynolds_exp=-0.4)
SYMMETRIC = dict(NORMAL, cl0=0.0, cl_min=-0.9, cl_max=0.9, cl_at_cd0=0.0, cd0=0.024)
CONFIDENCE = 98.0                   # the ESC is big enough in this many % of the cases (propulsion.esc_confidence)


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _plain(s):
    return re.sub(r"[^a-z0-9.]", "", str(s).lower())


def _rows(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(ln for ln in fh if ln.strip() and not ln.startswith("#")))


# -----------------------------------------------------------------------------
# The data files
# -----------------------------------------------------------------------------
class Test:
    """One motor with one propeller, rows sorted by thrust (N, V, W, rpm; nan where no rpm is printed)."""

    def __init__(self, rows):
        r = rows[0]
        self.maker, self.motor, self.kv = r["motor_maker"], r["motor"], _num(r["kv"])
        self.prop_maker, self.prop, self.kind = r["prop_maker"], r["prop"], r["prop_type"]
        self.d, self.p, self.blades = _num(r["diameter_in"]), _num(r["pitch_in"]), _num(r["blades"])
        self.rho, self.source, self.note = _num(r.get("air_density")) or RHO0, r["source"], r.get("note") or ""
        rows = sorted(rows, key=lambda x: _num(x["thrust_g"]))
        self.volts = np.array([_num(x["voltage_v"]) for x in rows])
        self.watts = np.array([_num(x["power_w"]) or _num(x["voltage_v"]) * _num(x["current_a"]) for x in rows])
        self.thrust = np.array([_num(x["thrust_g"]) for x in rows]) * GRAM
        self.rpm = np.array([_num(x["rpm"]) or np.nan for x in rows])
        self.mass_g = _num(r.get("mass_g"))          # only in files of --compare
        self.mkey, self.pkey = (_plain(self.maker), _plain(self.motor)), (_plain(self.prop_maker), _plain(self.prop), self.d, self.p, self.blades)

    @property
    def motor_name(self):
        return f"{self.maker} {self.motor} {self.kv:g}KV"

    @property
    def prop_name(self):
        return f"{self.prop_maker} {self.prop}".strip()


@functools.lru_cache(maxsize=4)
def _load_tests(path, _stamp):
    groups = {}
    for r in _rows(path):
        groups.setdefault(tuple(r.get(k) for k in ("motor_maker", "motor", "kv", "prop_maker", "prop", "prop_type", "source", "note")), []).append(r)
    out = []
    for key, rows in groups.items():
        rows = [r for r in rows if _num(r["thrust_g"]) and _num(r["voltage_v"]) and (_num(r["power_w"]) or _num(r["current_a"]))]
        if rows and _num(rows[0]["kv"]) and _num(rows[0]["diameter_in"]) and _num(rows[0]["pitch_in"]) and _num(rows[0]["blades"]):
            out.append(Test(rows))
    return tuple(out)


def load_tests(path=None):
    path = path or TESTS
    return _load_tests(path, os.path.getmtime(path))


@functools.lru_cache(maxsize=4)
def _load_specs(path, _stamp):
    out = {}
    for r in _rows(path):
        out[(_plain(r["motor_maker"]), _plain(r["motor"]), _num(r["kv"]))] = {
            k: _num(r[k]) for k in ("mass_g", "idle_current_a", "resistance_mohm", "peak_current_a", "diameter_mm", "height_mm")} | {
            "name": f"{r['motor_maker']} {r['motor']} {r['kv']}KV", "source": r["source"]}
    return out


def load_specs(path=None):
    path = path or SPECS
    return _load_specs(path, os.path.getmtime(path))


# -----------------------------------------------------------------------------
# Names
# -----------------------------------------------------------------------------
_KV = re.compile(r"(?<![\d.])(\d{2,5})\s*kv\b|\bkv\s*(\d{2,5})", re.I)
_SIZE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*[xX\u00d7*]\s*(\d+(?:\.\d+)?)(?:\s*[xX\u00d7*-]\s*(\d))?(?![\d.])")
_THREE_D = re.compile(r"\b3d\b|bidirectional|symmetric|reversible", re.I)
_FILLER = re.compile(r"(motor|brushless|fpv|velox|pacer|series|tornado|drone|racing|mm|inch|prop(eller)?s?|blades?|hurricane|cyclone|v1s|-)", re.I)


class Motor:
    """'BrotherHobby LPD 2306.5 2000KV' -> maker and model of the data files (None when they do not have it) and KV."""

    def __init__(self, text, kv=None):
        self.text = str(text or "").strip()
        m = _KV.search(self.text)
        self.kv = float(kv) if kv is not None else float(m.group(1) or m.group(2)) if m else None
        rest = _plain(_KV.sub(" ", self.text))
        known = {(_plain(t.maker), _plain(t.motor)) for t in load_tests()} | {k[:2] for k in load_specs()}
        hits = []
        for maker, model in known:
            if model and model in rest:
                left = rest.replace(model, "", 1).replace(maker, "", 1)
                if not _plain(_FILLER.sub("", left)):
                    hits.append((maker in rest, len(model), maker, model))
        hits.sort(reverse=True)
        self.key = None
        if hits and (hits[0][0] or len({h[2] for h in hits if h[1] == hits[0][1]}) == 1):      # a model name of two makers needs the maker
            self.key = hits[0][2:]

        makers = {t.maker for t in load_tests()}
        self.maker = self.key[0] if self.key else next((m for m in sorted(makers, key=len, reverse=True) if _plain(self.text).startswith(_plain(m))), None)

    def __str__(self):
        return self.text or f"{self.kv:g}KV motor"


class Prop:
    """'Gemfan 513D 5.1x3.5x3 3D' -> size, blades, kind, and the tests of the same propeller."""

    def __init__(self, text):
        self.text = str(text).strip()
        m = next((k for k in reversed(list(_SIZE.finditer(self.text))) if float(k.group(1)) <= 60 or "mm" in self.text.lower()), None)
        name = _plain(self.text)
        same = [t for t in load_tests() if _plain(t.prop_name) == name or (_plain(t.prop) == name)]
        if m:
            self.d, self.p = float(m.group(1)), float(m.group(2))
            self.blades = float(m.group(3)) if m.group(3) else (same[0].blades if same else None)
            if self.d > 60 or re.match(r"\s*mm", self.text[m.end():], re.I):
                self.d, self.p = self.d / 25.4, self.p / 25.4
        elif same:                              # "T5147-3": the size is in the data file
            self.d, self.p, self.blades = same[0].d, same[0].p, same[0].blades
        else:
            raise ValueError(f"propeller '{self.text}': not in {os.path.basename(TESTS)}; add its size as diameter x pitch x blades in inches, "
                             "e.g. 'Gemfan 513D 5.1x3.5x3 3D'")
        self.guessed_blades = self.blades is None
        self.blades = self.blades or 2.0
        if not (1.0 <= self.d <= 60 and 0.1 <= self.p / self.d <= 1.6 and 2 <= self.blades <= 8):
            raise ValueError(f"propeller '{self.text}': {self.d:g} x {self.p:g} inch with {self.blades:g} blades is not a usual propeller")
        self.three_d = bool(_THREE_D.search(self.text)) or bool(same and same[0].kind == "3d")
        self.kind = "3d" if self.three_d else "normal"
        self.maker = next((t.prop_maker for t in load_tests() if t.prop_maker and name.startswith(_plain(t.prop_maker))), "")

    def is_same(self, t):
        """Same maker, size, blades and kind.  Names differ from page to page (T5147 / T5147-3), the size does not."""
        return (self.size_of(t) and t.kind == self.kind and bool(self.maker) and _plain(t.prop_maker) == _plain(self.maker))

    def size_of(self, t):
        return abs(t.d - self.d) <= SAME_SIZE and abs(t.p - self.p) <= SAME_SIZE and t.blades == self.blades

    def like(self, other):
        """The same propeller as another one that was typed."""
        return (self.d, self.p, self.blades, self.kind, _plain(self.maker)) == (other.d, other.p, other.blades, other.kind, _plain(other.maker))

    @property
    def diameter_m(self):
        return self.d * INCH


class Known:
    """
    One full-throttle test of the user's own motor, typed as text: propeller, volts, thrust and amps (or watts), rpm if there is one:
    "HQ 5.1x4.1x3, 23.7 V, 2048 g, 52.9 A".  A shop page or one minute on a thrust stand is enough.
    """
    _UNITS = (("volts", r"v(?:olts?)?", 1.0), ("grams", r"g(?:rams?)?", 1.0), ("grams", r"kg", 1000.0), ("grams", r"n", 1.0 / GRAM), ("amps", r"a(?:mps?)?", 1.0),
              ("watts", r"w(?:atts?)?", 1.0), ("rpm", r"rpm", 1.0))

    def __init__(self, text):
        self.text, got = str(text).strip(), {}
        parts = [s.strip() for s in re.split(r"[,;]", self.text)]
        for s in parts[1:]:
            hit = next(((k, float(m.group(1)) * f) for k, unit, f in self._UNITS for m in [re.fullmatch(r"(\d+(?:\.\d+)?)\s*" + unit, s, re.I)] if m), None)
            if hit is None:
                raise ValueError(f"known test '{self.text}': '{s}' is not understood; write it like 'HQ 5.1x4.1x3, 23.7 V, 2048 g, 52.9 A'")
            got[hit[0]] = hit[1]
        self.prop, self.volts, self.rpm = Prop(parts[0]), got.get("volts"), got.get("rpm")
        self.watts = got.get("watts") or (got["amps"] * self.volts if got.get("amps") and self.volts else None)
        self.thrust = got["grams"] * GRAM if got.get("grams") else None
        if not (self.volts and self.thrust):
            raise ValueError(f"known test '{self.text}': the volts and the thrust are needed, e.g. 'HQ 5.1x4.1x3, 23.7 V, 2048 g, 52.9 A'")
        if self.watts and self.thrust ** 1.5 / math.sqrt(2 * RHO0 * math.pi * (self.prop.diameter_m / 2) ** 2) > 0.85 * self.watts:
            raise ValueError(f"known test '{self.text}': no propeller of this size makes that much thrust from {self.watts:.0f} W; check the numbers")

    def measured(self):
        return {k: v for k, v in (("thrust", self.thrust), ("watts", self.watts), ("rpm", self.rpm)) if v}


# -----------------------------------------------------------------------------
# What was learned from the tests
# -----------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _model(stamp):
    return thrust_model.load(load_tests(), load_specs(), (TESTS, SPECS), LEARNED, say=lambda t: print(t, file=sys.stderr))


def model():
    return _model((os.path.getmtime(TESTS), os.path.getmtime(SPECS)))


# -----------------------------------------------------------------------------
# 3D propellers
# -----------------------------------------------------------------------------
@functools.lru_cache(maxsize=64)
def symmetric_ratio(d_in, pitch_in, blades, ct, rpm):
    """(thrust ratio, torque ratio, blade width [m]) of a symmetric blade against a normal one of the same shape and speed."""
    from pythrust.propeller.blade import BladeGeometry, BladeSection
    from pythrust.propeller.blade_element import BladeElementPropeller
    R = 0.5 * d_in * INCH
    r = np.linspace(0.15, 1.0, 12)

    def run(chord, section):
        c = chord * np.interp(r, [0.15, 0.4, 0.75, 0.95, 1.0], [0.75, 1.1, 1.0, 0.7, 0.4])
        b = np.arctan(pitch_in * INCH / (2.0 * np.pi * r * R))
        prop = BladeElementPropeller(BladeGeometry(int(blades), R, tuple(r * R), tuple(c), tuple(b), (BladeSection(**section),) * len(r)))
        return prop.thrust_torque(RHO0, 0.0, rpm)

    want = ct * RHO0 * (rpm / 60.0) ** 2 * (2.0 * R) ** 4
    lo, hi = 0.04 * R, 0.9 * R
    miss = lambda c: run(c, NORMAL)[0] - want                                                     # noqa: E731
    chord = lo if miss(lo) > 0 else hi if miss(hi) < 0 else brentq(miss, lo, hi, xtol=1e-6)
    (t1, q1), (t2, q2) = run(chord, NORMAL), run(chord, SYMMETRIC)
    return t2 / t1, q2 / q1, chord


# -----------------------------------------------------------------------------
# The table
# -----------------------------------------------------------------------------
def find_test(motor, prop, volts, tests=None):
    """The real test of this pair (same KV, maker, size and blades; at least 3 rows), at the voltage nearest to `volts`."""
    hits = [t for t in (tests if tests is not None else load_tests())
            if motor.key and t.mkey == motor.key and t.kv == motor.kv and prop.is_same(t) and len(t.thrust) >= 3]
    return min(hits, key=lambda t: (abs(t.volts[-1] - volts), -len(t.thrust))) if hits else None


def resistance(data, R, kv, volts, amps, rpm):
    """Resistance under load: what was learned, but never so much that the motor would turn faster than its printed KV allows."""
    free = (volts - rpm / kv) / amps
    return max(R, min(data.hot(R), free)) if free > 0 else R


def estimate(motor, prop, volts, mass_g=None, r=None, i0=None, data=None, known=()):
    """
    Estimated rows (V, A, rpm, N, W), how they were made and how uncertain they are.  known: Known tests of this very motor (any propeller);
    each is estimated first, and how far off that was corrects the estimate.
    """
    data = data or model()
    spec = data.specs.get((*motor.key, motor.kv), {}) if motor.key else {}
    mass_g = spec.get("mass_g") or mass_g
    if not mass_g:
        raise ValueError("the motor is not in data/motor_specs.csv: its weight (motor.mass) is needed for an estimate")
    cold, I0, notes = data.constants(motor.kv, mass_g, spec, r, i0)
    normal = copy.copy(prop)
    normal.kind, normal.three_d = "normal", False
    find = lambda p: next((t for t in data.tests if p.is_same(t)), None)                         # noqa: E731
    own_prop, pairs, off = find(normal), [], []
    own_motor = [t for t in data.tests if motor.key and t.mkey == motor.key]
    fresh, blades = [], {}
    for k in known:
        if any(t.kv == motor.kv and k.prop.size_of(t) and abs(t.thrust[-1] / k.thrust - 1) < 0.01 and abs(t.volts[-1] / k.volts - 1) < 0.01 for t in own_motor):
            notes.append(f"your test '{k.text}' is already in the data file")
            continue
        e = estimate(motor, k.prop, k.volts, mass_g, r, i0, data)
        blades[id(k)] = e["ratio"]
        off.append({n: math.log(v / e["rows"][n][-1]) for n, v in k.measured().items()})
        fresh.append(k)
        notes.append(f"corrected with your test '{k.text}' (the estimate alone: {e['rows']['thrust'][-1] / GRAM:.0f} g, {e['rows']['watts'][-1] / k.volts:.1f} A)")
    for p, v, rt in [(prop, volts, next((blades[id(k)] for k in fresh if prop.like(k.prop)), None))] + [(k.prop, k.volts, blades[id(k)]) for k in fresh]:
        changed = rt and dict(thrust=math.log(rt["thrust"]), **{n: math.log(rt["torque"]) for n in ("watts", "part", "light")})
        plain = copy.copy(p)
        plain.kind, plain.three_d = "normal", False
        t = find(plain)
        pairs.append((p, (t.pkey[0], *t.pkey[2:]) if t else None, v, changed))
    got = data.full_throttle(motor.key or (_plain(motor.maker), None) if motor.maker else motor.key, motor.kv, pairs, mass_g, cold, I0, off)
    (thrust, sd_t), (watts, sd_w), (rpm, _), (part, sd_p), (light, sd_l) = (got[k] for k in thrust_model.TARGETS)
    d, amps = prop.diameter_m, watts / volts
    R = resistance(data, cold, motor.kv, volts, amps, rpm)
    kv = rpm / (volts - R * amps)
    ct = thrust / (RHO0 * (rpm / 60.0) ** 2 * d ** 4)
    cp = 2.0 * math.pi * max(amps - I0, 0.05 * amps) * 30.0 / (math.pi * kv) / (RHO0 * (rpm / 60.0) ** 2 * d ** 5)
    a = data.thrust_bend
    bends = [float(np.clip(data.torque_bend(rpm, amps, w, kv, R, I0, a, s), *usual)) for w, s, usual in zip((part, light), (PART, LIGHT), data.bend_range)]

    ratio = None
    if prop.three_d:
        rt, rq, chord = symmetric_ratio(prop.d, prop.p, prop.blades, round(ct, 5), round(rpm, -2))
        ct, cp, ratio = ct * rt, cp * rq, dict(thrust=rt, torque=rq, chord_mm=1000 * chord)
        rpm = float(balance(ct, cp, kv, R, I0, volts, d, RHO0)[0])
    share = np.array(SPEEDS)
    b = np.interp(share, [s ** (1.0 / (2.0 + a)) for s in (LIGHT, PART)], bends[::-1])
    n = share * rpm
    i = I0 + cp * (b + (1.0 - b) * share ** 2) * RHO0 * (rpm / 60.0) ** 2 * d ** 5 / (2.0 * math.pi) * math.pi * kv / 30.0
    rows = dict(volts=np.full(len(n), float(volts)), rpm=n, thrust=ct * share ** a * RHO0 * (n / 60.0) ** 2 * d ** 4, watts=(n / kv + R * i) * i)
    makes = sorted({t.motor_name for t in data.tests if own_prop and t.pkey[0] == own_prop.pkey[0] and t.pkey[2:] == own_prop.pkey[2:]})
    how = [*notes, f"physics of the motor and propeller, corrected by what {len(data.tests)} real tests show",
           f"this motor was tested {len(own_motor)} times with other propellers or KV" if own_motor else "this motor was never tested",
           f"this propeller was tested on {len(makes)} other motors ({', '.join(makes[:2])}{', ...' if len(makes) > 2 else ''})" if own_prop else "this propeller was never tested"]
    return dict(rows=rows, R=R, I0=I0, ct=ct, cp=cp, ratio=ratio, own_motor=bool(own_motor), own_prop=own_prop is not None, how=how,
                unsure=dict(thrust=sd_t, watts=sd_w, part=sd_p, light=sd_l))


def make(motor_text, prop_text, kv=None, rated_voltage=None, mass=None, r=None, i0=None, confidence=None, known=()):
    """
    The table for a motor and a propeller: dict(kind 'measured' or 'estimate', text (CSV with its notes), motor, prop, R, I0, ...).
    mass in kg; needed only for a motor that data/motor_specs.csv does not have.  esc_margin: full-throttle amps x this is enough for
    `confidence` % of such pairs.
    """
    motor, prop = Motor(motor_text, kv), Prop(prop_text)
    if motor.kv is None:
        raise ValueError(f"motor '{motor_text}': write its KV too, e.g. 'BrotherHobby LPD 2306.5 2000KV'")
    if not rated_voltage:
        raise ValueError("propulsion.motor_rated_voltage is needed (6S = 22.2, 4S = 14.8)")
    data, confidence = model(), float(confidence or CONFIDENCE)
    volts = data.volts_per_rated * float(rated_voltage)
    spec = (load_specs().get((*motor.key, motor.kv)) if motor.key else None) or {}
    test, warnings = find_test(motor, prop, volts), []
    if prop.guessed_blades:
        warnings.append(f"'{prop.text}' does not say how many blades: 2 are assumed (write 5.1x3.5x3 for three)")
    if motor.key is None:
        warnings.append(f"motor '{motor}' is not in the data files: only its KV and weight are used")
    if test is not None:
        R, I0, how = data.constants(motor.kv, spec.get("mass_g") or (1000 * mass if mass else None), spec, r, i0)
        if np.isfinite(test.rpm[-1]):
            R = resistance(data, R, motor.kv, test.volts[-1], test.watts[-1] / test.volts[-1], test.rpm[-1])
        rows = dict(volts=test.volts, rpm=test.rpm, thrust=test.thrust, watts=test.watts)
        keep = np.concatenate(([True], np.diff(np.maximum.accumulate(test.watts)) > 0))
        rows = {k: v[keep] for k, v in rows.items()}
        if abs(test.volts[-1] / volts - 1.0) > 0.25:
            warnings.append(f"the test was made at {test.volts[-1]:.1f} V, the motor is used at about {volts:.1f} V")
        out = dict(kind="measured", how=how, R=R, I0=I0, source=test.source, ratio=None, esc_margin=data.spare_tested(confidence))
        head = [f"REAL TEST: {test.motor_name} with {test.prop_name}", f"source: {test.source}"] + ([test.note] if test.note else [])
    else:
        out = estimate(motor, prop, volts, 1000 * mass if mass else None, r, i0, known=[Known(k) for k in known])
        rows = out.pop("rows")
        out.update(kind="estimate", source=None, esc_margin=data.spare(out["unsure"], confidence))
        head = [f"ESTIMATE, not a measurement: {motor} with {prop.text}", "No test of this pair is in data/motor_tests.csv. Replace this with your own thrust-stand numbers when you have them."]
        head += out["how"]
        if prop.three_d:
            if out["ratio"]:
                head.append(f"3D propeller: {out['ratio']['thrust']:.2f} x the thrust and {out['ratio']['torque']:.2f} x the torque of a normal one at the same rpm "
                            "(blade calculation, the sections are assumed)")
            warnings.append("3D propeller: the data has no thrust test of any 3D propeller, so the blade shape is assumed. "
                            "A quadcopter with Gemfan 513D propellers used 14 to 26% more power in hover than this estimate (whole drone): expect a shorter flight")
        head.append(error_text(out, prop))
    cols, use_rpm = "voltage (V), current (A), rpm, thrust (g), power (W)", bool(np.all(np.isfinite(rows["rpm"])))
    lines = [f"{v:.2f}, {w / v:.2f}, {n:.0f}, {t / GRAM:.1f}, {w:.1f}" if use_rpm else f"{v:.2f}, {w / v:.2f}, {t / GRAM:.1f}, {w:.1f}"
             for v, n, t, w in zip(rows["volts"], rows["rpm"], rows["thrust"], rows["watts"])]
    out.update(text="\n".join(["# " + h.replace("\n", " ") for h in head] + [cols if use_rpm else cols.replace(" rpm,", "")] + lines) + "\n",
               motor=motor, prop=prop, spec=spec, warnings=warnings, name=f"{motor} + {prop.text}")
    return out


def error_text(out, prop):
    near = {k: [100 * model().within(k, out["unsure"], q) for q in (50, 90)] for k in ("thrust", "part", "light")}
    return (f"expect errors of about {near['thrust'][0]:.0f}% in full-throttle thrust and {near['part'][0]:.0f}% / {near['light'][0]:.0f}% in power at {100 * PART:.0f}% / {100 * LIGHT:.0f}% "
            f"thrust; one in ten is off by more than {near['thrust'][1]:.0f}% and {near['part'][1]:.0f}% / {near['light'][1]:.0f}%" + (" (normal propellers; a 3D one is less certain)" if prop.three_d else ""))


# -----------------------------------------------------------------------------
# For opt.py
# -----------------------------------------------------------------------------
def resolve(pu, mass_kg, default_reverse=True):
    """
    A propulsion section with thrust_table 'auto' -> the section with the table in it (a dict(name, kind, text)) and the motor's
    numbers filled in where nothing was typed.  Returns (section, Prop, made).
    """
    pu = dict(pu)
    if not pu.get("prop") or not (pu.get("motor") or pu.get("motor_kv")):
        raise ValueError("thrust_table: auto needs propulsion.prop (e.g. 'Gemfan 513D 5.1x3.5x3 3D') and propulsion.motor "
                         "(e.g. 'BrotherHobby LPD 2306.5 2000KV')")
    made = make(pu.get("motor"), pu["prop"], pu.get("motor_kv"), pu.get("motor_rated_voltage"), mass_kg,
                pu.get("motor_resistance"), pu.get("motor_no_load_current"), pu.get("esc_confidence"), [pu["known_tests"]] if isinstance(pu.get("known_tests"), str) else pu.get("known_tests") or ())
    pu.update(motor_kv=float(made["motor"].kv), motor_resistance=float(made["R"]), motor_no_load_current=float(made["I0"]))
    if pu.get("motor_max_current") is None and made["spec"].get("peak_current_a"):
        pu["motor_max_current"] = made["spec"]["peak_current_a"]
    if made["prop"].three_d and default_reverse:
        pu["reverse_thrust_ratio"] = 1.0
    pu["thrust_table"] = dict(name=made["name"], kind=made["kind"], text=made["text"], warnings=made["warnings"], esc_margin=float(made["esc_margin"]))
    pu["prop"] = None
    return pu, made["prop"], made


# -----------------------------------------------------------------------------
# How good is it?
# -----------------------------------------------------------------------------
def check(out=print):
    """
    Every real test is estimated without itself: once with the motor's other tests kept ("motor") and once with all motors of that maker
    and stator size hidden ("new motor").  log(estimate / test) of each, for what thrust_model.py learns.
    """
    data, result = model(), {}
    inch = data.c["d"] / INCH
    for mode, hide in (("motor", data.hidden_one), ("new motor", data.hidden)):
        err = result[mode] = {k: hide(k)[0] for k in ("thrust", "watts", "part", "light")}
        for lab, sel in (("all", inch > 0), ("4.5 to 5.5 inch", (inch > 4.5) & (inch <= 5.5)), ("under 4.5 inch", inch <= 4.5)):
            text = f"{mode:10s} {lab:16s} {sel.sum():5d} tests"
            for k, name in (("thrust", "full thrust"), ("watts", "full amps"), ("part", f"power at {100 * PART:.0f}%"), ("light", f"power at {100 * LIGHT:.0f}%")):
                e = 100 * np.expm1(err[k][sel & np.isfinite(err[k])])
                text += f"; {name} {np.median(e):+.0f}% middle, half within {np.median(abs(e)):.0f}%, nine of ten within {np.percentile(abs(e), 90):.0f}%"
            out(text)
    return result


def compare(path, out=print, known=0):
    """
    Estimates against real tests of a file the estimate never reads (same columns as data/motor_tests.csv, plus mass_g).  Every test is
    estimated from what a user would type: the names, KV, propeller size and weight, at the test's full-throttle volts.
    known: give the estimate this many full-throttle tests of the same motor with other propellers from that file, as a user could type them
    (motors with fewer tests are left out).
    Returns one dict per test: errors (estimate / test - 1) of thrust and amps at full throttle and of power at 40% of the full thrust,
    and the ESC size from the estimated and from the measured amps.
    """
    from propulsion import ESC_SIZES
    data = model()
    esc = lambda amps: next((s for s in ESC_SIZES if s >= amps - 1e-9), math.inf)                   # noqa: E731
    got, seen, no, mine = [], 0, [], {}
    for t in load_tests(path):
        mine.setdefault((t.mkey, t.kv), []).append(t)
    for t in load_tests(path):
        others = [u for u in mine[(t.mkey, t.kv)] if u.pkey[2:] != t.pkey[2:]][:known]
        if len(others) < known:
            continue
        try:
            mo, pr = Motor(t.motor_name), Prop(f"{t.prop_name} {t.d:g}x{t.p:g}x{t.blades:g}" + (" 3D" if t.kind == "3d" else ""))
            if any(u.mkey == mo.key and u.kv == mo.kv and pr.size_of(u) for u in load_tests()):
                seen += 1                          # this pair is in the estimate's own data: not a fair test
                continue
            told = [Known(f"{u.prop_name} {u.d:g}x{u.p:g}x{u.blades:g}, {u.volts[-1]:g} V, {u.thrust[-1] / GRAM * RHO0 / u.rho:g} g, {u.watts[-1] * RHO0 / u.rho:g} W") for u in others]
            e = estimate(mo, pr, float(t.volts[-1]), t.mass_g, known=told)
        except ValueError as why:
            no.append(f"{t.motor_name}: {why}")
            continue
        r, k = e["rows"], t.rho / RHO0
        power, light = (float(np.exp(np.interp(math.log(s * t.thrust[-1]), np.log(r["thrust"]), np.log(r["watts"]))) / part_watts(t, s) - 1.0)
                        if t.thrust[0] <= s * t.thrust[-1] else None for s in (PART, LIGHT))      # at the same newtons, which is not the same share of the estimate's own full thrust
        amps, real = r["watts"][-1] / r["volts"][-1], t.watts[-1] / t.volts[-1]
        got.append(dict(test=t, own_motor=e["own_motor"], own_prop=e["own_prop"], thrust=float(r["thrust"][-1] * k / t.thrust[-1] - 1.0),
                        amps=float(amps / real - 1.0), power=power, light=light, thrust_g=float(r["thrust"][-1] * k / GRAM), amps_a=float(amps), real_amps=float(real),
                        esc=esc(amps * data.spare(e["unsure"], CONFIDENCE)), esc_real=esc(real)))
    out(f"{len(got)} tests of {len({(*g['test'].mkey, g['test'].kv) for g in got})} motors, none of them in {os.path.basename(TESTS)}"
        + (f" ({seen} skipped: that motor and propeller are in it)" if seen else "")
        + (f"; {known} other test{'s' * (known > 1)} of the same motor given" if known else "") + (f" ({len(no)} without an estimate)" if no else ""))
    if not got:
        return got
    out("estimate against test: middle error (+ = estimate too high), half of the tests are closer than, nine of ten are closer than")
    out(f"{'':30s}{'tests':>6s}  {'full thrust':>18s}  {'full amps':>18s}  {'power at 40%':>18s}  {'power at 20%':>18s}   ESC too small / sizes too big")

    def line(label, sel):
        if not sel:
            return
        text = f"{label[:29]:30s}{len(sel):6d}"
        for key in ("thrust", "amps", "power", "light"):
            v = 100 * np.array([g[key] for g in sel if g[key] is not None])
            text += f"  {np.median(v):+4.0f}% {np.median(abs(v)):4.0f}% {np.percentile(abs(v), 90):5.0f}%" if len(v) else f"  {'-':>18s}"
        out(text + f"   {100 * np.mean([g['esc'] < g['real_amps'] for g in sel]):5.1f}% / {np.mean([ESC_SIZES.index(g['esc']) - ESC_SIZES.index(g['esc_real']) for g in sel if g['esc'] in ESC_SIZES and g['esc_real'] in ESC_SIZES]):.1f}")

    line("all", got)
    line("motor in the data file", [g for g in got if g["own_motor"]])
    line("new motor", [g for g in got if not g["own_motor"]])
    line("new motor and propeller", [g for g in got if not g["own_motor"] and not g["own_prop"]])
    line("3D propellers", [g for g in got if g["test"].kind == "3d"])
    for lo, hi in ((0, 4.5), (4.5, 5.5), (5.5, 7.6), (7.6, 99)):
        line(f"{lo:g} to {hi:g} inch" if 0 < lo and hi < 99 else f"under {hi:g} inch" if not lo else f"over {lo:g} inch", [g for g in got if lo < g["test"].d <= hi])
    for maker in sorted({g["test"].maker for g in got}):
        line(maker, [g for g in got if g["test"].maker == maker])
    return got


def main(argv=None):
    ap = argparse.ArgumentParser(description="Thrust table of a motor and a propeller: a real test, or an estimate from real tests.")
    ap.add_argument("--motor", help="maker, model and KV, e.g. 'BrotherHobby LPD 2306.5 2000KV'")
    ap.add_argument("--prop", help="maker, name and size, e.g. 'Gemfan 513D 5.1x3.5x3 3D'")
    ap.add_argument("--volts", type=float, default=22.2, help="rated battery voltage (6S = 22.2, the default; 4S = 14.8)")
    ap.add_argument("--mass", type=float, help="motor weight in grams, for a motor that is not in data/motor_specs.csv")
    ap.add_argument("--known", action="append", default=[], metavar="TEST", help="a full-throttle test of this motor with any propeller, e.g. 'HQ 5.1x4.1x3, 23.7 V, 2048 g, 52.9 A'; may be given several times")
    ap.add_argument("--save", help="write the table to this CSV file")
    ap.add_argument("--list", metavar="NAME", help="real tests whose motor or propeller name contains NAME")
    ap.add_argument("--check", action="store_true", help="compare estimates with every real test")
    ap.add_argument("--compare", metavar="FILE", nargs="?", const=UNSEEN, help="compare estimates with the tests of another file (default: data/unseen_tests.csv)")
    ap.add_argument("--tests-known", type=int, default=0, metavar="N", help="with --compare: give the estimate N other tests of the same motor")
    a = ap.parse_args(argv)
    if a.check:
        check()
        return 0
    if a.compare:
        compare(a.compare, known=a.tests_known)
        return 0
    if a.list is not None:
        want = _plain(a.list)
        hits = [t for t in load_tests() if want in _plain(t.motor_name) or want in _plain(t.prop_name)]
        for t in hits:
            print(f"{t.motor_name:42s} {t.prop_name:28s} {t.d:g}x{t.p:g}x{t.blades:g}  {t.volts[-1]:5.1f} V  {t.watts[-1] / t.volts[-1]:5.1f} A  {t.thrust[-1] / GRAM:6.0f} g  {t.source}")
        print(f"{len(hits)} tests")
        return 0
    if not (a.motor and a.prop):
        ap.error("give --motor and --prop, or --list, or --check")
    try:
        made = make(a.motor, a.prop, rated_voltage=a.volts, mass=a.mass / 1000 if a.mass else None, known=a.known)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(made["text"], end="")
    for w in made["warnings"]:
        print("warning:", w)
    if a.save:
        with open(a.save, "x", encoding="utf-8") as fh:
            fh.write(made["text"])
        print("saved:", a.save)
    return 0


if __name__ == "__main__":
    sys.exit(main())
