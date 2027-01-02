"""
Thrust table of a motor and a propeller from the names printed on them (version 3.10).

    propulsion:
      thrust_table: auto
      motor: "BrotherHobby LPD 2306.5 2000KV"      # maker, model, KV
      prop: "Gemfan 513D 5.1x3.5x3 3D"             # maker, name, diameter x pitch (inches) x blades; 3D = pushes both ways

    python thrust.py --motor "BrotherHobby LPD 2306.5 2000KV" --prop "Gemfan 513D 5.1x3.5x3 3D"
    python thrust.py ... --save my_table.csv       write the table as a file for propulsion.thrust_table
    python thrust.py --list "T-Motor V2306"        the real tests in the data file
    python thrust.py --check                       how far the estimate is from the real tests (takes a minute)
    python thrust.py --compare [my_tests.csv]      the same with tests that are not in the data file (default data/unseen_tests.csv)

1. A REAL TEST of this motor, KV and propeller in data/motor_tests.csv (585 tests, 1 Jan 2027) is used as it is.
2. Otherwise the table is an ESTIMATE, and says so everywhere:

   motor      resistance and no-load current: typed > printed (data/motor_specs.csv) > trend of all printed values with KV and
              weight.  Speed under load is below KV x volts: the share comes from this motor's own tests with other propellers
              (one full-throttle point is enough), else the same maker's, else all.
   propeller  thrust and torque coefficient: this propeller's tests on other motors, else a trend over all tested propellers
              (diameter, pitch, blades), moved toward the tested propellers that are most alike.
   3D         the data file has no test of a 3D propeller, nobody seems to have published one.  PyThrust calculates a typical
              blade of this size twice, with a normal (curved) and with a symmetric section, and the ratio of the two is
              applied to the normal propeller's coefficients.  The blade's width is set so that the normal one gives the
              thrust coefficient of step "propeller"; the sections are assumptions (NORMAL, SYMMETRIC below).  Nothing was tuned to
              3D propellers.  The two published facts for the Gemfan 513D agree: 12.6 N maximum with this motor (arXiv 2209.10024,
              voltage not given; estimate 12.5 N at 23.4 V), and 88 / 121 W per motor in hover at 2.6 / 3.1 N on a quadcopter
              with T-Motor F60 Pro motors (PMC12606098, whole drone; estimate 78 / 100 W for the motors alone).

   Then, per rpm: thrust = CT rho n^2 D^4, torque = CP rho n^2 D^5 / (2 pi), current = no-load + torque x KV, and the full-throttle
   rpm is where volts = rpm / KV under load + R x amps.

The torque coefficients are worked out from electrical power with the same motor formulas that use them afterwards, so errors of the
resistance trend largely cancel.  They also hold the losses that those formulas do not know (ESC, iron).
"""
import argparse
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

TESTS = os.path.join(HERE, "data", "motor_tests.csv")
SPECS = os.path.join(HERE, "data", "motor_specs.csv")
UNSEEN = os.path.join(HERE, "data", "unseen_tests.csv")      # only for --compare: nothing of it goes into an estimate
INCH, GRAM, RHO0 = 0.0254, 9.80665e-3, 1.225
VOLTS_PER_RATED = 23.4 / 22.2       # makers test a 6S motor at 24-25 V light, 22-24 V at full throttle; rated 22.2 V
SPEEDS = (0.35, 0.5, 0.62, 0.74, 0.87, 1.0)        # rows of an estimated table, as shares of the full-throttle rpm
SAME_SIZE = 0.06                    # inches
# section data (QPROP form) at Reynolds 100000, typical of thin plastic blades; only the RATIO of the two is used
NORMAL = dict(cl0=0.45, cl_alpha_per_rad=5.5, cl_min=-0.6, cl_max=1.25, cd0=0.022, cd2_upper=0.02, cd2_lower=0.02,
              cl_at_cd0=0.4, reynolds_ref=1e5, reynolds_exp=-0.4)
SYMMETRIC = dict(NORMAL, cl0=0.0, cl_min=-0.9, cl_max=0.9, cl_at_cd0=0.0, cd0=0.024)
# python thrust.py --check (1 Jan 2027, all sizes).  In %: half of the real tests are closer than this in full-throttle thrust, in
# power at the same thrust; nine of ten closer than this in thrust, in power.  "new motor" is from --compare instead (880 tests the
# estimate never saw, 2 Jan 2027): hiding tests inside the own file gives only 8, 6, 22, 18, because its tests resemble each other.
TYPICAL_ERROR = {"motor": (5, 5, 16, 15), "new motor": (10, 9, 35, 47)}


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

    @property
    def diameter_m(self):
        return self.d * INCH


# -----------------------------------------------------------------------------
# Trends of the data
# -----------------------------------------------------------------------------
class Trends:
    """Everything an estimate takes from the data files.  leave_out(test) -> True hides tests (for the check)."""

    def __init__(self, tests, specs):
        self.specs = specs
        known = [(k[2], s) for k, s in specs.items() if k[2] and s["mass_g"]]
        fit = lambda key: np.linalg.lstsq(                                                       # noqa: E731
            np.array([[1.0, math.log(kv), math.log(s["mass_g"])] for kv, s in known if s[key]]),
            np.log([s[key] for kv, s in known if s[key]]), rcond=None)[0]
        self.r_fit, self.i_fit = fit("resistance_mohm"), fit("idle_current_a")
        self.points = [q for q in (self._point(t) for t in tests) if q]
        self.kv_all = float(np.median([q["slip"] for q in self.points]))
        by_prop = {}
        for q in self.points:
            by_prop.setdefault((q["t"].pkey, q["t"].kind), []).append(q)
        self.props = [dict(x=self._x(v[0]["t"].d, v[0]["t"].p, v[0]["t"].blades), kind=k[1], n=len(v), t=v[0]["t"],
                           y=np.median([[math.log(q["ct"]), math.log(q["cp"])] for q in v], axis=0)) for k, v in by_prop.items()]
        normal = [q for q in self.props if q["kind"] == "normal"]
        A, Y = np.array([self._features(q["x"]) for q in normal]), np.array([q["y"] for q in normal])
        W = np.sqrt(np.minimum([q["n"] for q in normal], 4.0))[:, None]
        self.beta = np.linalg.lstsq(A * W, Y * W, rcond=None)[0]
        self.normal, self.left = normal, Y - A @ self.beta

    @staticmethod
    def _x(d, p, blades):
        return np.array([math.log(d / 5.0), math.log(p / d), math.log(blades / 3.0)])

    @staticmethod
    def _features(x):
        return np.array([1.0, x[0], x[1], x[2]])

    def constants(self, kv, mass_g, spec=None, r=None, i0=None):
        """(R [ohm], no-load current [A], where from)"""
        spec, src = spec or {}, []
        x = None if not mass_g else np.array([1.0, math.log(kv), math.log(mass_g)])
        for key, typed, beta, scale, label in (("resistance_mohm", r, self.r_fit, 1e-3, "resistance"),
                                               ("idle_current_a", i0, self.i_fit, 1.0, "no-load current")):
            if typed is not None:
                src.append((float(typed), f"{label} typed"))
            elif spec.get(key):
                src.append((spec[key] * scale, f"{label} printed by the maker"))
            elif x is not None:
                src.append((float(np.exp(beta @ x)) * scale, f"{label} from the trend of printed values with KV and weight"))
            else:
                raise ValueError("the motor is not in data/motor_specs.csv: its weight (motor.mass) is needed to estimate the " + label)
        return src[0][0], src[1][0], [s for _, s in src]

    def _point(self, t):
        """Coefficients and speed under load of one test."""
        spec = self.specs.get((*t.mkey, t.kv), {})
        if not spec.get("mass_g") or not np.isfinite(t.rpm[-1]):
            return None
        R, i0, _ = self.constants(t.kv, spec["mass_g"], spec)
        kv = t.rpm[-1] / (t.volts[-1] - R * t.watts[-1] / t.volts[-1])
        if not 0.5 < kv / t.kv < 1.1:
            return None
        use = np.isfinite(t.rpm) & (t.thrust > 0.1 * t.thrust[-1])
        n, e = t.rpm[use] / 60.0, t.rpm[use] / kv
        amps = (np.sqrt(e * e + 4.0 * R * t.watts[use]) - e) / (2.0 * R)
        q = (amps - i0) * 30.0 / (math.pi * kv)
        d = t.d * INCH
        if not np.all(q > 0.0):
            return None
        # coefficients at full throttle and how they change with rpm, from the rows above 10% thrust: CT ~ rpm^a, and torque = a
        # part that does not depend on speed (a share b of the full-throttle torque) + a part ~ rpm^2
        ct, cp = t.thrust[use] / (t.rho * n ** 2 * d ** 4), 2.0 * math.pi * q / (t.rho * n ** 2 * d ** 5)
        top, slope = (float(ct[-1]), float(cp[-1])), None
        if len(n) >= 4:
            a, c = np.polyfit(np.log(n / n[-1]), np.log(ct), 1)
            fixed, square = np.polyfit((n[-1] / n) ** 2, cp, 1)
            top, slope = (math.exp(c), float(fixed + square)), (float(a), float(fixed / (fixed + square)))
        return dict(t=t, slip=kv / t.kv, ct=top[0], cp=top[1], slope=slope)

    def slip(self, key, kv):
        """KV under load / printed KV, and where it is from."""
        own = [q["slip"] for q in self.points if key and q["t"].mkey == key and q["t"].kv == kv]
        if own:
            return float(np.median(own)), f"{len(own)} test{'s' if len(own) > 1 else ''} of this motor with other propellers", True
        other = [q["slip"] for q in self.points if key and q["t"].mkey == key]
        if other:
            return float(np.median(other)), "this motor with another KV", True
        maker = {}
        for q in self.points:
            if key and q["t"].mkey[0] == key[0]:
                maker.setdefault(q["t"].mkey, []).append(q["slip"])
        if len(maker) >= 3:
            return float(np.median([np.median(v) for v in maker.values()])), "other motors of this maker", False
        return self.kv_all, "all tested motors", False

    def slopes(self, d_in, key=None):
        """
        How thrust and torque leave the rpm^2 law (a, b of _point): the middle of this motor's own tests, else of all tests with
        propellers of about this diameter.  CP grows at low rpm mostly because ESC and motor lose more at part throttle.
        """
        s = [q["slope"] for q in self.points if q["slope"] and key and q["t"].mkey == key and abs(math.log(q["t"].d / d_in)) < 0.3]
        s = s or [q["slope"] for q in self.points if q["slope"] and abs(math.log(q["t"].d / d_in)) < 0.3] or [(0.0, 0.0)]
        return tuple(np.median(s, axis=0))

    def coefficients(self, prop):
        """(CT, CP) of the NORMAL propeller of this size (or of the real one, when it was tested on another motor)."""
        own = [q for q in self.points if prop.is_same(q["t"])]
        if own:
            makes = sorted({q["t"].motor_name for q in own})
            return (float(np.median([q["ct"] for q in own])), float(np.median([q["cp"] for q in own])),
                    f"{len(own)} test{'s' if len(own) > 1 else ''} of this propeller on other motors ({', '.join(makes[:2])}{', ...' if len(makes) > 2 else ''})", True)
        x = self._x(prop.d, prop.p, prop.blades)
        y = self._features(x) @ self.beta
        gap = np.array([(q["x"] - x) / (0.12, 0.12, 0.25) for q in self.normal])
        w = np.exp(-0.5 * np.sum(gap ** 2, axis=1))
        y = y + (w[:, None] * self.left).sum(axis=0) / (w.sum() + 1.0)
        return float(np.exp(y[0])), float(np.exp(y[1])), (f"trend of {len(self.normal)} tested propellers, {int(np.sum(w > 0.3))} of them much alike"), False


@functools.lru_cache(maxsize=2)
def _trends(stamp):
    return Trends(load_tests(), load_specs())


def trends():
    return _trends((os.path.getmtime(TESTS), os.path.getmtime(SPECS)))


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


def estimate(motor, prop, volts, mass_g=None, r=None, i0=None, data=None):
    """Estimated rows (V, A, rpm, N, W) and how they were made."""
    data = data or trends()
    spec = data.specs.get((*motor.key, motor.kv), {}) if motor.key else {}
    R, I0, notes = data.constants(motor.kv, spec.get("mass_g") or mass_g, spec, r, i0)
    slip, slip_from, own_motor = data.slip(motor.key, motor.kv)
    ct, cp, prop_from, own_prop = data.coefficients(prop)
    kv = slip * motor.kv
    d = prop.diameter_m

    def torque(n, cp):
        return cp * RHO0 * (n / 60.0) ** 2 * d ** 5 / (2.0 * math.pi)

    def amps(n, cp):
        return I0 + torque(n, cp) * math.pi * kv / 30.0

    def top(cp):
        return brentq(lambda n: n / kv + R * amps(n, cp) - volts, 1.0, kv * volts)

    ratio = None
    if prop.three_d and not own_prop:
        rt, rq, chord = symmetric_ratio(prop.d, prop.p, prop.blades, round(ct, 5), round(top(cp), -2))
        ct, cp, ratio = ct * rt, cp * rq, dict(thrust=rt, torque=rq, chord_mm=1000 * chord)
    full = top(cp)
    n, share = np.array(SPEEDS) * full, np.array(SPEEDS)
    a, b = data.slopes(prop.d, motor.key)
    i = amps(n, cp * (1.0 - b + b / share ** 2))
    rows = dict(volts=np.full(len(n), float(volts)), rpm=n, thrust=ct * share ** a * RHO0 * (n / 60.0) ** 2 * d ** 4, watts=(n / kv + R * i) * i)
    return dict(rows=rows, R=R, I0=I0, ct=ct, cp=cp, slip=slip, ratio=ratio, own_motor=own_motor, own_prop=own_prop,
                how=[*notes, f"speed under load {100 * slip:.0f}% of KV x volts, from {slip_from}", f"propeller from {prop_from}"])


def make(motor_text, prop_text, kv=None, rated_voltage=None, mass=None, r=None, i0=None):
    """
    The table for a motor and a propeller: dict(kind 'measured' or 'estimate', text (CSV with its notes), motor, prop, R, I0, ...).
    mass in kg; needed only for a motor that data/motor_specs.csv does not have.
    """
    motor, prop = Motor(motor_text, kv), Prop(prop_text)
    if motor.kv is None:
        raise ValueError(f"motor '{motor_text}': write its KV too, e.g. 'BrotherHobby LPD 2306.5 2000KV'")
    if not rated_voltage:
        raise ValueError("propulsion.motor_rated_voltage is needed (6S = 22.2, 4S = 14.8)")
    volts = VOLTS_PER_RATED * float(rated_voltage)
    spec = (load_specs().get((*motor.key, motor.kv)) if motor.key else None) or {}
    test, warnings = find_test(motor, prop, volts), []
    if prop.guessed_blades:
        warnings.append(f"'{prop.text}' does not say how many blades: 2 are assumed (write 5.1x3.5x3 for three)")
    if motor.key is None:
        warnings.append(f"motor '{motor}' is not in the data files: only its KV and weight are used")
    if test is not None:
        R, I0, how = trends().constants(motor.kv, spec.get("mass_g") or (1000 * mass if mass else None), spec, r, i0)
        rows = dict(volts=test.volts, rpm=test.rpm, thrust=test.thrust, watts=test.watts)
        keep = np.concatenate(([True], np.diff(np.maximum.accumulate(test.watts)) > 0))
        rows = {k: v[keep] for k, v in rows.items()}
        if abs(test.volts[-1] / volts - 1.0) > 0.25:
            warnings.append(f"the test was made at {test.volts[-1]:.1f} V, the motor is used at about {volts:.1f} V")
        out = dict(kind="measured", how=how, R=R, I0=I0, source=test.source, ratio=None)
        head = [f"REAL TEST: {test.motor_name} with {test.prop_name}", f"source: {test.source}"] + ([test.note] if test.note else [])
    else:
        out = estimate(motor, prop, volts, 1000 * mass if mass else None, r, i0)
        rows = out.pop("rows")
        out.update(kind="estimate", source=None)
        head = [f"ESTIMATE, not a measurement: {motor} with {prop.text}", "No test of this pair is in data/motor_tests.csv. Replace this with your own thrust-stand numbers when you have them."]
        head += out["how"]
        if prop.three_d:
            if out["ratio"]:
                head.append(f"3D propeller: {out['ratio']['thrust']:.2f} x the thrust and {out['ratio']['torque']:.2f} x the torque of a normal one at the same rpm "
                            "(blade calculation, the sections are assumed)")
            warnings.append("3D propeller: the data has no thrust test of any 3D propeller, so the blade shape is assumed. "
                            "A quadcopter with Gemfan 513D propellers used 13 to 21% more power in hover than this estimate (whole drone): expect a shorter flight")
        head.append(error_text(out, prop))
    cols, use_rpm = "voltage (V), current (A), rpm, thrust (g), power (W)", bool(np.all(np.isfinite(rows["rpm"])))
    lines = [f"{v:.2f}, {w / v:.2f}, {n:.0f}, {t / GRAM:.1f}, {w:.1f}" if use_rpm else f"{v:.2f}, {w / v:.2f}, {t / GRAM:.1f}, {w:.1f}"
             for v, n, t, w in zip(rows["volts"], rows["rpm"], rows["thrust"], rows["watts"])]
    out.update(text="\n".join(["# " + h.replace("\n", " ") for h in head] + [cols if use_rpm else cols.replace(" rpm,", "")] + lines) + "\n",
               motor=motor, prop=prop, spec=spec, warnings=warnings, name=f"{motor} + {prop.text}")
    return out


def error_text(out, prop):
    e = TYPICAL_ERROR[("motor" if out["own_motor"] else "new motor")]
    return (f"expect errors of about {e[0]}% in full-throttle thrust and {e[1]}% in power at the same thrust; one in ten is off by more than "
            f"{e[2]}% and {e[3]}%" + (" (normal propellers; a 3D one is less certain)" if prop.three_d else ""))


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
                pu.get("motor_resistance"), pu.get("motor_no_load_current"))
    pu.update(motor_kv=float(made["motor"].kv), motor_resistance=float(made["R"]), motor_no_load_current=float(made["I0"]))
    if pu.get("motor_max_current") is None and made["spec"].get("peak_current_a"):
        pu["motor_max_current"] = made["spec"]["peak_current_a"]
    if made["prop"].three_d and default_reverse:
        pu["reverse_thrust_ratio"] = 1.0
    pu["thrust_table"] = dict(name=made["name"], kind=made["kind"], text=made["text"], warnings=made["warnings"])
    pu["prop"] = None
    return pu, made["prop"], made


# -----------------------------------------------------------------------------
# How good is it?
# -----------------------------------------------------------------------------
def check(out=print):
    """
    Every real test is estimated without itself: once with the motor's other tests kept ("motor") and once with every test of that
    motor hidden ("new motor").  Errors of full-throttle thrust, and of power at 40% of the test's full thrust.
    """
    tests, specs, result = load_tests(), load_specs(), {}
    full = trends()

    def one(t, data):
        mo = Motor("", t.kv)
        mo.key, mo.text = t.mkey, t.motor_name
        pr = Prop(f"{t.prop_maker} {t.prop} {t.d:g}x{t.p:g}x{t.blades:g}")
        pr.maker, pr.kind, pr.three_d = t.prop_maker, t.kind, False
        r = estimate(mo, pr, float(t.volts[-1]), data=data)["rows"]
        k = t.rho / RHO0                            # thin air: same rpm-torque balance only roughly; few tests
        goal = 0.4 * t.thrust[-1]
        if not t.thrust[0] <= goal:
            return r["thrust"][-1] * k / t.thrust[-1] - 1.0, None
        real = np.exp(np.interp(math.log(goal), np.log(t.thrust), np.log(t.watts)))
        est = np.exp(np.interp(math.log(goal), np.log(r["thrust"]), np.log(r["watts"])))
        return r["thrust"][-1] * k / t.thrust[-1] - 1.0, est / real - 1.0

    point = {id(q["t"]): q for q in full.points}
    for mode in ("motor", "new motor"):
        err = []
        for t in tests:
            spec = specs.get((*t.mkey, t.kv), {})
            if t.kind != "normal" or len(t.thrust) < 3 or not spec.get("mass_g"):
                continue
            hide = (lambda u: u is t) if mode == "motor" else (lambda u: u.mkey == t.mkey)        # noqa: E731
            if mode == "motor" and not any(u.mkey == t.mkey and u is not t and id(u) in point for u in tests):
                continue
            data = object.__new__(Trends)
            data.specs, data.r_fit, data.i_fit = full.specs, full.r_fit, full.i_fit
            data.points = [q for q in full.points if not hide(q["t"])]
            data.kv_all, data.beta = full.kv_all, full.beta
            drop = {(q["t"].pkey) for q in full.points if hide(q["t"])} - {q["t"].pkey for q in data.points}
            keep = [j for j, q in enumerate(full.normal) if q["t"].pkey not in drop]
            data.normal, data.left = [full.normal[j] for j in keep], full.left[keep]
            err.append((t, *one(t, data)))
        result[mode] = err
        for lab, sel in (("all", err), ("4.5 to 6.5 inch", [e for e in err if 4.5 <= e[0].d <= 6.5])):
            a, b = np.array([e[1] for e in sel]), np.array([e[2] for e in sel if e[2] is not None])
            out(f"{mode:10s} {lab:16s} {len(a):4d} tests: full-throttle thrust {100 * np.median(a):+5.1f}% middle, half within {100 * np.median(abs(a)):.0f}%, "
                f"nine of ten within {100 * np.percentile(abs(a), 90):.0f}%; power {100 * np.median(b):+5.1f}%, {100 * np.median(abs(b)):.0f}%, {100 * np.percentile(abs(b), 90):.0f}%")
    return result


def compare(path, out=print):
    """
    Estimates against real tests of a file the estimate never reads (same columns as data/motor_tests.csv, plus mass_g).  Every test is
    estimated from what a user would type: the names, KV, propeller size and weight, at the test's full-throttle volts.
    Returns one dict per test: errors (estimate / test - 1) of thrust and amps at full throttle and of power at 40% of the full thrust,
    and the ESC size from the estimated and from the measured amps.
    """
    from propulsion import ESC_MARGIN, ESC_SIZES
    esc = lambda amps: next((s for s in ESC_SIZES if s >= ESC_MARGIN * amps - 1e-9), math.inf)      # noqa: E731
    got, known, no = [], 0, []
    for t in load_tests(path):
        try:
            mo, pr = Motor(t.motor_name), Prop(f"{t.prop_name} {t.d:g}x{t.p:g}x{t.blades:g}" + (" 3D" if t.kind == "3d" else ""))
            if any(u.mkey == mo.key and u.kv == mo.kv and pr.size_of(u) for u in load_tests()):
                known += 1                          # this pair is in the estimate's own data: not a fair test
                continue
            e = estimate(mo, pr, float(t.volts[-1]), t.mass_g)
        except ValueError as why:
            no.append(f"{t.motor_name}: {why}")
            continue
        r, k, goal = e["rows"], t.rho / RHO0, 0.4 * t.thrust[-1]
        power = None
        if t.thrust[0] <= goal:
            at = lambda x, y: np.exp(np.interp(math.log(goal), np.log(x), np.log(y)))               # noqa: E731
            power = float(at(r["thrust"], r["watts"]) / at(t.thrust, t.watts) - 1.0)
        amps, real = r["watts"][-1] / r["volts"][-1], t.watts[-1] / t.volts[-1]
        got.append(dict(test=t, own_motor=e["own_motor"], own_prop=e["own_prop"], thrust=float(r["thrust"][-1] * k / t.thrust[-1] - 1.0),
                        amps=float(amps / real - 1.0), power=power, thrust_g=float(r["thrust"][-1] * k / GRAM), amps_a=float(amps), real_amps=float(real),
                        esc=esc(amps), esc_real=esc(real)))
    out(f"{len(got)} tests of {len({(*g['test'].mkey, g['test'].kv) for g in got})} motors, none of them in {os.path.basename(TESTS)}"
        + (f" ({known} skipped: that motor and propeller are in it)" if known else "") + (f" ({len(no)} without an estimate)" if no else ""))
    if not got:
        return got
    out("estimate against test: middle error (+ = estimate too high), half of the tests are closer than, nine of ten are closer than")
    out(f"{'':30s}{'tests':>6s}  {'full thrust':>18s}  {'full amps':>18s}  {'power at 40%':>18s}   ESC too small / same size")

    def line(label, sel):
        if not sel:
            return
        text = f"{label[:29]:30s}{len(sel):6d}"
        for key in ("thrust", "amps", "power"):
            v = 100 * np.array([g[key] for g in sel if g[key] is not None])
            text += f"  {np.median(v):+4.0f}% {np.median(abs(v)):4.0f}% {np.percentile(abs(v), 90):5.0f}%" if len(v) else f"  {'-':>18s}"
        out(text + f"   {100 * np.mean([g['esc'] < g['real_amps'] for g in sel]):5.1f}% / {100 * np.mean([g['esc'] == g['esc_real'] for g in sel]):.0f}%")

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
    ap.add_argument("--save", help="write the table to this CSV file")
    ap.add_argument("--list", metavar="NAME", help="real tests whose motor or propeller name contains NAME")
    ap.add_argument("--check", action="store_true", help="compare estimates with every real test")
    ap.add_argument("--compare", metavar="FILE", nargs="?", const=UNSEEN, help="compare estimates with the tests of another file (default: data/unseen_tests.csv)")
    a = ap.parse_args(argv)
    if a.check:
        check()
        return 0
    if a.compare:
        compare(a.compare)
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
        made = make(a.motor, a.prop, rated_voltage=a.volts, mass=a.mass / 1000 if a.mass else None)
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
