"""
Automatic battery and centre hub for opt.py (version 3.8).

The motor and propeller are known first.  From them this module works out which real battery the drone needs and how big
the centre hub must be to hold it.  The three depend on each other: a bigger battery holds more energy, but it is heavier
(more hover power, more max thrust needed) and needs a bigger hub (more frame weight, rotors further out).  So every pack
of the list (data/battery_packs.csv: real packs with the maker's size and weight) is worked through completely:

  1. hub          the smallest box that holds the pack(s) and the electronics, with a gap and walls (fit_hub)
  2. mass         rotors + arms + electronics + hub shell + pack
  3. max thrust   of a motor on THIS pack, nearly empty and sagging while it feeds the hardest hover job: weight_margin x
                  weight plus the torque reserve in the worst direction (propulsion.loaded_throttle).  Not every motor at
                  full throttle at once: no hover asks for that, and it would call for packs that are far too heavy
  4. reach        the heaviest weight the rotors can hold in the worst allowed direction, with the torque reserve:
                  the exact face test that opt.py uses
  5. hover power  the cheapest thrust split on the side opt.py times (the best one, or upright), P = c0 + k T^p per rotor
  6. minutes      the pack discharged at that power down to its usable share, cutoff voltage or current limit

The pack is refused when its cell count does not suit the motor, it cannot deliver the hover current, the drone would miss
hover_check.weight_margin, or the hub does not fit.  Of the rest, the lightest one that reaches
battery.auto.flight_time_min is taken (battery.auto.margin adds 5% to time and strength while the layout is a guess).  When none reaches it, the module says so and takes the lightest
pack within 3% of the longest flight; it never pretends that the target is met.

Before a search the rotor layout is not known, so steps 4 and 5 use a typical one (evenly spread rotors with a good
tilt for every angle, a canted ring for upright drones).  Give battery.auto.layout_from a results file to use a layout that opt.py found;
opt.py repeats the choice with its own layout at the end of a run and says when another pack would now be better.

    python autosize.py --config my_drone.yaml          # the choice and the ranking, no search (seconds)
"""
import copy
import csv
import functools
import itertools
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import lookup                                  # noqa: E402
from attitude import best_attitude             # noqa: E402

DATABASE = os.path.join(HERE, "data", "battery_packs.csv")
CHEMISTRY_LABEL = {"lipo": "", "lihv": " HV", "liion": " Li-ion", "semisolid": " Li-ion"}
# From 16 LiPo race packs with printed ratings of 120C to 180C that an independent bench measured (https://batt.rotorama.cz/en, December 2026):
# resistance x capacity 5 to 12, mostly 6 to 8 mOhm Ah (opt.py's estimate for any LiPo is 15), and 26C to 55C, mostly 35C to 40C, as the
# load that heats them by 35 K over a whole flight, whatever the label says.  Three Li-ion packs: 3C to 4C.
RACE_C, RACE_MOHM_AH = 100.0, 8.0              # a LiPo label from this C rating on counts as a race pack; its resistance estimate
STEADY_C = {"lipo": 35.0, "lihv": 35.0, "liion": 4.0, "semisolid": 3.0}   # highest steady hover load, if the label promises more
# (semi-solid: "Max Constant Current: 3C" on the makers' pages of packs sold as 10C; missing up to 3.8, so a 36 A pack was asked for 48 A)
CLOSE = 0.85                                   # a pack that misses a check by less than 15% on a guessed layout still gets a search
NEAR_LONGEST = 0.97                            # target out of reach: the lightest pack within 3% of the longest flight


def wanted(cfg):
    """True when the config leaves the battery, the hub size or the hub mass to this module."""
    return cfg["battery"]["pack"] == "auto" or cfg["hub"]["size"] == "auto" or cfg["hub"]["mass"] == "auto"


# -----------------------------------------------------------------------------
# Packs
# -----------------------------------------------------------------------------
def load_packs(path=None):
    """Rows of the pack list as dicts (SI units: Ah, A, kg, m)."""
    path = path or DATABASE
    with open(path, encoding="utf-8-sig", newline="") as fh:
        lines = [ln for ln in fh if ln.strip() and not ln.startswith("#")]
    out = []
    for i, r in enumerate(csv.DictReader(lines)):
        def num(key, need=False):
            v = (r.get(key) or "").strip()
            if not v:
                if need:
                    raise ValueError(f"{path}, pack {i + 1} ({r.get('name')}): {key} is missing")
                return None
            try:
                x = float(v)
            except ValueError:
                raise ValueError(f"{path}, pack {i + 1} ({r.get('name')}): {key} is '{v}', not a number") from None
            if not (math.isfinite(x) and x > 0):
                raise ValueError(f"{path}, pack {i + 1} ({r.get('name')}): {key} must be above 0")
            return x
        chem = (r.get("chemistry") or "lipo").strip().lower()
        if chem not in CHEMISTRY_LABEL:
            raise ValueError(f"{path}, pack {i + 1} ({r.get('name')}): chemistry must be one of {', '.join(CHEMISTRY_LABEL)}")
        p = dict(name=(r.get("name") or f"pack {i + 1}").strip(), series=int(num("series", True)),
                 parallel=int(num("parallel") or 1), capacity_ah=num("capacity_mah", True) / 1000.0,
                 c_rating=num("c_rating"), max_current=num("max_current_a"), mass=num("mass_g", True) / 1000.0,
                 size=tuple(num(k, True) / 1000.0 for k in ("length_mm", "width_mm", "height_mm")), chemistry=chem,
                 source=(r.get("source") or "").strip(), note=(r.get("note") or "").strip(),
                 cell_resistance=None if num("cell_mohm") is None else num("cell_mohm") / 1000.0, steady=num("steady_a"),
                 price=num("price"), currency=(r.get("currency") or "").strip(), stock=(r.get("stock") or "").strip())
        if p["cell_resistance"] is None and chem in ("lipo", "lihv") and (p["c_rating"] or 0.0) >= RACE_C:
            p["cell_resistance"] = RACE_MOHM_AH / 1000.0 * p["parallel"] / p["capacity_ah"]
        if p["c_rating"] is None and p["max_current"] is None:
            raise ValueError(f"{path}, pack '{p['name']}': give c_rating or max_current_a")
        out.append(p)
    if not out:
        raise ValueError(f"{path}: no packs")
    return out


def pack_label(p, count=1):
    """The label opt.py understands for `count` equal packs in parallel, e.g. '6S2P 2800mAh 150C 448g'."""
    s = f"{p['series']}S{p['parallel'] * count}P {1000 * p['capacity_ah'] * count:g}mAh"
    if p["max_current"] is not None:
        s += f" {p['max_current'] * count:g}A"
    elif p["c_rating"] is not None:
        s += f" {p['c_rating']:g}C"
    return s + CHEMISTRY_LABEL[p["chemistry"]] + f" {1000 * p['mass'] * count:g}g"


# -----------------------------------------------------------------------------
# Hub box
# -----------------------------------------------------------------------------
def arrangements(pack_size, count, elec_size, gap):
    """
    Ways to put `count` equal packs and one electronics box side by side, all edges parallel to the hub's.
    Yields (inner size [3], pack centres (count, 3), pack size as placed [3], electronics centre [3]) about the centre
    of the inner space.  `gap` is left between neighbours.
    """
    elec = elec_size is not None and min(elec_size) > 0
    seen = set()
    for pk in set(itertools.permutations([float(v) for v in pack_size])):
        for el in (set(itertools.permutations([float(v) for v in elec_size])) if elec else [None]):
            for axis in range(3):                                  # everything is lined up along `axis` ...
                for side in range(3):                              # ... after the packs were put next to each other along `side`
                    for sandwich in ((False, True) if elec and count % 2 == 0 else (False,)):
                        if count == 1 and side != axis:
                            continue
                        per = count // 2 if sandwich else count
                        grp = np.array(pk)
                        grp[side] = per * pk[side] + (per - 1) * gap
                        rows = [("p", grp)] + ([("e", np.array(el))] if elec else []) + ([("p", grp)] if sandwich else [])
                        inner = np.max([b for _, b in rows], axis=0)
                        inner[axis] = sum(b[axis] for _, b in rows) + gap * (len(rows) - 1)
                        key = (tuple(np.round(inner, 6)), tuple(np.round(pk, 6)), sandwich, axis, side, el)
                        if key in seen:
                            continue
                        seen.add(key)
                        at, packs, e_pos = -inner[axis] / 2.0, [], np.zeros(3)
                        for kind, b in rows:
                            c = np.zeros(3)
                            c[axis] = at + b[axis] / 2.0
                            at += b[axis] + gap
                            if kind == "e":
                                e_pos = c
                                continue
                            for j in range(per):
                                q = c.copy()
                                q[side] += (j - (per - 1) / 2.0) * (pk[side] + gap)
                                packs.append(q)
                        yield inner, np.array(packs), np.array(pk), e_pos


def fit_hub(pack_size, count, pack_mass, contents, hub_size=None, hub_mass=None, clear=None):
    """
    The smallest hub box (shortest half diagonal: every angle counts the same for a tilting drone; then the least volume)
    that holds the packs and the electronics, or the best way to fit them into a given hub_size (None if they don't fit).
    clear(size, com): optional test that a box must pass, e.g. that it misses the rotors of a known layout.
    contents: electronics_size, electronics_mass, gap, wall, shell_kg_per_m2.  hub_mass: a typed mass without the battery.
    Returns size, shell mass, and the pack / electronics centres about the centre of the box, and the centre of mass.
    """
    gap, wall = float(contents["gap"]), float(contents["wall"])
    border = 2.0 * (gap + wall)
    best = None
    for inner, packs, placed, e_pos in arrangements(pack_size, count, contents["electronics_size"], gap):
        outer = inner + border
        if hub_size is not None:
            if np.any(outer > np.asarray(hub_size, float) + 1e-9):
                continue
            size = np.asarray(hub_size, float)
        else:
            size = outer
        x, y, z = size
        if hub_mass is None:
            shell, e_mass = float(contents["shell_kg_per_m2"]) * 2.0 * (x * y + y * z + z * x), float(contents["electronics_mass"])
        else:
            shell, e_mass = float(hub_mass), 0.0                   # typed: all of it at the middle of the box
        com = (count * pack_mass * packs.mean(axis=0) + e_mass * e_pos) / (count * pack_mass + e_mass + shell)
        # tie-breaks: volume, then the centre of mass nearest the middle, then the longest side along x
        rank = (round(float(np.linalg.norm(size)) / 2.0, 5), round(float(np.prod(size)), 9),
                round(float(np.linalg.norm(com)), 5), -round(x, 6), -round(y, 6))
        if (best is None or rank < best[0]) and (clear is None or clear(size, com)):
            best = (rank, dict(size=size, shell_mass=shell, electronics_mass=e_mass, packs=packs, pack_size=placed,
                               electronics=e_pos, com=com, half_diagonal=float(np.linalg.norm(size)) / 2.0))
    return None if best is None else best[1]


# -----------------------------------------------------------------------------
# Rotor layout: what the hover job asks of the rotors
# -----------------------------------------------------------------------------
class Layout:
    """Rotor directions, places about the centre of mass, arms and turning directions of one layout."""

    def __init__(self, r, u, spin, arm_length, names, source):
        self.r, self.u, self.spin, self.arm_length = r, u, spin, arm_length
        self.names, self.source = names, source

    def wrench(self, c_tau):
        return np.vstack((self.u, np.cross(self.r.T, self.u.T).T - self.spin * np.asarray(c_tau) * self.u))


# Drones that hover at every angle: (tilt, heading, turning pattern, spins) of the thrust axes on evenly spread rotors, picked by
# scanning these four numbers for the most weight held at the worst angle.  They stand in for a layout that a search has
# improved: opt.py's own starting layouts need about 30% more hover power than its results.  With 8 rotors this one needs 2.74 x
# the power of 8 rotors that all point up; the finished 8-rotor design this was compared with needs 2.70 x.
_OMNI = {6: (55, 150, "d", "a"), 7: (60, 135, "d", "a"), 8: (60, 75, "a", "a"), 10: (50, 120, "d", "h"), 12: (55, 15, "b", "a")}


def _omni(n, tilt, heading, pattern, spins):
    """Places on the unit sphere, thrust axes and turning directions."""
    k = np.arange(n)
    if n == 8:
        r = np.array([(1, 1, 1), (-1, 1, 1), (-1, -1, 1), (1, -1, 1), (1, 1, -1), (-1, 1, -1), (-1, -1, -1), (1, -1, -1)], float).T / 3.0 ** 0.5
    else:
        phi, th = np.arccos(1.0 - 2.0 * (k + 0.5) / n), np.pi * (1.0 + 5.0 ** 0.5) * (k + 0.5)
        r = np.array([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)])
    zs, alt = np.where(r[2] >= 0.0, 1.0, -1.0), np.where(k % 2 == 0, 1.0, -1.0)
    az = np.arctan2(r[1], r[0]) + {"a": zs * alt, "b": alt, "d": np.ones(n)}[pattern] * np.deg2rad(heading)
    t = np.deg2rad(tilt)
    u = np.array([np.sin(t) * np.cos(az), np.sin(t) * np.sin(az), zs * np.cos(t)])
    return r, u, (np.where(k < n / 2.0, 1.0, -1.0) if spins == "h" else alt)


@functools.lru_cache(maxsize=None)
def _omni_scan(n):
    job = dict(torque=np.zeros(3), shared=True, side=0.0, up=np.array([0.0, 0.0, 1.0]), cap=np.pi)

    def held(v):
        r, u, spin = _omni(n, *v)
        lay = Layout(r, u, spin, np.ones(n), None, "")
        return heaviest_weight(faces(lay.wrench(np.full(n, 0.09))), np.ones(n), -0.73 * np.ones(n), job)
    return max(itertools.product((50, 60), range(15, 181, 15), "abd", "ah"), key=held)


def typical_layout(n, radius, upright, up=(0.0, 0.0, 1.0), cant_deg=15.0):
    """A plausible finished layout with the rotors `radius` from the centre, for the time before the search."""
    k = np.arange(n)
    alt = np.where(k % 2 == 0, 1.0, -1.0)
    if upright:                                                    # a ring, canted sideways in turns so it can steer
        az = 2.0 * np.pi * k / n
        r = radius * np.array([np.cos(az), np.sin(az), np.zeros(n)])
        cant = np.deg2rad(cant_deg)
        tang = np.array([-np.sin(az), np.cos(az), np.zeros(n)])
        u = np.cos(cant) * np.array([[0.0], [0.0], [1.0]]) + np.sin(cant) * alt * tang
        up = np.asarray(up, float) / np.linalg.norm(up)            # turn z onto the drone's up axis
        v, c = np.cross([0.0, 0.0, 1.0], up), up[2]
        K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
        R = np.eye(3) + K + K @ K / (1.0 + c) if c > -1.0 + 1e-9 else np.diag([1.0, -1.0, -1.0])
        r, u = R @ r, R @ u
        spin = alt
    else:
        r, u, spin = _omni(n, *(_OMNI.get(n) or _omni_scan(n)))
        r = radius * r
    return Layout(r, u, spin, np.full(n, radius), None, "typical layout (no search yet)")


def saved_layout(path):
    """The best design of an opt.py results file."""
    with open(path, encoding="utf-8") as fh:
        recs = json.load(fh)
    recs = [recs] if isinstance(recs, dict) else recs
    return record_layout(next((r for r in recs if r.get("is_overall_best")), recs[0]), os.path.basename(path))


def record_layout(rec, source):
    rows = rec["rotors"]
    prop = np.array([[w["prop_x_m"], w["prop_y_m"], w["prop_z_m"]] for w in rows]).T
    com = np.asarray(rec.get("centre_of_mass_m", [0.0, 0.0, 0.0]), float)
    return Layout(prop - com[:, None], np.array([[w["axis_x"], w["axis_y"], w["axis_z"]] for w in rows]).T,
                  np.asarray(rec["spin"], float), np.array([w["arm_length_m"] for w in rows]),
                  [w["type"] for w in rows], source)


def faces(G):
    """Directions and offsets of every possible face of the reachable force/torque shape (as opt.py's build_faces)."""
    n = G.shape[1]
    if np.linalg.matrix_rank(G) < 6:
        return None
    S = np.transpose(G[:, np.array(list(itertools.combinations(range(n), 5)))], (1, 2, 0))
    _, sv, Vt = np.linalg.svd(S)
    nrm = Vt[sv[:, -1] > 1e-9 * sv[:, 0], -1, :]
    nrm = np.vstack((nrm, -nrm))
    return nrm, nrm @ G


def heaviest_weight(face, t_hi, t_lo, job):
    """
    Largest weight [N] the rotors can hold in every allowed direction with the torque reserve kept, 0 if none.
    (Without hover_check.min_weight_factor and with the side force added on the safe side; opt.py has the full test.)
    """
    if face is None:
        return 0.0
    nrm, a = face
    h = (np.maximum(a, 0.0) * t_hi + np.minimum(a, 0.0) * t_lo).sum(axis=1)
    tq = np.abs(nrm[:, 3:]) * job["torque"]
    h = h - (tq.max(axis=1) if job["shared"] else tq.sum(axis=1)) - job["side"] * np.linalg.norm(nrm[:, :3], axis=1)
    f = np.linalg.norm(nrm[:, :3], axis=1)
    psi = np.arccos(np.clip(nrm[:, :3] @ job["up"] / np.where(f > 1e-12, f, 1.0), -1.0, 1.0))
    need = f * np.cos(np.maximum(0.0, psi - job["cap"]))           # reach asked per newton of weight on this face
    pos, neg = need > 1e-9, need < -1e-9
    if np.any(h[~pos & ~neg] < -1e-9) or not np.any(pos):
        return 0.0
    top = float(np.min(h[pos] / need[pos]))
    low = float(np.max(h[neg] / need[neg])) if np.any(neg) else 0.0   # one-way rotors need some weight to push against
    return top if top > 0.0 and low <= top else 0.0


def hover_directions(cap, up):
    """The same directions as opt.py's hover_attitudes()."""
    if cap < np.pi / 2.0 - 1e-9:
        return [up]
    e1 = np.cross([0.0, 1.0, 0.0] if abs(up[1]) < 0.9 else [-1.0, 0.0, 0.0], up)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    return [up, e1, -e1, e2, -e2] + ([-up] if cap >= np.pi - 1e-9 else [])


def cheapest_power(G, force, k, p, rev, t_lo, t_hi, torque=(0.0, 0.0, 0.0)):
    """
    Least sum of k |T|^p (reversed rotors x rev) over the thrusts that give `force` and `torque`; and the thrusts.
    inf when the thrust range does not allow it.  (Also with a G of 4 rows, force along one line and torque: attitude.py.)
    """
    w = np.concatenate((force, torque))
    scale = max(float(np.linalg.norm(force)) / G.shape[1], 1e-9)
    T0 = np.linalg.pinv(G) @ w
    if np.linalg.norm(G @ T0 - w) > 1e-6 * max(1.0, np.linalg.norm(w)):
        return np.inf, T0
    _, sv, Vt = np.linalg.svd(G)
    Z = Vt[int(np.sum(sv > 1e-9 * sv[0])):].T
    span = np.maximum(t_hi - t_lo, 1e-9)

    def fun(y):
        T = T0 + Z @ (y * scale)
        a = np.abs(T)
        kk = np.where(T < 0.0, k * rev, k)
        out = np.maximum(T - t_hi, 0.0) - np.maximum(t_lo - T, 0.0)          # a steep wall outside the thrust range
        big = 1e4 * float(np.max(k)) * scale ** p[0]
        f = np.sum(kk * a ** p) + big * np.sum((out / span) ** 2)
        g = kk * p * a ** (p - 1.0) * np.sign(T) + 2.0 * big * out / span ** 2
        return f, scale * (Z.T @ g)
    T = T0
    if Z.shape[1] > 0:
        res = minimize(fun, np.zeros(Z.shape[1]), jac=True, method="BFGS",
                       options=dict(gtol=1e-7 * max(1.0, fun(np.zeros(Z.shape[1]))[0])))
        T = T0 + Z @ (res.x * scale)
    if np.any(np.maximum(T - t_hi, t_lo - T) > 0.01 * span):
        return np.inf, T
    return float(np.sum(np.where(T < 0.0, k * rev, k) * np.abs(T) ** p)), T


# -----------------------------------------------------------------------------
# One pack, worked through
# -----------------------------------------------------------------------------
class Sizer:
    """
    cfg: the whole config (battery.pack / hub.size may be 'auto'); types: opt.py's flat rotor records; counts: rotors per
    type.  One object keeps what does not change from pack to pack.
    """

    def __init__(self, cfg, types, counts, base_dir, layout=None):
        import propulsion
        self.prop_mod = propulsion
        self.cfg, self.types, self.counts, self.base_dir = cfg, types, counts, base_dir
        self.auto, self.contents = cfg["battery"]["auto"], cfg["hub"]["contents"]
        self.names = list(cfg["rotors"]["layout"] or ["base"] * int(cfg["rotors"]["count"]))
        self.n = len(self.names)
        hc = cfg["hover_check"]
        up = np.asarray(hc["up_axis"], float)
        self.g, self.margin = float(hc["gravity"]), float(hc["weight_margin"])
        self.job = dict(torque=np.asarray(hc["torque_reserve"], float), shared=hc["torque_reserve_mode"] == "shared",
                        side=float(hc["side_force_reserve"]), up=up / np.linalg.norm(up),
                        cap=float(np.deg2rad(float(hc["attitude_cap_deg"]))))
        self.upright = self.job["cap"] < np.pi / 2.0 - 1e-9
        self.on_best = not self.upright and cfg["power"].get("hover_attitude", "best") == "best"
        self.rho = float(cfg["power"]["air_density"])
        self.rev = float(cfg["power"]["reverse_power_factor"])
        self.layout = layout
        if layout is not None and layout.names is not None and layout.names != self.names:
            raise ValueError(f"battery.auto.layout_from ({layout.source}) has other rotors than this config")
        if layout is None and len(set(self.names)) > 1:
            raise ValueError("battery.pack / hub.size 'auto' with several rotor types needs a layout: run once with a typed "
                             "pack, then give that results file as battery.auto.layout_from")
        self.has_data = {nm: propulsion.has_data(types[nm]["propulsion"]) for nm in counts}
        self._units, self.calculated, self.estimated = {}, set(), set()      # rotor types without measured propeller data

    # -- rotors on a pack ------------------------------------------------------
    def units(self, pack):
        key = pack.series
        if key not in self._units:
            sel = {nm: dict(propulsion=t["propulsion"], D_prop=t["D_prop"], m_prop=t["m_prop"], m_motor=t["m_motor"],
                            D_motor=t["D_motor"]) for nm, t in self.types.items() if nm in self.counts and self.has_data[nm]}
            self._units[key], extras = self.prop_mod.build_units(sel, self.counts, pack, self.base_dir, self.rho)
            for nm, e in extras.items():
                if ((e["prop_data"] or {}).get("chosen") or {}).get("kind") == "calculated" or self.types[nm]["propulsion"].get("prop_file"):
                    self.calculated.add(nm)
                if ((e["prop_data"] or {}).get("chosen") or {}).get("kind") == "estimated":
                    self.estimated.add(nm)
        return self._units[key]

    def typed_curve(self, nm):
        t = self.types[nm]
        area = np.pi * (t["D_prop"] / 2.0) ** 2
        return 0.0, 1.0 / (t["fm"] * t["eta"] * np.sqrt(2.0 * self.rho * area)), 1.5, t["c_tau"]

    def rotors(self, pack, load_w=None):
        """
        Per rotor: max forward / lowest thrust, c0, k, p, c_tau on this pack; and what limits full throttle.
        load_w: what the pack feeds meanwhile (None = every motor at full throttle at once).
        """
        typed = {nm: self.typed_curve(nm) for nm in self.counts if not self.has_data[nm]}
        typed_w = sum(self.counts[nm] * c[1] * self.types[nm]["T_fwd"] ** 1.5 for nm, c in typed.items())
        units = self.units(pack)
        per, limit = {}, "typed max thrust"
        if units:
            if load_w is None:
                _, pts, _, _, lim = self.prop_mod.full_throttle(units, pack, self.rho, pack.max_thrust_charge, typed_w)
            else:
                _, pts, _, _, lim = self.prop_mod.loaded_throttle(units, pack, self.rho, pack.max_thrust_charge, load_w)
            limit = ", ".join(sorted(set(lim.values())))
            for u in units:
                T = float(pts[u.name].thrust_n)
                if not (math.isfinite(T) and T > 0.0):
                    raise ValueError("the motor cannot turn this propeller on this pack")
                c0, k, p, c_tau, _, _ = self.prop_mod.power_curve(u, T, pack.ocv(0.5), self.rho)
                rev = float(self.types[u.name]["propulsion"]["reverse_thrust_ratio"]) if self.types[u.name]["T_rev"] > 0 else 0.0
                per[u.name] = (T, -rev * T if rev > 0 else self.types[u.name]["idle"], c0, k, p, c_tau)
        for nm, (c0, k, p, c_tau) in typed.items():
            t = self.types[nm]
            per[nm] = (t["T_fwd"], -t["T_rev"] if t["T_rev"] > 0 else t["idle"], c0, k, p, c_tau)
        cols = np.array([per[nm] for nm in self.names], float).T
        return dict(t_hi=cols[0], t_lo=cols[1], c0=cols[2], k=cols[3], p=cols[4], c_tau=cols[5], limit=limit)

    def hardest_job(self, lay, rot, weight):
        """Battery power [W] of the hardest hover job: weight_margin x weight and the torque reserve, worst direction."""
        G = lay.wrench(rot["c_tau"])
        up, cap = self.job["up"], self.job["cap"]
        dirs = hover_directions(cap, up)
        if len(dirs) > 5:                                          # every angle: also the corners between the axes
            dirs = dirs + [np.array(s) / 3.0 ** 0.5 for s in itertools.product((1.0, -1.0), repeat=3)]
        far = 1e3 * np.max(rot["t_hi"])                            # the thrust range is checked by `reach`, not here
        lo = np.where(rot["t_lo"] < 0.0, -far, rot["t_lo"])

        def watts(d, tq=(0.0, 0.0, 0.0)):
            return cheapest_power(G, self.margin * weight * d, rot["k"], rot["p"], self.rev, lo, np.full(self.n, far), tq)[0]
        base = [watts(d) for d in dirs]
        worst = dirs[int(np.argmax(base))]
        tq = self.job["torque"]
        axes = [s * tq * e for e in np.eye(3) for s in (1.0, -1.0)] if self.job["shared"] else \
            [tq * np.array(s) for s in itertools.product((1.0, -1.0), repeat=3)]
        top = max([max(base)] + [watts(worst, t) for t in axes if np.any(t)])
        return top + float(np.sum(rot["c0"])) + float(self.cfg["power"]["avionics_w"])

    def hub_clears_rotors(self, size, com):
        """The hub box (its centre of mass at the layout's) against the propeller discs of a known layout, sampled on the discs."""
        lay, gap = self.layout, float(self.cfg["geometry"]["clearance"])
        for i, nm in enumerate(self.names):
            t = self.types[nm]
            u = lay.u[:, i]
            e1 = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.8 else [0.0, 1.0, 0.0])
            e1 = e1 / np.linalg.norm(e1)
            a = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
            ring = np.outer(np.cos(a), e1) + np.outer(np.sin(a), np.cross(u, e1))
            pts = lay.r[:, i] + com + np.vstack([s * t["D_prop"] / 2.0 * ring for s in (1.0, 0.75, 0.5, 0.25)])
            if np.min(np.linalg.norm(np.maximum(np.abs(pts) - size / 2.0, 0.0), axis=1)) < gap + self.cfg["propeller"]["thickness"] / 2.0:
                return False
        return True

    def cant_ring(self, radius, rot, weight):
        """Upright drones: the ring with the least sideways cant that does the hover job with 10% to spare, else the strongest."""
        rings = []
        for cant in range(5, 56, 5):
            lay = typical_layout(self.n, radius, True, self.job["up"], cant)
            top = heaviest_weight(faces(lay.wrench(rot["c_tau"])), rot["t_hi"], rot["t_lo"], self.job)
            rings.append((top, lay))
            if top >= 1.1 * self.margin * (1.0 + float(self.auto["margin"])) * weight:
                return lay
        return max(rings, key=lambda v: v[0])[1]

    # -- the drone around a pack -----------------------------------------------
    def rotor_radius(self, half_diagonal):
        """Where opt.py's rotors end up at the closest: the disc clears the hub's corners (never below its usual 0.54 r_max)."""
        t = max((self.types[nm] for nm in self.counts), key=lambda t: t["D_prop"])
        clear = half_diagonal + t["D_prop"] / 2.0 + float(self.cfg["geometry"]["clearance"]) + 0.01
        return max(clear, 0.54 * t["r_max"], 1.05 * t["r_min"]), t["r_max"]

    def evaluate(self, p, count):
        """Everything about `count` packs of kind p, with the reasons why it is refused in 'problems'."""
        label = pack_label(p, count)
        row = dict(name=p["name"], label=label, count=count, series=p["series"], battery_mass=count * p["mass"],
                   pack_size=list(p["size"]), chemistry=p["chemistry"], source=p["source"], price=p["price"], currency=p["currency"], stock=p["stock"],
                   cell_resistance=p["cell_resistance"], problems=[], minutes=None, reach=None)
        typed = self.cfg["hub"]
        want = (p["size"], count, p["mass"], self.contents, None if typed["size"] == "auto" else typed["size"],
                None if typed["mass"] == "auto" else float(typed["mass"]))
        hub = fit_hub(*want, clear=self.hub_clears_rotors if self.layout and typed["size"] == "auto" else None)
        if hub is None and self.layout and typed["size"] == "auto":
            hub = fit_hub(*want)
            row["problems"].append("its hub hits the rotors of this layout")
        if hub is None:
            row["problems"].append("does not fit into the typed hub.size with the electronics")
            return row
        row["hub"] = hub
        radius, r_max = self.rotor_radius(hub["half_diagonal"])
        if self.layout is None and radius > r_max:
            row["problems"].append(f"hub too big: rotors would sit at {1000 * radius:.0f} mm, radius_max is {1000 * r_max:.0f} mm")
        lay = self.layout or typical_layout(self.n, min(radius, r_max), self.upright, self.job["up"])
        row["rotor_radius"] = float(np.mean(np.linalg.norm(lay.r, axis=0)))
        arms = float(np.sum(lay.arm_length * [self.types[nm]["rho_arm"] for nm in self.names]))
        rest = (sum(self.types[nm]["m_prop"] + self.types[nm]["m_motor"] for nm in self.names) + arms + hub["shell_mass"]
                + hub["electronics_mass"] + sum(float(c["mass"]) for c in self.cfg["components"]))
        mass = rest + row["battery_mass"]
        weight = mass * self.g
        row.update(mass=mass, rest_mass=rest, arm_mass=arms)
        bat = {**self.cfg["battery"], "pack": label, "cell_resistance": p["cell_resistance"]}
        pack = self.prop_mod.Pack(bat, self.cfg["power"], self.base_dir)
        row.update(energy_wh=pack.energy_wh, current_limit=pack.max_current)
        weak = None
        try:
            if self.units(pack):
                most = self.prop_mod.most_power(pack, pack.max_thrust_charge)
                rot = self.rotors(pack, 0.7 * most)
                if self.layout is None and self.upright:
                    lay = self.cant_ring(min(radius, r_max), rot, weight)
                load = self.hardest_job(lay, rot, weight)
                if load > most:                                    # not enough battery: go on with what it can give
                    weak = (most, load)
                rot = self.rotors(pack, min(load, most))           # the power curves barely move with the load
                row["max_thrust_load"] = load
            else:
                rot = self.rotors(pack)
                if self.layout is None and self.upright:
                    lay = self.cant_ring(min(radius, r_max), rot, weight)
        except ValueError as e:
            row["problems"].append(str(e).split(":")[0])
            return row
        G = lay.wrench(rot["c_tau"])
        top = heaviest_weight(faces(G), rot["t_hi"], rot["t_lo"], self.job)
        row.update(max_thrust=float(np.max(rot["t_hi"])), thrust_limit=rot["limit"], reach=top / weight)
        if weak:
            row["problems"].append(f"battery too weak: gives {weak[0]:.0f} W when nearly empty, the hardest hover job needs {weak[1]:.0f} W")
            row["battery_share"] = weak[0] / weak[1]
        need = self.margin * (1.0 if self.layout else 1.0 + float(self.auto["margin"]))
        if top < need * weight * (0.99 if self.layout else 1.0):   # opt.py's own numbers and these agree within 1%
            row["problems"].append(f"too weak: holds {top / weight:.2f} x its weight at the worst angle, {self.margin:g} needed"
                                   + ("" if self.layout or top < self.margin * weight else f" and {need:.2f} wanted before the search"))
        powers = [cheapest_power(G, weight * d, rot["k"], rot["p"], self.rev, rot["t_lo"], rot["t_hi"])[0]
                  for d in hover_directions(self.job["cap"], self.job["up"])]
        if not all(math.isfinite(v) for v in powers):
            row["problems"].append("too weak to hover at every angle")
            return row
        used = float(np.mean(powers))
        if self.on_best:                                           # version 3.9: it hovers on its cheapest side
            def solve(A, b):
                watts, T = cheapest_power(A, b[:-3], rot["k"], rot["p"], self.rev, rot["t_lo"], rot["t_hi"], b[-3:])
                return (T, watts) if math.isfinite(watts) else (None, watts)
            found = best_attitude(solve, G, weight, rot["k"], self.rev * rot["k"], rot["p"], rot["t_lo"], rot["t_hi"], self.job["up"], self.job["cap"])
            used = min(powers) if found is None else min(found[0], min(powers))
        power = used + float(np.sum(rot["c0"])) + float(self.cfg["power"]["avionics_w"])
        ideal = float(np.sum(rot["k"] * (weight / self.n) ** rot["p"]))
        row.update(power=power, layout_factor=used / ideal)
        amps, crate = pack.current_at_power(power, soc=1.0 - pack.usable_fraction)
        row.update(minutes=pack.flight_minutes(power), hover_current=amps, hover_c=crate)
        if amps > pack.max_current:
            row["problems"].append(f"hover needs {amps:.0f} A at the end of the flight, the pack gives {pack.max_current:.0f} A"
                                   if math.isfinite(amps) else "the pack cannot deliver the hover power")
        steady = (p["steady"] or STEADY_C.get(p["chemistry"], math.inf) * p["capacity_ah"]) * count    # measured, else the usual limit
        if steady < amps < pack.max_current:
            row["problems"].append(f"would overheat: hover needs {amps:.0f} A, such a pack stands about {steady:.0f} A for a whole flight")
        row["_curve"] = dict(p=float(np.mean(rot["p"])), fixed=float(np.sum(rot["c0"])) + float(self.cfg["power"]["avionics_w"]))
        return row


def allowed_cells(cfg, types, counts):
    """Cell counts the motors may get: battery.auto.cells, else from the motor's rated voltage (3.7 V per cell)."""
    given = cfg["battery"]["auto"]["cells"]
    if given is not None:
        return sorted({int(c) for c in (given if isinstance(given, (list, tuple)) else [given])}), "battery.auto.cells"
    volts = [types[nm]["propulsion"].get("motor_rated_voltage") for nm in counts]
    if any(v is None for v in volts):
        raise ValueError("battery.pack 'auto': which cell counts is the motor made for? Set battery.auto.cells (for example 6 "
                         "or [4, 6], from the motor's listing). A wrong one can burn the motor, so it is never guessed.")
    cells = {max(1, int(round(float(v) / 3.7))) for v in volts}
    if len(cells) > 1:
        raise ValueError("battery.pack 'auto': the rotor types have different rated voltages; set battery.auto.cells")
    return sorted(cells), "propulsion.motor_rated_voltage"


def ceiling_minutes(row, usable):
    """
    The longest hover any amount of this kind of battery could give, ignoring thrust limits.  With hover power
    P = a + b m^p and energy e per kg of battery, minutes(x) = e x / (a + b (m0 + x)^p) has one maximum (near x = m0 / (p - 1)).
    """
    c, e = row["_curve"], row["energy_wh"] / row["battery_mass"]
    b = (row["power"] - c["fixed"]) / row["mass"] ** c["p"]
    x = row["rest_mass"] * np.geomspace(0.05, 20.0, 600)
    t = 60.0 * usable * e * x / (c["fixed"] + b * (row["rest_mass"] + x) ** c["p"])
    i = int(np.argmax(t))
    return float(t[i]), float(x[i])


def choose(cfg, types, counts, base_dir, layout=None):
    """Works through the list and picks the pack.  Returns dict(best, rows, target, reached, ...)."""
    auto = cfg["battery"]["auto"]
    typed_target = float(cfg["requirements"]["min_flight_time_min"])
    target = max(float(auto["flight_time_min"]), typed_target)
    if layout is None and auto["layout_from"]:
        path = str(auto["layout_from"])
        path = path if os.path.isabs(path) else os.path.join(base_dir, path)
        if not os.path.isfile(path):
            raise ValueError(f"battery.auto.layout_from: no file {path}")
        layout = saved_layout(path)
    db = auto["database"]
    db = None if db is None else (db if os.path.isabs(str(db)) else os.path.join(base_dir, str(db)))
    packs = load_packs(db)
    cells, cells_from = allowed_cells(cfg, types, counts)
    kinds = None if auto["chemistry"] in (None, "any") else ([auto["chemistry"]] if isinstance(auto["chemistry"], str) else list(auto["chemistry"]))
    usable = [p for p in packs if p["series"] in cells and (kinds is None or p["chemistry"] in kinds)]
    if not usable:
        raise ValueError(f"battery.pack 'auto': no pack with {' or '.join(str(c) + 'S' for c in cells)}"
                         + ("" if kinds is None else f" and chemistry {kinds}") + f" in {db or DATABASE}. Add rows or change battery.auto.")
    sizer = Sizer(cfg, types, counts, base_dir, layout)
    n_packs = auto["packs"] if isinstance(auto["packs"], (list, tuple)) else [auto["packs"]]
    rows = []
    for p in usable:
        for c in sorted({int(v) for v in n_packs}):
            if auto["max_mass"] is None or c * p["mass"] <= float(auto["max_mass"]) + 1e-9:
                rows.append(sizer.evaluate(p, c))
    if not rows:
        raise ValueError("battery.pack 'auto': every pack is heavier than battery.auto.max_mass")
    want = target * (1.0 if layout else 1.0 + float(auto["margin"]))
    good = [r for r in rows if not r["problems"]]
    enough = [r for r in good if r["minutes"] >= want]
    light = lambda r: (r["mass"], r["hub"]["half_diagonal"], r["count"])       # noqa: E731
    if enough:
        best = min(enough, key=light)
    elif good:
        longest = max(r["minutes"] for r in good)
        best = min((r for r in good if r["minutes"] >= NEAR_LONGEST * longest), key=light)
    else:                                                                       # nothing passes: the one that misses by the least
        flying = [r for r in rows if r["reach"] and r["minutes"] and "hub" in r]
        if not flying:
            near = sorted(rows, key=lambda r: -min((r["reach"] or 0.0) / sizer.margin, r.get("battery_share", 1.0)))[:5]
            raise ValueError("battery.pack 'auto': no battery of the list is strong enough to hover this drone at every angle it must. Closest:\n  - "
                             + "\n  - ".join(f"{r['label']}: " + "; ".join(r["problems"]) for r in near))
        best = max(flying, key=lambda r: min(r["reach"] / sizer.margin, r.get("battery_share", 1.0)))
        close = layout is None and min(best["reach"] / sizer.margin, best.get("battery_share", 1.0)) >= CLOSE
    rows.sort(key=lambda r: (bool(r["problems"]), -(r["minutes"] or 0.0)))
    ceiling = None
    if not enough and best.get("_curve"):
        ceiling = max((ceiling_minutes(r, float(cfg["power"]["usable_fraction"])) for r in rows if r.get("_curve")), key=lambda t: t[0])
    return dict(best=best, rows=rows, target=target, reached=bool(enough), valid=bool(good), close=bool(not good and close), cells=cells, cells_from=cells_from,
                layout=sizer.layout.source if sizer.layout else "typical layout (no search yet)", ceiling=ceiling,
                tried=len(rows), margin=sizer.margin, upright=sizer.upright, on_best=sizer.on_best, typed_requirement=typed_target > 0,
                power_from="typed" if not all(sizer.has_data.values()) else ("calculated" if sizer.calculated else "estimated" if sizer.estimated else "measured"))


# -----------------------------------------------------------------------------
# Putting the choice into the config
# -----------------------------------------------------------------------------
def place(cfg, hub, count, pack_mass):
    """
    The config with the hub box, the packs and the electronics at their real places.  An automatic hub is moved so that
    the centre of mass of everything in it sits at the origin, where the arms meet.
    """
    move = hub["com"] if cfg["hub"]["size"] == "auto" and not np.any(cfg["hub"]["position"]) else np.zeros(3)
    at = np.asarray(cfg["hub"]["position"], float) - move
    cfg["battery"].update(count=int(count), size=[float(v) for v in hub["pack_size"]],
                          positions=[[float(v) for v in at + q] for q in hub["packs"]])
    if hub["electronics_mass"] > 0.0:
        cfg["components"] = list(cfg["components"]) + [dict(
            name="electronics", size=[float(v) for v in hub["electronics_size"]], position=[float(v) for v in at + hub["electronics"]],
            mass=float(hub["electronics_mass"]), solid=False, blocks_wake=False)]
    cfg["hub"].update(size=[float(v) for v in np.round(hub["size"], 6)], mass=float(hub["shell_mass"]), position=[float(v) for v in at])


def resolve(cfg, types, counts, base_dir):
    """
    The config with every 'auto' replaced by numbers, and what was chosen (None without an automatic battery).
    A typed pack with hub.size 'auto' needs battery.size (one pack, metres) and battery.count, or a name from the pack list.
    """
    cfg = copy.deepcopy(cfg)
    contents = cfg["hub"]["contents"]
    if cfg["battery"]["pack"] != "auto":
        bat = cfg["battery"]
        count, size, mass = int(bat["count"]), bat["size"], None
        parsed = lookup.parse_pack(bat["pack"])
        mass = float(bat["mass"]) or parsed["mass_kg"]
        if size is None or not mass:
            raise ValueError("hub.size / hub.mass 'auto' needs the battery: set battery.pack: auto, or type its label with the weight "
                             "and battery.size [length, width, height] in metres (and battery.count for several equal packs)")
        hub = fit_hub(size, count, mass / count, contents, None if cfg["hub"]["size"] == "auto" else cfg["hub"]["size"],
                      None if cfg["hub"]["mass"] == "auto" else float(cfg["hub"]["mass"]))
        if hub is None:
            raise ValueError("the battery and the electronics do not fit into hub.size; make it bigger or set it to auto")
        hub["electronics_size"] = contents["electronics_size"]
        place(cfg, hub, count, mass / count)
        return cfg, None
    found = choose(cfg, types, counts, base_dir)
    best = found["best"]
    if not (found["valid"] or found["close"]):
        raise ValueError("no battery of the list is strong enough for this drone, so there is nothing to search for\n"
                         + "\n".join(report(found, 8)))
    best["hub"]["electronics_size"] = contents["electronics_size"]
    cfg["battery"].update(pack=best["label"], max_thrust_load=best.get("max_thrust_load"), cell_resistance=best["cell_resistance"], mass=0.0, cell_mass=0.0, cell_file=None, voltage=None)
    place(cfg, best["hub"], best["count"], best["battery_mass"] / best["count"])
    if found["reached"]:
        cfg["requirements"]["min_flight_time_min"] = found["target"]      # from here on a must-have for every layout
    return cfg, plain(found)


def plain(v):
    """JSON-friendly copy without the working numbers (keys that start with _)."""
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items() if not str(k).startswith("_")}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        v = v.item()
    return None if isinstance(v, float) and not math.isfinite(v) else v


# -----------------------------------------------------------------------------
# Report
# -----------------------------------------------------------------------------
def mm(v):
    return " x ".join(f"{1000 * float(x):.0f}" for x in v) + " mm"


def report(found, top=0):
    """Lines for the screen and the results text file."""
    b, hub = found["best"], found["best"]["hub"]
    packs = f"{b['count']} x " if b["count"] > 1 else ""
    out = [f"Automatic battery: {packs}{b['name']}  ({b['label']})",
           f"  battery {1000 * b['battery_mass']:.0f} g, {b['energy_wh']:.0f} Wh, each pack {mm(b['pack_size'])}",
           f"  hub     {mm(hub['size'])} (outside), shell {1000 * hub['shell_mass']:.0f} g"
           + (f", electronics {1000 * hub['electronics_mass']:.0f} g" if hub["electronics_mass"] > 0 else " (hub.mass as typed)"),
           f"  drone   {b['mass']:.3f} kg, rotors about {1000 * b['rotor_radius']:.0f} mm from the centre",
           f"  hover   {b['power']:.0f} W " + ("standing upright (tilted costs more)" if found.get("upright") else "on its best side (the others cost more)" if found.get("on_best")
                                                   else "on average over the body directions")
           + f", {b['hover_current']:.0f} A at the end of the flight, "
           f"about {b['minutes']:.1f} min; holds {b['reach']:.2f} x its weight at the worst angle ({found['margin']:g} needed)"]
    if found["reached"]:
        out.append(f"  The target of {found['target']:g} min is reached. It is now a must-have for the search.")
    else:
        out.append(f"  WARNING: NO PACK REACHES {found['target']:g} MIN with these motors and propellers."
                   + (f" {b['minutes']:.1f} min is about the longest that is still strong enough to fly." if found["valid"] else
                      " No pack passes every check either: this is the one that misses by the least (" + "; ".join(b["problems"]) + ")."))
        if found["ceiling"]:
            t, x = found["ceiling"]
            out.append(f"  Even without a thrust limit, more battery stops helping at about {t:.1f} min ({x:.1f} kg of battery): "
                       "beyond that its own weight costs more than it brings.")
            out.append("  What helps: bigger or more efficient propellers, less frame weight, or a smaller set of allowed angles.")
        out.append("  The flight time is NOT enforced in the search." if not found.get("typed_requirement") else
                   "  requirements.min_flight_time_min is typed, so it stays a must-have: expect no valid design.")
    if found["power_from"] == "estimated":
        out.append("  CAREFUL, thrust and power are an ESTIMATE from tests of similar motors and propellers (thrust.py), not a test of yours.")
    elif found["power_from"] != "measured":
        out.append("  CAREFUL, the power is a " + ("calculation from a propeller file" if found["power_from"] == "calculated" else
                   "rough formula from typed numbers") + ", not a test. For a 5-inch FPV motor such a calculation gave 1.6 x too little power, so 1.6 x "
                   "too many minutes. The maker's test table (propulsion.thrust_table) is much safer.")
    out.append(f"  {found['tried']} combinations of real packs tried ({'/'.join(str(c) + 'S' for c in found['cells'])}, {found['cells_from']}); "
               f"layout used: {found['layout']}")
    if b["source"]:
        out.append(f"  pack data: {b['source']}")
    if b.get("price") or b.get("stock"):
        out.append("  price   " + (f"{b['price']:,.10g} {b['currency']} each" if b.get("price") else "not known")
                   + (f", {b['stock']}" if b.get("stock") else "") + " when the list was made; check the shop")
    if top:
        out.append("")
        out.append(f"  {'pack':<36s}{'bat g':>7s}{'kg':>7s}{'W':>7s}{'min':>6s}{'x weight':>9s}  hub mm / why not")
        for r in found["rows"][:top]:
            f = lambda k, s: format(r[k], s) if r.get(k) is not None else "-"      # noqa: E731
            why = "; ".join(r["problems"]) if r["problems"] else mm(r["hub"]["size"])
            nm = (f"{r['count']} x " if r["count"] > 1 else "") + r["name"]
            out.append(f"  {nm:<36s}{1000 * r['battery_mass']:>7.0f}{f('mass', '.2f'):>7s}{f('power', '.0f'):>7s}{f('minutes', '.1f'):>6s}"
                       f"{f('reach', '.2f'):>9s}  {why}")
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Choose the battery and the hub size for a config, without a search.")
    ap.add_argument("--config", required=True, help="an opt.py config with battery.pack: auto")
    ap.add_argument("--top", type=int, default=15, help="packs to list (default 15; 0 = only the choice)")
    a = ap.parse_args()
    sys.argv = ["opt.py", "--config", a.config]
    import opt
    if opt.AUTO is None:
        raise SystemExit("this config types its battery: set battery.pack: auto")
    print("\n".join(report(opt.AUTO, a.top)))


if __name__ == "__main__":
    try:
        main()
    except ValueError as err:
        raise SystemExit(str(err))
