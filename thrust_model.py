"""
What thrust.py knows about motors and propellers, learned from the real tests in data/ (version 3.11, light load since 3.13).  No size, maker or load gets a
rule of its own, and no error, margin or correction is typed in: all of them follow from data/motor_tests.csv and data/motor_specs.csv.

1. PHYSICS for every pair:  volts = rpm / KV' + R' x amps,  amps = no-load + torque x KV',  torque and thrust ~ rpm^2.  Ten numbers,
   the same for all motors, are fitted to all tests: how thrust and torque of a propeller follow from its diameter, pitch and blades, the
   KV under load (KV' / printed KV) and how much larger the resistance is under load than the printed cold one (hot copper, ESC, wires,
   iron).  That last one is what slows an overloaded motor down.
2. CORRECTION learned from what the physics misses, for thrust, watts, rpm at full throttle and watts at 40% and 20% of the full thrust.  It is a
   Gaussian process: a test counts more the more it is like the pair in question (diameter, pitch, blades, KV, volts, weight, load: how
   much each matters is learned too), and the same motor, maker, propeller or test bench counts extra.  A motor that was tested with
   another propeller therefore needs no special case.
3. HOW SURE: the process also says how uncertain each estimate is.  That is checked by hiding whole motor families, estimating them and
   counting how far off they really are; the error in the reports and the spare amps of the ESC come from that count.
4. KNOWN TESTS (version 3.12): what the printed data cannot show is mostly the same for all propellers on one motor.  So the error of
   the estimate at a test of this motor says what to correct at another propeller.  Counted apart, with one test of each hidden motor given.

Learning takes a few minutes.  The result is kept in data/thrust_model.json and made again when a data file changes.
"""
import copy
import hashlib
import json
import math
import os
import re

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky
from scipy.optimize import least_squares, minimize

INCH, RHO0 = 0.0254, 1.225
PART, LIGHT = 0.4, 0.2              # the watts below full throttle are learned at these shares of the full thrust
TARGETS = ("thrust", "watts", "rpm", "part", "light")
ALIKE = ("motor and KV", "motor", "maker", "test bench", "propeller")
FOLDS = 8
LEVELS = (0.5, 1, 2, 5, 10, 25, 50, 75, 90, 95, 98, 99, 99.5)          # percentiles kept of the errors that were counted
FORMAT = 3                          # raise when the method changes: the kept result is then made again


def family(t):
    """Motors that share a stator size are often the same motor with other paint: they are hidden together."""
    m = re.search(r"(?<!\d)(\d{4}(?:\.\d)?)(?!\d|KV)", t.motor_name)
    return f"{t.mkey[0]}|{m.group(1) if m else t.mkey[1]}"


def bench(t):
    """Who measured: a note that starts with 'bench: NAME' says it, otherwise the maker of the motor did."""
    m = re.match(r"bench: ([^;]+)", t.note or "")
    return m.group(1).strip() if m else t.mkey[0] if "miniquadtestbench" not in t.source else t.source.split("/")[2]


def physics(c, x):
    """Full throttle of the pairs in c with the ten numbers x: rpm, thrust [N], watts, share of the volts lost in the resistance."""
    shape = np.array([np.ones_like(c["d"]), np.log(c["d"] / (5 * INCH)), np.log(c["p"]), np.log(c["blades"] / 3.0)])
    ct, cp, kv, R = np.exp(x[:4] @ shape), np.exp(x[4:8] @ shape), math.exp(x[8]) * c["kv"], math.exp(x[9]) * c["R"]
    return balance(ct, cp, kv, R, c["I0"], c["volts"], c["d"], c["rho"])


def balance(ct, cp, kv, R, I0, volts, d, rho):
    k = cp * rho * d ** 5 / (2.0 * math.pi * 3600.0) * math.pi * kv / 30.0      # amps for the torque = k rpm^2
    a, b, c = R * k, 1.0 / kv, R * I0 - volts
    rpm = -2.0 * c / (b + np.sqrt(b * b - 4.0 * a * c))
    amps = I0 + k * rpm ** 2
    return rpm, ct * rho * (rpm / 60.0) ** 2 * d ** 4, volts * amps, R * amps / volts


class Process:
    """Gaussian process for one target.  h = log of: 1 / reach of each input, size of the smooth, straight and ALIKE parts, noise."""

    def __init__(self, X, groups, y, h=None):
        self.ok = np.isfinite(y)
        self.X, self.groups, self.y, self.h = X, groups, y, h

    def _parts(self, h, A, B, ga, gb):
        m = A.shape[1]
        apart = ((A[:, None, :] - B[None, :, :]) * np.exp(h[:m])) ** 2
        smooth = math.exp(2 * h[m]) / (1.0 + 0.5 * apart.sum(axis=2))
        straight = math.exp(2 * h[m + 1]) * (1.0 + A @ B.T)
        return apart, smooth, straight, [math.exp(2 * h[m + 2 + j]) * (ga[:, j][:, None] == gb[:, j][None, :]) for j in range(len(ALIKE))]

    def _cov(self, A, B, ga, gb):
        _, smooth, straight, same = self._parts(self.h, A, B, ga, gb)
        return smooth + straight + sum(same)

    def learn(self):
        """The h under which the tests are most probable (marginal likelihood), from a neutral start."""
        A, g, y = self.X[self.ok], self.groups[self.ok], self.y[self.ok]
        m, n, spread = A.shape[1], len(y), math.log(np.std(y))
        start = np.r_[np.full(m, -0.5 * math.log(m)), np.full(2 + len(ALIKE) + 1, spread - 0.5 * math.log(3 + len(ALIKE)))]

        def cost(h):
            apart, smooth, straight, same = self._parts(h, A, A, g, g)
            noise = math.exp(2 * h[-1])
            try:
                L = cholesky(smooth + straight + sum(same) + noise * np.eye(n), lower=True)
            except np.linalg.LinAlgError:
                return 1e9, np.zeros_like(h)
            a, inv = cho_solve((L, True), y), cho_solve((L, True), np.eye(n))
            G = inv - np.outer(a, a)
            u = G * smooth ** 2 * math.exp(-2 * h[m])
            slope = np.r_[[-0.5 * np.sum(u * apart[:, :, j]) for j in range(m)], np.sum(G * smooth), np.sum(G * straight),
                          [np.sum(G * s) for s in same], noise * np.trace(G)]
            return 0.5 * y @ a + np.log(np.diag(L)).sum() + np.sum((h - start) ** 2) / 8.0, slope + (h - start) / 4.0
        self.h = minimize(cost, start, jac=True, method="L-BFGS-B", options=dict(maxiter=60)).x
        return self

    def use(self, keep=None):
        """Base the estimates on these tests (default all)."""
        self.i = np.flatnonzero(self.ok if keep is None else self.ok & keep)
        A, g = self.X[self.i], self.groups[self.i]
        self.L = cho_factor(self._cov(A, A, g, g) + math.exp(2 * self.h[-1]) * np.eye(len(self.i)), lower=True)
        self.a = cho_solve(self.L, self.y[self.i])
        return self

    def estimate(self, X, groups):
        k = self._cov(X, self.X[self.i], groups, self.groups[self.i])
        own = math.exp(2 * self.h[X.shape[1]]) + math.exp(2 * self.h[X.shape[1] + 1]) * (1.0 + np.sum(X * X, axis=1)) + np.exp(2 * self.h[-len(ALIKE) - 1:]).sum()
        return k @ self.a, np.sqrt(own - np.einsum("ij,ji->i", k, cho_solve(self.L, k.T)))

    def joint(self, X, groups):
        """Mean and full covariance of several pairs at once."""
        k = self._cov(X, self.X[self.i], groups, self.groups[self.i])
        return k @ self.a, self._cov(X, X, groups, groups) - k @ cho_solve(self.L, k.T)

    def without_each(self):
        """(error, sd) of every test when only this one test is hidden."""
        d = 1.0 / np.diag(cho_solve(self.L, np.eye(len(self.i))))
        e, s = np.full(len(self.y), np.nan), np.full(len(self.y), np.nan)
        e[self.i], s[self.i] = -self.a * d, np.sqrt(d)
        return e, s


class Model:
    def __init__(self, tests, specs, kept=None):
        self.specs = specs
        known = [(k[2], s) for k, s in specs.items() if k[2] and s["mass_g"]]
        fit = lambda key: np.linalg.lstsq(                                                       # noqa: E731
            np.array([[1.0, math.log(kv), math.log(s["mass_g"])] for kv, s in known if s[key]]),
            np.log([s[key] for kv, s in known if s[key]]), rcond=None)[0]
        self.r_fit, self.i_fit = fit("resistance_mohm"), fit("idle_current_a")
        self.tests = [t for t in tests if t.kind == "normal" and self.mass(t)]
        ts = self.tests
        col = lambda f: np.array([f(t) for t in ts], dtype=float)                                 # noqa: E731
        const = [self.constants(t.kv, self.mass(t), specs.get((*t.mkey, t.kv))) for t in ts]
        self.c = dict(d=col(lambda t: t.d * INCH), p=col(lambda t: t.p / t.d), blades=col(lambda t: t.blades), kv=col(lambda t: t.kv), volts=col(lambda t: t.volts[-1]),
                      mass=col(self.mass), rho=col(lambda t: t.rho), R=np.array([c[0] for c in const]), I0=np.array([c[1] for c in const]))
        self.real = dict(thrust=col(lambda t: t.thrust[-1]), watts=col(lambda t: t.watts[-1]), rpm=col(lambda t: t.rpm[-1]),
                         part=col(part_watts), light=col(lambda t: part_watts(t, LIGHT)))
        self.names = {}
        self.groups = np.array([self.group(t.mkey, t.kv, bench(t),
                                           (*t.pkey[:1], *t.pkey[2:]) if t.pkey[0] else t, add=True) for t in ts])
        self.x = np.array(kept["physics"]) if kept else self._fit_physics()
        raw, base = self._inputs(self.c)
        self.mid, self.wide = raw.mean(axis=0), raw.std(axis=0)
        X = (raw - self.mid) / self.wide
        self.missed = {k: np.log(self.real[k] / base[k]) for k in TARGETS}
        self.gp = {k: Process(X, self.groups, self.missed[k], np.array(kept["learned"][k]) if kept else None) for k in TARGETS}
        if not kept:
            for p in self.gp.values():
                p.learn()
        self.counted = kept["counted"] if kept else self._count()
        for p in self.gp.values():
            p.use()
        cells = np.round(self.c["volts"] / 3.95)
        share, makers = self.c["volts"] / (3.7 * cells), np.array([t.mkey[0] for t in ts])
        self.volts_per_rated = float(np.median([np.median(share[makers == m]) for m in sorted(set(makers))]))     # full-throttle volts of a test / rated volts
        self.thrust_bend, self.bend_range = self._bend()                                  # bend_range: of part and of light

    # -- inputs ------------------------------------------------------------------------------------------------------------------------
    def mass(self, t):
        return getattr(t, "mass_g", None) or (self.specs.get((*t.mkey, t.kv)) or {}).get("mass_g")

    def constants(self, kv, mass_g, spec=None, r=None, i0=None):
        """(cold R [ohm], no-load current [A], where from)"""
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

    def group(self, motor, kv, bench, prop, add=False):
        """Numbers for what makes two tests ALIKE; a new name gets a number that fits nothing."""
        keys = ((motor, kv), motor, motor[0] if motor else None, bench, prop)
        out = []
        for j, k in enumerate(keys):
            k = None if k is None or (j < 2 and motor is None) else (j, k)
            if k is not None and add:
                self.names.setdefault(k, len(self.names))
            out.append(self.names.get(k, -1))
        return out

    def _inputs(self, c):
        rpm, thrust, watts, lost = physics(c, self.x)
        X = np.log(np.array([c["d"], c["p"], c["blades"], c["kv"], c["volts"], c["mass"], lost, watts / c["mass"]])).T
        return X, dict(thrust=thrust, watts=watts, rpm=rpm, part=watts * PART ** self.power_law, light=watts * LIGHT ** self.power_law)

    # -- learning ----------------------------------------------------------------------------------------------------------------------
    power_law = 1.5                 # watts ~ thrust^1.5 of an ideal propeller; the difference is learned

    def _fit_physics(self):
        real, ran = self.real, np.isfinite(self.real["rpm"])

        def miss(x):
            rpm, thrust, watts, _ = physics(self.c, x)
            return np.r_[np.log(thrust / real["thrust"]), np.log(watts / real["watts"]), np.log(rpm[ran] / real["rpm"][ran])]
        start = np.r_[math.log(0.15), 0, 0.5, 0.5, math.log(0.1), 0, 0.5, 0.5, 0, 0]
        first = least_squares(miss, start, loss="soft_l1").x
        return least_squares(miss, first, loss="soft_l1", f_scale=float(np.median(np.abs(miss(first))))).x      # odd tests count less

    def _count(self):
        """Hide whole motor families, estimate them: percentiles of error / stated uncertainty, and of the error itself (log)."""
        out, every = {}, []

        def count(e, s):
            ok = np.isfinite(e)
            return dict(tests=int(ok.sum()), ratio=np.percentile(e[ok] / s[ok], LEVELS).tolist(), error=np.percentile(e[ok], LEVELS).tolist(),
                        size=np.percentile(np.abs(e[ok] / s[ok]), LEVELS).tolist())
        for k in TARGETS:
            e, s = self.hidden(k)
            every.append(e)
            out[k] = count(e, s)
        full = np.array(every)[:, np.all(np.isfinite(every), axis=0)]
        out["together"] = (full @ full.T / full.shape[1]).tolist()          # how the errors of the targets go together
        self.counted = out
        out["one known"] = {k: count(*(v if np.isfinite(v[0]).any() else self.hidden(k))) for k, v in self.hidden_known(1).items()}
        return out

    def folds(self):
        return np.array([int(hashlib.md5(family(t).encode()).hexdigest(), 16) % FOLDS for t in self.tests])

    def hidden_known(self, n):
        """The same when n full-throttle tests (thrust and watts) of that motor with other propellers are known: {target: (error, uncertainty)}"""
        fold, first = self.folds(), {k: self.hidden(k)[0] for k in TARGETS}
        motors = {}
        for i, t in enumerate(self.tests):
            motors.setdefault((t.mkey, t.kv), []).append(i)
        out = {k: (np.full(len(fold), np.nan), np.full(len(fold), np.nan)) for k in TARGETS}
        mix = lambda i, j: hashlib.md5(f"{i}-{j}".encode()).hexdigest()                            # noqa: E731   any n of them, the same every time
        told = {}
        for i, t in enumerate(self.tests):
            others = [j for j in motors[(t.mkey, t.kv)] if self.tests[j].pkey[2:] != t.pkey[2:]]
            if len(others) >= n:
                told[i] = sorted(others, key=lambda j: mix(i, j))[:n]
        filled = {j: self.fill({k: -first[k][j] for k in ("thrust", "watts")}) for j in {j for v in told.values() for j in v}}
        for t, k in enumerate(TARGETS):
            p = self.gp[k]
            for f in range(FOLDS):
                at = np.flatnonzero(fold == f)
                m, V = p.use(fold != f).joint(p.X[at], p.groups[at])
                for q, i in enumerate(at):
                    if i in told and np.isfinite(p.y[i]):
                        shift, var = self._correct(V, q, np.searchsorted(at, told[i]), [filled[j] for j in told[i]], t)
                        out[k][0][i], out[k][1][i] = m[q] + shift - p.y[i], math.sqrt(var)
            p.use()
        return out

    def _correct(self, V, q, known, filled, t):
        """Shift and remaining variance of estimate q when the errors of the known ones are given (V = covariance of all)."""
        noise = math.exp(2 * self.gp[TARGETS[t]].h[-1])
        gain = np.linalg.solve(V[np.ix_(known, known)] + np.diag([noise + f[1][t] for f in filled]), V[known, q])
        return float(gain @ [f[0][t] for f in filled]), max(float(V[q, q] - gain @ V[known, q]), 0.0)

    def hidden(self, k):
        """(log of estimate / test, stated uncertainty) of every test, its whole motor family hidden."""
        fold = self.folds()
        p = self.gp[k]
        e, s = np.full(len(fold), np.nan), np.full(len(fold), np.nan)
        for f in range(FOLDS):
            m, s[fold == f] = p.use(fold != f).estimate(p.X[fold == f], p.groups[fold == f])
            e[fold == f] = m - p.y[fold == f]
        p.use()
        return e, s

    def hidden_one(self, k):
        """The same with only the one test hidden."""
        return self.gp[k].use().without_each()

    def _bend(self):
        """Thrust ~ rpm^(2 + a) below full throttle: the middle a of all tests; and the usual ranges of b (see torque_bend) at PART and LIGHT."""
        a = []
        for t in self.tests:
            use = np.isfinite(t.rpm) & (t.thrust > 0.1 * t.thrust[-1])
            if use[-1] and use.sum() >= 4:
                a.append(np.polyfit(np.log(t.rpm[use] / t.rpm[-1]), np.log(t.thrust[use] / t.thrust[-1]), 1)[0] - 2.0)
        a = float(np.median(a))
        c, r, ran = self.c, self.real, np.isfinite(self.real["rpm"] * self.real["part"])
        R = math.exp(self.x[9]) * c["R"]
        kv = r["rpm"] / (c["volts"] - R * r["watts"] / c["volts"])
        b = [self.torque_bend(r["rpm"], r["watts"] / c["volts"], r[k], kv, R, c["I0"], a, s)[ran] for k, s in (("part", PART), ("light", LIGHT))]
        return a, tuple(np.nanpercentile(x, [5, 95]) for x in b)

    @staticmethod
    def torque_bend(rpm, amps, part, kv, R, I0, a, of=PART):
        """Torque below full throttle = full torque x (b + (1 - b) share of rpm ^ 2): the b that gives the watts `part` at this share of the thrust."""
        share = of ** (1.0 / (2.0 + a))
        e = share * rpm / kv
        i = (np.sqrt(e * e + 4.0 * R * part) - e) / (2.0 * R)
        return ((i - I0) / (amps - I0) - share ** 2) / (1.0 - share ** 2)

    # -- use ---------------------------------------------------------------------------------------------------------------------------
    def full_throttle(self, motor, kv, pairs, mass_g, R, I0, known=()):
        """
        Estimates for one motor with the NORMAL propeller of pairs[0] = (prop, prop_key, volts): {target: (value,
        (uncertainty of its log, the same without any test of this motor))}; the first is None when the motor was never tested.
        known[j] = {target: log(measured / estimated)} of pairs[1 + j]: what the user knows about this very motor.  The estimate moves by
        as much as such an error at pairs[1 + j] says about pairs[0].  pairs[j][3] (or nothing) = {target: log of what the blade calculation
        changed} of a 3D propeller: no test says how good that calculation is, so a known test of the same 3D propeller may correct all of it.
        """
        n, col = len(pairs), lambda f: np.array([float(f(p)) for p in pairs])                      # noqa: E731
        c = dict(d=col(lambda p: p[0].diameter_m), p=col(lambda p: p[0].p / p[0].d), blades=col(lambda p: p[0].blades), volts=col(lambda p: p[2]),
                 **{k: np.full(n, float(v)) for k, v in dict(kv=kv, mass=mass_g, rho=RHO0, R=R, I0=I0).items()})
        X, base = self._inputs(c)
        g = np.array([self.group(motor, kv, None, p[1]) for p in pairs])
        own = self.groups.max() + 1 if len(self.groups) else 0
        g[:, 3] = own + 3 + n                                                                          # = what the bench of the known tests would measure
        for j in range(3):                                                                        # a motor nobody tested is still the same motor in all pairs
            g[g[:, j] < 0, j] = own + j
        for j in range(n):
            if g[j, -1] < 0:
                g[j, -1] = own + 3 + next(i for i in range(n) if pairs[i][0].like(pairs[j][0]))
        out = {}
        filled = [self.fill(k) for k in known]
        mine = np.array([t.mkey == motor for t in self.tests])
        for t, k in enumerate(TARGETS):
            m, V = self.gp[k].joint((X - self.mid) / self.wide, g)
            shift, blade = 0.0, np.array([p[3].get(k, 0.0) if p[3] else 0.0 for p in pairs])
            extra = np.outer(blade, blade) * [[a[0].like(b[0]) for b in pairs] for a in pairs]
            V = V + extra
            var = V[0, 0]
            if known:
                shift, var = self._correct(V, 0, np.arange(1, n), filled, t)
            if not extra[0, 1:].any():
                var -= extra[0, 0]                   # not in the number: the report says it in words
            alone = V[0, 0] - extra[0, 0]
            if mine.any():
                alone = copy.copy(self.gp[k]).use(~mine).joint(((X - self.mid) / self.wide)[:1], g[:1])[1][0, 0]
            out[k] = (float(base[k][0] * math.exp(m[0] + shift)), (math.sqrt(max(var, 0.0)) if known or mine.any() else None, math.sqrt(alone)))
        return out

    def fill(self, known):
        """(error, extra variance) of every target when only some were measured: the rest from how the errors go together."""
        C = np.array(self.counted["together"])
        a = [i for i, k in enumerate(TARGETS) if k in known]
        e, v = np.zeros(len(TARGETS)), np.diag(C).copy()
        if a:
            B = np.linalg.solve(C[np.ix_(a, a)], C[a])
            e, v = np.array([known[TARGETS[i]] for i in a]) @ B, np.maximum(v - np.sum(C[a] * B, axis=0), 0.0)
            v[a] = 0.0
        return e, v

    def hot(self, R):
        return math.exp(self.x[9]) * R

    def within(self, k, unsure, percent):
        """percent of the estimates that are as uncertain as this one are closer than this (a share: 0.1 = 10%).  unsure: from full_throttle"""
        return math.exp(min(s * float(np.interp(percent, LEVELS, table[k]["size"])) for s, table in self._tables(unsure, k))) - 1.0

    def spare(self, unsure, percent):
        """Factor on estimated watts (so amps) that is enough in this many % of the cases."""
        return max(1.0, math.exp(min(-s * float(np.interp(100.0 - percent, LEVELS, table["watts"]["ratio"])) for s, table in self._tables(unsure, "watts"))))

    def _tables(self, unsure, k):
        """Uncertainty and the count that belongs to it.  A test of the motor has its own count, and never makes an estimate less certain."""
        with_test, without = unsure[k]
        return [(without, self.counted)] + ([(with_test, self.counted["one known"])] if with_test is not None else [])

    def spare_any(self, percent):
        """The same for an estimate of unknown quality: as far off as hidden motors were."""
        return max(1.0, math.exp(-float(np.interp(100.0 - percent, LEVELS, self.counted["watts"]["error"]))))

    def spare_tested(self, percent):
        """The same when this very pair was tested: how much two tests of one pair on different benches differ."""
        h = self.gp["watts"].h
        return self.spare(dict(watts=(None, math.sqrt(math.exp(2 * h[-1]) + math.exp(2 * h[-2 - ALIKE[::-1].index("test bench")])))), percent)

    def to_keep(self):
        return dict(physics=self.x.tolist(), learned={k: p.h.tolist() for k, p in self.gp.items()}, counted=self.counted)


def part_watts(t, of=PART):
    """Watts of a test at this share of its full thrust (nan when it has no row that low)."""
    goal = of * t.thrust[-1]
    return float(np.exp(np.interp(math.log(goal), np.log(t.thrust), np.log(t.watts)))) if t.thrust[0] <= goal else math.nan


def fingerprint(paths):
    h = hashlib.sha256(f"format {FORMAT}".encode())
    for p in paths:
        with open(p, "rb") as fh:
            h.update(fh.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def load(tests, specs, paths, keep_in, say=None):
    """The model for these data files: the kept one when it was learned from exactly these files, else learned now and kept."""
    mark, kept = fingerprint(paths), None
    try:
        with open(keep_in, encoding="utf-8") as fh:
            kept = json.load(fh)
    except (OSError, ValueError):
        pass
    if kept and kept.get("data") == mark:
        return Model(tests, specs, kept)
    if say:
        say("the motor test data changed: learning from it again (a few minutes)")
    model = Model(tests, specs)
    try:
        tmp = f"{keep_in}.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(dict(what="made by thrust_model.py from motor_tests.csv and motor_specs.csv; delete it to learn again", data=mark, **model.to_keep()), fh, indent=1)
        os.replace(tmp, keep_in)
    except OSError:
        pass
    return model
