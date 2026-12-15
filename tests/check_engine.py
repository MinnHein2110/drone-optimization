"""
Brute-force check of the capability engine with LPs (HiGHS), for the config in DRONE_OPT_CONFIG.
Independent of the engine's formulas: a wrench is reachable iff an LP finds thrusts within the limits.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the folder with opt.py
sys.argv = ["opt.py"]
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import linprog, minimize
import opt

rng = np.random.default_rng(7)
N = opt.N
tab = opt.rotor_table(N)
LO, HI = tab.t_lo, tab.t_fwd
UP, CAP = opt.UP_AXIS, opt.ATT_CAP
TR, MODE, SIDE = opt.TORQUE_RESERVE, opt.TORQUE_MODE, opt.SIDE_RESERVE
G0 = opt.GRAVITY * opt.WEIGHT_MARGIN


def reachable(G, w, lo=LO, hi=HI):
    res = linprog(np.zeros(G.shape[1]), A_eq=G, b_eq=w, bounds=list(zip(lo, hi)), method="highs")
    return res.status == 0


def ray(G, w_dir, w_fixed, lo=LO, hi=HI):
    """largest s with  s*w_dir + w_fixed  reachable (None if not even s=0... is infeasible)"""
    n = G.shape[1]
    c = np.zeros(n + 1); c[-1] = -1.0
    A = np.hstack((G, -w_dir[:, None]))
    res = linprog(c, A_eq=A, b_eq=w_fixed, bounds=list(zip(lo, hi)) + [(0, None)], method="highs")
    return res.x[-1] if res.status == 0 else None


def perp_basis(v):
    h = np.array([1.0, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(v, h); e1 /= np.linalg.norm(e1)
    return e1, np.cross(v, e1)


def cap_dirs(k):
    """unit vectors within CAP of UP: random inside + a ring on the edge + UP itself"""
    e1, e2 = perp_basis(UP)
    out = [UP.copy()]
    for _ in range(k):
        ang = np.arccos(1 - rng.random() * (1 - np.cos(CAP))) if CAP > 0 else 0.0
        az = rng.random() * 2 * np.pi
        out.append(np.cos(ang) * UP + np.sin(ang) * (np.cos(az) * e1 + np.sin(az) * e2))
    for az in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        out.append(np.cos(CAP) * UP + np.sin(CAP) * (np.cos(az) * e1 + np.sin(az) * e2))
    return out


def cap_argmax(v):
    nv = np.linalg.norm(v)
    if nv < 1e-12:
        return UP.copy()
    psi = np.arccos(np.clip(v @ UP / nv, -1, 1))
    if psi <= CAP:
        return v / nv
    e = v - (v @ UP) * UP
    e = e / np.linalg.norm(e) if np.linalg.norm(e) > 1e-12 else perp_basis(UP)[0]
    return np.cos(CAP) * UP + np.sin(CAP) * e


def torque_vertices():
    if MODE == "all_axes":
        return [np.array([sx, sy, sz]) * TR for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    return [s * TR[i] * np.eye(3)[i] for i in range(3) for s in (-1, 1)]


def torque_argmax(nM):
    if MODE == "all_axes":
        return np.sign(nM) * TR
    i = int(np.argmax(np.abs(nM) * TR))
    return np.sign(nM[i]) * TR[i] * np.eye(3)[i]


def side_dirs(k):
    """unit vectors that are horizontal for some attitude within CAP: polar angle from UP in [90-CAP, 90+CAP]"""
    e1, e2 = perp_basis(UP)
    band = min(CAP, np.pi / 2)
    out = []
    for _ in range(k):
        pol = np.pi / 2 + (rng.random() * 2 - 1) * band
        az = rng.random() * 2 * np.pi
        out.append(np.cos(pol) * UP + np.sin(pol) * (np.cos(az) * e1 + np.sin(az) * e2))
    return out


def side_argmax(v):
    nv = np.linalg.norm(v)
    band = min(CAP, np.pi / 2)
    if nv < 1e-12:
        return perp_basis(UP)[0]
    psi = np.arccos(np.clip(v @ UP / nv, -1, 1))
    pol = np.clip(psi, np.pi / 2 - band, np.pi / 2 + band)
    e = v - (v @ UP) * UP
    e = e / np.linalg.norm(e) if np.linalg.norm(e) > 1e-12 else perp_basis(UP)[0]
    return np.cos(pol) * UP + np.sin(pol) * e


def job_points(G, mass, normals, payload=0.0, lever=np.zeros(3), side=SIDE, weight_scale=1.0, k=60):
    """Test wrenches of the job: (force part scaled by weight, fixed part).  Random points + the support point of every face."""
    pts = []
    def wrench(d, tau, sd):
        f = (mass + payload) * G0 * d * weight_scale
        m = payload * G0 * np.cross(lever, d) * weight_scale
        fixed = np.concatenate((side * sd, tau))
        return np.concatenate((f, m)), fixed
    dirs, tvs = cap_dirs(k), torque_vertices()
    sds = side_dirs(k) if side > 0 else [np.zeros(3)]
    for d in dirs:
        pts.append(wrench(d, tvs[rng.integers(len(tvs))], sds[rng.integers(len(sds))]))
    for n in normals:
        V = (mass + payload) * n[:3] + payload * np.cross(n[3:], lever)
        pts.append(wrench(cap_argmax(V), torque_argmax(n[3:]), side_argmax(n[:3]) if side > 0 else np.zeros(3)))
    return pts


def light_scales():
    """weights (as a share of mass x G0) the job must work at: the full weight, and the lightest one asked for"""
    return [1.0] + ([opt.MIN_WEIGHT_FACTOR / opt.WEIGHT_MARGIN] if opt.MIN_WEIGHT_FACTOR < 1 else [])


def ray_min(G, mass, normals, pick, k=30):
    """
    Smallest LP ray over test points.  pick(n_or_None, d, sd) -> (fixed wrench without the weight, ray direction);
    n is a face normal (support point of that face) or None (random point).  Weight along d, side force along sd.
    """
    best = np.inf
    for sc in light_scales():
        W = mass * G0 * sc
        pts = [(n, cap_argmax(n[:3]), side_argmax(n[:3]) if SIDE > 0 else np.zeros(3)) for n in normals]
        sds = side_dirs(k) if SIDE > 0 else [np.zeros(3)]
        pts += [(None, d, sds[rng.integers(len(sds))]) for d in cap_dirs(k)]
        for n, d, sd in pts:
            got = pick(n, d, sd)
            if got is None:
                continue
            fixed, direction = got
            v = ray(G, direction, fixed + np.concatenate((W * d + SIDE * sd, np.zeros(3))))
            if v is not None:
                best = min(best, v)
    return best


def designs(count):
    out, tries = [], 0
    spins = [np.array([1.0 if (i + s) % 2 == 0 else -1.0 for i in range(N)]) for s in (0, 1)]
    b = np.array(opt.design_bounds(N))
    while len(out) < count and tries < 4000:
        tries += 1
        spin = spins[tries % 2]
        pm = rng.uniform(0.118, 0.144) * opt._SEED_SCALE
        x = opt.seed_guess(spin, pm, rng.uniform(45, 65), rng.choice([-1.0, 1.0]), twist=rng.uniform(0, 6.28),
                           order=rng.permutation(N))
        x = np.clip(x + rng.normal(0, np.tile([0.01, 0.15, 0.15, 0.25, 0.3], N)), b[:, 0], b[:, 1])
        a = opt.analyze_configuration(x, spin, detail=True)
        if opt.build_faces(a["wrench_matrix"]) is not None and 0.2 < a["hover_safety_factor"] < 6 and a["hover_ok"]:
            out.append((x, spin, a))
    return out


fails = 0
def check(name, cond, detail=""):
    global fails
    fails += (not cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name} {detail}")


cfg_name = os.path.basename(os.environ.get("DRONE_OPT_CONFIG", "defaults"))
print(f"== {cfg_name}: {N} rotors, cap {np.rad2deg(CAP):.0f} deg, reserve {TR.tolist()} ({MODE}), side {SIDE} N, "
      f"limits {np.round(LO, 1).tolist()} .. {np.round(HI, 1).tolist()}")
ds = designs(6)
check("found test designs that pass the hover job", len(ds) >= 3, f"({len(ds)})")
zero_inside = bool(np.all(LO <= 0))
err_s = err_r = err_p = err_side = err_fail = err_pow = 0.0
err_faces = err_newton = err_clear = 0.0
err_agil = err_contact = err_lever = 0.0
err_tilt = n_tilt = n_agil = n_contact = 0
err_minw = n_minw = 0
optimistic = tight = 0
for x, spin, a in ds:
    G, mass = a["wrench_matrix"], a["total_mass"]
    normals, _ = opt.build_faces(G)
    # 1. the job as configured: engine says it fits -> every test wrench must be reachable
    for wf, fixed in job_points(G, mass, normals):
        optimistic += not reachable(G, wf + fixed)
    if opt.MIN_WEIGHT_FACTOR < 1:      # ... and also at the lightest weight asked for
        for wf, fixed in job_points(G, mass, normals, weight_scale=opt.MIN_WEIGHT_FACTOR):
            optimistic += not reachable(G, wf + fixed)
    mw = a["hover_min_weight"]
    if mw > 1e-6:                      # one-way motors: just above the minimum weight works, just below does not
        sc = mw / (mass * G0)
        ok_above = all(reachable(G, wf + fixed) for wf, fixed in job_points(G, mass, normals, weight_scale=sc * (1 + 1e-4)))
        ok_below = all(reachable(G, wf + fixed) for wf, fixed in job_points(G, mass, normals, weight_scale=sc * (1 - 2e-3)))
        err_minw += (not ok_above) + ok_below
        n_minw += 1
    # 2. safety factor: scale the whole job (only meaningful when zero thrust is allowed)
    if zero_inside and opt.MIN_WEIGHT_FACTOR >= 1:
        s = a["hover_safety_factor"]
        rays = [ray(G, wf + fixed, np.zeros(6)) for wf, fixed in job_points(G, mass, normals)]
        err_s = max(err_s, abs(min(rays) - s) / s)
    # 3. weakest-direction force with the reserves kept: scale only the weight piece
    r = a["hover_min_force"]
    rays = [ray(G, wf / (mass * G0), fixed) for wf, fixed in job_points(G, mass, normals)]
    rays = [v for v in rays if v is not None]
    err_r = max(err_r, abs(min(rays) - r) / r)
    # 4. payload at the configured position (moves the centre of mass)
    mp, lever = a["payload_kg"], opt.PAYLOAD_POS - a["com_vector"]
    ok_below = all(reachable(G, wf + fixed) for wf, fixed in job_points(G, mass, normals, payload=mp * (1 - 1e-4), lever=lever))
    ok_above = all(reachable(G, wf + fixed) for wf, fixed in job_points(G, mass, normals, payload=mp * (1 + 2e-3) + 1e-4, lever=lever))
    err_p += (not ok_below) + ok_above
    # 5. side force in every horizontal direction (on top of weight and torque reserve)
    sf = a["side_force_n"]
    if sf > 1e-6:
        # the side force must be available at every weight from the lightest one asked for up to the full weight
        scales = [1.0] + ([opt.MIN_WEIGHT_FACTOR] if opt.MIN_WEIGHT_FACTOR < 1 else [])
        ok_below = all(reachable(G, wf + fixed) for sc in scales
                       for wf, fixed in job_points(G, mass, normals, side=sf * (1 - 1e-4), weight_scale=sc))
        ok_above = all(reachable(G, wf + fixed) for sc in scales
                       for wf, fixed in job_points(G, mass, normals, side=sf * (1 + 2e-3), weight_scale=sc))
        err_side += (not ok_below) + ok_above
    # 6. one motor stopped: same test with that motor's limits set to zero
    mf = a["motor_failure"]
    if mf is not None and zero_inside:
        old = (CAP, TR.copy())
        CAP, TR = opt.FAIL_CAP, opt.TORQUE_RESERVE * opt.FAIL_TR_SCALE
        for kk in range(N):
            lo, hi = LO.copy(), HI.copy(); lo[kk] = hi[kk] = 0.0
            if not mf["full_control"][kk]:
                continue
            pts = job_points(G, mass / opt.WEIGHT_MARGIN * opt.FAIL_MARGIN, normals, side=0.0)
            rays = [ray(G, wf + fixed, np.zeros(6), lo, hi) for wf, fixed in pts]
            err_fail = max(err_fail, abs(min(rays) - mf["safety_factors"][kk]) / max(mf["safety_factors"][kk], 1e-3))
        CAP, TR = old
    # 7. hover power: compare with a general constrained solver on all N thrusts
    pw = a["power"]
    if pw is not None:
        w = np.concatenate((mass * opt.GRAVITY * UP, np.zeros(3)))
        PP = tab.p_pow     # 1.5 = momentum theory; PyThrust curves (version 3.4) have their own exponent and offset
        f = lambda T: float(np.sum(np.where(T >= 0, tab.k_fwd, tab.k_rev) * (T * T + 1e-9) ** (PP / 2.0)))
        best = np.inf
        for start in (pw["upright_thrusts"], np.linalg.lstsq(G, w, rcond=None)[0], np.clip(rng.normal(2, 2, N), LO, HI)):
            res = minimize(f, start, method="trust-constr", bounds=list(zip(LO, HI)),
                           constraints=[{"type": "eq", "fun": lambda T: G @ T - w, "jac": lambda T: G}],
                           options={"maxiter": 3000, "gtol": 1e-10, "xtol": 1e-12})
            if np.max(np.abs(G @ res.x - w)) < 1e-6:
                best = min(best, float(np.sum(np.where(res.x >= 0, tab.k_fwd, tab.k_rev) * np.abs(res.x) ** PP))
                           + tab.power_offset)
        err_pow = max(err_pow, abs(pw["upright"] - best) / best)
    # 8. compiled face directions = the original SVD route (same safety factor and weakest force)
    fs, ff = opt.build_faces_svd(G), opt.build_faces(G)
    for faces in (fs, ff):
        assert faces is not None
    fits = []
    for nrm, af in (fs, ff):
        hz = opt.reach(af, tab.t_fwd, tab.t_rev_eff)
        _, c, _, hr = opt.job_pieces(nrm, TR, MODE, CAP, UP, SIDE)
        fits.append(opt.fit_job(hz, c, hr, mass * G0))
    for key in ("safety_factor", "min_force"):
        err_faces = max(err_faces, abs(fits[0][key] - fits[1][key]) / max(abs(fits[0][key]), 1e-9))
    # 9. compiled hover-power solver = the original SLSQP route (never worse)
    for d in opt.hover_attitudes():
        w = np.concatenate((mass * opt.GRAVITY * d, np.zeros(3)))
        Tn, Pn = opt.min_power_split(G, w, LO, HI, tab.k_fwd, tab.k_rev, p_pow=tab.p_pow, offset=tab.power_offset)
        Ts, Ps = opt.min_power_split(G, w, LO, HI, tab.k_fwd, tab.k_rev, solver="slsqp", p_pow=tab.p_pow,
                                     offset=tab.power_offset)
        if (Tn is None) != (Ts is None):
            err_newton = max(err_newton, 1.0)
        elif Tn is not None:
            err_newton = max(err_newton, (Pn - Ps) / Ps)
    # 10. refined clearance never above the true gap (closest points found by long alternating projection)
    r_, u_ = opt.get_vectors(x)
    pp = r_ + tab.offset_prop * u_
    for i in range(N):
        for j in range(i + 1, N):
            est = opt.hw_clearance(pp[:, i], u_[:, i], tab.R_prop[i], tab.H_prop[i], pp[:, j], u_[:, j], tab.R_prop[j], tab.H_prop[j],
                                   1.0, 1e9, opt.REFINE_STEPS)
            p1 = pp[:, i].copy()
            for _ in range(2000):
                q = opt.closest_point_on_cylinder(p1, pp[:, j], u_[:, j], tab.R_prop[j], tab.H_prop[j])
                p1 = opt.closest_point_on_cylinder(q, pp[:, i], u_[:, i], tab.R_prop[i], tab.H_prop[i])
            true = float(np.linalg.norm(q - p1))
            if true > 1e-6:
                err_clear = max(err_clear, est - true)

    # 11-13: version 3.3 goals.  CAP is changed for the tilt test, so these run last for each design.
    normals, af = opt.build_faces(G)
    hz = opt.reach(af, tab.t_fwd, tab.t_rev_eff)
    _, c_, ht_, hr_ = opt.job_pieces(normals, TR, MODE, CAP, UP, SIDE)
    wl = None if opt.MIN_WEIGHT_FACTOR >= 1 else mass * opt.GRAVITY * opt.MIN_WEIGHT_FACTOR
    # 11. agility: angular acceleration alpha about every axis (torque J alpha) in place of the torque reserve
    J = a["inertia_tensor"]
    al = a["agility_rad_s2"]
    if al is not None and al > 1e-6:
        def pick_agility(n, d, sd):
            if n is None:
                e = rng.normal(size=3)
            else:
                e = J @ n[3:]
                if np.linalg.norm(e) < 1e-12:
                    return None
            e = e / np.linalg.norm(e)
            return np.zeros(6), np.concatenate((np.zeros(3), J @ e))
        lp = ray_min(G, mass, normals, pick_agility)
        err_agil = max(err_agil, abs(lp - al) / al)
        n_agil += 1
    # 12. contact force at the configured point, and at an off-centre point through the function itself
    def contact_err(F, point, direction):
        wc = np.concatenate((direction, np.cross(point - a["com_vector"], direction)))
        pick = lambda n, d, sd: (np.concatenate((np.zeros(3), torque_argmax(n[3:]) if n is not None
                                                 else torque_vertices()[rng.integers(len(torque_vertices()))])), wc)
        return abs(ray_min(G, mass, normals, pick) - F) / max(F, 1e-3)
    F = a["contact_force_n"]
    if F is not None and F > 1e-6:
        err_contact = max(err_contact, contact_err(F, opt.CONTACT_POS, opt.CONTACT_DIR))
        n_contact += 1
    p_tool, d_tool = np.array([0.25, 0.05, -0.10]), np.array([1.0, 0.3, -0.2]) / np.linalg.norm([1.0, 0.3, -0.2])
    wc = np.concatenate((d_tool, np.cross(p_tool - a["com_vector"], d_tool)))
    F2 = opt.max_contact_force(normals, hz, c_, hr_, mass * G0, wc, wl)
    if F2 > 1e-6:
        err_lever = max(err_lever, contact_err(F2, p_tool, d_tool))
    # 13. tilt range (upright jobs): the job fits just inside it and fails just outside
    th = a["tilt_range_rad"]
    if th is not None and 1e-3 < th < np.pi - 1e-3:
        cap0 = CAP
        CAP = th * (1 - 1e-5)
        inside = all(reachable(G, wf + fixed) for sc in light_scales()
                     for wf, fixed in job_points(G, mass, normals, weight_scale=sc))
        CAP = th * (1 + 1e-3)
        outside = all(reachable(G, wf + fixed) for sc in light_scales()
                      for wf, fixed in job_points(G, mass, normals, weight_scale=sc))
        CAP = cap0
        err_tilt += (not inside) + outside
        n_tilt += 1

check("no test wrench of a passing job is unreachable", optimistic == 0, f"({optimistic} unreachable)")
if n_minw:
    check("minimum weight (one-way motors): works just above, fails just below", err_minw == 0, f"({n_minw} designs)")
if zero_inside and opt.MIN_WEIGHT_FACTOR >= 1:
    check("safety factor = LP ray shooting", err_s < 1e-6, f"(max rel. error {err_s:.1e})")
check("weakest-direction force = LP ray shooting", err_r < 1e-6, f"(max rel. error {err_r:.1e})")
check("payload capacity: fits just below, fails just above", err_p == 0)
check("side force: fits just below, fails just above", err_side == 0)
if ds and ds[0][2]["motor_failure"] is not None and zero_inside:
    check("one-motor-out safety factors = LP ray shooting", err_fail < 1e-6, f"(max rel. error {err_fail:.1e})")
check("hover power = general convex solver", err_pow < 2e-3, f"(max rel. error {err_pow:.1e})")
check("compiled face directions = SVD face directions", err_faces < 1e-9, f"(max rel. difference {err_faces:.1e})")
check("compiled power solver matches SLSQP (never more than 1e-6 worse)", err_newton < 1e-6, f"(max rel. excess {err_newton:.1e})")
if n_agil:
    check("agility (angular acceleration about every axis) = LP ray shooting", err_agil < 1e-6,
          f"(max rel. error {err_agil:.1e}, {n_agil} designs)")
if n_contact:
    check("contact force at goal.contact_point = LP ray shooting", err_contact < 1e-6, f"(max rel. error {err_contact:.1e})")
check("contact force at an off-centre tool point = LP ray shooting", err_lever < 1e-6, f"(max rel. error {err_lever:.1e})")
if n_tilt:
    check("tilt range: job fits just inside, fails just outside", err_tilt == 0, f"({n_tilt} designs)")
check("refined prop-prop clearance never above the true gap", err_clear < 1e-7, f"(largest excess {err_clear:.1e} m)")
sys.exit(1 if fails else 0)
