"""Scores a fixed set of designs with one optimizer module and pickles every number (used by compare_legacy.py)."""
import sys, pickle, importlib.util
import numpy as np

mod_path, out_path, n_random = sys.argv[1], sys.argv[2], int(sys.argv[3])
detail = len(sys.argv) > 4 and sys.argv[4] == "detail"     # also the report-only numbers (hover power, payload, ...)
import os, importlib
sys.argv = [mod_path]
sys.path.insert(0, os.path.dirname(mod_path))
opt = importlib.import_module(os.path.splitext(os.path.basename(mod_path))[0])

N = opt.N
rng = np.random.default_rng(12345)
bounds = []
for _ in range(N):
    bounds.extend([(opt.RADIUS_MIN, opt.BOUND), (-np.pi, np.pi), (0.0, np.pi), (0.0, np.pi), (-np.pi, np.pi)])
b = np.array(bounds)
spins = []
for k in range(4):
    s = np.full(N, -1.0)
    s[rng.permutation(N)[: N // 2]] = 1.0
    spins.append(s)

designs = []
for k in range(n_random):                       # fully random designs (mostly infeasible)
    designs.append((b[:, 0] + rng.random(5 * N) * (b[:, 1] - b[:, 0]), spins[k % 4]))
sigma = np.tile([0.005 * opt._SEED_SCALE, 0.07, 0.07, 0.12, 0.15], N)
for k in range(n_random):                       # noisy seeds (many feasible)
    pm, td, sw = opt.SEED_CONFIGS[k % len(opt.SEED_CONFIGS)]
    base = opt.seed_guess(spins[k % 4], pm, td, sw)
    scale = 0.0 if k < len(opt.SEED_CONFIGS) else (0.2 if k % 2 else 1.0)
    designs.append((np.clip(base + rng.normal(0.0, sigma * scale), b[:, 0], b[:, 1]), spins[k % 4]))

rows = []
for x, s in designs:
    a = opt.analyze_configuration(x, s, detail=detail)
    row = {"objective": opt.objective_function(x, s),
           **{k: (np.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in a.items()}}
    pw = a.get("power")
    if isinstance(pw, dict):                     # dicts are skipped by the comparison: flatten the power numbers
        for k in ("upright", "mean", "best", "worst", "flight_time_min"):
            row["power_" + k] = pw.get(k)
        row["power_thrusts"] = None if pw.get("upright_thrusts") is None else np.asarray(pw["upright_thrusts"])
    rows.append(row)
with open(out_path, "wb") as fh:
    pickle.dump(rows, fh)
print(f"{mod_path}: {len(rows)} designs, {sum(bool(r['is_feasible']) for r in rows)} feasible")
