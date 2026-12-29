"""
The body attitude in which a drone hovers with the least power (version 3.9), for opt.py and autosize.py.

A drone that can hover at any angle still spends its time on the side that costs least.  Finding it means choosing the thrust
direction d (body frame) and the thrusts T together:

    least sum_i k_i |T_i|^p_i   with   |force(T)| = weight,   torque(T) = 0,   thrust limits,   d within the allowed tilt

1. A cheap guess of the power in 300 directions finds the promising valleys.
2. From the best few, repeat: ask for the weight along d only, let the force lean sideways if that is cheaper (a convex
   problem), and turn d to where the force went.  Each step can only lower the power, so it ends at the bottom of the valley.
"""
import numpy as np

GUESSES = 300
PASSES = 1
STARTS = 3


def spread_directions(count):
    """Evenly spread unit vectors (golden spiral), one per row."""
    i = np.arange(count)
    z = 1.0 - (2.0 * i + 1.0) / count
    turn = i * np.pi * (3.0 - np.sqrt(5.0))
    s = np.sqrt(1.0 - z * z)
    return np.column_stack((s * np.cos(turn), s * np.sin(turn), z))


_DIRS = spread_directions(GUESSES)


def _clip_to_cap(d, up, cap):
    """The nearest direction within cap of up."""
    c = float(np.clip(d @ up, -1.0, 1.0))
    if cap >= np.pi - 1e-9 or c >= np.cos(cap):
        return d, False
    side = d - c * up
    n = np.linalg.norm(side)
    if n < 1e-9:
        side = np.cross(up, [1.0, 0.0, 0.0] if abs(up[0]) < 0.9 else [0.0, 1.0, 0.0])
        n = np.linalg.norm(side)
    return np.cos(cap) * up + np.sin(cap) * side / n, True


def best_attitude(solve, G, weight, k_fwd, k_rev, p, t_lo, t_hi, up, cap, moment=None, extra=(), starts=STARTS):
    """
    solve(A, b) -> (T, watts): the cheapest thrusts with A T = b inside the limits, T = None if there are none.
    G: 6 x N (force and torque per newton of each rotor).  moment: 3 x 3 matrix M, the torque M F has to be balanced when the
    rotors push with F (a payload away from the centre of mass); None = no torque.
    extra: directions to try as they are, too.  Returns (watts, direction, T), or None if no allowed direction works.
    """
    GF = G[:3]
    GT = G[3:] if moment is None else G[3:] - moment @ GF
    A = np.vstack((GF, GT))
    dirs = _DIRS[_DIRS @ up >= np.cos(cap) - 1e-12] if cap < np.pi - 1e-9 else _DIRS
    if len(extra):
        dirs = np.vstack((np.asarray(extra, dtype=float), dirs))

    # 1. the guess: least-squares thrusts, leaned towards low power, with a steep price for leaving the thrust limits
    T = weight * dirs @ np.linalg.pinv(A)[:, :3].T
    floor = 0.05 * weight / G.shape[1]
    for _ in range(PASSES):              # least squares, weighted so that it leans towards the least power
        k = np.where(T >= 0.0, k_fwd, k_rev)
        ease = np.maximum(np.abs(T), floor) ** (2.0 - p) / k                         # directions x rotors
        AD = ease[:, None, :] * A
        T = np.einsum("dir,di->dr", AD, np.linalg.solve(AD @ A.T, weight * np.hstack((dirs, np.zeros_like(dirs)))[:, :, None])[:, :, 0])
    out = np.maximum(T - t_hi, 0.0) + np.maximum(t_lo - T, 0.0)
    guess = np.sum(np.where(T >= 0.0, k_fwd, k_rev) * (np.abs(T) + 3.0 * out) ** p, axis=1)
    picked = []
    for i in np.argsort(guess, kind="stable"):
        if all(dirs[i] @ dirs[j] < 0.85 for j in picked):         # one start per valley (about 32 deg apart)
            picked.append(i)
            if len(picked) >= starts:
                break

    def exact(d):
        T, watts = solve(A, np.concatenate((weight * d, np.zeros(3))))
        return None if T is None else (float(watts), d, T)

    # 2. down the valley
    best = None
    for i in picked:
        d, here = dirs[i], None
        for _ in range(60):
            T, watts = solve(np.vstack((d @ GF, GT)), np.array([weight, 0.0, 0.0, 0.0]))
            if T is None:
                break
            F = GF @ T
            new, clipped = _clip_to_cap(F / np.linalg.norm(F), up, cap)
            turned = float(np.linalg.norm(new - d))
            d = new
            if turned < 1e-6:
                break
            if best is not None and abs(d @ best[1]) > 1.0 - 1e-6 and d @ best[1] > 0.0:      # the same valley again
                break
        here = exact(d)
        if here is not None and (best is None or here[0] < best[0]):
            best = here
    for d in extra:                                               # never worse than the directions given
        here = exact(np.asarray(d, dtype=float))
        if here is not None and (best is None or here[0] < best[0]):
            best = here
    return best
