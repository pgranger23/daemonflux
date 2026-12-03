"""The lattice of members with offsets (stage B, order R1; ``stageB/PHASE_B5_PLAN.md``).

For G2.4(c1): the projections on the registered basis (first 61 vectors) of the
members m(c, phi, h, o, L) with o in E, W, N, S, up, down and L = 25 km, at the
registered (s, phi) of the lattice and the 12 altitudes of the coarse layers; c from
s as in ``family_b.cmd_lattice``.  A move "down the line" that would put the
attachment below the ground takes the largest L' (bisection to 0.01 km) that keeps
the moved point at h >= 0; L' is stored beside the coefficients.

Usage::

    taskset -c 8 $PY tools/cascade3d/lattice_offset.py build OUT --part k --nparts N
"""

import argparse
import glob
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "gates"))

import family_b as FB  # noqa: E402

DIRS = ("E", "W", "N", "S", "up", "down")
L_KM = 25.0


def coarse_h():
    import assemble_local as AL

    return np.asarray(AL.layer_mids("coarse"), float)


def points(L=L_KM):
    """[(dir index, i, j, k)] interleaved over the directions."""
    s, phi, _h = FB.lattice_nodes(1)
    h = coarse_h()
    base = [(i, j, k) for k in range(h.size) for j in range(phi.size)
            for i in range(s.size)]
    return [(d, *p) for p in base for d in range(len(DIRS))], s, phi, h


def feasible_L(c, phi, h, o, L, tol=0.01):
    """L itself if the moved point stays above the ground, else the largest such
    offset (bisection)."""
    import boundary as B
    import family as F

    rh = B.pos_from_xy(0.0, 0.0)[0]

    def ok(x):
        try:
            F.offset_point(rh, h, phi, c, o, x)
            return True
        except ValueError:
            return False
    if ok(L):
        return L
    lo, hi = 0.0, L
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def cmd_build(a):
    import boundary as B
    import g2_7

    path = os.path.join(a.out, f"lattice_off_part{a.part:02d}of{a.nparts:02d}.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    c0 = FB.cpu()
    _ry, ks, _sha = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    bz = np.load(os.path.join(a.out, "basis.npz"))
    basis = bz["basis"][:FB.N_FMODES]
    pts, s, phi, h = points()
    mine = pts[a.part::a.nparts]
    grid = FB.grid_a()
    Fst, _p = FB.forb_stack(grid)
    nodes = B.line_nodes()
    U = np.zeros((len(mine), basis.shape[0]))
    Lused = np.zeros(len(mine))
    for q, (d, i, j, k) in enumerate(mine):
        al = s[i] * FB.alpha_of_c(0.0, h[k])
        c = FB.c_of_alpha(al, h[k]) if h[k] > 0 else 1.0
        o = DIRS[d]
        L = feasible_L(c, float(phi[j]), float(h[k]), o, L_KM)
        Lused[q] = L
        m = (c, float(phi[j]), float(h[k]), o, L) if L > 0 else \
            (c, float(phi[j]), float(h[k]), None, 0.0)
        U[q] = basis @ FB.vec(FB.member(m, Fst, grid, nodes), W1, b0)
    np.savez(path, U=U, idx=np.array(mine), L_used=Lused, s=s, phi=phi, h=h,
             dirs=np.array(DIRS), L=np.asarray(L_KM), cpu_s=np.asarray(FB.cpu() - c0))
    print(f"{path}: {len(mine)} points, {int((Lused < L_KM).sum())} below the "
          f"ground at 25 km, {FB.cpu() - c0:.0f} core-s")


def load(out, base="setting"):
    """{dir: (s, phi, h, U)} and {dir: L_used (s, phi, h)}; U in the setting (as
    ``family_b.load_lattice``) unless base="member"."""
    s = phi = h = None
    U = Lu = None
    for p in sorted(glob.glob(os.path.join(out, "lattice_off_part*.npz"))):
        d = np.load(p)
        if U is None:
            s, phi, h = d["s"], d["phi"], d["h"]
            U = np.full((len(DIRS), s.size, phi.size, h.size, d["U"].shape[1]),
                        np.nan)
            Lu = np.full((len(DIRS), s.size, phi.size, h.size), np.nan)
        for (dd, i, j, k), u, L in zip(d["idx"], d["U"], d["L_used"]):
            U[dd, i, j, k] = u
            Lu[dd, i, j, k] = L
    if U is None or not np.all(np.isfinite(U)):
        raise SystemExit(f"offset lattice incomplete in {out}")
    if base == "setting":
        bz = np.load(os.path.join(out, "basis.npz"))
        U = U + (bz["p_v0"] - bz["p_m00"])[:U.shape[-1]]
    return ({o: (s, phi, h, U[q]) for q, o in enumerate(DIRS)},
            {o: Lu[q] for q, o in enumerate(DIRS)})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build",))
    ap.add_argument("out")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args(argv)
    return cmd_build(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
