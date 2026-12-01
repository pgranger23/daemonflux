"""T2 and T3 of phase 1b: pilot of G2.11 on ``sky/`` and the outer spacing.

``$N3/c2/solver/stageA/PHASE_1B_PLAN.md``, T2 and T3 (reported).  Members in
forbidden-share space (``family.member_many``); the registered measure from the C2
deficit (``family.member_vector``); the T1 measure from ``kmeasure.KMeasure``.

Usage::

    taskset -c 8-15 /usr/bin/time -v -o T $PY gates/pilot_g211.py t2 OUTDIR
    taskset -c 8-15 /usr/bin/time -v -o T $PY gates/pilot_g211.py t3 OUTDIR
    $PY gates/pilot_g211.py time OUTDIR      # unit cost of a member, no output
"""

import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
S = os.path.join(N3, "c2", "solver")
SKY = os.path.join(S, "sky")
RADIUS = 2.0
NQUAD = 4
OFFS = ("E", "W", "N", "S", "up", "down")


def cpu():
    t = os.times()
    return t.user + t.system


def forb_tables(B, grid):
    F = {}
    for p in range(grid.n):
        t = B.SkyTable.load(B.table_path(SKY, (grid.x[p], grid.y[p]), 0.0))
        grid.check_table(t, p)
        if np.any(np.asarray(t.never)):
            raise SystemExit("a table has lines that never reach the sphere")
        F[p] = 1.0 - np.asarray(t.allowed, float)
    return F


def stack(F, grid):
    return np.stack([F[p] for p in range(grid.n)])


def t2_members():
    tr, ho = [], []
    for c in (0.0, 0.1, 0.3):
        for phi in range(0, 360, 60):
            for h in (0.0, 3.0, 6.0, 9.0, 12.0):
                for o in (None,) + OFFS:
                    if h == 0.0 and o == "down":
                        continue
                    tr.append((c, float(phi), h, o, 0.0 if o is None else 25.0))
    for h in (0.0, 3.0, 6.0, 9.0, 12.0):
        for o in (None,) + OFFS:
            if h == 0.0 and o == "down":
                continue
            tr.append((1.0, 0.0, h, o, 0.0 if o is None else 25.0))
    for c in (0.05, 0.2):
        for phi in (30.0, 150.0, 270.0):
            for h in (1.5, 4.5, 7.5, 10.5):
                ho.append((c, phi, h, None, 0.0))
                for L in (12.5, 25.0):
                    for o in OFFS:
                        ho.append((c, phi, h, o, L))
    return tr, ho


class Ctx:
    def __init__(self):
        import assemble3d as A3
        import boundary as B
        import family as F
        import g2_7
        import kernelset as K
        import kmeasure as KM

        self.B, self.F = B, F
        ks = K.KernelSet.load(g2_7.KS_PATH)
        _i, b0 = A3.b0_rows(ks)
        self.b0 = np.asarray(b0, float)
        gw = B.GroupWeights(ks.e_bins, model="GSFG:GH")
        self.Wc2 = self.b0[:, :, None] * gw.C                   # (2, nE, nr)
        self.nodes = B.line_nodes()
        self.km = KM.KMeasure()
        cb = np.load(os.path.join(S, "caps_M8/cap10_B/cells_M8.npz"))
        self.Kref = cb["phi_cut"] / cb["phi_0"][..., None]

    def vec(self, f):
        D = np.einsum("ijr,xkr->ijkx", f, self.Wc2)
        return self.F.member_vector(D, self.b0)

    def member(self, m, Fst, grid, az_interp=False):
        c, phi, h, o, L = m
        return self.F.member_many(c, phi, h, o, L, Fst, grid, self.nodes,
                                  radius_deg=RADIUS, n_quad=NQUAD,
                                  az_interp=az_interp)


def rank_scan(cx, Ftr, Fho, rmax=200):
    X = np.stack([cx.vec(f) for f in Ftr])
    Yh = np.stack([cx.vec(f) for f in Fho])
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    rmax = min(rmax, s.size)
    C = Yh @ Vt[:rmax].T
    R = Yh.copy()
    worst = [float(np.abs(R).max())]
    for r in range(rmax):
        R -= np.outer(C[:, r], Vt[r])
        worst.append(float(np.abs(R).max()))
    # T1 measure: modes carried to forbidden-share space
    Phi = np.einsum("ij,i...->j...", U[:, :rmax] / s[:rmax], Ftr)
    Kh = cx.km.dK(Fho).reshape(len(Fho), -1)
    KP = cx.km.dK(Phi).reshape(rmax, -1)
    Kref = cx.Kref.ravel()
    RK = Kh.copy()
    wk = [float(np.abs(RK).max())]
    wkr = [float(np.max(np.abs(RK) / Kref))]
    for r in range(rmax):
        RK -= np.outer(C[:, r], KP[r])
        wk.append(float(np.abs(RK).max()))
        wkr.append(float(np.max(np.abs(RK) / Kref)))

    def first(v, tol):
        for r, x in enumerate(v):
            if x <= tol:
                return r
        return None

    return {"sv": (s / s[0]).tolist(), "worst_entry": worst, "worst_dK": wk,
            "worst_dK_rel": wkr, "r_entry_1e-3": first(worst, 1e-3),
            "r_entry_3e-3": first(worst, 3e-3), "r_K_1e-3": first(wk, 1e-3),
            "r_K_5e-3": first(wk, 5e-3), "dim": int(X.shape[1]),
            "n_train": len(Ftr), "n_held": len(Fho),
            "held_dK_max": float(np.abs(Kh).max())}


def cmd_t2(out):
    import boundary as B

    cx = Ctx()
    g = B.LocationGrid(2.5, 10.0)
    Fr = forb_tables(B, g)
    tr, ho = t2_members()
    # members whose moved point lies below the ground are left out (plan,
    # correction 1)
    import family as FM

    def above_ground(m):
        c, phi, h, o, L = m
        try:
            FM.offset_point(B.pos_from_xy(0.0, 0.0)[0], h, phi, c, o, L)
            return True
        except ValueError:
            return False

    left = [m for m in tr + ho if not above_ground(m)]
    tr = [m for m in tr if above_ground(m)]
    ho = [m for m in ho if above_ground(m)]
    res = {"members": {"train": tr, "held": ho, "left_out": left}}
    t0 = cpu()
    for name, Fd, azi in (("raw", Fr, False),
                          ("control", cx.F.smooth_tables(Fr, g), True)):
        Fst = stack(Fd, g)
        Ftr = np.stack([cx.member(m, Fst, g, azi) for m in tr])
        Fho = np.stack([cx.member(m, Fst, g, azi) for m in ho])
        res[name + "_counts"] = [len(tr), len(ho)]
        res[name] = rank_scan(cx, Ftr, Fho)
        res[name]["member_cpu_s"] = cpu() - t0
        print(name, {k: res[name][k] for k in ("r_entry_1e-3", "r_entry_3e-3",
                                               "r_K_1e-3", "r_K_5e-3")}, flush=True)
        t0 = cpu()
    return res


def cmd_t3(out):
    import boundary as B

    cx = Ctx()
    grids = {"2.5x2.5": B.LocationGrid(2.5, 10.0), "5x2.5": B.LocationGrid(
        (5.0, 2.5), 10.0), "5x5": B.LocationGrid(5.0, 10.0),
        "5x1.25": B.LocationGrid((5.0, 1.25), 10.0)}
    Fst = {k: stack(forb_tables(B, g), g) for k, g in grids.items()}
    mem = [(c, float(phi), h, None, 0.0) for c in (0.0, 0.1, 0.3)
           for phi in range(0, 360, 30) for h in (3.0, 6.0, 9.0, 12.0)]
    M = {k: np.stack([cx.member(m, Fst[k], grids[k]) for m in mem]) for k in grids}
    pairs = (("y 5 vs 2.5 (x 5)", "5x5", "5x2.5"),
             ("x 5 vs 2.5 (y 2.5)", "5x2.5", "2.5x2.5"),
             ("y 2.5 vs 1.25 (x 5)", "5x2.5", "5x1.25"))
    res = {"members": mem}
    sp = ("nue", "antinue", "numu", "antinumu")
    for lab, a, b in pairs:
        d = M[a] - M[b]
        dK = cx.km.dK(d)                                   # (n, 4, 10, 10, 12)
        rel = np.abs(dK) / cx.Kref[None]
        i = np.unravel_index(np.argmax(rel), rel.shape)
        ent = np.array([np.abs(cx.vec(x)).max() for x in d])
        res[lab] = {"max_abs_dK": float(np.abs(dK).max()),
                    "max_rel": float(rel[i]),
                    "at": {"member": mem[i[0]], "species": sp[i[1]], "band": int(i[2]),
                           "row": int(i[3]), "az": int(i[4])},
                    "max_rel_per_h": {str(h): float(rel[[j for j, m in enumerate(mem)
                                                         if m[2] == h]].max())
                                      for h in (3.0, 6.0, 9.0, 12.0)},
                    "max_entry_registered": float(ent.max())}
        print(lab, res[lab]["max_rel"], res[lab]["at"], flush=True)
    return res


def cmd_time():
    import boundary as B

    cx = Ctx()
    g = B.LocationGrid(2.5, 10.0)
    Fst = stack(forb_tables(B, g), g)
    t = cpu()
    for m in ((0.0, 30.0, 9.0, "up", 25.0), (0.3, 200.0, 6.0, None, 0.0)):
        cx.member(m, Fst, g)
    print(json.dumps({"member_cpu_s": (cpu() - t) / 2, "n_points": 2 * NQUAD ** 2}))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0]
    if cmd == "time":
        return cmd_time()
    out = argv[1]
    os.makedirs(out, exist_ok=True)
    js = os.path.join(out, f"{cmd}.json")
    if os.path.exists(js):
        raise SystemExit(f"{js} exists")
    c0, w0 = cpu(), time.time()
    res = {"t2": cmd_t2, "t3": cmd_t3}[cmd](out)
    res["cost"] = {"cpu_s": cpu() - c0, "wall_s": time.time() - w0}
    res["command"] = " ".join(sys.argv)
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
