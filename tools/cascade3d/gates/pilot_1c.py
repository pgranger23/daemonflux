"""C2 and C3 of phase 1c (reported): the granularity floor against the cap radius
with a control from two disjoint table sets, and the tangent chains in both branch
conventions.  ``$N3/c2/solver/stageA/PHASE_1C_PLAN.md``.

Usage::

    taskset -c C /usr/bin/time -v -o T $PY gates/pilot_1c.py set NAME OUTDIR
        NAME: r2, r4, r6 (grid A, raw), r4_A1 (the rows of grid B not in A)
    $PY gates/pilot_1c.py analyse OUTDIR
    taskset -c C /usr/bin/time -v -o T $PY gates/pilot_1c.py branch OUTDIR
"""

import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import pilot_g211 as P  # noqa: E402

NQ = 8
OFF4 = ("E", "W", "N", "S")


def cpu():
    t = os.times()
    return t.user + t.system


def c2_members():
    tr, ho = [], []
    for c in (0.0, 0.3):
        for phi in range(0, 360, 60):
            for h in (0.0, 1.0, 2.0, 3.0):
                for o in (None,) + OFF4:
                    tr.append((c, float(phi), h, o, 0.0 if o is None else 25.0))
    for h in (0.0, 1.0, 2.0, 3.0):
        for o in (None,) + OFF4:
            tr.append((1.0, 0.0, h, o, 0.0 if o is None else 25.0))
    for c in (0.05, 0.2):
        for phi in (30.0, 270.0):
            for h in (0.5, 2.5):
                ho.append((c, phi, h, None, 0.0))
                for L in (12.5, 25.0):
                    for o in OFF4:
                        ho.append((c, phi, h, o, L))
    return tr, ho


def grid_of(name):
    import boundary as B
    import family as F

    if name == "r4_A1":
        return F.RectGrid(np.arange(-10.0, 10.0 + 1e-9, 5.0),
                          np.arange(-8.75, 8.75 + 1e-9, 2.5))
    return B.LocationGrid((5.0, 2.5), 10.0)


def curve(Vt, s_ok, Y, rmax=200):
    rmax = min(rmax, Vt.shape[0])
    C = Y @ Vt[:rmax].T
    R = Y.copy()
    w = [float(np.abs(R).max())]
    for r in range(rmax):
        R -= np.outer(C[:, r], Vt[r])
        w.append(float(np.abs(R).max()))
    return w


def first(v, tol):
    for r, x in enumerate(v):
        if x <= tol:
            return r
    return None


def cmd_set(name, out):
    import boundary as B

    path = os.path.join(out, f"c2_{name}.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    radius = {"r2": 2.0, "r4": 4.0, "r6": 6.0, "r4_A1": 4.0}[name]
    cx = P.Ctx()
    g = grid_of(name)
    Fst = P.stack(P.forb_tables(B, g), g)
    tr, ho = c2_members()
    t0 = cpu()
    X = np.stack([cx.vec(cx.F.member_many(*m, Fst, g, cx.nodes, radius_deg=radius,
                                          n_quad=NQ)) for m in tr])
    t1 = cpu()
    Y = np.stack([cx.vec(cx.F.member_many(*m, Fst, g, cx.nodes, radius_deg=radius,
                                          n_quad=NQ)) for m in ho])
    per = (cpu() - t0) / (len(tr) + len(ho))
    _u, s, Vt = np.linalg.svd(X, full_matrices=False)
    w = curve(Vt, s, Y)
    res = {"set": name, "radius": radius, "n_quad": NQ, "n_train": len(tr),
           "n_held": len(ho), "member_cpu_s": per, "train_cpu_s": t1 - t0,
           "sv": (s / s[0]).tolist(), "worst_entry": w,
           "floor_r200": w[min(200, len(w) - 1)], "min_worst": min(w),
           "r_3e-3": first(w, 3e-3), "r_1e-3": first(w, 1e-3)}
    np.savez(path, X=X.astype(np.float32), Y=Y.astype(np.float32),
             res=json.dumps(res))
    print(json.dumps({k: res[k] for k in ("set", "member_cpu_s", "floor_r200",
                                          "min_worst", "r_3e-3", "r_1e-3")}))


def cmd_analyse(out):
    js = os.path.join(out, "c2_analyse.json")
    if os.path.exists(js):
        raise SystemExit(f"{js} exists")
    d = {n: np.load(os.path.join(out, f"c2_{n}.npz")) for n in
         ("r2", "r4", "r6", "r4_A1")}
    res = {n: json.loads(str(v["res"])) for n, v in d.items()}
    X0, Y0 = d["r4"]["X"].astype(float), d["r4"]["Y"].astype(float)
    X1, Y1 = d["r4_A1"]["X"].astype(float), d["r4_A1"]["Y"].astype(float)
    _u, s0, V0 = np.linalg.svd(X0, full_matrices=False)
    _u, s1, V1 = np.linalg.svd(X1, full_matrices=False)
    cross = {"A1_basis_A0_held": curve(V1, s1, Y0),
             "A0_basis_A1_held": curve(V0, s0, Y1),
             "A0_self": res["r4"]["worst_entry"],
             "A1_self": res["r4_A1"]["worst_entry"]}
    # the difference of the two sets for the same member (granularity + location)
    diff_train = float(np.abs(X0 - X1).max())
    diff_held = float(np.abs(Y0 - Y1).max())
    out_res = {"sets": {n: {k: r[k] for k in ("radius", "floor_r200", "min_worst",
                                               "r_3e-3", "r_1e-3", "member_cpu_s")}
                        for n, r in res.items()},
               "worst_at_r": {n: {str(k): r["worst_entry"][k] for k in
                                  (0, 1, 3, 6, 10, 15, 20, 30, 50, 100, 150, 200)
                                  if k < len(r["worst_entry"])}
                              for n, r in res.items()},
               "sv_at_r": {n: {str(k): r["sv"][k] for k in (1, 3, 10, 20, 50, 100, 200)
                               if k < len(r["sv"])} for n, r in res.items()},
               "cross": {k: {str(r): v[r] for r in (0, 1, 3, 6, 10, 15, 20, 30, 50,
                                                    100, 150, 200) if r < len(v)}
                         for k, v in cross.items()},
               "cross_r_3e-3": {k: first(v, 3e-3) for k, v in cross.items()},
               "cross_min": {k: min(v) for k, v in cross.items()},
               "same_member_two_sets_max_entry": {"train": diff_train,
                                                  "held": diff_held}}
    with open(js, "w") as fh:
        json.dump(out_res, fh, indent=1)
    print(json.dumps(out_res, indent=1))


def cmd_branch(out):
    import boundary as B

    js = os.path.join(out, "c3_branch.json")
    if os.path.exists(js):
        raise SystemExit(f"{js} exists")
    c0 = cpu()
    cx = P.Ctx()
    g = B.LocationGrid(2.5, 10.0)
    Fs = cx.F.smooth_tables(P.forb_tables(B, g), g)
    Fst = P.stack(Fs, g)
    tr, ho = P.t2_members()
    import family as FM

    def ok(m):
        try:
            FM.offset_point(B.pos_from_xy(0.0, 0.0)[0], m[2], m[1], m[0], m[3], m[4])
            return True
        except ValueError:
            return False

    tr = [m for m in tr if ok(m)]
    ho = [m for m in ho if ok(m)]
    V = {}
    for mode in ("in", "out"):
        V[mode] = (np.stack([cx.vec(cx.F.member_many(*m, Fst, g, cx.nodes,
                                                     radius_deg=P.RADIUS,
                                                     n_quad=P.NQUAD, az_interp=True,
                                                     tangent=mode)) for m in tr]),
                   np.stack([cx.vec(cx.F.member_many(*m, Fst, g, cx.nodes,
                                                     radius_deg=P.RADIUS,
                                                     n_quad=P.NQUAD, az_interp=True,
                                                     tangent=mode)) for m in ho]))
    res = {"n_train": len(tr), "n_held": len(ho)}
    for name, (X, Y) in (("in", V["in"]), ("out", V["out"]),
                         ("union", (np.concatenate([V["in"][0], V["out"][0]]),
                                    np.concatenate([V["in"][1], V["out"][1]])))):
        _u, s, Vt = np.linalg.svd(X, full_matrices=False)
        w = curve(Vt, s, Y)
        res[name] = {"r_1e-3": first(w, 1e-3), "r_3e-3": first(w, 3e-3),
                     "worst_at_r": {str(k): w[k] for k in (0, 6, 10, 15, 20, 25, 30,
                                                          40, 50, 100, 200)
                                    if k < len(w)},
                     "sv_at_r": {str(k): float(s[k] / s[0]) for k in (1, 3, 10, 20,
                                                                    30, 50)}}
    t2 = json.load(open(os.path.join(P.S, "stageA", "pilot", "t2.json")))
    res["tables_convention_T2_control"] = {"r_1e-3": t2["control"]["r_entry_1e-3"],
                                           "r_3e-3": t2["control"]["r_entry_3e-3"]}
    res["cpu_s"] = cpu() - c0
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


def main():
    a = sys.argv[1:]
    os.makedirs(a[-1], exist_ok=True)
    if a[0] == "set":
        return cmd_set(a[1], a[2])
    if a[0] == "analyse":
        return cmd_analyse(a[1])
    if a[0] == "branch":
        return cmd_branch(a[1])
    raise SystemExit("set | analyse | branch")


if __name__ == "__main__":
    main()
