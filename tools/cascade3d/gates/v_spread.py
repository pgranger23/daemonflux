"""Item V of phase 1i (reported, not gated): the spread of the cell response over the
held-out members of G2.11b, in the rough measure of T1.
``$N3/c2/solver/stageA/PHASE_1H_PLAN.md``, section V.

Step 1: ``kmeasure.KMeasure`` on the two solved residuals of G2.11d (key ``df`` of
``caps_G211d/inputs/resid_r{21,50}.npz``), divided by K of ``caps_M8/cap10_B``,
against the solves' ΔK/K.  If the largest values differ by more than a factor of 3
at either rank, the script stops there (exit 4) and writes step 1 only.
Step 2: the family of G2.11b on A0 rebuilt as in ``export_resid_G211d.py``; the
residual of every held-out member at r = 21 and r = 50 in forbidden shares; its T1
measure; the distribution, the largest, the rank of the solved member.
Guard: projected after 10 members, stops before GUARD_CORE_H.

Usage::

    taskset -c 12 /usr/bin/time -v -o T $PY gates/v_spread.py OUTDIR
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
RANKS = (21, 50)
FACTOR = 3.0
GUARD_CORE_H = 0.28


def cpu():
    t = os.times()
    return t.user + t.system


def solver_dkk(r):
    c = np.load(os.path.join(S, "caps_G211d", f"r{r}", "cells_M8.npz"))
    b = np.load(os.path.join(S, "caps_M8", "cap10_B", "cells_M8.npz"))
    return (c["phi_cut"] - c["phi_0"][..., None]) / b["phi_cut"]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = argv[0]
    js = os.path.join(out, "v_spread.json")
    if os.path.exists(js):
        raise SystemExit(f"{js} exists")
    os.makedirs(out, exist_ok=True)
    import kmeasure as KM

    c0, w0 = cpu(), time.time()
    km = KM.KMeasure()
    b = np.load(os.path.join(S, "caps_M8", "cap10_B", "cells_M8.npz"))
    Kb = b["phi_cut"] / b["phi_0"][..., None]
    res = {"step1": {}}
    ok = True
    for r in RANKS:
        f = np.load(os.path.join(S, "caps_G211d", "inputs", f"resid_r{r}.npz"))
        est = km.dK(f["df"]) / Kb
        sol = solver_dkk(r)
        ratio = float(np.abs(est).max() / np.abs(sol).max())
        res["step1"][str(r)] = {
            "est_max_abs": float(np.abs(est).max()),
            "solver_max_abs": float(np.abs(sol).max()),
            "ratio_est_over_solver": ratio,
            "corr_cells": float(np.corrcoef(est.ravel(), sol.ravel())[0, 1]),
            "est_rms": float(np.sqrt(np.mean(est ** 2))),
            "solver_rms": float(np.sqrt(np.mean(sol ** 2)))}
        ok = ok and (1.0 / FACTOR <= ratio <= FACTOR)
    res["step1_within_factor_3"] = bool(ok)
    print(json.dumps(res["step1"], indent=1), flush=True)
    if not ok:
        res["stopped"] = "the measure is off by more than a factor of 3: item stops"
        res["cost"] = {"core_s": cpu() - c0}
        with open(js, "w") as fh:
            json.dump(res, fh, indent=1)
        return 4
    import boundary as B
    import family as F
    import g2_11b as G
    import pilot_g211 as P

    tr_w, ho_w = G.members()
    tr = [m for m in tr_w if G.above_ground(B, F, m)]
    ho = [m for m in ho_w if G.above_ground(B, F, m)]
    cx = P.Ctx()
    grid = B.LocationGrid((5.0, 2.5), 10.0)
    Fst = P.stack(P.forb_tables(B, grid), grid)

    def member(m):
        return F.member_many(*m, Fst, grid, cx.nodes, radius_deg=G.RADIUS,
                             n_quad=G.NQUAD)

    t = cpu()
    first = [member(m) for m in tr[:10]]
    per = (cpu() - t) / 10
    proj = (cpu() - c0 + per * (len(tr) + len(ho) - 10) + 120.0) / 3600.0
    print(f"per member {per:.3f} core-s; projected {proj:.3f} core-h", flush=True)
    if proj > GUARD_CORE_H:
        res["stopped"] = f"projected {proj:.3f} core-h passes the guard"
        with open(js, "w") as fh:
            json.dump(res, fh, indent=1)
        return 3
    Ftr = np.stack(first + [member(m) for m in tr[10:]])
    Fho = np.stack([member(m) for m in ho])
    X = np.stack([cx.vec(f) for f in Ftr])
    Y = np.stack([cx.vec(f) for f in Fho])
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    solved = json.load(open(os.path.join(S, "caps_G211d", "inputs", "export.json")))
    res["step2"] = {}
    arrays = {}
    for r in RANKS:
        C = Y @ Vt[:r].T
        R = Y - C @ Vt[:r]
        entry = np.abs(R).max(axis=1)                          # (n_held,)
        Phi = np.einsum("ij,i...->j...", U[:, :r] / s[:r], Ftr)
        dF = Fho - np.tensordot(C, Phi, axes=(1, 0))           # (n_held, nn, ns, nr)
        est = km.dK(dF) / Kb[None]                             # (n_held, 4,10,10,12)
        mx = np.abs(est).reshape(len(ho), -1).max(axis=1)
        k = int(solved["ranks"][str(r)]["member_index"])
        order = np.argsort(-mx)
        rank_solved = int(np.flatnonzero(order == k)[0]) + 1
        q = np.quantile(mx, [0.5, 0.9, 0.99, 1.0])
        top = order[:5]
        res["step2"][str(r)] = {
            "n_members": len(ho), "solved_member": list(ho[k]),
            "solved_est_max_abs": float(mx[k]),
            "solved_rank_of_n": [rank_solved, len(ho)],
            "median": float(q[0]), "q90": float(q[1]), "q99": float(q[2]),
            "largest": float(q[3]), "largest_over_solved": float(q[3] / mx[k]),
            "largest_member": list(ho[int(order[0])]),
            "top5": [{"member": list(ho[int(i)]), "est_max_abs": float(mx[i]),
                      "entry": float(entry[i])} for i in top],
            "spearman_entry_vs_est": float(np.corrcoef(
                np.argsort(np.argsort(entry)), np.argsort(np.argsort(mx)))[0, 1])}
        arrays[f"est_max_r{r}"] = mx
        arrays[f"entry_r{r}"] = entry
        print(json.dumps(res["step2"][str(r)]), flush=True)
    res["cost"] = {"core_s": cpu() - c0, "wall_s": time.time() - w0,
                   "per_member_core_s": per}
    res["command"] = " ".join(sys.argv)
    np.savez(os.path.join(out, "v_spread.npz"), **arrays,
             members=np.array([str(m) for m in ho]))
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
