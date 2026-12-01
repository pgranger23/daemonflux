"""Gate G2.11b (smooth rank on two table sets; stage A, phase 1f): G2.11b.md / .json.

Binding text: ``$N3/c2/solver/stageA/GATES_STAGE_A_1f.md``, "G2.11b, written before
its run" (quoted verbatim in the result file; the script refuses to run without it).
The plan of the run: ``stageA/PHASE_1F_PLAN.md``.

- Family: the member lists of ``G2.11_family.md`` (931 training, 228 held out),
  scaled to ``sky/`` by s = 0.35 (cap 3.5 deg, offsets x s, altitudes x s^2), 32 cap
  points, 4 sub-azimuths per sector, the tables' convention for tangent nodes.
  Members whose moved point lies below the ground are left out.
- Table sets, raw: A0 = grid A (``LocationGrid((5, 2.5))``), A1 = the rows
  y = odd x 1.25 deg of grid B on the x of grid A (``family.RectGrid``).
- Each set its own basis (SVD of its own training vectors, not centred); the
  residuals R0, R1 of the held-out members after rank r; common part (R0 + R1)/2,
  half difference (R0 - R1)/2; correlation sum R0 R1 / sqrt(sum R0^2 sum R1^2).
- r_s: the smallest r such that at every rank r .. r + 20 |correlation| <= 0.1 and
  the worst entry of the common part <= 0.003 (``smooth_rank``); judged up to
  R_MAX - 20.
- Guard: the cost is projected after 10 members; the run stops (exit 3, nothing
  written) if the projection passes GUARD_CORE_H, and stops during the build if the
  CPU used passes STOP_CORE_H.

Usage::

    taskset -c 8 /usr/bin/time -v -o T $PY tools/cascade3d/gates/g2_11b.py
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
COPY = os.path.join(N3, "c2", "solver", "stageA", "GATES_STAGE_A_1f.md")
OUTDIR = os.path.join(N3, "c2", "solver", "gates", "G2.11b")
S = 0.35
RADIUS = 10.0 * S
NQUAD = 4
R_MAX = 200
WINDOW = 20
TOL_CORR = 0.1
TOL_COMMON = 0.003
GUARD_CORE_H = 0.28
STOP_CORE_H = 0.29
DIRS = ("E", "W", "N", "S", "up", "down")


def cpu():
    t = os.times()
    return t.user + t.system


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def gate_text(path=COPY):
    s = open(path).read()
    i = s.index("**2026-12-01. G2.11b, written before its run.")
    j = s.index("**Phase 1f (the order", i)
    return s[i:j].rstrip()


def smooth_rank(corr, common_worst, window=WINDOW, tol_corr=TOL_CORR,
                tol_common=TOL_COMMON):
    """r_s from the curves (index = rank): the smallest r with |corr| <= tol_corr and
    common_worst <= tol_common at every rank r .. r + window.  Returns
    ``(r_s or None, last rank that can be judged)``."""
    corr = np.asarray(corr, float)
    cw = np.asarray(common_worst, float)
    n = min(corr.size, cw.size)
    last = n - 1 - window
    good = (np.abs(corr[:n]) <= tol_corr) & (cw[:n] <= tol_common)
    for r in range(0, last + 1):
        if good[r:r + window + 1].all():
            return r, last
    return None, last


def members():
    hs_tr = [h * S * S for h in (0, 5, 10, 20, 30, 40, 50)]
    hs_ho = [h * S * S for h in (15, 35)]
    off_tr = [(None, 0.0)] + [(d, 25.0 * S) for d in DIRS]
    off_ho = [(None, 0.0)] + [(d, L * S) for L in (12.5, 25.0, 50.0) for d in DIRS]
    tr = [(c, float(p), h, o, L) for c in (0.0, 0.1, 0.3) for p in range(0, 360, 60)
          for h in hs_tr for o, L in off_tr]
    tr += [(1.0, 0.0, h, o, L) for h in hs_tr for o, L in off_tr]
    ho = [(c, float(p), h, o, L) for c in (0.05, 0.2) for p in (30, 150, 270)
          for h in hs_ho for o, L in off_ho]
    return tr, ho


def above_ground(B, F, m):
    try:
        F.offset_point(B.pos_from_xy(0.0, 0.0)[0], m[2], m[1], m[0], m[3], m[4])
        return True
    except ValueError:
        return False


def first(v, tol):
    for r, x in enumerate(v):
        if x <= tol:
            return r
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=OUTDIR)
    a = ap.parse_args(argv)
    md, js, nz = (os.path.join(a.outdir, "G2.11b" + s) for s in (".md", ".json",
                                                                  ".npz"))
    for p in (md, js, nz):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; result files are never overwritten")
    text = gate_text()
    import boundary as B
    import family as F
    import pilot_g211 as P

    c0, w0 = cpu(), time.time()
    tr_w, ho_w = members()
    tr = [m for m in tr_w if above_ground(B, F, m)]
    ho = [m for m in ho_w if above_ground(B, F, m)]
    cx = P.Ctx()
    grids = {"A0": B.LocationGrid((5.0, 2.5), 10.0),
             "A1": F.RectGrid(np.arange(-10.0, 10.0 + 1e-9, 5.0),
                              np.arange(-8.75, 8.75 + 1e-9, 2.5))}
    Fs = {k: P.stack(P.forb_tables(B, g), g) for k, g in grids.items()}

    def vec(m, k):
        return cx.vec(F.member_many(*m, Fs[k], grids[k], cx.nodes, radius_deg=RADIUS,
                                    n_quad=NQUAD))

    n_all = 2 * (len(tr) + len(ho))
    t = cpu()
    probe = [vec(m, "A0") for m in tr[:10]]
    per = (cpu() - t) / 10
    proj = (cpu() - c0 + per * (n_all - 10) + 90.0) / 3600.0
    print(f"per member {per:.3f} core-s; {n_all} members; projected {proj:.3f} "
          f"core-h (guard {GUARD_CORE_H})", flush=True)
    if proj > GUARD_CORE_H:
        print("the projection passes the guard: stop, nothing written")
        return 3
    V = {}
    for k in grids:
        X = probe + [vec(m, k) for m in tr[10:]] if k == "A0" else \
            [vec(m, k) for m in tr]
        if (cpu() - c0) / 3600.0 > STOP_CORE_H:
            print("the guard was passed during the build: stop, nothing written")
            return 3
        Y = [vec(m, k) for m in ho]
        V[k] = (np.stack(X), np.stack(Y))
        if (cpu() - c0) / 3600.0 > STOP_CORE_H:
            print("the guard was passed during the build: stop, nothing written")
            return 3
    t_mem = cpu() - c0
    bases = {}
    for k, (X, Y) in V.items():
        _u, s, Vt = np.linalg.svd(X, full_matrices=False)
        bases[k] = (s, Vt[:R_MAX])
    C = {k: V[k][1] @ bases[k][1].T for k in V}
    R = {k: V[k][1].copy() for k in V}
    keys = ("worst_R0", "rms_R0", "worst_R1", "rms_R1", "worst_common", "rms_common",
            "worst_halfdiff", "rms_halfdiff", "corr")
    cur = {k: [] for k in keys}
    cls_r = None
    snap = {}
    for r in range(R_MAX + 1):
        if r > 0:
            for k in V:
                R[k] -= np.outer(C[k][:, r - 1], bases[k][1][r - 1])
        m = 0.5 * (R["A0"] + R["A1"])
        d = 0.5 * (R["A0"] - R["A1"])
        cur["worst_R0"].append(float(np.abs(R["A0"]).max()))
        cur["rms_R0"].append(float(np.sqrt(np.mean(R["A0"] ** 2))))
        cur["worst_R1"].append(float(np.abs(R["A1"]).max()))
        cur["rms_R1"].append(float(np.sqrt(np.mean(R["A1"] ** 2))))
        cur["worst_common"].append(float(np.abs(m).max()))
        cur["rms_common"].append(float(np.sqrt(np.mean(m ** 2))))
        cur["worst_halfdiff"].append(float(np.abs(d).max()))
        cur["rms_halfdiff"].append(float(np.sqrt(np.mean(d ** 2))))
        cur["corr"].append(float(np.sum(R["A0"] * R["A1"]) / np.sqrt(
            np.sum(R["A0"] ** 2) * np.sum(R["A1"] ** 2))))
        if r in (50,):
            snap[r] = {k: R[k].copy() for k in R}
    r_s, last = smooth_rank(cur["corr"], cur["worst_common"])
    cls_r = r_s if r_s is not None else 50
    if cls_r not in snap:
        # recompute the residual at cls_r
        snap[cls_r] = {k: V[k][1] - (C[k][:, :cls_r] @ bases[k][1][:cls_r])
                       for k in V}
    Rc = snap[cls_r]
    per_member = {k: np.abs(Rc[k]).max(axis=1) for k in Rc}
    common_pm = np.abs(0.5 * (Rc["A0"] + Rc["A1"])).max(axis=1)

    def cls(f):
        out = {}
        for i, m in enumerate(ho):
            key = f(m)
            v = (float(per_member["A0"][i]), float(per_member["A1"][i]),
                 float(common_pm[i]))
            o = out.get(key)
            out[key] = v if o is None or v[0] > o[0] else o
        return {str(k): {"A0": v[0], "A1": v[1], "common": v[2]}
                for k, v in sorted(out.items(), key=lambda t: str(t[0]))}

    classes = {"cosz": cls(lambda m: m[0]),
               "altitude_km": cls(lambda m: round(m[2], 4)),
               "offset": cls(lambda m: "none" if m[3] is None
                             else f"{m[3]} {m[4]:g} km")}
    res = {"gate": "G2.11b", "r_s": r_s, "judged_up_to": last,
           "stop_rule": ("no r_s up to the last rank that can be judged: to the PI"
                         if r_s is None else
                         ("r_s above 45: to the PI before any table is built"
                          if r_s > 45 else
                          "r_s of 45 or less: to the PI with the plan of stage B")),
           "n_written": [len(tr_w), len(ho_w)], "n_used": [len(tr), len(ho)],
           "common_falls_to": {str(t): first(cur["worst_common"], t)
                               for t in (0.009, 0.003, 0.001)},
           "G2.11_measure": {k: {"r_3e-3": first(cur[f"worst_R{k[1]}"], 3e-3),
                                 "r_1e-3": first(cur[f"worst_R{k[1]}"], 1e-3)}
                             for k in ("A0", "A1")},
           "curves": cur,
           "sv": {k: (bases[k][0] / bases[k][0][0]).tolist() for k in bases},
           "classes_at_rank": cls_r, "classes": classes,
           "same_member_two_sets_max_entry": float(np.abs(V["A0"][1]
                                                          - V["A1"][1]).max()),
           "cost": {"member_core_s": per, "members_core_s": t_mem,
                    "core_s": cpu() - c0, "wall_s": time.time() - w0,
                    "affinity": sorted(os.sched_getaffinity(0))},
           "command": " ".join(sys.argv),
           "script_sha256": sha256(os.path.abspath(__file__)),
           "family_sha256": sha256(os.path.join(_HERE, "..", "family.py"))}
    os.makedirs(a.outdir, exist_ok=True)
    np.savez(nz, **{k: np.asarray(v) for k, v in cur.items()},
             sv_A0=bases["A0"][0], sv_A1=bases["A1"][0])
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    R_SHOW = tuple(r for r in (0, 3, 6, 10, 15, 20, 30, 40, 50, 72, 100, 150, 200)
                   if r <= R_MAX)
    L = ["# Gate G2.11b: the smooth rank on two table sets", "", text, "",
         f"## Result: r_s = **{r_s if r_s is not None else 'none'}** "
         f"(judged up to rank {last}: the rule needs r_s + {WINDOW} <= {R_MAX})", "",
         f"Stop rule: {res['stop_rule']}.", "",
         f"Members: written {len(tr_w)} / {len(ho_w)}, used {len(tr)} / {len(ho)} "
         "(below the ground left out). Same member on the two sets: largest entry "
         f"difference {res['same_member_two_sets_max_entry']:.3f} of B0.", "",
         "| r | " + " | ".join(str(r) for r in R_SHOW) + " |",
         "|---|" + "---|" * len(R_SHOW)]
    for k, lab in (("worst_R0", "worst R0"), ("worst_R1", "worst R1"),
                   ("worst_common", "worst common"),
                   ("worst_halfdiff", "worst half diff."), ("rms_common", "rms common"),
                   ("rms_halfdiff", "rms half diff."), ("corr", "correlation")):
        fmt = "{:+.2f}" if k == "corr" else "{:.1e}"
        L.append(f"| {lab} | " + " | ".join(fmt.format(cur[k][r]) for r in R_SHOW)
                 + " |")
    L.append("| s_r/s_0 A0 | " + " | ".join(
        f"{bases['A0'][0][r] / bases['A0'][0][0]:.1e}" for r in R_SHOW) + " |")
    L += ["", "Worst common part falls to 0.009 / 0.003 / 0.001 at r = "
          + " / ".join(str(res["common_falls_to"][t]) for t in ("0.009", "0.003",
                                                                 "0.001")) + ".", "",
          "Measure of G2.11 on each set (worst held-out entry): r at 0.003 / 0.001: "
          + "; ".join(f"{k} {v['r_3e-3']} / {v['r_1e-3']}"
                      for k, v in res["G2.11_measure"].items()) + ".", "",
          f"Worst held-out member per class at rank {cls_r} (A0, A1, common):", ""]
    for cname, d in classes.items():
        L.append(f"- {cname}: " + "; ".join(
            f"{k}: {v['A0']:.1e}, {v['A1']:.1e}, {v['common']:.1e}"
            for k, v in d.items()))
    L += ["", f"Cost: {res['cost']['core_s'] / 3600:.3f} core-h "
          f"({per:.3f} core-s per member), wall {res['cost']['wall_s'] / 60:.1f} min.",
          "", "Command:", "", f"    {res['command']}", "",
          f"Script sha256 {res['script_sha256']}; family.py {res['family_sha256']}", ""]
    with open(md, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
