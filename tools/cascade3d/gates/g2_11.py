"""Gate G2.11 (size of the reduced basis; registered in stage A, run in stage B):
G2.11.md / .json in ``$N3/c2/solver/gates/G2.11/``.

Binding texts, quoted verbatim (the script refuses to run without them): the G2.11
block of ``stageA/GATES_STAGE_A.md`` and the changed stop rule of
``stageA/GATES_STAGE_A_1m.md``.  The family, its training and held-out members and
the metric: ``stageA/G2.11_family.md``; the vectors at the setting of the state
(level 1 of the moments), with level 0 reported beside them
(``stageB/PHASE_B1_PLAN.md``).

- Family: the parts of ``family_b.py family`` in ``stageB/b3/`` (plan A tables of
  ``sky_wide/`` and ``sky/``; 931 / 228 written, members below the ground left
  out).
- POD of the training vectors, not centred; r = the smallest rank at which every
  entry of every held-out member is within 0.001 of B0; the rank at 0.003; the
  singular values; the worst entry against the rank (r = 0 .. 300).
- Stop rule as changed on 2026-12-02: r at 0.003 above 150 goes to the PI before
  any solve.

Usage::

    taskset -c 4-7 $PY tools/cascade3d/gates/g2_11.py --family $N3/c2/solver/stageB/b3
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
COPY_A = os.path.join(N3, "c2", "solver", "stageA", "GATES_STAGE_A.md")
COPY_M = os.path.join(N3, "c2", "solver", "stageA", "GATES_STAGE_A_1m.md")
OUTDIR = os.path.join(N3, "c2", "solver", "gates", "G2.11")
R_MAX = 300
STOP_R3 = 150


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def texts():
    a = open(COPY_A).read()
    i = a.index("**G2.11 Size of the reduced basis")
    j = a.index("**Limits of stage A.**", i)
    m = open(COPY_M).read()
    k = m.index("**The stop rule of the registered G2.11 is changed")
    n = m.index("**The tables: plan A.**", k)
    return a[i:j].rstrip(), m[k:n].rstrip()


def curve(X, Y, rmax=R_MAX):
    _u, s, Vt = np.linalg.svd(X, full_matrices=False)
    rmax = min(rmax, Vt.shape[0])
    C = Y @ Vt[:rmax].T
    R = Y.copy()
    w = [float(np.abs(R).max())]
    for r in range(rmax):
        R -= np.outer(C[:, r], Vt[r])
        w.append(float(np.abs(R).max()))
    return s, w


def first(v, tol):
    for r, x in enumerate(v):
        if x <= tol:
            return r
    return None


def main(argv=None):
    import family_b as FB
    import g2_7

    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--outdir", default=OUTDIR)
    a = ap.parse_args(argv)
    md, js = (os.path.join(a.outdir, "G2.11" + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; result files are never overwritten")
    t_reg, t_stop = texts()
    c0 = FB.cpu()
    _ry, ks, ks_sha = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    import assemble3d as A3
    import boundary as B

    gw = B.GroupWeights(ks.e_bins, model="GSFG:GH")
    W0 = np.asarray(A3.b0_rows(ks)[1], float)[:, :, None] * gw.C
    Ftr, Fho, tr, ho, tabs = FB.load_family(a.family)
    res = {"gate": "G2.11", "n_written": [931, 228], "n_used": [len(tr), len(ho)],
           "tables": len(tabs), "levels": {}}
    for lev, W in (("1", W1), ("0", W0)):
        X = np.stack([FB.vec(f, W, b0) for f in Ftr])
        Y = np.stack([FB.vec(f, W, b0) for f in Fho])
        s, w = curve(X, Y)
        res["levels"][lev] = {"r_1e-3": first(w, 1e-3), "r_3e-3": first(w, 3e-3),
                              "worst_entry": w, "sv": (s / s[0]).tolist(),
                              "dim": int(X.shape[1])}
    # decision 1 of 2026-12-02: stop point 1 holds for the larger of the two r
    r3s = [res["levels"][k]["r_3e-3"] for k in ("1", "0")]
    r3 = None if any(x is None for x in r3s) else max(r3s)
    res["stop_point_1"] = ("r at 0.003 above 150 (or none up to 300) at level 1 or 0:"
                           " to the PI before any solve" if (r3 is None
                                                              or r3 > STOP_R3)
                           else f"the larger r at 0.003 is {r3}, not above 150: the "
                           "first block may start")
    res.update({"cpu_s": FB.cpu() - c0, "command": " ".join(sys.argv),
                "script_sha256": sha256(os.path.abspath(__file__)),
                "ks_sha256": ks_sha})
    os.makedirs(a.outdir, exist_ok=True)
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    R = (0, 1, 3, 6, 10, 20, 30, 50, 100, 150, 200, 300)
    L = ["# Gate G2.11: size of the reduced basis (full scale)", "", t_reg, "", t_stop,
         "", "## Result", "",
         f"Members used {len(tr)} / {len(ho)} (written 931 / 228; below the ground "
         f"left out). Tables read: {len(tabs)}.", ""]
    for lev in ("1", "0"):
        d = res["levels"][lev]
        lab = ("level 1 (the setting of the state; the read of the gate)"
               if lev == "1" else "level 0 (the frozen scheme; reported)")
        L += [f"### Vectors at {lab}", "",
              f"r at 0.001 of B0: **{d['r_1e-3']}**; r at 0.003: **{d['r_3e-3']}** "
              f"(none: no rank up to {R_MAX}).", "",
              "| r | " + " | ".join(str(r) for r in R if r < len(d["worst_entry"]))
              + " |", "|---|" + "---|" * len([r for r in R
                                               if r < len(d["worst_entry"])]),
              "| worst held-out entry | " + " | ".join(
                  f"{d['worst_entry'][r]:.1e}" for r in R
                  if r < len(d["worst_entry"])) + " |",
              "| s_r / s_0 | " + " | ".join(
                  f"{d['sv'][r]:.1e}" for r in R if r < len(d["sv"])) + " |", ""]
    L += [f"**Stop point 1:** {res['stop_point_1']}.", "",
          f"Cost {res['cpu_s'] / 60:.1f} core-min.", "", "Command:", "",
          f"    {res['command']}", "", f"Script sha256: {res['script_sha256']}", ""]
    with open(md, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
