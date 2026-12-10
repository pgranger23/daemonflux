"""The solves of the pilot of stage 2 (G2.16, order AD): the term (A) of one vector,
component north, readings a1, b2, c1, d1, e0; one process per call, batches of 3
tangents.  The machinery and settings of the stage-1 solves (``run_resid_solve``:
``g2_7.build_geometry``, guard ``GUARD_PROTOTYPE``, M = 8, the frozen primal), the
vector's deficit from ``stageB/b3/inputs/mode_JJ.npz`` (key ``Dc``) and its tangents
``assemble3d.order_tangents`` (top -D).

Steps (each writes one file into OUT, never overwritten):
- ``fg --part i``: the tangents of the vector (17, in parts of 3: 6 parts) with
  their node fields: f_N (the horizontal part has the vector's own top) ->
  ``fg_partII.npz`` (d_F float64 (n, nE, nT, N), tangents).
- ``fr --radius k --part i``: the vertical tops at the radius RADII_KM[k] for the
  component north (``stage2_term.vertical_tops``: orders m +- 1 of the vector's
  orders, above 8 dropped), with node fields -> ``fr{k}_partII.npz``.
- ``H --radius k --part i``: the source -Omega . f of the collided parts (the
  uncollided nucleons subtracted, ``stage2_term.uncollided_field``) for the output
  orders of part i, read from the fg and fr{k} files of the orders it needs (m and
  m +- 1); the response split by fine layer and branch -> ``H{k}_partII.npz``
  (dI_layers, dI).
``plan``: the list of processes and whether each file exists.
"""

import argparse
import glob
import json
import os
import resource
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
S = os.path.join(N3, "c2", "solver")
INPUTS = os.path.join(S, "stageB", "b3", "inputs")
BATCH = 3
BATCH_H = 3            # the node fields it reads are freed before the solve
COMP = "N"


def cpu():
    t = os.times()
    return t.user + t.system


def setup(vec):
    import assemble3d as A3
    import g2_7
    import solver3d as S3

    import run_resid_solve as RR

    ry, ks, sha = g2_7.build_geometry()
    Dc = RR.load_deficit(os.path.join(INPUTS, f"mode_{vec:02d}.npz"), ry, ks)
    tl = A3.order_tangents(Dc, RR.M, ks)
    ts = S3.TangentSolver(ry, ks, guard=S3.GUARD_PROTOTYPE, store_nodes=True)
    return ry, ks, sha, tl, ts


def parts_of(tl):
    return [tl[i:i + BATCH] for i in range(0, len(tl), BATCH)]


def vertical(tl, ry, k):
    import stage2_term as T2

    tops = {(m, p): t for m, p, t in tl}
    vt = T2.vertical_tops(tops, ry, ry.r_e + T2.RADII_KM[k] * 1e5, COMP)
    order = T2.tangent_list()
    return [(m, p, vt[(m, p)]) for m, p in order if (m, p) in vt]


def node_fields(out, kind, keys):
    """{(m, p): (nE, nT, N)} of the orders asked, from the files of a kind."""
    got = {}
    for f in sorted(glob.glob(os.path.join(out, f"{kind}_part*.npz"))):
        with np.load(f) as z:
            for i, (m, p) in enumerate(json.loads(str(z["tangents"]))):
                if (m, p) in keys and (m, p) not in got:
                    got[(m, p)] = np.array(z["d_F"][i])
    miss = [k for k in keys if k not in got]
    if miss:
        raise SystemExit(f"{kind}: the node fields of {miss} are missing")
    return got


def save(path, **kw):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    tmp = path + ".tmp.npz"
    np.savez(tmp, **kw)
    os.replace(tmp, path)


def cmd(a):
    import layers as LY
    import stage2_term as T2

    os.makedirs(a.out, exist_ok=True)
    c0, w0 = cpu(), time.time()
    ry, ks, sha, tl, ts = setup(a.vec)
    mask = LY.masks(ry, LY.FINE_KM)
    if a.step == "fg":
        part = parts_of(tl)[a.part]
        path = os.path.join(a.out, f"fg_part{a.part:02d}.npz")
        r = T2.run_tangents(ts, part, BATCH, mask, keep_nodes=True)
    elif a.step == "fr":
        part = parts_of(vertical(tl, ry, a.radius))[a.part]
        path = os.path.join(a.out, f"fr{a.radius}_part{a.part:02d}.npz")
        r = T2.run_tangents(ts, part, BATCH, mask, keep_nodes=True)
    else:
        outs = [T2.tangent_list()[i:i + BATCH_H] for i in range(
            0, len(T2.tangent_list()), BATCH_H)][a.part]
        path = os.path.join(a.out, f"H{a.radius}_part{a.part:02d}.npz")
        T_idx = list(ts.sv.T)
        prm = ks.params()
        need_h, need_r = set(), set()
        for m, p in outs:
            for mm in (m - 1, m + 1):
                if 0 <= mm <= T2.M_ORDER:
                    need_h |= {(mm, "c"), (mm, "s")} - ({(0, "s")} if mm == 0
                                                       else set())
            need_r.add((m, p))
        tops = {(m, p): t for m, p, t in tl}
        vt = {(m, p): t for m, p, t in vertical(tl, ry, a.radius)}
        need_h &= set(tops)
        need_r &= set(vt)
        fH = node_fields(a.out, "fg", need_h)
        fr = node_fields(a.out, f"fr{a.radius}", need_r)
        fH = {k: v - T2.uncollided_field(ry, prm, tops[k], T_idx)
              for k, v in fH.items()}
        fr = {k: v - T2.uncollided_field(ry, prm, vt[k], T_idx)
              for k, v in fr.items()}
        src = T2.source_H(fH, fr, ry, COMP)
        zero = np.zeros(ks.phi_top.shape + (ry.Nl,))
        src = {k: src[k] for k in outs if k in src}
        del fH, fr
        r = T2.run_tangents(ts, [(m, p, zero) for m, p in outs], BATCH_H, mask,
                            dsrc=src)
    cost = {"cpu_s": cpu() - c0, "wall_s": time.time() - w0,
            "peak_rss_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024.0 ** 2, "ks_sha256": sha, "vector": a.vec, "step": a.step,
            "radius_km": (None if a.step == "fg" else
                          __import__("stage2_term").RADII_KM[a.radius]),
            "part": a.part, "component": COMP}
    kw = {"dI_layers": r["dI_layers"], "dI": r["dI"], "mu0": r["mu0"],
          "tangents": json.dumps(r["tangents"]), "cost_json": json.dumps(cost)}
    if r["d_F"] is not None:
        kw["d_F"] = r["d_F"]
    save(path, **kw)
    print(json.dumps(cost), flush=True)
    return 0


def cmd_plan(a):
    import stage2_term as T2

    for st, k, i, name in plan_rows():
        have = os.path.exists(os.path.join(a.out, name))
        print(st, "" if k is None else k, i, name, "done" if have else "to run")
    return 0


def plan_rows():
    """[(step, radius, part, file)] in the order of the driver."""
    import stage2_term as T2

    n_tl = len(T2.tangent_list())
    n3 = -(-n_tl // BATCH)
    nH = -(-n_tl // BATCH_H)
    rows = [("fg", None, i, f"fg_part{i:02d}.npz") for i in range(n3)]
    for k in range(3):
        rows += [("fr", k, i, f"fr{k}_part{i:02d}.npz") for i in range(n3)]
    for k in range(3):
        rows += [("H", k, i, f"H{k}_part{i:02d}.npz") for i in range(nH)]
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("fg", "fr", "H", "plan"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--vec", type=int, default=0)
    ap.add_argument("--radius", type=int, default=0)
    ap.add_argument("--part", type=int, default=0)
    a = ap.parse_args(argv)
    return cmd_plan(a) if a.step == "plan" else cmd(a)


if __name__ == "__main__":
    sys.exit(main())
