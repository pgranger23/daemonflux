"""Tangents of a cap solve whose deficit is read from a file (G2.11d, stage A).

``$N3/c2/solver/stageA/PHASE_1G_PLAN.md`` section 2.  The machinery and settings
of the frozen ``caps_M8/cap10_B`` (geometry and kernel set of
``g2_7.build_geometry``, guard ``solver3d.GUARD_PROTOTYPE``, M = 8, the frozen
primal: no ``top_c``), with the cap deficit replaced by the array ``Dc`` (chain,
sector, bin, nucleon) of an npz file (key ``Dc``).  The steps after the boundary are
those of ``run_solve3d.cmd_run`` (``assemble3d.order_tangents``,
``assemble3d.run_tangents``); ``run_solve3d.py`` itself is not edited.  The output
``OUTDIR/tangents_<tag>.npz`` has the keys of ``run_solve3d.py run`` and is read by
``run_solve3d.py combine``; cost_json["boundary"] records the file and its sha256.

Usage::

    taskset -c 4-7 $PY gates/run_resid_solve.py OUTDIR --deficit-file F.npz \
        --orders 0c,1c,1s,2c,2s --batch 5 --tag b1
"""

import argparse
import json
import os
import resource
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import run_solve3d as RS  # noqa: E402

M = 8
FROZEN = {"cap_deg": 10.0, "spacing_deg": [5.0, 1.25], "h_ref_km": 0.0,
          "shift_deg": [0.0, 0.0]}


def load_deficit(path, ry, ks):
    """Dc of the file, checked against the geometry and the kernel set."""
    with np.load(path) as f:
        Dc = np.array(f["Dc"], dtype=float)
    want = (ry.Nl, 36, ks.e_bins.size - 1, 2)
    if Dc.shape != want:
        raise SystemExit(f"{path}: Dc has shape {Dc.shape}, expected {want}")
    if not np.all(np.isfinite(Dc)):
        raise SystemExit(f"{path}: non-finite entries")
    return Dc


def tangents_of(Dc, ks, orders):
    import assemble3d as A3

    allt = A3.order_tangents(Dc, M, ks)
    want = RS.parse_orders(orders, M)
    tl = allt if want is None else [t for t in allt if (t[0], t[1]) in want]
    if want is not None and len(tl) != len(want):
        raise SystemExit("an asked order has no tangent")
    return tl


def cmd_run(a):
    import assemble3d as A3
    import boundary as B
    import g2_7
    import solver3d as S3

    path = os.path.join(a.outdir, f"tangents_{a.tag}.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    w0, c0 = time.time(), RS.cpu()
    ry, ks, sha = g2_7.build_geometry()
    Dc = load_deficit(a.deficit_file, ry, ks)
    tl = tangents_of(Dc, ks, a.orders)
    ts = S3.TangentSolver(ry, ks, guard=S3.GUARD_PROTOTYPE)
    w1, c1 = time.time(), RS.cpu()
    extra = {}
    if getattr(a, "layers", False):
        # stage B: the response split by altitude layer and branch (layers.py);
        # every other output by the same calls as run_tangents
        import layers as LY

        mask = LY.masks(ry, LY.FINE_KM)
        r = LY.run_tangents_layered(ts, tl, a.batch, mask,
                                    log=lambda s: print(s, flush=True))
        extra = {"dI_layers": r["dI_layers"],
                 "layer_edges_km": np.asarray(LY.FINE_KM, float),
                 "layer_coarse_km": np.asarray(LY.COARSE_KM, float),
                 "n_branch": np.asarray(LY.N_BRANCH)}
    else:
        r = A3.run_tangents(ts, tl, a.batch, log=lambda s: print(s, flush=True))
    w2, c2 = time.time(), RS.cpu()
    where = dict(FROZEN, deficit_file=os.path.abspath(a.deficit_file),
                 deficit_sha256=B._sha256(a.deficit_file))
    if extra:
        where["layers"] = True
    cost = {"setup_cpu_s": c1 - c0, "solve_cpu_s": c2 - c1, "total_cpu_s": c2 - c0,
            "total_wall_s": w2 - w0,
            "peak_rss_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024.0 ** 2, "affinity": sorted(os.sched_getaffinity(0)),
            "batch": a.batch, "n_tangents": len(tl), "timing": r["timing"],
            "boundary": where, "sky": [], "ks_sha256": sha,
            "guard": S3.GUARD_PROTOTYPE.as_dict(), "M": M,
            "res_max": float(r["res"].max()),
            "d_res_max": float(r["d_res"].max()),
            "d_up_res": r["d_up_res"].tolist()}
    print(json.dumps({k: v for k, v in cost.items() if k != "timing"}, indent=1),
          flush=True)
    os.makedirs(a.outdir, exist_ok=True)
    np.savez(path, mu0=r["mu0"], I=r["I"], F_ground=r["F_ground"], res=r["res"],
             up_res=r["up_res"], dI=r["dI"], dF_ground=r["dF_ground"],
             d_res=r["d_res"], d_up_res=r["d_up_res"],
             orders=np.array([t[0] for t in r["tangents"]]),
             parts=np.array([t[1] for t in r["tangents"]]),
             cost_json=json.dumps(cost), ground_mu0=ry.ground_mu0, **extra)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--deficit-file", required=True)
    ap.add_argument("--orders", default="all")
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layers", action="store_true",
                    help="stage B: also store the response split by altitude "
                    "layer and branch (layers.FINE_KM), key dI_layers")
    a = ap.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    return cmd_run(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
