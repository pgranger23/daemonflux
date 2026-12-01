"""G2.9, the check before the solves: does a level move Phi_0 of a cell by > 0.5%?

One C1 primal (geometry, kernel set and guard of the frozen cap solves) with the
no-cutoff boundary of level n (``boundary.EnergyLevels(...).b0`` for p and n on
every chain; the other species as the kernel set), its cells ``phi_0``
(``assemble3d.phi0_cells``) against the cells of level 0 (the frozen primal; taken
from ``--ref``, an ``emis_profile.py`` output whose ground intensities are checked
bit for bit against ``caps_M8/cap10_B``).  Writes ``OUT.json`` and ``OUT.npz``,
never overwriting.

Usage::

    taskset -c 0-3 /usr/bin/time -v -o T $PY gates/g2_9_phi0.py OUT --level 1 \
        --ref $N3/c2/solver/stageA/emis/emis_profile.npz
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


def cpu():
    t = os.times()
    return t.user + t.system


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--ref", required=True)
    a = ap.parse_args(argv)
    for s in (".json", ".npz"):
        if os.path.exists(a.out + s):
            raise SystemExit(f"{a.out + s} exists")
    import assemble as A
    import assemble3d as A3
    import boundary as B
    import g2_7
    import solver3d as S3

    c0, w0 = cpu(), time.time()
    ry, ks, sha = g2_7.build_geometry()
    (ip, iN), b0 = A3.b0_rows(ks)
    EL = B.EnergyLevels(ks.e_bins, ks.e_grid, np.asarray(b0, float), a.level)
    sv = S3.ModeSolver(ry, ks, guard=S3.GUARD_PROTOTYPE)
    prm = ks.params()
    top = np.array(ks.phi_top, float)
    top[ip], top[iN] = EL.b0[0], EL.b0[1]
    prm["phi_top_c"] = np.broadcast_to(top[:, :, None], top.shape + (ry.Nl,)).copy()
    out = sv.solve(prm)
    I = np.asarray(A.sink_intensity(sv, np.asarray(out["emis"])))
    nodes, mu0 = S3.ground_table_nodes(ry)
    Ig = I[:, :, nodes]
    ref = np.load(a.ref)
    if not np.array_equal(ref["mu0"], mu0):
        raise SystemExit("ground nodes differ from the reference")
    c_new = A3.phi0_cells(mu0, Ig, ks)
    c_ref = A3.phi0_cells(mu0, ref["I_ground"], ks)
    rel = c_new / c_ref - 1
    i = np.unravel_index(np.argmax(np.abs(rel)), rel.shape)
    res = {"level": a.level, "max_abs_rel_move": float(np.abs(rel[i])),
           "at": {"species": A.G13_SPECIES[i[0]], "band": int(i[1]),
                  "band_GeV": [A.G13_BAND_EDGES[i[1]], A.G13_BAND_EDGES[i[1] + 1]],
                  "row": int(i[2]), "move": float(rel[i])},
           "per_band_max": np.abs(rel).max(axis=(0, 2)).tolist(),
           "per_band_mean_signed": rel.mean(axis=(0, 2)).tolist(),
           "cells_above_0p5pct": int(np.sum(np.abs(rel) > 0.005)),
           "b0_max_rel_move": float(np.max(np.abs(EL.b0 / np.where(
               b0 > 0, b0, 1) - 1) * (np.asarray(b0) > 0))),
           "res_max": float(np.max(out["res"])),
           "cost": {"cpu_s": cpu() - c0, "wall_s": time.time() - w0,
                    "peak_rss_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    / 1024.0 ** 2, "affinity": sorted(os.sched_getaffinity(0))},
           "ks_sha256": sha, "command": " ".join(sys.argv)}
    np.savez(a.out + ".npz", I_ground=Ig, phi0_cells=c_new, phi0_cells_ref=c_ref,
             b0_level=EL.b0, mu0=mu0)
    with open(a.out + ".json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
