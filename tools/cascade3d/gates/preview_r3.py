"""Order R, R3: the lattice step of G2.13(a) at n = 7 (preview; no gate, no solve).

- The registered lattice (step 1, ``stageB/b3``) read at the nodes of the finer one
  (step 2, ``stageB/b6``) that it does not hold, at the 12 altitudes of the coarse
  layers, with the scheme's bilinear interpolation and with a Catmull-Rom cubic,
  against the finer lattice's own values: rms per entry and largest absolute
  difference of the first n coefficients and of all 61 (the basis is orthonormal:
  the coefficient difference is the vector difference).
- The cells at n (coarse layers): step 1 cubic against step 2 cubic (the measure of
  G2.13(a), limit 0.05%); beside it step 1 bilinear against step 2 bilinear (the
  first preview) and step 2 bilinear against step 2 cubic.
Writes ``stageB/preview_n07/R3_lattice_step_n07_preview.*``.

Usage::

    taskset -c 18 $PY tools/cascade3d/gates/preview_r3.py --n 7
"""

import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import b_common as BC  # noqa: E402
import b_preview as P  # noqa: E402

LIMIT = 5e-4
B6 = os.path.join(BC.S, "stageB", "b6")
DIM = 53550


def node_check(lat1, lat2, hl, n):
    import lattice_interp as LI

    s2, phi2, hh2, U2 = lat2
    res = {}
    for kind in ("bilinear", "catmull_rom"):
        f = {"bilinear": LI.bilinear, "catmull_rom": LI.catmull_rom}[kind]
        d_n, d_all = [], []
        for h in hl:
            k1 = LI._k_of(lat1, h)
            k2 = LI._k_of(lat2, h)
            for i in range(s2.size):
                for j in range(phi2.size):
                    if i % 2 == 0 and j % 2 == 0:
                        continue                      # held by step 1
                    d = f(lat1, s2[i], phi2[j], k1) - U2[i, j, k2]
                    d_n.append(d[:n])
                    d_all.append(d)
        d_n, d_all = np.array(d_n), np.array(d_all)
        res[kind] = {"nodes": int(d_n.shape[0]),
                     "rms_per_entry_first_n": float(np.sqrt((d_n ** 2).sum(1).mean()
                                                            / DIM)),
                     "max_rms_per_entry_first_n": float(np.sqrt((d_n ** 2).sum(1)
                                                                .max() / DIM)),
                     "max_abs_coef_first_n": float(np.abs(d_n).max()),
                     "rms_per_entry_all61": float(np.sqrt((d_all ** 2).sum(1).mean()
                                                          / DIM))}
    return res


def main(argv=None):
    import assemble_coef as AC
    import assemble_local as AL
    import family_b as FB
    import lattice_interp as LI

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--b3", default=BC.B3)
    ap.add_argument("--b6", default=B6)
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args(argv)
    md, js = P.out_paths("R3_lattice_step", a.n, True, a.outdir)
    I0, mu0, sv, lat1, ks = BC.inputs(a.n, 1, a.solves, a.b3)
    lat2 = FB.load_lattice(a.b6, 2)
    hl = list(AL.layer_mids("coarse"))
    nodes = node_check(lat1, lat2, hl, a.n)
    cells = {}
    for name, lat, kind in (("s1_lin", lat1, "bilinear"), ("s2_lin", lat2, "bilinear"),
                            ("s1_cr", lat1, "catmull_rom"),
                            ("s2_cr", lat2, "catmull_rom")):
        cells[name] = AC.cells(I0, mu0, sv, ks, a.n, ucoef=LI.coef(lat, hl, kind))
    ref = AL.cells(I0, mu0, sv, lat1, ks, a.n, "coarse")
    same = float(np.max(np.abs(cells["s1_lin"] / ref - 1)))
    mv = {"s2_cr_vs_s1_cr": P.move(cells["s2_cr"], cells["s1_cr"]),
          "s2_lin_vs_s1_lin": P.move(cells["s2_lin"], cells["s1_lin"]),
          "s2_cr_vs_s2_lin": P.move(cells["s2_cr"], cells["s2_lin"]),
          "s1_cr_vs_s1_lin": P.move(cells["s1_cr"], cells["s1_lin"])}
    s1, phi1, h1, _U = lat1
    quarter_all = (4 * (s1.size - 1) + 1) * (4 * phi1.size) * h1.size
    quarter_12 = (4 * (s1.size - 1) + 1) * (4 * phi1.size) * len(hl)
    res = {"n": a.n, "preview": True, "limit_G2.13a": LIMIT, "nodes": nodes,
           "cells": mv, "check_s1_lin_equals_assemble_local": same,
           "quarter_step_points": {"all_altitudes": quarter_all,
                                   "coarse_12": quarter_12,
                                   "core_h_at_1.32_s_all": quarter_all * 1.32 / 3600,
                                   "core_h_at_1.32_s_coarse_12":
                                       quarter_12 * 1.32 / 3600},
           "script_sha256": P.sha256(os.path.abspath(__file__)),
           "command": " ".join(sys.argv)}
    L = P.header("R3: the lattice step of G2.13(a)", os.path.abspath(__file__), True,
                 a.n)
    L += ["Coefficients at the nodes of half the step that the registered lattice "
          "does not hold (12 coarse altitudes), registered lattice interpolated "
          "against the finer lattice's values (rms per entry, units of B0):", "",
          "| interpolation | nodes | rms, first n | largest, first n | largest "
          "\\|Δu\\| | rms, all 61 |", "|---|---|---|---|---|---|"]
    for k, v in nodes.items():
        L.append(f"| {k} | {v['nodes']} | {v['rms_per_entry_first_n']:.2e} | "
                 f"{v['max_rms_per_entry_first_n']:.2e} | "
                 f"{v['max_abs_coef_first_n']:.2e} | {v['rms_per_entry_all61']:.2e} |")
    L += ["", f"Cells at n = {a.n} (largest |ΔK|/K; the limit of G2.13(a) is 0.05%):",
          ""]
    for k, v in mv.items():
        L.append(f"- {k}: {P.fmt(v, LIMIT)}; cells above 0.05%: {v['n_above_5e-4']}")
    L += ["", f"Check: step 1 bilinear through `assemble_coef` against "
          f"`assemble_local`: {same:.1e}.", "",
          f"A lattice of a quarter of the registered step: {quarter_all} points at "
          f"all 36 altitudes ({res['quarter_step_points']['core_h_at_1.32_s_all']:.1f}"
          f" core-h at 1.32 core-s per point [e]), {quarter_12} at the 12 coarse "
          f"altitudes ({res['quarter_step_points']['core_h_at_1.32_s_coarse_12']:.1f}"
          " core-h [e]); the points shared with the finer lattice need no new build.",
          "", "Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0


if __name__ == "__main__":
    sys.exit(main())
