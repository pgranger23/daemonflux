"""Order Q, Q0: preview of the partial sums at n = 7 (reported, no gate).

The node-local cells with the first k vectors, k = 1 .. n (as ``g2_12.py`` forms the
partial sums: coarse layers, lattice of step 1); for every single vector 1 .. n - 1
the largest |ΔK|/K that it adds (|cell_k / cell_{k-1} - 1|), the cell, the largest
per band and per row.  The limit of G2.12 (0.1% for the move of a block of five) is
shown beside.  Writes ``stageB/preview_n07/Q0_partial_sums_n07_preview.*``.

Usage::

    taskset -c 4 $PY tools/cascade3d/gates/preview_q0.py [--n 7]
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


def main(argv=None):
    import assemble_local as AL

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--b3", default=BC.B3)
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args(argv)
    md, js = P.out_paths("Q0_partial_sums", a.n, True, a.outdir)
    I0, mu0, sv, lat, ks = BC.inputs(a.n, 1, a.solves, a.b3)
    base, parts = AL.iaz_parts(I0, mu0, sv, lat, a.n, "coarse")
    cum = base + np.cumsum(parts, axis=0)
    cells = [AL.cells_from(mu0, cum[k], ks) for k in range(a.n)]
    single = []
    for k in range(1, a.n):
        m = P.move(cells[k], cells[k - 1])
        single.append({"vector": k, **m})
    res = {"n": a.n, "preview": True, "limit_G2.12": 1e-3, "single": single,
           "script_sha256": P.sha256(os.path.abspath(__file__)),
           "command": " ".join(sys.argv)}
    np.savez(os.path.splitext(js)[0] + "_cells.npz", cells=np.stack(cells))
    L = P.header("Q0: partial sums over the first vectors", os.path.abspath(__file__),
                 True, a.n)
    L += ["The cells are 4 species x 10 bands x 10 rows x 12 azimuth bins; a cell "
          "index is [species, band, row, azimuth].", "",
          "| vector | largest \\|ΔK\\|/K it adds | cell | > 0.1% | > 0.05% | "
          "largest per band (0.1 → 10 GeV) | largest per row (cos Z 0 → 1) |",
          "|---|---|---|---|---|---|---|"]
    for s in single:
        L.append(f"| {s['vector']} | {s['max']:.3e} | {s['at']} | {s['n_above_1e-3']}"
                 f" | {s['n_above_5e-4']} | "
                 + ", ".join(f"{x:.1e}" for x in s["max_per_band"]) + " | "
                 + ", ".join(f"{x:.1e}" for x in s["max_per_row"]) + " |")
    L += ["", "The limit of G2.12 beside it: 0.1% (= 1e-3) for the move of a block of "
          "five vectors, at n - 5 → n and n - 10 → n - 5; G2.12 starts at n = 26.", "",
          "Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0


if __name__ == "__main__":
    sys.exit(main())
