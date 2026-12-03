"""Order T, T1 d: preview of the partial sums at n = 7 in the reading "in" beside
the tables' convention (reported, no gate).

The node-local cells with the first k registered vectors, k = 1 .. n, coarse layers,
the scheme's reading of the lattice (Catmull-Rom): once with the registered lattice
(the tables' convention) and once with the lattice of the convention "in" at the 12
coarse altitudes (``stageB/b8_g214``, ``g2_14.load_conv_lattice``) on every segment
(branch 1 of the stored response is zero for the cells).  For each single vector
1 .. n - 1 the largest |ΔK|/K it adds, in both; and the cells "in" against the
tables' at each k.  Writes ``stageB/preview_n07/T1d_partial_sums_in_n07_preview.*``.

Usage::

    taskset -c 8 $PY tools/cascade3d/gates/preview_t1d.py --n 7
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


def partial(I0, mu0, sv, ks, n, ucoef):
    import assemble_coef as AC
    import assemble_local as AL

    base, parts = AC.iaz_parts(I0, mu0, sv, n, "coarse", ucoef=ucoef)
    cum = base + np.cumsum(parts, axis=0)
    return [AL.cells_from(mu0, cum[k], ks) for k in range(n)]


def main(argv=None):
    import assemble_local as AL
    import g2_14 as G14
    import lattice_interp as LI

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--b3", default=BC.B3)
    ap.add_argument("--b8", default=os.path.join(BC.S, "stageB", "b8_g214"))
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args(argv)
    md, js = P.out_paths("T1d_partial_sums_in", a.n, True, a.outdir)
    I0, mu0, sv, lat, ks = BC.inputs(a.n, 1, a.solves, a.b3)
    hl = list(AL.layer_mids("coarse"))
    li = G14.load_conv_lattice(a.b8, "in", "coarseh")
    tab = partial(I0, mu0, sv, ks, a.n, LI.coef(lat, hl, "catmull_rom"))
    cin = partial(I0, mu0, sv, ks, a.n, LI.coef(li, hl, "catmull_rom"))
    rows = []
    for k in range(1, a.n):
        rows.append({"vector": k, "tables": P.move(tab[k], tab[k - 1]),
                     "in": P.move(cin[k], cin[k - 1])})
    cmp_ = [P.move(cin[k], tab[k]) for k in range(a.n)]
    res = {"n": a.n, "preview": True, "reading": "catmull_rom", "single": rows,
           "in_vs_tables_at_k": cmp_, "limit_G2.12": 1e-3, "limit_G2.14": 5e-3,
           "script_sha256": P.sha256(os.path.abspath(__file__)),
           "command": " ".join(sys.argv)}
    L = P.header("T1 d: partial sums in the reading 'in' and in the tables' "
                 "convention", os.path.abspath(__file__), True, a.n)
    L += ["The lattices in the scheme's reading (Catmull-Rom); 'in' from the lattice "
          "of that convention at the 12 coarse altitudes on every segment.", "",
          "| vector | largest \\|ΔK\\|/K it adds, tables | cells > 0.1% | the same, "
          "'in' | cells > 0.1% |", "|---|---|---|---|---|"]
    for r in rows:
        t, i = r["tables"], r["in"]
        L.append(f"| {r['vector']} | {t['max']:.3e} at {t['at']} | {t['n_above_1e-3']}"
                 f" | {i['max']:.3e} at {i['at']} | {i['n_above_1e-3']} |")
    L += ["", "'in' against the tables' convention with the first k vectors "
          "(largest |ΔK|/K; the limit of G2.14's rule is 0.5%):", ""]
    for k, m in enumerate(cmp_, start=1):
        L.append(f"- k = {k}: {m['max']:.3e} at {m['at']}; cells above 0.5%: "
                 f"{m['n_above_5e-3']}")
    L += ["", "Limits beside: 0.1% of G2.12 for a block of five; 0.5% of G2.14.", "",
          "Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0


if __name__ == "__main__":
    sys.exit(main())
