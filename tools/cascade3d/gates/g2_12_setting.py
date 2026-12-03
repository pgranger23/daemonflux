"""Gate G2.12 in the scheme's reading of the lattice (stage B; decision 2 of
``stageA/GATES_STAGE_A_1x.md``): ``G2.12_n<NN>_setting.md`` / ``.json`` in
``$N3/c2/solver/gates/G2.12/``, one result file per n, never overwritten.

The measure of ``gates/g2_12.py`` unchanged (the same gate text, quoted from
``stageA/GATES_STAGE_A_1m.md``, the same limit 0.1% of K, the same partial sums over
the first n vectors from one set of solves, coarse layers, lattice of step 1), with
one difference: the coefficients are read from the lattice with the scheme's
setting, the Catmull-Rom cubic in (s, phi) (decision 1 of ``_1x``;
``lattice_interp.catmull_rom`` through ``assemble_coef.iaz_parts``), not bilinear.
``--reading bilinear`` gives the cells of ``g2_12.py`` bit for bit (test) and then
writes ``G2.12_n<NN>_reading_bilinear.*`` (a check, not the gate's file).

Pass at n: the partial sums at n - 5 and n differ by at most 0.1% of K in every cell,
and so do those at n - 10 and n - 5.  Reported: the largest move of every block of 5
and of every single vector, its cell, the pattern over rows and bands.

Usage (after the block; ``--b3 $S/stageB/b5/view`` for n > 7)::

    taskset -c 4-7 $PY tools/cascade3d/gates/g2_12_setting.py --n 26 \
        --b3 $S/stageB/b5/view
"""

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import b_common as BC  # noqa: E402
import g2_12 as G12  # noqa: E402

READINGS = ("catmull_rom", "bilinear")


def partial_cells(I0, mu0, sv, lat, ks, n, reading):
    """The cells of the partial sums at n' = 1 .. n (dict n' -> cells)."""
    import assemble_coef as AC
    import assemble_local as AL
    import lattice_interp as LI

    hl = list(AL.layer_mids("coarse"))
    base, parts = AC.iaz_parts(I0, mu0, sv, n, "coarse",
                               ucoef=LI.coef(lat, hl, reading))
    cum = base + np.cumsum(parts, axis=0)
    return {k: AL.cells_from(mu0, cum[k - 1], ks) for k in range(1, n + 1)}


def measure(cells, n):
    single = []
    for k in range(2, n + 1):
        m, at, _r = BC.rel_move(cells[k], cells[k - 1])
        single.append({"vector": k - 1, "max": m, "at": at})
    blocks = []
    for k in range(5, n + 1, 5):
        if k - 5 < 1:
            continue
        m, at, r = BC.rel_move(cells[k], cells[k - 5])
        blocks.append({"from": k - 5, "to": k, "max": m, "at": at, **BC.pattern(r)})
    m1, at1, r1 = BC.rel_move(cells[n], cells[n - 5])
    m2, at2, r2 = BC.rel_move(cells[n - 5], cells[n - 10])
    return single, blocks, (m1, at1, r1), (m2, at2, r2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--reading", choices=READINGS, default="catmull_rom")
    ap.add_argument("--outdir", default=G12.OUTDIR)
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--b3", default=BC.B3)
    a = ap.parse_args(argv)
    if a.n < 11:
        raise SystemExit("G2.12 needs n >= 11 (blocks n - 10, n - 5, n)")
    stem = (f"G2.12_n{a.n:02d}_setting" if a.reading == "catmull_rom"
            else f"G2.12_n{a.n:02d}_reading_bilinear")
    md, js = (os.path.join(a.outdir, stem + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; result files are never overwritten")
    text = G12.gate_text()
    I0, mu0, sv, lat, ks = BC.inputs(a.n, 1, a.solves, a.b3)
    cells = partial_cells(I0, mu0, sv, lat, ks, a.n, a.reading)
    single, blocks, (m1, at1, r1), (m2, at2, r2) = measure(cells, a.n)
    ok = bool(m1 <= G12.LIMIT and m2 <= G12.LIMIT)
    res = {"gate": "G2.12", "reading": a.reading,
           "scheme_setting": a.reading == "catmull_rom", "n": a.n,
           "verdict": "PASS" if ok else "FAIL", "limit": G12.LIMIT,
           "n_minus_5_to_n": {"max": m1, "at": at1, **BC.pattern(r1)},
           "n_minus_10_to_n_minus_5": {"max": m2, "at": at2, **BC.pattern(r2)},
           "blocks": blocks, "single": single,
           "what_follows": ("pass: the setting is n modes, step B6 follows" if ok
                            else ("no pass: the next test at n + 5" if a.n < 51
                                  else "no pass at n = 51: to the PI, no further "
                                  "solve")),
           "note": ("the gate's verdict for the scheme is the one in the scheme's "
                    "reading (decision 2 of _1x); g2_12.py reports the bilinear "
                    "reading beside it; if they differ in pass or fail nothing "
                    "follows before the PI has seen both"),
           "command": " ".join(sys.argv),
           "script_sha256": G12.sha256(os.path.abspath(__file__))}
    os.makedirs(a.outdir, exist_ok=True)
    with open(js, "x") as fh:
        json.dump(res, fh, indent=1)
    sp = ("nue", "antinue", "numu", "antinumu")
    L = ["# Gate G2.12: convergence over the modes, in the scheme's reading of the "
         f"lattice ({a.reading})", "", text, "",
         "Reading: the coefficients are read from the lattice with the "
         + ("Catmull-Rom cubic in (s, phi), the scheme's setting (decision 1 of "
            "_1x); the gate's verdict for the scheme." if a.reading == "catmull_rom"
            else "bilinear reading (a check: the cells of g2_12.py)."), "",
         f"## Result at n = {a.n}: **{res['verdict']}**", "", res["what_follows"], "",
         f"- n − 5 → n: largest |ΔK|/K {m1:.2e} at {sp[at1[0]]}, band {at1[1]}, row "
         f"{at1[2]}, az {at1[3]} (limit {G12.LIMIT})",
         f"- n − 10 → n − 5: largest |ΔK|/K {m2:.2e} at {sp[at2[0]]}, band {at2[1]}, "
         f"row {at2[2]}, az {at2[3]}", "", "Blocks of 5:", ""]
    for b in blocks:
        L.append(f"- {b['from']} → {b['to']}: {b['max']:.2e} at {b['at']}")
    L += ["", "Single vectors (largest |ΔK|/K):", "",
          ", ".join(f"{s['vector']}: {s['max']:.1e}" for s in single), "",
          res["note"], "", "Command:", "", f"    {res['command']}", "",
          f"Script sha256: {res['script_sha256']}", ""]
    with open(md, "x") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
