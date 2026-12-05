"""G2.12 in the convention "in" at n = 26 + k (order AA, AA2).  Text:
``stageA/GATES_STAGE_A_1m.md`` ("G2.12 Convergence over the modes"), quoted.

The cells of the site with the node-local attachment "in" (every segment reads the
lattice "in", ``stageB/b10_in``, step 1, the 12 coarse altitudes; coarse layers), as
partial sums over the first n' vectors (the 26 registered, then the extra modes
1..k), from one set of solves (``g2_14k.inputs``); the scheme's reading (Catmull-Rom),
the bilinear beside it.  Pass at n: the partial sums at n - 5 and n differ by at most
0.1% of K in every cell, and so do those at n - 10 and n - 5 (|ΔK|/K =
|cell_n / cell_{n-5} - 1|).  Reported: every block of 5 from 26 on, every single
vector beyond 26, the cells and the pattern.

One result file ``gates/G2.12/G2.12_in_nNN.md`` + ``.json`` when not a preview;
``--preview --outdir DIR`` writes ``G2.12_in_nNN_preview.*`` (never into ``gates/``).
Never overwrites.  Exit 0 pass (or preview written), 1 fail, 2 refused.

Usage (the gate, n = 41)::

    OMP_NUM_THREADS=1 taskset -c 4 $PY tools/cascade3d/gates/g2_12_in.py --n 41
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
import g2_14_in as G14I  # noqa: E402
import lattice_in as LIN  # noqa: E402

LIMIT = 1e-3
OUTDIR = os.path.join(BC.S, "gates", "G2.12")


def gate_text():
    return P.gate_text("**G2.12 Convergence over the modes (gated).**", "**G2.13")


def partial(I0, mu0, sv, ks, n, lat, reading):
    import assemble_coef as AC
    import assemble_local as AL
    import lattice_interp as LI

    hl = list(AL.layer_mids("coarse"))
    base, parts = AC.iaz_parts(I0, mu0, sv, n, "coarse",
                               ucoef=LI.coef(lat, hl, reading))
    cum = base + np.cumsum(parts, axis=0)
    return {m: AL.cells_from(mu0, cum[m - 1], ks) for m in range(1, n + 1)}


def main(argv=None):
    import g2_14k as G14K

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--view", default=G14K.VIEW)
    ap.add_argument("--solves-in", default=G14K.SOLVES_IN)
    ap.add_argument("--b10", default=LIN.B10)
    a = ap.parse_args(argv)
    k = a.n - LIN.N_REG
    if k < 10 or k > LIN.N_EXT:
        raise SystemExit("G2.12 'in' needs n - 10 >= 26 (n in 36 .. 56)")
    stem = f"G2.12_in_n{a.n:02d}"
    if a.preview:
        md, js = G14I.out_paths(stem, True, a.outdir)
    else:
        md, js = G14I.out_paths(stem, False, a.outdir or OUTDIR)
    text = gate_text()
    I0, mu0, sv, ks, dirs = G14K.inputs(LIN.N_REG, k, a.solves, a.view, a.solves_in)
    li, _lt = G14I.lattices(k, a.b10)
    out = {}
    for rd in ("catmull_rom", "bilinear"):
        C = partial(I0, mu0, sv, ks, a.n, li, rd)
        m1 = P.move(C[a.n], C[a.n - 5])
        m2 = P.move(C[a.n - 5], C[a.n - 10])
        blocks = [{"from": m, "to": m + 5, **P.move(C[m + 5], C[m])}
                  for m in range(LIN.N_REG, a.n - 4, 5)]
        single = [{"vector": m - 1, **{x: P.move(C[m], C[m - 1])[x]
                                       for x in ("max", "at", "n_above_1e-3")}}
                  for m in range(LIN.N_REG + 1, a.n + 1)]
        out[rd] = {"n_minus_5_to_n": m1, "n_minus_10_to_n_minus_5": m2,
                   "blocks": blocks, "single": single,
                   "within": bool(m1["max"] <= LIMIT and m2["max"] <= LIMIT)}
    ok = out["catmull_rom"]["within"]
    res = {"gate": "G2.12", "convention": "in", "n": a.n, "k": k,
           "preview": a.preview, "limit": LIMIT, "reading": "catmull_rom",
           "cubic": out["catmull_rom"], "bilinear": out["bilinear"],
           "solve_dirs": [d[1] for d in dirs],
           "script_sha256": P.sha256(os.path.abspath(__file__)),
           "command": " ".join([os.path.basename(sys.executable)] + sys.argv)}
    if not a.preview:
        res["verdict"] = "PASS" if ok else "FAIL"
    c, b = out["catmull_rom"], out["bilinear"]
    L = [f"# G2.12 in the convention \"in\", n = {a.n}"
         + (" — preview (no gate, no verdict)" if a.preview else ""), "",
         f"Script `{os.path.basename(__file__)}` sha256 {res['script_sha256']}.", "",
         "Gate text (copy `stageA/GATES_STAGE_A_1m.md`):", "", text, ""]
    if not a.preview:
        L += [f"## Result at n = {a.n}: **{res['verdict']}**", ""]
    L += [f"Vectors: the 26 registered, then the extra modes 1..{k}; the lattice "
          "\"in\" (b10_in), coarse layers; the scheme's reading (Catmull-Rom), the "
          "bilinear beside it.", "",
          f"- n − 5 → n: {P.fmt(c['n_minus_5_to_n'], LIMIT)} (bilinear "
          f"{b['n_minus_5_to_n']['max']:.3e})",
          f"- n − 10 → n − 5: {P.fmt(c['n_minus_10_to_n_minus_5'], LIMIT)} (bilinear "
          f"{b['n_minus_10_to_n_minus_5']['max']:.3e})", "", "Blocks of 5:", ""]
    for x, y in zip(c["blocks"], b["blocks"]):
        L.append(f"- {x['from']} → {x['to']}: {x['max']:.3e} at {x['at']}; cells "
                 f"> 0.1%: {x['n_above_1e-3']}; per band "
                 f"{np.round(x['max_per_band'], 5).tolist()}; per row "
                 f"{np.round(x['max_per_row'], 5).tolist()} (bilinear "
                 f"{y['max']:.3e})")
    L += ["", "Single vectors beyond 26 (largest |ΔK|/K): " + ", ".join(
        f"{s['vector']}: {s['max']:.1e}" for s in c["single"]), "",
        "Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0 if (a.preview or ok) else 1


if __name__ == "__main__":
    sys.exit(main())
