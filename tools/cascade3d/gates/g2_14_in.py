"""G2.14 at 26 + k (order AA, AA1): the cells with the tangent chains attached by
branch against the convention of the tables, with the 26 registered vectors and the
first k extra modes.  Text: ``stageA/GATES_STAGE_A_1m.md`` ("G2.14 Tangent chains by
branch"), quoted verbatim in the result.

- Branch 0 reads the lattice "in" (``stageB/b10_in/lattice_k_in_*``, step 1, the 12
  coarse altitudes); branch 1 is the lattice "out", which holds no extra mode.  Branch
  1 of the stored response by layer (``assemble_coef.by_branch(dI_layers, "fine")``,
  index 1) is asserted zero in EVERY tangent file read (vectors 0..25 and extra modes
  1..k, four files each); if one entry is not zero the script stops with exit 3 and
  writes nothing.  With branch 1 zero its coefficient does not enter the cells; the
  script gives it a zero coefficient function.
- The convention of the tables: ``b10_in/lattice_k_table_*`` (the same nodes).
- Solves as ``g2_14k.inputs`` (scales of the registered vectors from ``stageB/b5/view``,
  extra modes scale 1).  Coarse layers; the scheme's reading (Catmull-Rom), the
  bilinear beside it.
- The registered rule: a cell above 0.5% -> the attachment by branch becomes the
  setting (rule 4) and its modes stay; none -> the convention stays.

One result file ``gates/G2.14/G2.14_in_kKK.md`` + ``.json`` when not a preview;
``--preview --outdir DIR`` writes ``G2.14_in_kKK_preview.*`` (never into ``gates/``).
Never overwrites.  Exit 0 written, 2 refused, 3 branch 1 not zero.

Usage (the gate, k = 15)::

    OMP_NUM_THREADS=1 taskset -c 4 $PY tools/cascade3d/gates/g2_14_in.py --k 15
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
import lattice_in as LIN  # noqa: E402

LIMIT = 5e-3
GATES = os.path.join(BC.S, "gates")
OUTDIR = os.path.join(GATES, "G2.14")


def out_paths(stem, preview, outdir):
    if preview:
        if outdir is None:
            raise SystemExit("--preview needs --outdir")
        if os.path.realpath(outdir).startswith(os.path.realpath(GATES)):
            raise SystemExit("a preview never writes into gates/")
        stem += "_preview"
    outdir = outdir or OUTDIR
    md, js = (os.path.join(outdir, stem + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; never overwritten")
    return md, js


def branch1_check(dirs):
    """Largest |branch 1| over every tangent file of the solves; per file."""
    import assemble_coef as AC

    rows = []
    for _j, d, _s in dirs:
        for i in range(1, 5):
            p = os.path.join(d, f"tangents_b{i}.npz")
            with np.load(p) as z:
                b1 = AC.by_branch(z["dI_layers"], "fine")[:, 1]
                rows.append((p, float(np.abs(b1).max()), int(b1.size)))
    return rows


def lattices(k, b10):
    import u3_lattice_k as U3

    (s, phi, h, Ui), _o = U3.load(b10, "in")
    (_s, _p, _h, Ut), _o2 = U3.load(b10, "table")
    c = LIN.cols(k)
    return (s, phi, h, Ui[..., c]), (s, phi, h, Ut[..., c])


def main(argv=None):
    import assemble_coef as AC
    import assemble_local as AL
    import g2_14k as G14K
    import lattice_interp as LI

    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--view", default=G14K.VIEW)
    ap.add_argument("--solves-in", default=G14K.SOLVES_IN)
    ap.add_argument("--b10", default=LIN.B10)
    a = ap.parse_args(argv)
    md, js = out_paths(f"G2.14_in_k{a.k:02d}", a.preview, a.outdir)
    text = P.gate_text("**G2.14 Tangent chains by branch", "**Control of the layered")
    n = LIN.N_REG + a.k
    I0, mu0, sv, ks, dirs = G14K.inputs(LIN.N_REG, a.k, a.solves, a.view,
                                        a.solves_in)
    b1 = branch1_check(dirs)
    bad = [r for r in b1 if r[1] != 0.0]
    if bad:
        for p, m, _sz in bad:
            print(f"branch 1 not zero: {p}: largest |entry| {m:.3e}")
        return 3
    li, lt = lattices(a.k, a.b10)
    hl = list(AL.layer_mids("coarse"))

    def zero(l, s, phi):
        return np.zeros(n)
    mvr = {}
    for rd in ("catmull_rom", "bilinear"):
        ref = AC.cells(I0, mu0, sv, ks, n, ucoef=LI.coef(lt, hl, rd))
        br = AC.cells(I0, mu0, sv, ks, n, branches=(LI.coef(li, hl, rd), zero))
        mvr[rd] = P.move(br, ref)
    mv = mvr["catmull_rom"]
    big = bool(mv["max"] > LIMIT)
    outcome = ("a cell moves by more than 0.5%: the attachment by branch becomes the "
               "setting (rule 4) and its modes stay" if big else
               "no cell moves by more than 0.5%: the convention stays")
    res = {"gate": "G2.14", "convention_branch0": "in", "k": a.k, "n_vectors": n,
           "preview": a.preview, "limit": LIMIT, "lattice_reading": "catmull_rom",
           "by_branch_vs_convention": mv,
           "by_branch_vs_convention_bilinear": mvr["bilinear"],
           "branch1": {"files": len(b1), "entries": int(sum(r[2] for r in b1)),
                       "largest_abs": max(r[1] for r in b1)},
           "solve_dirs": [d[1] for d in dirs],
           "script_sha256": P.sha256(os.path.abspath(__file__)),
           "command": " ".join([os.path.basename(sys.executable)] + sys.argv)}
    if not a.preview:
        res["outcome"] = outcome
    L = [f"# G2.14: tangent chains by branch, 26 + {a.k} vectors"
         + (" — preview (no gate, no outcome)" if a.preview else ""), "",
         f"Script `{os.path.basename(__file__)}` sha256 {res['script_sha256']}.", "",
         "Gate text (copy `stageA/GATES_STAGE_A_1m.md`):", "", text, ""]
    if not a.preview:
        L += [f"## Outcome: **{outcome}**", ""]
    L += [f"Vectors: the 26 registered and the extra modes 1..{a.k} (n = {n}). Branch "
          f"0 on the lattice \"in\" (b10_in), branch 1: zero in all {len(b1)} tangent "
          f"files read ({res['branch1']['entries']} entries), so its lattice does not "
          "enter; against the tables' convention (b10_in, lattice_k_table). Coarse "
          "layers; the scheme's reading (Catmull-Rom), the bilinear beside it.", "",
          f"By branch against the tables' convention: {P.fmt(mv, LIMIT)}; cells above "
          f"0.5%: {mv['n_above_5e-3']} (bilinear {mvr['bilinear']['max']:.3e}, "
          f"{mvr['bilinear']['n_above_5e-3']} cells).",
          f"Per band {np.round(mv['max_per_band'], 5).tolist()}; per row "
          f"{np.round(mv['max_per_row'], 5).tolist()}; per species "
          f"{np.round(mv['max_per_species'], 5).tolist()}.", "",
          "Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0


if __name__ == "__main__":
    sys.exit(main())
