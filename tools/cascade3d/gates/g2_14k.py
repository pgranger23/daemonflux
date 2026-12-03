"""The reading of k for G2.14 (registered in ``stageA/GATES_STAGE_A_1z.md``, quoted
verbatim): ``gates/G2.14/G2.14_k_bNN.md`` / ``.json``, one result file per block,
never overwritten.

C(k): the 4800 cells of the site with the node-local attachment in the convention
"in" (every segment reads the lattice "in"), the scheme's reading of the lattice
(Catmull-Rom on the registered step at the 12 coarse altitudes; ``stageB/b10_in``,
``u3_lattice_k.py``), coarse layers, summed over the first 26 registered vectors
(``stageB/solves/vec_00..25``, scales from ``stageB/b5/view``) and the first k extra
modes (``stageB/solves_in/extra_KK``, scale 1).  The coefficient of an extra mode at
a node is the projection of the node's member "in" on the mode's vector.

- Block b' = extra modes 5b' - 4 .. 5b'; its move is the largest
  |C(5b') / C(5b' - 5) - 1| over the cells (the |ΔK|/K of G2.12).
- The rule: the reading ends at the first b' >= 2 at which block b' - 1 and block b'
  each move no cell by more than 0.1% of K; then k = 5b'.  Ceiling 6 blocks.
- Reported without a rule: the move of every single mode and its cell; the cells
  above 0.1%; the pattern over rows and bands; "in" against the tables' convention
  with the same modes (the measure of G2.14, its 0.5% beside it); the estimate of
  the tail [e]: the largest move per unit of rms coefficient among the solved modes
  times the rms over the lattice of what the members hold outside the solved basis.

``--blocks b`` evaluates blocks 1 .. b (needs modes 1 .. 5b solved).  ``--preview-n07``
(for the test only): 7 registered vectors and no extra mode, the cells "in" against
the tables', written to ``stageB/preview_n07/G2.14k_n07_preview.*``.

Usage::

    taskset -c 4-7 $PY tools/cascade3d/gates/g2_14k.py --blocks 1
"""

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import b_common as BC  # noqa: E402
import u3_lattice_k as U3  # noqa: E402

S = BC.S
COPY = os.path.join(S, "stageA", "GATES_STAGE_A_1z.md")
B10 = os.path.join(S, "stageB", "b10_in")
SOLVES_IN = os.path.join(S, "stageB", "solves_in")
VIEW = os.path.join(S, "stageB", "b5", "view")
B9 = os.path.join(S, "stageB", "b9_in")
OUTDIR = os.path.join(S, "gates", "G2.14")
LIMIT_BLOCK = 1e-3
LIMIT_G214 = 5e-3
N_REG = 26
CEILING = 6


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def reading_text(path=COPY):
    s = open(path).read()
    i = s.index("**The reading of k for G2.14 (registered here")
    j = s.index("**Decisions of the manager.**", i)
    return s[i:j].rstrip()


def rule(block_moves):
    """The first b' >= 2 at which blocks b' - 1 and b' are both within 0.1%, or
    None."""
    for b in range(2, len(block_moves) + 1):
        if block_moves[b - 2] <= LIMIT_BLOCK and block_moves[b - 1] <= LIMIT_BLOCK:
            return b
    return None


def partial_cells(I0, mu0, sv, ks, n_vec, lat):
    import assemble_coef as AC
    import assemble_local as AL
    import lattice_interp as LI

    hl = list(AL.layer_mids("coarse"))
    base, parts = AC.iaz_parts(I0, mu0, sv, n_vec, "coarse",
                               ucoef=LI.coef(lat, hl, "catmull_rom"))
    cum = base + np.cumsum(parts, axis=0)
    return [AL.cells_from(mu0, cum[k], ks) for k in range(n_vec)]


def inputs(n_reg, n_ext, solves, view, solves_in):
    import assemble_local as AL
    import g2_7
    import kernelset as K

    dirs = list(BC.solved(n_reg, solves, view))
    for m in range(1, n_ext + 1):
        d = os.path.join(solves_in, f"extra_{m:02d}")
        if not all(os.path.exists(os.path.join(d, f"tangents_b{i}.npz"))
                   for i in range(1, 5)):
            raise SystemExit(f"extra mode {m} is not solved ({d})")
        dirs.append((n_reg + m - 1, d, 1.0))
    I0, mu0, sv = AL.load_solves(dirs)
    return I0, mu0, sv, K.KernelSet.load(g2_7.KS_PATH), dirs


def lattices(b10, n_reg, n_ext):
    (s, phi, h, Ui), Oi = U3.load(b10, "in")
    (_s, _p, _h, Ut), _Ot = U3.load(b10, "table")
    cols = list(range(n_reg)) + list(range(U3.N_REG, U3.N_REG + n_ext))
    return (s, phi, h, Ui[..., cols]), (s, phi, h, Ut[..., cols]), Oi, Ui


def cmd_preview(a):
    import b_preview as P

    md, js = P.out_paths("G2.14k", 7, True, a.preview_outdir)
    I0, mu0, sv, ks, _d = inputs(7, 0, a.solves, BC.B3, a.solves_in)
    li, lt, _O, _U = lattices(a.b10, 7, 0)
    ci = partial_cells(I0, mu0, sv, ks, 7, li)[-1]
    ct = partial_cells(I0, mu0, sv, ks, 7, lt)[-1]
    mv = P.move(ci, ct)
    res = {"preview": True, "n_reg": 7, "k": 0, "in_vs_tables": mv,
           "limit_G2.14": LIMIT_G214,
           "script_sha256": sha256(os.path.abspath(__file__)),
           "command": " ".join(sys.argv)}
    L = P.header("G2.14 reading of k: the cells 'in' against the tables', 7 "
                 "registered vectors, no extra mode", os.path.abspath(__file__),
                 True, 7)
    L += [f"'in' against the tables' convention: {P.fmt(mv, LIMIT_G214)}; cells above "
          f"0.5%: {mv['n_above_5e-3']} (the preview of G2.14 of order S: 2.776% at "
          "[0, 4, 0, 11], 929 cells).", "", "Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0


def cmd_blocks(a):
    import b_preview as P

    b = a.blocks
    if not 1 <= b <= CEILING:
        raise SystemExit(f"blocks 1 .. {CEILING}")
    md, js = (os.path.join(a.outdir, f"G2.14_k_b{b:02d}" + s) for s in (".md",
                                                                       ".json"))
    for p in (md, js):
        if os.path.exists(p):
            print(f"{p} exists; never overwritten")
            return 2
    text = reading_text(a.copy)
    n_ext = 5 * b
    I0, mu0, sv, ks, dirs = inputs(N_REG, n_ext, a.solves, a.view, a.solves_in)
    li, lt, Oi, Uall = lattices(a.b10, N_REG, n_ext)
    n_vec = N_REG + n_ext
    Ci = partial_cells(I0, mu0, sv, ks, n_vec, li)
    Ct = partial_cells(I0, mu0, sv, ks, n_vec, lt)

    def C(k):
        return Ci[N_REG + k - 1]
    blocks = []
    for bb in range(1, b + 1):
        m = P.move(C(5 * bb), C(5 * bb - 5))
        blocks.append({"block": bb, "modes": [5 * bb - 4, 5 * bb], **m})
    single = []
    rmsu = np.sqrt((Uall[..., U3.N_REG:U3.N_REG + n_ext] ** 2).mean(axis=(0, 1, 2)))
    for k in range(1, n_ext + 1):
        m = P.move(C(k), C(k - 1))
        single.append({"mode": k, "max": m["max"], "at": m["at"],
                       "n_above_1e-3": m["n_above_1e-3"],
                       "rms_coefficient": float(rmsu[k - 1])})
    per_unit = max(s_["max"] / s_["rms_coefficient"] for s_ in single
                   if s_["rms_coefficient"] > 0)
    kidx = list(U3.KS).index(n_ext)
    rms_out = float(np.sqrt(Oi[..., kidx].mean()))
    tail = per_unit * rms_out
    bm = [x["max"] for x in blocks]
    end = rule(bm)
    g214 = P.move(Ci[-1], Ct[-1])
    res = {"reading": "G2.14 k", "blocks_evaluated": b, "n_extra": n_ext,
           "block_moves": blocks, "single_modes": single,
           "reading_ends": end is not None, "ends_at_block": end,
           "k": (5 * end) if end else None,
           "ceiling_reached_without_end": bool(end is None and b == CEILING),
           "in_vs_tables_same_modes": g214, "limit_G2.14": LIMIT_G214,
           "tail_estimate": {"largest_move_per_unit_rms_coefficient": per_unit,
                             "rms_outside_over_lattice": rms_out, "estimate": tail},
           "inputs_sha256": {
               "extra_inputs": {str(m): sha256(os.path.join(B9, f"extra_{m:02d}.npz"))
                                for m in range(1, n_ext + 1)},
               "lattice_parts": {os.path.basename(p): sha256(p) for p in
                                 sorted(glob.glob(os.path.join(a.b10,
                                                               "lattice_k_*.npz")))},
               "extra_tangents": {f"{m}/{i}": sha256(os.path.join(
                   a.solves_in, f"extra_{m:02d}", f"tangents_b{i}.npz"))
                   for m in range(1, n_ext + 1) for i in range(1, 5)}},
           "command": " ".join(sys.argv),
           "script_sha256": sha256(os.path.abspath(__file__)),
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    L = [f"# G2.14: the reading of k, blocks 1 to {b}", "",
         "The reading as registered (copy `stageA/GATES_STAGE_A_1z.md`):", "", text,
         "", f"## The reading ends: **{'yes' if end else 'no'}**"
         + (f" (at block {end}; k = {5 * end})" if end else ""), ""]
    if end is None and b == CEILING:
        L += ["The ceiling of 6 blocks is reached without an end: no further mode is "
              "solved; to the PI with the numbers.", ""]
    L += ["| block | modes | largest \\|ΔK\\|/K | cell | cells > 0.1% |",
          "|---|---|---|---|---|"]
    for x in blocks:
        L.append(f"| {x['block']} | {x['modes'][0]}–{x['modes'][1]} | {x['max']:.3e} "
                 f"| {x['at']} | {x['n_above_1e-3']} |")
    L += ["", "Single modes (largest |ΔK|/K, cell, cells > 0.1%, rms coefficient):", ""]
    for s_ in single:
        L.append(f"- {s_['mode']}: {s_['max']:.2e} at {s_['at']}, {s_['n_above_1e-3']}"
                 f", {s_['rms_coefficient']:.2e}")
    last = blocks[-1]
    L += ["", f"Pattern of the last block: largest per band "
          + ", ".join(f"{v:.1e}" for v in last["max_per_band"]) + "; per row "
          + ", ".join(f"{v:.1e}" for v in last["max_per_row"]) + ".", "",
          f"'in' against the tables' convention with the same modes (the measure of "
          f"G2.14): {P.fmt(g214, LIMIT_G214)}; cells above 0.5%: "
          f"{g214['n_above_5e-3']}.", "",
          f"Estimate of the tail [e]: {per_unit:.3e} per unit of rms coefficient × "
          f"{rms_out:.3e} rms outside the solved basis = {tail:.3e}.", "",
          "Command:", "", f"    {res['command']}", "",
          f"Script sha256: {res['script_sha256']}", ""]
    os.makedirs(a.outdir, exist_ok=True)
    with open(js, "x") as fh:
        json.dump(res, fh, indent=1)
    with open(md, "x") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int)
    ap.add_argument("--preview-n07", action="store_true")
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--solves-in", default=SOLVES_IN)
    ap.add_argument("--view", default=VIEW)
    ap.add_argument("--b10", default=B10)
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--preview-outdir", default=None)
    ap.add_argument("--copy", default=COPY)
    a = ap.parse_args(argv)
    if a.preview_n07:
        return cmd_preview(a)
    if a.blocks is None:
        raise SystemExit("--blocks b or --preview-n07")
    return cmd_blocks(a)


if __name__ == "__main__":
    sys.exit(main())
