"""Gate G2.12 (convergence over the modes; stage B): G2.12_n<NN>.md / .json in
``$N3/c2/solver/gates/G2.12/``, one result file per n, never overwritten.

Binding text quoted from ``stageA/GATES_STAGE_A_1m.md`` ("G2.12 Convergence over the
modes").  The cells of the site with the node-local attachment (``assemble_local``,
coarse layers, lattice of step 1), as partial sums over the first n vectors of the
basis (vector 0 = mode 0, the cap of the site at h = 0), from one set of solves.
Pass at n: the partial sums at n - 5 and n differ by at most 0.1% of K in every cell
(|ΔK|/K = |cell_n / cell_{n-5} - 1|, Φ_0 common), and so do those at n - 10 and
n - 5.  Reported: the largest move of every block of 5 from the first on and of every
single vector, the cell where it lies, the pattern over rows and bands.

Usage::

    $PY tools/cascade3d/gates/g2_12.py --n 26
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import b_common as BC  # noqa: E402

COPY = os.path.join(BC.S, "stageA", "GATES_STAGE_A_1m.md")
OUTDIR = os.path.join(BC.S, "gates", "G2.12")
LIMIT = 0.001


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def gate_text(path=COPY):
    s = open(path).read()
    i = s.index("**G2.12 Convergence over the modes (gated).**")
    j = s.index("**G2.13", i)
    return s[i:j].rstrip()


def main(argv=None):
    import assemble_local as AL

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--b3", default=BC.B3)
    a = ap.parse_args(argv)
    if a.n < 11:
        raise SystemExit("G2.12 needs n >= 11 (blocks n - 10, n - 5, n)")
    md, js = (os.path.join(a.outdir, f"G2.12_n{a.n:02d}" + s) for s in (".md",
                                                                         ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; result files are never overwritten")
    text = gate_text()
    I0, mu0, sv, lat, ks = BC.inputs(a.n, 1, a.solves, a.b3)
    base, parts = AL.iaz_parts(I0, mu0, sv, lat, a.n, "coarse")
    cum = base + np.cumsum(parts, axis=0)          # partial sums at n' = 1 .. n
    cells = {k: AL.cells_from(mu0, cum[k - 1], ks) for k in range(1, a.n + 1)}
    single = []
    for k in range(2, a.n + 1):
        m, at, r = BC.rel_move(cells[k], cells[k - 1])
        single.append({"vector": k - 1, "max": m, "at": at})
    blocks = []
    for k in range(5, a.n + 1, 5):
        if k - 5 < 1:
            continue
        m, at, r = BC.rel_move(cells[k], cells[k - 5])
        blocks.append({"from": k - 5, "to": k, "max": m, "at": at, **BC.pattern(r)})
    m1, at1, r1 = BC.rel_move(cells[a.n], cells[a.n - 5])
    m2, at2, r2 = BC.rel_move(cells[a.n - 5], cells[a.n - 10])
    ok = bool(m1 <= LIMIT and m2 <= LIMIT)
    res = {"gate": "G2.12", "n": a.n, "verdict": "PASS" if ok else "FAIL",
           "limit": LIMIT, "n_minus_5_to_n": {"max": m1, "at": at1, **BC.pattern(r1)},
           "n_minus_10_to_n_minus_5": {"max": m2, "at": at2, **BC.pattern(r2)},
           "blocks": blocks, "single": single,
           "what_follows": ("pass: the setting is n modes, step B6 follows" if ok
                            else ("no pass: the next test at n + 5" if a.n < 51
                                  else "no pass at n = 51: to the PI, no further "
                                  "solve")),
           "command": " ".join(sys.argv),
           "script_sha256": sha256(os.path.abspath(__file__))}
    os.makedirs(a.outdir, exist_ok=True)
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    sp = ("nue", "antinue", "numu", "antinumu")
    L = ["# Gate G2.12: convergence over the modes", "", text, "",
         f"## Result at n = {a.n}: **{res['verdict']}**", "", res["what_follows"], "",
         f"- n − 5 → n: largest |ΔK|/K {m1:.2e} at {sp[at1[0]]}, band {at1[1]}, row "
         f"{at1[2]}, az {at1[3]} (limit {LIMIT})",
         f"- n − 10 → n − 5: largest |ΔK|/K {m2:.2e} at {sp[at2[0]]}, band {at2[1]}, "
         f"row {at2[2]}, az {at2[3]}", "", "Blocks of 5:", ""]
    for b in blocks:
        L.append(f"- {b['from']} → {b['to']}: {b['max']:.2e} at {b['at']}")
    L += ["", "Single vectors (largest |ΔK|/K):", "",
          ", ".join(f"{s['vector']}: {s['max']:.1e}" for s in single), "",
          "Command:", "", f"    {res['command']}", "",
          f"Script sha256: {res['script_sha256']}", ""]
    with open(md, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
