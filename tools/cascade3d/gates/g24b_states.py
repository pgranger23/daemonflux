"""States of the second evaluation of G2.3 after G2.4(b) (``GATES.md``, entry of
2026-11-30, section 4, and its addition of the same day).

Writes one cells file with the keys of ``run_solve3d.py combine`` (``phi_cut``,
``phi_cut_M8``, ``phi_0``, the axes, ``species``, ``tags``):

- ``--x X --lam L`` (default): ``phi_cut = B + L (X - A)`` cell by cell, with B the
  frozen ``caps_M8/cap10_B/cells_M8.npz``, A ``caps_M8/cap10_A/cells_M8.npz`` and X a
  cells file of ``shift_cells.py`` (V_A, or V_A^rot).  ``phi_0`` is that of B; it is
  checked equal to those of A and X.
- ``--as-is``: X itself (``phi_cut = X``, ``phi_0`` of X, checked equal to B's).

The file also holds ``lam`` (NaN with ``--as-is``), ``kind``, the paths and sha256
of the three inputs (``sources_json``) and whether X is rotated.  It is never
overwritten.  ``g2_3_file.py --cap10-cells FILE`` takes the cap-10 slot from it.

Usage::

    $PY tools/cascade3d/gates/g24b_states.py OUT.npz --x V_A.npz --lam 1
    $PY tools/cascade3d/gates/g24b_states.py OUT.npz --x V_A.npz --as-is
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
CAPS = os.path.join(N3, "c2", "solver", "caps_M8")
B_CELLS = os.path.join(CAPS, "cap10_B", "cells_M8.npz")
A_CELLS = os.path.join(CAPS, "cap10_A", "cells_M8.npz")
AXES = ("e_band_edges_GeV", "cosz_edges", "azimuth_edges_deg")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def state(b, a, x, lam=None):
    """``(phi_cut, phi_0)``: B + lam (X - A), or X itself when ``lam`` is None.

    ``b``, ``a``, ``x``: mappings with ``phi_cut``, ``phi_0``, the axes and
    ``species``; all axes, species and ``phi_0`` must agree."""
    for k in AXES + ("species", "phi_0"):
        if not (np.array_equal(b[k], a[k]) and np.array_equal(b[k], x[k])):
            raise SystemExit(f"{k} differs between B, A and X")
    pb, pa, px = (np.asarray(c["phi_cut"], float) for c in (b, a, x))
    if not (pb.shape == pa.shape == px.shape):
        raise SystemExit("cells: shapes differ")
    if lam is None:
        return px.copy(), np.asarray(x["phi_0"], float)
    return pb + float(lam) * (px - pa), np.asarray(b["phi_0"], float)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--x", required=True, help="V_A or V_A^rot (shift_cells.py)")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--as-is", action="store_true", help="X itself")
    ap.add_argument("--b", default=B_CELLS)
    ap.add_argument("--a", default=A_CELLS)
    ap.add_argument("--kind", default="", help="label stored in the file")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    b, aa, x = np.load(a.b), np.load(a.a), np.load(a.x)
    lam = None if a.as_is else a.lam
    pc, p0 = state(b, aa, x, lam)
    if not np.all(np.isfinite(pc)) or np.any(pc <= 0):
        raise SystemExit("state: non-finite or non-positive cells")
    rot = bool(x["rotate"]) if "rotate" in x.files else False
    kind = a.kind or (
        ("V_A^rot" if rot else "V_A") + " as is"
        if a.as_is
        else f"B + {a.lam:g} ({'V_A^rot' if rot else 'V_A'} - A)"
    )
    src = {
        k: [os.path.abspath(p), sha256(p)]
        for k, p in (("B", a.b), ("A", a.a), ("X", a.x))
    }
    np.savez(
        a.out,
        phi_cut=pc,
        phi_cut_M8=pc,
        phi_0=p0,
        **{k: np.asarray(b[k]) for k in AXES},
        species=np.asarray(b["species"]),
        tags=np.asarray(f"state: {kind}"),
        lam=np.asarray(np.nan if lam is None else float(lam)),
        kind=np.asarray(kind),
        x_rotated=np.asarray(rot),
        sources_json=json.dumps(src),
        command=" ".join(sys.argv),
    )
    print(f"wrote {a.out}: {kind}; cells {pc.shape}, min {pc.min():.4g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
